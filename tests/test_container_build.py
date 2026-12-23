# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Packaging a container: provenance, staging, build argv, and the interrupt guard.

A cold build is 2.5-4 hours, so everything up to and after `docker build` is tested
without one: a fake git repo on disk, a fake `docker` on PATH, and no daemon.
"""

import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import yaml

from tt_kernel import build, oci
from tt_kernel.build import BuildError, InterruptGuard

from test_container_manifest import BASE


# ------------------------------------------------------------------ fixtures


@pytest.fixture(autouse=True)
def _no_real_skopeo(monkeypatch):
    """Force ``oci.save``'s docker-save fallback, which ``_fake_docker`` mocks.

    When ``skopeo`` is on PATH (it is on a GitHub runner, but not on many dev boxes),
    ``oci.save`` shells out to ``skopeo copy docker-daemon:<image> …`` against the real
    daemon — which has no such image in these tests, so the copy fails. Pretending skopeo is
    absent routes every test through the deterministic ``docker save`` path the fake driver
    already handles, so the build tests pass whether or not the host has skopeo installed.
    """
    monkeypatch.setattr(oci, "_skopeo", lambda: None)


def _fake_metal(root: Path, *, commit: bool = True) -> Path:
    """A directory that passes the tt-metal shape check, optionally a git repo."""
    metal = root / "tt-metal"
    (metal / "tt_metal" / "python_env").mkdir(parents=True)
    (metal / "tt_metal" / "python_env" / "requirements-dev.txt").write_text(
        "--extra-index-url https://download.pytorch.org/whl/cpu\n"
        "torch==2.11.0 ; platform_machine == 'x86_64'\n"
    )
    (metal / "models" / "common").mkdir(parents=True)
    (metal / "models" / "common" / "mod.py").write_text("x = 1\n")
    (metal / "build_metal.sh").write_text("#!/bin/bash\n")
    # the submodule sentinel tt-metal's CMakeLists.txt checks for
    sentinel = metal / "tt_metal" / "third_party" / "umd" / "CMakeLists.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("# umd\n")
    # things that must NOT reach the build context
    (metal / ".cpmcache").mkdir()
    (metal / ".cpmcache" / "huge").write_text("x" * 100)
    (metal / "build_Release").mkdir()
    (metal / "build_Release" / "obj").write_text("x")
    (metal / "docs").mkdir()
    (metal / "docs" / "d.md").write_text("d")
    if commit:
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "init", "-q", str(metal)], check=True)
        subprocess.run(["git", "-C", str(metal), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(metal), "commit", "-qm", "i"], check=True, env=env)
    return metal


def _manifest_file(tmp_path: Path, metal: Path, **over) -> Path:
    raw = json.loads(json.dumps(BASE))
    raw["source"] = dict(raw["source"], tt_metal=str(metal), code=["models/common"])
    raw.update(over)
    p = tmp_path / "tt-model.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def _no_network(monkeypatch):
    """resolve_git_ref must not reach the network in these tests."""
    monkeypatch.setattr(build, "resolve_git_ref", lambda repo, ref: "s" * 40)


def _git_repo(root: Path, *files: str) -> Path:
    """A real, local git repo — so resolve_git_ref and `git clone` can run for real
    against it, with no network involved."""
    for f in files:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "i"], check=True, env=env)
    return root


# ------------------------------------------------------------------ provenance


def test_a_directory_without_tt_metal_is_refused(tmp_path):
    (tmp_path / "nope").mkdir()
    m_path = _manifest_file(tmp_path, tmp_path / "nope")
    with pytest.raises(BuildError, match="does not look like a tt-metal checkout"):
        build.stage(m_path, out_root=tmp_path / "out")


def test_the_head_sha_and_clean_state_are_recorded(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert len(staged.built["tt_metal"]["sha"]) == 40
    assert staged.built["tt_metal"]["dirty"] is False


def test_an_uncommitted_tree_is_packaged_but_recorded_as_dirty(tmp_path, monkeypatch):
    """Packaging a dirty tree is the point of the hermetic default — but it is RECORDED."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    (metal / "models" / "common" / "mod.py").write_text("x = 2  # uncommitted\n")
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.built["tt_metal"]["dirty"] is True


def test_runtime_refs_are_pinned_to_shas(tmp_path, monkeypatch):
    """A branch name in the manifest becomes a sha in the published one — the whole
    point: a plugin that moves under a validated model is the bug this prevents."""
    monkeypatch.setattr(build, "resolve_git_ref", lambda repo, ref: "a" * 40)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.manifest.runtime["plugin"]["sha"] == "a" * 40
    assert staged.built["plugin"] == {
        "repo": "https://github.com/tenstorrent/vllm-tt-plugin", "sha": "a" * 40}


def test_a_full_sha_needs_no_remote_lookup():
    assert build.resolve_git_ref("https://x/y", "b" * 40) == "b" * 40


def test_extra_code_git_root_is_pinned_to_a_sha(tmp_path, monkeypatch):
    """A branch name in source.extra_code becomes a sha in the published manifest, the
    same guarantee runtime.plugin/vllm already get — a moving ref must not silently drift
    under a validated model."""
    metal = _fake_metal(tmp_path)
    extra = _git_repo(tmp_path / "adiff", "animatediff_ttnn/__init__.py")
    head = subprocess.run(["git", "-C", str(extra), "rev-parse", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.strip()

    real_resolve = build.resolve_git_ref
    monkeypatch.setattr(
        build, "resolve_git_ref",
        lambda repo, ref: real_resolve(repo, ref) if repo == str(extra) else "a" * 40,
    )
    src = dict(BASE["source"], tt_metal=str(metal), code=["models/common"],
               extra_code=[{"root": {"repo": str(extra), "ref": "HEAD"},
                            "paths": ["animatediff_ttnn"]}])
    staged = build.stage(_manifest_file(tmp_path, metal, source=src), out_root=tmp_path / "out")

    assert staged.manifest.source.extra_code[0].root.sha == head
    assert (staged.ctx / "code" / "animatediff_ttnn" / "__init__.py").exists()


def test_temporary_clones_are_cleaned_up_even_when_staging_fails(tmp_path, monkeypatch):
    """A failed build must not leave multi-GB clones sitting under ctx/."""
    metal = _fake_metal(tmp_path)
    extra = _git_repo(tmp_path / "adiff", "animatediff_ttnn/__init__.py")
    monkeypatch.setattr(build, "resolve_git_ref", lambda repo, ref: "HEAD")
    src = dict(BASE["source"], tt_metal=str(metal), code=["models/common"],
               # a path that does not exist under the cloned root, so stage_code raises
               # AFTER the clone has already landed under ctx/
               extra_code=[{"root": {"repo": str(extra), "ref": "HEAD"},
                            "paths": ["does_not_exist"]}])
    out = tmp_path / "out"
    with pytest.raises(BuildError, match="does not exist under"):
        build.stage(_manifest_file(tmp_path, metal, source=src), out_root=out)

    assert not (out / "my-model" / "ctx" / "extra-code-0").exists()


def test_an_unresolvable_ref_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(build.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 1, "", ""))
    with pytest.raises(BuildError, match="could not resolve ref"):
        build.resolve_git_ref("https://x/y", "no-such-branch")


@pytest.mark.parametrize("desc,expected", [
    ("v0.72.0-0-gabc1234567", "0.72.0"),
    ("v0.72.0-14-gabc1234567", "0.72.1.dev14"),
    ("v0.72.0-14-gabc1234567-dirty", "0.72.1.dev14+gabc1234567"),
])
def test_scm_version_mirrors_setuptools_scm(tmp_path, monkeypatch, desc, expected):
    monkeypatch.setattr(build, "_git", lambda *a, **k: desc)
    assert build.scm_version(tmp_path) == expected


def test_scm_version_falls_back_when_git_says_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "_git", lambda *a, **k: None)
    assert build.scm_version(tmp_path) == "0.0.0.dev0"


# ------------------------------------------------------------------ staging


def test_the_build_context_excludes_the_expensive_trees(tmp_path, monkeypatch):
    """Handing BuildKit the raw checkout would transfer .git (~5.7 GB) before the
    Dockerfile's excludes ever run."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    ctx_metal = staged.metal.context
    for gone in (".git", ".cpmcache", "build_Release", "docs", "models"):
        assert not (ctx_metal / gone).exists(), gone
    assert (ctx_metal / "tt_metal").is_dir()   # the tree itself survives


def test_models_is_excluded_from_the_context_so_the_allowlist_is_the_only_source(
        tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert not (staged.metal.context / "models").exists()
    assert (staged.ctx / "code" / "models" / "common" / "mod.py").exists()


def test_a_missing_code_entry_is_an_error_not_a_skip(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    src = dict(BASE["source"], tt_metal=str(metal), code=["models/common", "models/gone"])
    with pytest.raises(BuildError, match="models/gone"):
        build.stage(_manifest_file(tmp_path, metal, source=src), out_root=tmp_path / "out")


def test_weights_and_junk_never_ride_along_in_code(tmp_path, monkeypatch):
    """Weights are a POINTER in this design; a stray .safetensors would silently make
    the repo enormous."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    (metal / "models" / "common" / "w.safetensors").write_text("W")
    (metal / "models" / "common" / "__pycache__").mkdir()
    (metal / "models" / "common" / "__pycache__" / "x.pyc").write_text("c")
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    code = staged.ctx / "code" / "models" / "common"
    assert (code / "mod.py").exists()
    assert not (code / "w.safetensors").exists()
    assert not (code / "__pycache__").exists()


def test_the_generated_scripts_and_docker_assets_land_in_the_context(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    for f in ("install_engine.sh", "verify.sh", "Dockerfile", "entrypoint.sh"):
        assert (staged.ctx / f).is_file(), f
    assert (staged.ctx / "install_engine.sh").read_text().startswith("#!/bin/bash\nset -euxo")


def test_a_missing_lock_file_is_an_error(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    rt = dict(json.loads(json.dumps(BASE))["runtime"], lock="nope.lock")
    with pytest.raises(BuildError, match="does not exist"):
        build.stage(_manifest_file(tmp_path, metal, runtime=rt), out_root=tmp_path / "out")


def test_the_code_digest_changes_when_the_code_changes(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    a = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    (metal / "models" / "common" / "mod.py").write_text("x = 99\n")
    b = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out2")
    assert a.built["code_sha256"] != b.built["code_sha256"]


# ------------------------------------------------------------------ build argv


def test_build_argv_carries_the_named_metal_context_and_the_args(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    argv = build.build_argv(staged)
    assert argv[:2] == ["docker", "build"]
    assert f"metalsrc={staged.metal.context}" in argv
    assert f"--build-arg" in argv
    joined = " ".join(argv)
    assert "METAL_MODE=local" in joined
    assert "TT_MODEL_KIND=vllm" in joined
    assert "MODEL_PROFILES=p150x4" in joined
    assert argv[-1] == str(staged.ctx)


def test_builtin_models_is_suppressed_only_when_an_extension_ships(tmp_path, monkeypatch):
    """"0" for a builtin-registry model would register ZERO architectures."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    plain = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "o1")
    assert plain.build_args["TT_VLLM_BUILTIN_MODELS"] == ""
    assert plain.build_args["EXTRA_MODELS_DIR"] == ""

    rt = dict(json.loads(json.dumps(BASE))["runtime"], extension="models/common/ext")
    ext = build.stage(_manifest_file(tmp_path, metal, runtime=rt), out_root=tmp_path / "o2")
    assert ext.build_args["TT_VLLM_BUILTIN_MODELS"] == "0"
    assert ext.build_args["EXTRA_MODELS_DIR"].endswith("/extra_models")


def test_the_build_tag_is_provisional(tmp_path, monkeypatch):
    """`stage` cannot know the image's digest — it does not exist until the build runs — so
    it names the output provisionally and `finalize` retags by digest."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.image == f"tt-model/my-model:build-{staged.built['tt_metal']['sha'][:9]}"
    assert staged.digest is None


def test_the_published_tag_is_the_image_digest(tmp_path, monkeypatch):
    """The old tag came from tt-metal's HEAD, which is not the image's identity: a
    republish that changed the plugin pin or the allowlist without moving that sha reused
    the tag, so a consumer's pull skipped the load and served the previous image."""
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    build.run_build(staged)
    final = build.retag_to_digest(staged)
    assert final == "tt-model/my-model:ee5226aec965"
    assert staged.digest.startswith("sha256:")
    assert staged.built["image"] == final
    assert staged.built["image_digest"] == staged.digest


def test_two_builds_with_the_same_content_get_the_same_tag(tmp_path, monkeypatch):
    """And the corollary: an unrelated commit in the metal tree no longer mints a new
    10 GB tag for byte-identical content."""
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)
    tags = []
    for i in range(2):
        staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / f"out{i}")
        build.run_build(staged)
        tags.append(build.retag_to_digest(staged))
    assert tags[0] == tags[1]


def test_a_missing_digest_is_a_clear_error(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, 'exit 1\n')
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    with pytest.raises(BuildError, match="could not read the digest"):
        build.retag_to_digest(staged)


# ------------------------------------------------------------------ model card


def _built(**over):
    b = {"tt_metal": {"sha": "a" * 40, "dirty": False, "scm_version": "0.72.1",
                      "pushed": True,
                      "remote": "https://github.com/tenstorrent/tt-metal"},
         "vllm": {"repo": "https://github.com/tenstorrent/vllm", "sha": "b" * 40},
         "code_sha256": "c" * 64, "created_at": "2026-01-01T00:00:00+00:00",
         "tt_model_version": "0.1.0"}
    b.update(over)
    return b


def _card(**over):
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw.update(over)
    m = ContainerManifest.model_validate(raw)
    return build.render_model_card(m, _built())


def test_a_single_profile_card_states_the_hardware_up_front_with_no_table():
    card = _card()
    assert "Runs on Tenstorrent **p150x4**" in card
    assert "--profile" not in card
    assert "## Serving profiles" not in card


def test_a_multi_profile_card_lists_every_profile_and_marks_the_default():
    profiles = [
        {"name": "p150x2", "hardware": "p150x2", "mesh_device": "P150x2",
         "max_num_seqs": 8, "max_model_len": 65536},
        {"name": "p150x4", "hardware": "p150x4", "mesh_device": "P150x4",
         "max_num_seqs": 32, "max_model_len": 131072},
    ]
    card = _card(serve_profiles=profiles, default_profile="p150x4")
    assert "`p150x2`" in card and "`p150x4` *(default)*" in card
    assert "## Serving profiles\n\nSelect a different serving profile using `--profile`." in card
    assert "Runs on Tenstorrent **p150x2** or **p150x4**" in card
    assert "| description |" not in card          # no profile described one


def test_a_described_profile_gets_a_description_column():
    profiles = [
        {"name": "fast", "hardware": "p150", "mesh_device": "P150",
         "description": "Lowest latency | one user"},
        {"name": "wide", "hardware": "p150x4", "mesh_device": "P150x4"},
    ]
    card = _card(serve_profiles=profiles, default_profile="fast")
    assert "| profile | hardware | mesh | description |" in card
    assert "| `fast` *(default)* | p150 | P150 | Lowest latency \\| one user |" in card
    assert "| `wide` | p150x4 | P150x4 |  |" in card


def test_the_title_names_the_boards():
    assert "\n# my-model on Tenstorrent p150x4\n" in _card()
    profiles = [{"name": "a", "hardware": "p150", "mesh_device": "P150"},
                {"name": "b", "hardware": "p150x4", "mesh_device": "P150x4"}]
    card = _card(serve_profiles=profiles, default_profile="a")
    assert "\n# my-model on Tenstorrent p150 and p150x4\n" in card


def test_the_card_names_the_tool_and_schema_and_links_the_repo():
    card = _card()
    assert "https://github.com/tenstorrent/tt-model-manager" in card
    assert "manifest schema 5.1" in card
    assert "0.1.0" in card  # the tt-model version that built it


def test_the_card_leads_with_the_authors_description():
    card = _card(card={"description": "Intended for agentic coding."})
    assert card.index("Intended for agentic coding.") < card.index("## Quickstart")


def test_attribution_is_a_block_quote_under_the_title_before_the_description():
    card = _card(card={"description": "A small model.",
                       "attribution": "Serves org/Upstream-7B\nby the Upstream team."})
    assert "> Serves org/Upstream-7B\n> by the Upstream team." in card
    assert card.index("# my-model") < card.index("> Serves") < card.index("A small model.")


def test_intended_use_comes_before_prerequisites_and_the_quickstart():
    card = _card(card={"intended_use": "Chat."})
    assert card.index("## Intended use") < card.index("## Prerequisites")
    assert card.index("## Prerequisites") < card.index("## Quickstart")


def test_prerequisites_are_derived_and_the_authors_extras_follow():
    bare = _card()
    section = bare[bare.index("## Prerequisites"):bare.index("## Quickstart")]
    assert ("[Tenstorrent CLI](https://github.com/tenstorrent/tt-cli/blob/main/docs/"
            "prerequisites.md)") in section
    assert "uv tool install tenstorrent" in section
    assert "or use tt-model alone" in section     # invariant 1: tt-cli is optional
    assert "- Docker" in section
    assert "- Tenstorrent hardware: **p150x4**" in section

    card = _card(card={"prerequisites": "- 64 GB of host RAM\n\nA PCIe Gen5 slot"})
    section = card[card.index("## Prerequisites"):card.index("## Quickstart")]
    # one list: the author's lines follow the derived bullets with no blank line between
    assert "**p150x4**\n- 64 GB of host RAM\n- A PCIe Gen5 slot\n" in section

    # numbered items and indented continuation lines are kept as written
    card = _card(card={"prerequisites": "1. A PCIe Gen5 slot\n   in an x16 lane"})
    assert "**p150x4**\n1. A PCIe Gen5 slot\n   in an x16 lane\n" in card


def test_no_attribution_quote_when_unset():
    assert "\n> " not in _card(card={"description": "x"})


def test_the_quickstart_is_tt_serve_with_a_tt_model_only_line():
    """`tt serve` installs and serves, so the fence is that one command. The tt-model line
    stays because AGENTS.md invariant 1 says the card must never need tt-cli."""
    card = _card()
    quick = card[card.index("## Quickstart"):card.index("## Capabilities")]
    assert "```bash\ntt serve you/my-model\n```" in quick
    assert quick.count("```bash") == 1
    assert "Without tt-cli: `tt-model serve you/my-model`." in quick
    assert "tt model pull" not in quick
    assert "`tt serve` downloads the Docker image" in quick
    assert "several minutes" in quick
    assert "Application startup complete" in quick


def test_a_vllm_card_names_the_openai_endpoint_and_the_weights_id():
    card = _card()
    assert "## Capabilities" in card
    assert "http://127.0.0.1:20000/v1" in card
    # Flow-neutral: the Quickstart offers a tt-model-only path, so a reader may never
    # have run `tt serve` at all.
    assert "or whichever port your serve command reported" in card
    assert "the port `tt serve` reported" not in card
    # the model id a client sends is the WEIGHTS repo, not this package's name
    assert '"model": "org/Weights-7B"' in card


def test_usage_is_the_authors_notes_under_capabilities():
    card = _card(card={"usage": "Send `tools` for function calling."})
    caps = card[card.index("## Capabilities"):card.index("## Expected performance")]
    assert "Send `tools` for function calling." in caps
    assert caps.index("http://127.0.0.1") < caps.index("Send `tools`")


def test_an_http_server_card_names_the_openai_api_only_when_declared():
    from test_container_run import HTTP

    assert "**not** an OpenAI-compatible" in _card(**HTTP)
    card = _card(**{**HTTP, "runtime": {**HTTP["runtime"], "openai_compatible": True}})
    assert "speaks the OpenAI chat API at `http://127.0.0.1:20000/v1`" in card
    assert "**not** an OpenAI-compatible" not in card


def test_a_fork_card_names_the_openai_endpoint_and_its_own_ready_line():
    """`vllm-fork` has a different launcher, ready line and serve path; until now no card
    test exercised it, which is how a reworded SERVER_DESC could break every fork card
    with the suite green."""
    from test_container_manifest import FORK

    card = _card(**FORK)
    assert "## Capabilities" in card
    assert "http://127.0.0.1:20000/v1" in card
    assert '"model": "org/Weights-7B"' in card
    assert "Server ready after" in card
    assert "not** an OpenAI-compatible" not in card


def test_the_card_documents_tool_calling_and_reasoning_when_declared():
    card = _card(serve={**BASE["serve"],
                        "capabilities": {"tool_parser": "hermes",
                                         "reasoning_parser": "deepseek_r1"}})
    assert "--tool-call-parser hermes" in card
    assert "finish_reason: tool_calls" in card
    assert "--reasoning_parser deepseek_r1" in card
    # one profile: stated once, unqualified
    assert "On `--profile" not in card


_REASONING = {**BASE["serve"], "capabilities": {"reasoning_parser": "deepseek_r1"}}


@pytest.mark.parametrize("version, field", [
    ("0.30.0", "`reasoning`"),
    ("0.11.1", "`reasoning`"),
    ("0.11.0", "`reasoning_content`"),
])
def test_the_reasoning_field_follows_the_packaged_vllm_version(version, field):
    """vLLM 0.11.1 renamed the response field to `reasoning` and 0.16.0 removed
    `reasoning_content`, so a card naming the old field sent clients to a missing key."""
    card = _card(serve=_REASONING, runtime={**BASE["runtime"], "vllm": {"version": version}})
    assert f"the thinking text arrives in {field}, apart from `content`." in card


@pytest.mark.parametrize("runtime", [
    {**BASE["runtime"], "vllm": {"wheel": "/tmp/vllm-0.30.0-py3-none-any.whl"}},
    {"vllm": {"repo": "https://github.com/tenstorrent/vllm", "ref": "bf98d556"},
     "model_dir": "models/common"},
])
def test_the_reasoning_field_names_both_when_the_vllm_version_is_unknown(runtime):
    kind = "vllm-fork" if "repo" in runtime["vllm"] else "vllm-plugin"
    card = _card(kind=kind, serve=_REASONING, runtime=runtime)
    assert ("the thinking text arrives in `reasoning` (`reasoning_content` on vLLM "
            "before 0.11.1), apart from `content`." in card)


def test_a_card_without_capabilities_claims_no_tool_calling():
    card = _card()
    assert "Tool calling is enabled" not in card
    assert "Reasoning output is separated" not in card


def _two_profiles(default_caps, other_caps):
    profiles = [
        {"name": "latency", "hardware": "p150x2", "mesh_device": "P150x2",
         "max_num_seqs": 1, "max_model_len": 65536, "capabilities": default_caps},
        {"name": "tools", "hardware": "p150x4", "mesh_device": "P150x4",
         "max_num_seqs": 32, "max_model_len": 131072, "capabilities": other_caps},
    ]
    return _card(serve_profiles=profiles, default_profile="latency")


def test_identical_capabilities_across_profiles_are_stated_once():
    caps = {"tool_parser": "hermes"}
    card = _two_profiles(caps, caps)
    assert card.count("--tool-call-parser hermes") == 1
    assert "On `--profile" not in card


def test_a_capability_only_a_non_default_profile_has_is_still_documented():
    """Reading only the default profile said nothing about tool calling here, while
    `tt serve --profile tools` started the server with the parser — directly under a
    table inviting the reader to pick that profile."""
    card = _two_profiles({}, {"tool_parser": "hermes"})
    assert "On `--profile tools`: tool calling is enabled (`--tool-call-parser hermes`)" in card
    assert "On `--profile latency`" not in card  # nothing to say about it


def test_a_capability_only_the_default_profile_has_is_qualified_not_universal():
    """The mirror image: a reasoning parser only the default sets must not be claimed
    for every profile.

    And it has to say which profile the reader already gets. "On `--profile latency`"
    alone reads as "only if you pass this", when a bare `serve` is in fact already on
    it — the same class of mistake as claiming it universally, in the other direction."""
    card = _two_profiles({"reasoning_parser": "qwen3"}, {})
    assert "On `--profile latency` (the default): reasoning output is separated" in card
    assert "Reasoning output is separated (" not in card  # no unqualified claim


def test_every_card_tells_readers_how_to_reach_the_author_and_the_tooling():
    """Three channels because they reach three different people. The one that reaches
    the bundle's AUTHOR is the repo's Discussions tab; `tt report issue` files against
    tenstorrent/tt-cli, so it is offered for `tt` problems, not for this package."""
    card = _card()
    assert "## Feedback" in card
    assert "https://huggingface.co/you/my-model/discussions" in card
    assert "tt report issue" in card
    assert "tenstorrent/tt-cli" in card
    assert "support@tenstorrent.com" in card
    # `tt report feedback` is still a stub that exits UNSUPPORTED
    assert "tt report feedback" not in card


# -- the authored sections -----------------------------------------------------------
# Everything the tool cannot derive: what the model is for, how fast it is, where it
# falls short. The renderer owns the ORDER so a reader finds the same thing in the same
# place on every card; the author owns the words.

_FULL_CARD = {
    "description": "A 7B dense decoder-only instruct model for chat and code.",
    "attribution": "Serves org/Upstream-7B by the Upstream team, unmodified.",
    "prerequisites": "- 64 GB of host RAM",
    "intended_use": "General chat and code assistance.",
    "quickstart": "Run `scripts/demo.py` for a chat demo.",
    "usage": "Send `tools` for function calling.",
    "performance": "78.1% GSM8K; 41 ms/token at batch 1 on p150x4.",
    "limitations": "No image input; only p150x4 was validated.",
    "licensing": "Weights under Apache-2.0; port code Apache-2.0.",
    "related": "See `you/my-model-p300x2` for the two-board build.",
    "license": {"id": "apache-2.0"},
    # Deliberately NOT the derivable defaults (text-generation / the weights repo): a
    # renderer that ignored the author's override would otherwise pass these tests.
    "pipeline_tag": "text2text-generation",
    "base_model": ["org/Upstream-A", "org/Upstream-B"],
}


def test_the_authored_sections_render_in_template_order():
    """A fixed order is the point of a template: a reader should not have to hunt for
    limitations in a different place on every card."""
    card = _card(card=_FULL_CARD)
    order = [
        "# my-model on Tenstorrent p150x4",
        "> Serves org/Upstream-7B",
        "A 7B dense decoder-only instruct model",
        "Runs on Tenstorrent",
        "## At a glance",
        "## Intended use",
        "## Prerequisites",
        "## Quickstart",
        "## Capabilities",
        "## Expected performance",
        "## Limitations",
        "## Licensing",
        "## Related packages",
        "## Feedback",
        "## Provenance",
    ]
    found = [card.index(h) for h in order]
    assert found == sorted(found), [h for h in order if h in card]


def test_each_authored_section_carries_the_authors_words():
    card = _card(card=_FULL_CARD)
    for key in ("description", "attribution", "prerequisites", "intended_use", "quickstart",
                "usage", "performance", "limitations", "licensing", "related"):
        assert _FULL_CARD[key] in card, key


def test_an_optional_section_the_author_skipped_is_absent_not_empty():
    card = _card(card={"description": "x", "performance": "fast", "limitations": "none"})
    assert "## Licensing" not in card
    assert "## Related packages" not in card
    assert "## Intended use" not in card


def test_performance_and_limitations_are_always_rendered():
    """Silence reads as "no limitations". An explicit "not provided" is both true and
    the same absence `tt-model publish` refuses on."""
    card = _card()
    assert "## Expected performance" in card
    assert "## Limitations" in card
    assert card.count("_Not provided by the package author._") == 2


def test_at_a_glance_derives_what_the_manifest_already_knows():
    card = _card(card=_FULL_CARD)
    assert "| Hardware | p150x4 |" in card
    assert "| Context | 131,072 tokens |" in card
    assert "| License | apache-2.0 |" in card


def test_at_a_glance_omits_a_row_it_cannot_fill():
    """A row reading "unknown" is worse than a shorter table."""
    card = _card()  # no card block at all
    assert "| License |" not in card
    assert "| Hardware | p150x4 |" in card  # still derived


# -- retired card fields ---------------------------------------------------------------

_RETIRED_CARD = {
    "description": "A chat model.",
    "architecture": "7B dense decoder-only",
    "status": "Experimental community bring-up",
    "out_of_scope_use": "Image input.",
    "limitations": "Only p150x4 was validated.",
    "risks": "Repetition loops above 25k tokens.",
}


def test_retired_card_fields_fold_into_their_replacements():
    from tt_kernel.container_manifest import CardSettings

    card = CardSettings.model_validate(_RETIRED_CARD)
    assert card.description == "A chat model. Architecture: 7B dense decoder-only."
    assert card.limitations == ("Only p150x4 was validated.\n\nOut of scope: Image input."
                                "\n\nRepetition loops above 25k tokens.")
    assert not any((card.architecture, card.status, card.out_of_scope_use, card.risks))


def test_each_retired_field_gets_one_note():
    from tt_kernel.container_manifest import CardSettings, card_retired_notes

    notes = card_retired_notes(CardSettings.model_validate(_RETIRED_CARD))
    assert len(notes) == 4
    assert "card.status is retired and was dropped" in notes
    assert "card.risks is retired; its text was moved into card.limitations" in notes
    assert card_retired_notes(CardSettings.model_validate({"description": "x"})) == []


def test_a_card_with_retired_fields_renders_none_of_the_retired_sections():
    card = _card(card=_RETIRED_CARD)
    for gone in ("| Architecture |", "| Status |", "Out-of-scope use",
                 "## Risks and safety considerations", "Experimental community bring-up"):
        assert gone not in card, gone
    assert "Repetition loops above 25k tokens." in card     # moved, not lost


def test_retired_fields_fold_through_the_real_loader(tmp_path):
    """Through load_container_manifest, not model_validate, so the canary sees whatever
    validation production applies."""
    import yaml
    from tt_kernel.container_manifest import card_retired_notes, load_container_manifest

    raw = json.loads(json.dumps(BASE))
    raw["card"] = _RETIRED_CARD
    path = tmp_path / "tt-model.yaml"
    path.write_text(yaml.safe_dump(raw))
    m = load_container_manifest(path)
    assert "Out of scope: Image input." in m.card.limitations
    assert len(card_retired_notes(m.card)) == 4


@pytest.mark.parametrize("card", [
    {"risks": ["a", "b"]},
    {"out_of_scope_use": {"a": 1}},
    {"architecture": "x", "description": 5},
])
def test_a_retired_field_that_is_not_text_is_a_field_error(card):
    from pydantic import ValidationError
    from tt_kernel.container_manifest import CardSettings

    with pytest.raises(ValidationError, match="must be text"):
        CardSettings.model_validate(card)


def test_an_empty_retired_field_still_gets_a_note():
    from tt_kernel.container_manifest import CardSettings, card_retired_notes

    card = CardSettings.model_validate({"status": None, "risks": "  "})
    assert card_retired_notes(card) == ["card.status is retired and was dropped",
                                        "card.risks is retired and was dropped"]


# -- the LLM performance-table check ----------------------------------------------------

_PERF_TABLE = """Top-1 agreement with the reference: 98.7%.

| profile | ISL | OSL | concurrency | N | TTFT (ms) | prefill tok/s/u | decode tok/s/u | E2EL (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 128 | 128 | 1 | 1 | 11 | 11,402 | 189 | 0.69 |
"""


def _perf_gaps(performance, kind="vllm-plugin"):
    from tt_kernel.container_manifest import CardSettings, card_performance_gaps

    return card_performance_gaps(CardSettings.model_validate({"performance": performance}), kind)


def test_a_full_performance_table_has_no_gaps():
    assert _perf_gaps(_PERF_TABLE) == []


def test_a_performance_table_missing_a_column_names_it():
    assert _perf_gaps(_PERF_TABLE.replace(" E2EL (s) |", "").replace(" 0.69 |", "")) == ["e2el"]


def test_prose_performance_lacks_every_column():
    from tt_kernel.container_manifest import PERFORMANCE_COLUMNS

    assert _perf_gaps("41 ms/token at batch 1.") == list(PERFORMANCE_COLUMNS)


def test_the_best_of_several_tables_is_judged():
    accuracy = "| metric | value |\n| --- | --- |\n| top-1 | 98.7% |\n\n"
    assert _perf_gaps(accuracy + _PERF_TABLE) == []


def test_the_performance_check_skips_non_llm_kinds_and_empty_text():
    assert _perf_gaps("2.1 s per image at 1024x1024.", kind="tt-dit-server") == []
    assert _perf_gaps("") == []


def test_no_model_ci_row_until_that_gate_exists():
    """DEVSTACK-430 is not built. A "not yet run" row would be a claim frozen at build
    time that no consumer could refresh."""
    assert "Model CI" not in _card(card=_FULL_CARD)


def test_the_frontmatter_carries_the_hub_license_keys():
    """`license`/`pipeline_tag`/`base_model` are the Hub's own field names, so ModelInfo
    surfaces them without anyone scraping markdown. (`license_link` is only emitted
    beside `id: other` — the two tests below cover both sides of that.)"""
    import yaml

    card = _card(card=_FULL_CARD)
    meta = yaml.safe_load(card.split("---")[1])
    assert meta["license"] == "apache-2.0"
    # the author's overrides, not the derivable defaults
    assert meta["pipeline_tag"] == "text2text-generation"
    assert meta["base_model"] == ["org/Upstream-A", "org/Upstream-B"]


def test_a_standard_license_emits_neither_name_nor_link():
    """`license_name`/`license_link` are what the Hub documents for `other`. Beside a
    standard id their acceptance is unverified, and the Hub validates frontmatter on
    the README commit — inside `push`, after the build — so they are not gambled."""
    import yaml

    card = _card(card={"license": {"id": "apache-2.0", "name": "Apache",
                                   "link": "https://example.invalid/LICENSE"}})
    meta = yaml.safe_load(card.split("---")[1])
    assert meta["license"] == "apache-2.0"
    assert "license_name" not in meta and "license_link" not in meta


def test_a_license_called_other_is_named_and_linked_in_the_frontmatter():
    """The frontmatter's `license_name` is a slug, not the title. The Hub validates it
    server-side (`"license_name" must only contain lowercase characters`), so the
    author's human-readable title is slugified here — see the License row below, which
    keeps it verbatim."""
    import yaml

    card = _card(card={"license": {"id": "other", "name": "Fish Audio Research License",
                                   "link": "https://example.invalid/LICENSE"}})
    meta = yaml.safe_load(card.split("---")[1])
    assert meta["license"] == "other"
    assert meta["license_name"] == "fish-audio-research-license"
    assert meta["license_link"] == "https://example.invalid/LICENSE"
    assert "Fish Audio Research License" in card  # the prose keeps the title


def test_a_license_name_is_slugified_before_the_hub_sees_it():
    """Observed: `MiniMax Model License Agreement` was accepted by every client-side check
    and refused by the Hub on the README commit — i.e. inside `push`, after the build and
    the multi-GB upload. On a huggingface_hub old enough to still have
    `upload_large_folder` there is no client-side YAML validation at all, so it was
    published invalid and unindexed instead of refused."""
    import yaml

    from tt_kernel.build import _license_name_slug

    card = _card(card={"license": {"id": "other", "name": "MiniMax Model License Agreement"}})
    meta = yaml.safe_load(card.split("---")[1])
    assert meta["license_name"] == "minimax-model-license-agreement"

    # The shape the Hub documents for this field: lowercase, digits, '-' and '.'.
    for title, slug in [
        ("Apache 2.0 (see LICENSE)", "apache-2.0-see-license"),
        ("CC BY-NC 4.0", "cc-by-nc-4.0"),
        ("  Spaced  Out  ", "spaced-out"),
    ]:
        assert _license_name_slug(title) == slug
    # A title with nothing slug-shaped in it must not become an empty frontmatter value,
    # which the Hub would reject in its own way.
    assert _license_name_slug("***") is None


def test_the_frontmatter_never_emits_a_multiline_scalar_from_a_wire_manifest():
    """The renderer's inputs come off a WIRE manifest, possibly written by another
    tt-model, so it normalises rather than trusting the authoring model to have done it.

    `license` is the field the Hub validates server-side on the README commit, so a
    folded scalar there fails after the build; and un-normalised, "other\\n" also misses
    the `== "other"` branch and drops the name and link entirely."""
    import yaml

    card = _card(card={"license": {"id": "other\n", "name": "Custom\nLicence",
                                   "link": "https://example.invalid/L\n"},
                       "pipeline_tag": "text-to-image\n",
                       "base_model": ["org/Upstream-A\n"]})
    block = card.split("---")[1]
    meta = yaml.safe_load(block)
    assert meta["license"] == "other"
    assert meta["license_name"] == "custom-licence"
    assert meta["license_link"] == "https://example.invalid/L"
    assert meta["pipeline_tag"] == "text-to-image"
    assert meta["base_model"] == ["org/Upstream-A"]
    # ...and the block carries no blank line, which is what a folded scalar produces
    assert "\n\n" not in block.strip()


def test_the_frontmatter_defaults_the_lineage_to_the_weights_repo():
    """Stating the base model is what makes this package show up on the upstream
    model's own Hub page; the weights repo IS that model, so it need not be typed."""
    import yaml

    meta = yaml.safe_load(_card().split("---")[1])
    assert meta["base_model"] == ["org/Weights-7B"]
    assert meta["pipeline_tag"] == "text-generation"  # derived for the vLLM kinds


def test_a_diffusion_card_claims_no_text_generation_task():
    from tt_kernel.container_manifest import ContainerManifest
    import yaml

    raw = json.loads(json.dumps(BASE))
    raw["kind"] = "tt-dit-server"
    raw["runtime"] = {"app": "models.tt_dit.server.flux2.app:app"}
    raw["serve"] = {"hardware": "p150x4", "mesh_device": "P150x4", "port": 8000}
    raw.pop("serve_profiles", None)
    raw.pop("default_profile", None)
    meta = yaml.safe_load(
        build.render_model_card(ContainerManifest.model_validate(raw), _built())
        .split("---")[1])
    assert "pipeline_tag" not in meta  # only the author can say what a dit server does

    # ...and when the author does say, it is carried through
    raw["card"] = {"pipeline_tag": "text-to-image"}
    meta = yaml.safe_load(
        build.render_model_card(ContainerManifest.model_validate(raw), _built())
        .split("---")[1])
    assert meta["pipeline_tag"] == "text-to-image"


def test_an_http_server_card_claims_text_generation_only_when_declared():
    """An http-server that declares the OpenAI chat API gets the chat task, so a pulled
    package's `tt-model check "hello"` sends a chat request instead of only a health
    check; one that declares nothing still claims no task."""
    import yaml
    from test_container_run import HTTP
    from tt_kernel.launchers import default_pipeline_tag

    declared = {**HTTP, "runtime": {**HTTP["runtime"], "openai_compatible": True}}
    assert "pipeline_tag" not in yaml.safe_load(_card(**HTTP).split("---")[1])
    assert yaml.safe_load(_card(**declared).split("---")[1])["pipeline_tag"] == "text-generation"
    assert default_pipeline_tag("http-server", HTTP["runtime"]) is None
    assert default_pipeline_tag("http-server", declared["runtime"]) == "text-generation"
    # ...and what the author states still wins
    stated = yaml.safe_load(_card(**declared, card={"pipeline_tag": "image-text-to-text"})
                            .split("---")[1])
    assert stated["pipeline_tag"] == "image-text-to-text"


def test_every_kind_declares_a_default_pipeline_tag():
    """The frontmatter's `pipeline_tag` default is read off the launcher, never decided by
    string-comparing SERVER_DESC — the same coupling that once broke every fork card."""
    from tt_kernel.launchers import KINDS

    for name, launcher in KINDS.items():
        assert hasattr(launcher, "DEFAULT_PIPELINE_TAG"), f"kind {name} has no DEFAULT_PIPELINE_TAG"
    assert KINDS["vllm-plugin"].DEFAULT_PIPELINE_TAG == "text-generation"
    assert KINDS["vllm-fork"].DEFAULT_PIPELINE_TAG == "text-generation"
    assert KINDS["tt-dit-server"].DEFAULT_PIPELINE_TAG is None


def test_at_a_glance_cells_survive_pipes_and_newlines():
    """A `|` in a value added a column, and a trailing newline ended the table mid-row.
    The licence name is the author-typed value left in the table, so it must be
    neutralised."""
    card = _card(card={"license": {"id": "other", "name": "Org | Research License\n"}})
    table = card[card.index("## At a glance"):card.index("## Quickstart")]
    rows = [l for l in table.splitlines() if l.startswith("| ") and "---" not in l
            and l != "| | |"]
    assert rows == [
        "| Hardware | p150x4 |",
        "| Context | 131,072 tokens |",
        "| License | Org \\| Research License |",
    ]


def test_a_whitespace_only_description_renders_nothing():
    """Easy to produce from an empty `>`-folded scalar; it left a blank paragraph between
    the title and the hardware sentence."""
    card = _card(card={"description": "  \n"})
    title_to_hardware = card[card.index("# my-model"):card.index("Runs on")]
    assert title_to_hardware.strip() == "# my-model on Tenstorrent p150x4"


def test_the_card_pins_provenance():
    card = _card()
    assert "a" * 40 in card and "b" * 40 in card


def test_the_card_flags_a_dirty_build():
    from tt_kernel.container_manifest import ContainerManifest

    m = ContainerManifest.model_validate(json.loads(json.dumps(BASE)))
    card = build.render_model_card(
        m, _built(tt_metal={"sha": "a" * 40, "dirty": True}))
    assert "dirty tree" in card


def test_the_card_says_weights_are_not_baked_in():
    assert "not in the image" in _card()


def test_the_card_names_every_auxiliary_weight_and_pin():
    card = _card(
        auxiliary_weights=[
            {"repo": "org/drafter", "revision": "deadbeef"},
            "org/adapter",
        ]
    )
    assert "[`org/drafter`](https://huggingface.co/org/drafter) at `deadbeef`" in card
    assert "[`org/adapter`](https://huggingface.co/org/adapter)" in card
    assert "downloads the Docker image and all three required checkpoints: " in card


def test_the_card_puts_a_single_weights_pin_after_the_word_weights():
    card = _card(weights={"repo": "org/model", "revision": "deadbeef"})
    assert "the [`org/model`](https://huggingface.co/org/model) weights at `deadbeef` (into" in card


def test_the_card_includes_the_authors_quickstart():
    assert "point it here" in _card(card={"quickstart": "point it here"}).lower()


def test_the_card_never_shows_the_internal_kind_slug_as_prose():
    card = _card()
    assert "serving stack" not in card
    assert "**serving stack**" not in card


def test_the_card_deep_links_every_pushed_pin():
    from tt_kernel.container_manifest import ContainerManifest

    m = ContainerManifest.model_validate(json.loads(json.dumps(BASE)))
    built = _built(
        tt_metal={"sha": "a" * 40, "dirty": False, "pushed": True,
                  "remote": "git@github.com:tenstorrent/tt-metal.git"},
        plugin={"sha": "d" * 40,
                "repo": "https://github.com/tenstorrent/vllm-tt-plugin"},
        vllm=None,  # no built entry -> the row falls back to runtime.vllm.version
    )
    card = build.render_model_card(m, built)
    # ssh remotes are normalized to browsable https commit URLs
    assert f"https://github.com/tenstorrent/tt-metal/commit/{'a' * 40}" in card
    assert f"https://github.com/tenstorrent/vllm-tt-plugin/commit/{'d' * 40}" in card
    # a released vLLM links to the actual release, and the plugin is named officially
    assert "https://github.com/vllm-project/vllm/releases/tag/v0.24.0" in card
    assert "vllm-tt-plugin" in card
    assert "| plugin |" not in card


def test_a_commit_that_is_not_public_is_not_shown_at_all():
    from tt_kernel.container_manifest import ContainerManifest

    m = ContainerManifest.model_validate(json.loads(json.dumps(BASE)))
    built = _built(
        tt_metal={"sha": "a" * 40, "dirty": False, "pushed": False,
                  "remote": "https://github.com/tenstorrent/tt-metal"},
        plugin={"sha": "d" * 40, "path": "/home/me/vllm-tt-plugin", "dirty": True},
    )
    card = build.render_model_card(m, built)
    # not the sha, not a link to it — the cell says the commit is unpublished instead
    assert "a" * 40 not in card
    assert "d" * 40 not in card
    assert "commit not published" in card
    assert "dirty tree" in card


def test_the_card_has_no_shipped_code_listing_and_no_what_is_inside():
    card = _card()
    assert "Shipped code" not in card
    assert "What is inside" not in card
    assert "byte-identical" in card  # the fact moved into Provenance


# ------------------------------------------------------------------ interrupt guard


def test_the_first_ctrl_c_on_a_tty_only_warns():
    warnings = []
    g = InterruptGuard("the build", tty=True, warn=warnings.append,
                       on_cancel_note="costs the stage")
    g._handle(signal.SIGINT, None)
    assert not g.cancelled
    assert "STILL RUNNING" in warnings[0]
    assert "costs the stage" in warnings[0]


def test_a_second_ctrl_c_within_the_window_cancels():
    g = InterruptGuard("the build", tty=True, warn=lambda s: None)
    g._handle(signal.SIGINT, None)
    g._handle(signal.SIGINT, None)
    assert g.cancelled


def test_a_second_ctrl_c_after_the_window_only_warns_again():
    """The guard re-arms; a Ctrl-C an hour later must not cancel by surprise."""
    warnings = []
    g = InterruptGuard("the build", window_s=0.01, tty=True, warn=warnings.append)
    g._handle(signal.SIGINT, None)
    time.sleep(0.02)
    g._handle(signal.SIGINT, None)
    assert not g.cancelled and len(warnings) == 2


def test_without_a_tty_the_first_interrupt_cancels():
    """Nobody is there to press twice."""
    g = InterruptGuard("the build", tty=False, warn=lambda s: None)
    g._handle(signal.SIGINT, None)
    assert g.cancelled


def test_sigterm_always_cancels_immediately():
    g = InterruptGuard("the build", tty=True, warn=lambda s: None)
    g._handle(signal.SIGTERM, None)
    assert g.cancelled


def test_the_warning_names_the_stage_being_lost():
    warnings = []
    g = InterruptGuard("the build", tty=True, warn=warnings.append)
    g.note_line("#24 [builder 5/9] RUN ./build_metal.sh --enable-ccache\n")
    g._handle(signal.SIGINT, None)
    assert "builder 5/9" in warnings[0]


def test_signal_handlers_are_restored_on_exit():
    before = signal.getsignal(signal.SIGINT)
    with InterruptGuard("x", warn=lambda s: None):
        assert signal.getsignal(signal.SIGINT) is not before
    assert signal.getsignal(signal.SIGINT) is before


def test_the_child_runs_in_its_own_process_group():
    """A terminal Ctrl-C otherwise reaches the child directly and there is nothing
    left to intercept."""
    with InterruptGuard("x", warn=lambda s: None) as g:
        p = g.spawn([sys.executable, "-c", "import os; print(os.getpgrp())"],
                    stdout=subprocess.PIPE, text=True)
        out, _ = p.communicate()
    assert int(out.strip()) != os.getpgrp()


def test_elapsed_is_human_readable():
    g = InterruptGuard("x", warn=lambda s: None)
    g.started = time.monotonic() - 3700
    assert g.elapsed().startswith("1h")


# ------------------------------------------------------------------ run_build


def _fake_docker(tmp_path, monkeypatch, script: str):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / "docker"
    exe.write_text("#!/bin/bash\n" + script)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")


def test_a_failing_build_reports_the_log_path(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, 'echo "#1 [prep 1/2] boom"\nexit 3\n')
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    with pytest.raises(BuildError, match="exit 3"):
        build.run_build(staged)
    assert build.build_log_path("my-model").exists()


def test_output_is_teed_to_the_log_and_echoed(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, 'echo "#7 [builder 1/9] hello"\nexit 0\n')
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    seen = []
    build.run_build(staged, echo=seen.append)
    assert any("hello" in ln for ln in seen)
    assert "hello" in build.build_log_path("my-model").read_text()


# ------------------------------------------------------------------ end to end
#
# stage -> build -> finalize, against a fake `docker` that behaves like the real one for
# the three things we ask of it: build, save (an OCI-layout tar), and run (the env freeze).
# This is the only test that exercises finalize(), which is what actually produces the
# directory `push` uploads.

FAKE_DOCKER = r'''
case "$1" in
  build) echo "#7 [builder 1/9] RUN ./build_metal.sh"; exit 0 ;;
  save)
    d=$(mktemp -d)
    mkdir -p "$d/blobs/sha256"
    printf '{"imageLayoutVersion":"1.0.0"}' > "$d/oci-layout"
    printf '{"manifests":[]}' > "$d/index.json"
    printf 'layer-bytes' > "$d/blobs/sha256/aaaaaaaaaaaaaaaa"
    tar -C "$d" -cf - .
    exit 0 ;;
  run)
    # the in-image freeze: name==version<TAB>origin (origin = index | local, local meaning
    # a PEP 610 direct_url.json is present: built from a path inside the image)
    printf 'torch==2.11.0+cpu\tindex\n'
    printf 'ttnn==0.65.2.dev9797\tlocal\n'
    printf 'ttnn==0.75.0rc10.dev1336+g8e18a76b7a2\tindex\n'
    printf 'vllm==0.24.0+empty\tindex\n'
    printf 'vllm-tt-plugin==0.1.0\tlocal\n'
    printf 'my-runtime-extras==0.0.1\tlocal\n'
    printf 'transformers==5.14.1\tindex\n'
    exit 0 ;;
  image)
    # `image inspect --format {{.Id}}` — the digest the final tag is derived from — and
    # `image rm` for dropping the provisional tag.
    case "$2" in
      inspect) echo "sha256:ee5226aec96561844c9371059d44338202eff46d1a2572815b716215205cbb0d"; exit 0 ;;
      rm) exit 0 ;;
    esac
    exit 1 ;;
  tag) exit 0 ;;
esac
exit 1
'''


def test_package_end_to_end_produces_a_publishable_directory(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)

    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    build.run_build(staged)
    out = build.finalize(staged)

    # the four things a consumer's pull depends on
    assert (out / "tt_kernel_manifest.json").is_file()
    assert (out / "README.md").is_file()
    assert (out / "code" / "models" / "common" / "mod.py").is_file()
    assert (out / "image" / "oci-layout").is_file()
    assert (out / "image" / "blobs" / "sha256" / "aaaaaaaaaaaaaaaa").is_file()

    # the build context is gone; only the publishable tree remains
    assert not staged.ctx.exists()


def test_the_published_manifest_is_a_readable_v5_1_document(tmp_path, monkeypatch):
    from tt_kernel.manifest import Manifest

    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    build.run_build(staged)
    out = build.finalize(staged)

    m = Manifest.from_json((out / "tt_kernel_manifest.json").read_text())
    assert m.schema_version == "5.1" and m.is_container
    assert m.container.image.tag == staged.image
    assert m.container.resolve_profile().name == "p150x4"
    assert m.weights.repo_id == "org/Weights-7B"
    # provenance survived into the published document
    assert m.container.built["tt_metal"]["sha"] == staged.built["tt_metal"]["sha"]
    assert m.container.built["repo"] == "you/my-model"


def test_the_env_is_frozen_from_the_image_when_no_lock_was_supplied(tmp_path, monkeypatch):
    """The first build resolves live; freezing is what makes every later build reproducible."""
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    build.run_build(staged)
    out = build.finalize(staged)

    lock = (out / "requirements.lock").read_text()
    assert "torch==2.11.0+cpu" in lock and "transformers==5.14.1" in lock
    assert staged.manifest.runtime["lock"] == "requirements.lock"


def test_the_frozen_lock_leaves_out_what_the_image_builds_itself(tmp_path, monkeypatch):
    """The lock has to be installable by the NEXT build's `uv pip install -r`. ttnn is the
    editable install of /opt/tt-metal (its scm version moves with every commit, and a tree
    with a stale egg-info freezes as TWO ttnn pins), vLLM is the +empty sdist build and the
    plugin / the model's extension are path installs: none of those is on any index. The
    olmo3 package shipped exactly this freeze and every rebuild after a code change failed
    with an unsatisfiable ttnn pin."""
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    build.run_build(staged)
    out = build.finalize(staged)

    lock = (out / "requirements.lock").read_text()
    assert lock == "torch==2.11.0+cpu\ntransformers==5.14.1\n", lock


def test_lock_from_freeze_drops_local_excluded_and_duplicate_pins():
    freeze = (
        "aiohttp==3.14.3\tindex\n"
        "torch==2.11.0+cpu\tindex\n"
        "ttnn==0.65.2.dev9797\tlocal\n"
        "ttnn==0.75.0rc10.dev1336\tindex\n"   # stale egg-info beside the editable install
        "vllm==0.26.0+empty\tindex\n"
        "vllm_tt_plugin==0.1.0\tlocal\n"
        "typing_extensions==4.16.0\tindex\n"
        "typing-extensions==4.16.0\tindex\n"   # the same name spelled both ways
    )
    lock = build.lock_from_freeze(freeze, exclude=("ttnn", "vllm", "vllm-tt-plugin"))
    assert lock == "aiohttp==3.14.3\ntorch==2.11.0+cpu\ntyping_extensions==4.16.0\n"
    # a freeze without origin tags (older output) is taken as index-installed
    assert build.lock_from_freeze("a==1\nb==2\n") == "a==1\nb==2\n"
    assert build.lock_from_freeze("a==1\nb==2\n", exclude=("B",)) == "a==1\n"


def test_an_existing_lock_is_passed_through_untouched(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _fake_docker(tmp_path, monkeypatch, FAKE_DOCKER)
    metal = _fake_metal(tmp_path)
    (tmp_path / "requirements.lock").write_text("pinned==1.0\n")
    rt = dict(json.loads(json.dumps(BASE))["runtime"], lock="requirements.lock")
    staged = build.stage(_manifest_file(tmp_path, metal, runtime=rt), out_root=tmp_path / "out")
    build.run_build(staged)
    out = build.finalize(staged)
    assert (out / "requirements.lock").read_text() == "pinned==1.0\n"


def test_uninitialised_submodules_are_caught_before_any_docker_work(tmp_path, monkeypatch):
    """tt-metal's CMakeLists refuses to configure without them. Catching it at stage time
    turns a failure that costs a base-image pull + a CMake configure into an instant one,
    and names the command that fixes it."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    sentinel = metal / build.SUBMODULE_SENTINEL
    assert sentinel.is_file()          # _fake_metal creates it
    sentinel.unlink()
    with pytest.raises(BuildError, match="submodule update --init --recursive"):
        build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")


# ------------------------------------------------------------------ the ignore list


def test_a_package_named_like_a_bring_up_artifact_is_NOT_dropped(tmp_path, monkeypatch):
    """`readiness_*` used to be in CODE_IGNORE and silently ate
    models/common/readiness_check — a real package models import. The failure surfaced
    only as a ModuleNotFoundError inside the finished image, after the full build."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    rc = metal / "models" / "common" / "readiness_check"
    rc.mkdir(parents=True)
    (rc / "contract.py").write_text("class Generator: pass\n")
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert (staged.ctx / "code" / "models" / "common" / "readiness_check" / "contract.py").is_file()


def test_the_ignore_list_holds_no_pattern_that_could_match_a_package_name():
    """Every entry must be build detritus or model weights — never a bare name that a
    real python package could plausibly have."""
    for pat in build.CODE_IGNORE:
        assert pat.startswith("*") or pat.startswith(".") or pat in (
            "__pycache__", "venv", "logs"
        ), f"{pat!r} could match a package directory"


def test_weights_are_still_dropped_from_inside_an_allowlisted_path(tmp_path, monkeypatch):
    """The narrowing must not reopen the 60 GB image hole."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    (metal / "models" / "common" / "w.safetensors").write_text("W")
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert not (staged.ctx / "code" / "models" / "common" / "w.safetensors").exists()


def test_whatever_the_ignore_list_drops_is_reported(tmp_path, monkeypatch):
    """A skip must never be silent — that is the whole failure mode."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    (metal / "models" / "common" / "w.safetensors").write_text("W")
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert any("w.safetensors" in p for p in staged.code_skipped)


def test_nothing_skipped_means_an_empty_report(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.code_skipped == []


def test_the_default_serve_script_lands_in_the_build_context(tmp_path, monkeypatch):
    """It becomes the image's CMD, so a bare `docker run` is configured correctly rather
    than silently misconfigured."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    script = (staged.ctx / "serve-default.sh").read_text()
    assert script.startswith("#!/bin/bash")
    assert "exec vllm serve" in script
    assert "/dev/tenstorrent" in script


# ------------------------------------------------------------------ local plugin checkout
#
# v5 shipped the author's own plugin WHEEL, so the plugin got the same hermetic treatment
# as tt-metal. v5.1 could only clone a pushed ref, which meant an author iterating on the
# plugin could not package what they were actually running — and a local-only commit
# failed the build outright, an hour in.


def _fake_plugin(root: Path, *, commit: bool = True) -> Path:
    d = root / "vllm-tt-plugin"
    (d / "src" / "vllm_tt_plugin").mkdir(parents=True)
    (d / "src" / "vllm_tt_plugin" / "__init__.py").write_text("x = 1\n")
    (d / "pyproject.toml").write_text("[project]\nname='vllm-tt-plugin'\nversion='0.1.0'\n")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "x.pyc").write_text("c")
    if commit:
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(d), "commit", "-qm", "i"], check=True, env=env)
    return d


def _with_local_plugin(tmp_path, metal, plugin, **over):
    rt = json.loads(json.dumps(BASE))["runtime"]
    rt["plugin"] = {"path": str(plugin)}
    return _manifest_file(tmp_path, metal, runtime=rt, **over)


def test_a_local_plugin_checkout_is_staged_into_the_build_context(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal, plugin = _fake_metal(tmp_path), _fake_plugin(tmp_path)
    staged = build.stage(_with_local_plugin(tmp_path, metal, plugin),
                         out_root=tmp_path / "out")
    ctx = staged.ctx / "plugin-src"
    assert (ctx / "pyproject.toml").is_file()
    assert (ctx / "src" / "vllm_tt_plugin" / "__init__.py").is_file()
    assert not (ctx / "__pycache__").exists()   # build detritus dropped
    assert not (ctx / ".git").exists()


def test_the_install_line_uses_the_staged_tree_not_a_clone(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal, plugin = _fake_metal(tmp_path), _fake_plugin(tmp_path)
    build.stage(_with_local_plugin(tmp_path, metal, plugin), out_root=tmp_path / "out")
    from tt_kernel.container_manifest import load_container_manifest
    from tt_kernel.launchers import launcher_for

    m = load_container_manifest(_with_local_plugin(tmp_path, metal, plugin))
    lines = "\n".join(launcher_for(m.kind).install_lines(m))
    assert "/ctx/plugin-src" in lines
    assert "git clone" not in lines


def test_the_local_plugin_sha_and_dirty_flag_are_recorded(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal, plugin = _fake_metal(tmp_path), _fake_plugin(tmp_path)
    staged = build.stage(_with_local_plugin(tmp_path, metal, plugin),
                         out_root=tmp_path / "out")
    rec = staged.built["plugin"]
    assert len(rec["sha"]) == 40 and rec["dirty"] is False
    assert rec["path"] == str(plugin)


def test_an_uncommitted_plugin_is_packaged_but_flagged_dirty(tmp_path, monkeypatch):
    """The point of the hermetic default — but never claimed as pinned."""
    _no_network(monkeypatch)
    metal, plugin = _fake_metal(tmp_path), _fake_plugin(tmp_path)
    (plugin / "src" / "vllm_tt_plugin" / "__init__.py").write_text("x = 2  # local\n")
    staged = build.stage(_with_local_plugin(tmp_path, metal, plugin),
                         out_root=tmp_path / "out")
    assert staged.built["plugin"]["dirty"] is True


def test_a_path_that_is_not_a_python_package_is_refused(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    nope = tmp_path / "nope"
    nope.mkdir()
    with pytest.raises(BuildError, match="does not look like a python package"):
        build.stage(_with_local_plugin(tmp_path, metal, nope), out_root=tmp_path / "out")


def test_the_context_dir_exists_even_without_a_local_plugin(tmp_path, monkeypatch):
    """The Dockerfile COPYs it unconditionally; a missing dir would break every other
    model's build."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert (staged.ctx / "plugin-src").is_dir()
    assert not any((staged.ctx / "plugin-src").iterdir())


def test_a_local_plugin_ships_what_git_considers_the_project(tmp_path, monkeypatch):
    """A hardcoded exclude list is not enough: a real plugin checkout was carrying a 30 GB
    gitignored model_cache/ beside 928 KB of src/. The project already declares what is
    not part of it."""
    _no_network(monkeypatch)
    metal, plugin = _fake_metal(tmp_path), _fake_plugin(tmp_path)
    (plugin / ".gitignore").write_text("model_cache/\n")
    junk = plugin / "model_cache"
    junk.mkdir()
    (junk / "huge.bin").write_text("x" * 1000)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "-C", str(plugin), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(plugin), "commit", "-qm", "ignore"], check=True, env=env)

    staged = build.stage(_with_local_plugin(tmp_path, metal, plugin),
                         out_root=tmp_path / "out")
    ctx = staged.ctx / "plugin-src"
    assert (ctx / "pyproject.toml").is_file()
    assert not (ctx / "model_cache").exists(), "gitignored artifacts must not be staged"


def test_uncommitted_edits_to_tracked_files_still_ship(tmp_path, monkeypatch):
    """The hermetic default: package what you validated, not what you remembered to commit."""
    _no_network(monkeypatch)
    metal, plugin = _fake_metal(tmp_path), _fake_plugin(tmp_path)
    (plugin / "src" / "vllm_tt_plugin" / "__init__.py").write_text("x = 99  # uncommitted\n")
    staged = build.stage(_with_local_plugin(tmp_path, metal, plugin),
                         out_root=tmp_path / "out")
    got = (staged.ctx / "plugin-src" / "src" / "vllm_tt_plugin" / "__init__.py").read_text()
    assert "uncommitted" in got
    assert staged.built["plugin"]["dirty"] is True


def test_a_non_git_plugin_directory_still_works(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    plugin = _fake_plugin(tmp_path, commit=False)
    staged = build.stage(_with_local_plugin(tmp_path, metal, plugin),
                         out_root=tmp_path / "out")
    assert (staged.ctx / "plugin-src" / "pyproject.toml").is_file()


# ------------------------------------------------------------------ fork provenance
#
# Local mode records the LOCAL checkout's HEAD, which is exactly right for a fork — but a
# 40-character sha with no remote is unfindable, and on a personal fork guessing the
# upstream repo does not help. The plugin always recorded its repo; tt-metal did not.


def test_the_remote_and_branch_are_recorded_for_a_local_checkout(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    subprocess.run(["git", "-C", str(metal), "remote", "add", "origin",
                    "https://github.com/someone/tt-metal.git"], check=True)
    subprocess.run(["git", "-C", str(metal), "checkout", "-qb", "my/fork-branch"], check=True)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    rec = staged.built["tt_metal"]
    assert rec["remote"] == "https://github.com/someone/tt-metal.git"
    assert rec["branch"] == "my/fork-branch"


def test_the_tracking_fork_is_recorded_when_it_contains_head(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    fork = tmp_path / "fork.git"
    subprocess.run(["git", "init", "-q", "--bare", str(fork)], check=True)
    subprocess.run(
        ["git", "-C", str(metal), "remote", "add", "origin", "https://github.com/upstream/tt-metal.git"],
        check=True,
    )
    subprocess.run(["git", "-C", str(metal), "remote", "add", "fork", str(fork)], check=True)
    subprocess.run(["git", "-C", str(metal), "checkout", "-qb", "my/fork-branch"], check=True)
    subprocess.run(["git", "-C", str(metal), "push", "-qu", "fork", "HEAD"], check=True)

    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    rec = staged.built["tt_metal"]
    assert rec["pushed"] is True
    assert rec["remote"] == str(fork)


def test_an_unpushed_commit_is_recorded_as_not_pushed(tmp_path, monkeypatch):
    """Packaging local work stays allowed — it is the hermetic default — but a manifest
    saying "built from <sha>" must not imply anyone can obtain that commit."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.built["tt_metal"]["pushed"] is False


def test_a_commit_reachable_from_a_remote_branch_is_recorded_as_pushed(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    # a bare repo to push into, so `git branch -r --contains HEAD` finds it
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    subprocess.run(["git", "-C", str(metal), "remote", "add", "origin", str(bare)], check=True)
    subprocess.run(["git", "-C", str(metal), "push", "-q", "origin", "HEAD:main"], check=True)
    subprocess.run(["git", "-C", str(metal), "fetch", "-q", "origin"], check=True)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.built["tt_metal"]["pushed"] is True


def test_the_fork_sha_is_the_local_head_not_an_upstream_one(tmp_path, monkeypatch):
    """Nothing assumes upstream tt-metal: the recorded sha is whatever the author's
    checkout is on, which is the whole point of the hermetic default."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    head = subprocess.run(["git", "-C", str(metal), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.built["tt_metal"]["sha"] == head


def test_an_unpushed_commit_is_reported_as_normal_not_as_a_defect(tmp_path, monkeypatch,
                                                                  capsys):
    """The target user is a community developer on a local branch or fork. The image ships
    the tree, so nothing ever resolves this sha — presenting it as something to fix made a
    normal situation read like a problem."""
    from tt_kernel import container_cli

    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    monkeypatch.setattr(container_cli, "run_build", lambda *a, **k: None)
    monkeypatch.setattr(container_cli, "finalize", lambda *a, **k: tmp_path / "out")
    try:
        container_cli.package_container(str(_manifest_file(tmp_path, metal)),
                                        out_root=str(tmp_path / "out"))
    except Exception:
        pass
    out = " ".join(capsys.readouterr().out.split())
    assert "that is fine" in out
    assert "push the branch" not in out          # no imperative to fix a non-problem
    assert "⚠" not in out                        # informational, not a warning

def _rt(**over):
    rt = json.loads(json.dumps(BASE))["runtime"]
    rt.update(over)
    return rt


def test_a_local_vllm_wheel_is_staged_and_installed(tmp_path, monkeypatch):
    """v5's --vllm-wheel: the binary the author actually ran, not a rebuild that may
    resolve differently."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    wheel = tmp_path / "vllm-0.24.0+empty-py3-none-any.whl"
    wheel.write_text("wheel")
    staged = build.stage(
        _manifest_file(tmp_path, metal, runtime=_rt(vllm={"wheel": str(wheel)})),
        out_root=tmp_path / "out")
    assert (staged.ctx / "wheels" / wheel.name).is_file()
    assert staged.built["vllm"] == {"wheel": wheel.name}

    from tt_kernel.container_manifest import load_container_manifest
    from tt_kernel.launchers import launcher_for
    m = load_container_manifest(
        _manifest_file(tmp_path, metal, runtime=_rt(vllm={"wheel": str(wheel)})))
    lines = "\n".join(launcher_for(m.kind).install_lines(m))
    assert "/ctx/wheels/vllm-*.whl" in lines
    assert "--no-binary vllm" not in lines      # no sdist rebuild


def test_a_local_vllm_source_tree_is_staged(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    vllm = tmp_path / "vllm"
    vllm.mkdir()
    (vllm / "pyproject.toml").write_text("[project]\nname='vllm'\nversion='0.24.0'\n")
    staged = build.stage(
        _manifest_file(tmp_path, metal, runtime=_rt(vllm={"path": str(vllm)})),
        out_root=tmp_path / "out")
    assert (staged.ctx / "vllm-src" / "pyproject.toml").is_file()


def test_extra_wheels_are_staged(tmp_path, monkeypatch):
    """v5's --extra-wheel."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    extra = tmp_path / "mylib-1.0-py3-none-any.whl"
    extra.write_text("w")
    staged = build.stage(
        _manifest_file(tmp_path, metal, runtime=_rt(wheels=[str(extra)])),
        out_root=tmp_path / "out")
    assert (staged.ctx / "wheels" / extra.name).is_file()


def test_an_extra_wheel_named_like_vllm_is_refused(tmp_path, monkeypatch):
    """The Dockerfile installs /ctx/wheels/vllm-*.whl, so such a name would be silently
    picked up as the engine."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    bad = tmp_path / "vllm-plugin-extras-1.0.whl"
    bad.write_text("w")
    with pytest.raises(BuildError, match="runtime.vllm.wheel for that"):
        build.stage(_manifest_file(tmp_path, metal, runtime=_rt(wheels=[str(bad)])),
                    out_root=tmp_path / "out")


def test_a_missing_extra_wheel_is_an_error(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    with pytest.raises(BuildError, match="does not exist"):
        build.stage(_manifest_file(tmp_path, metal, runtime=_rt(wheels=["/nope.whl"])),
                    out_root=tmp_path / "out")


def test_the_wheel_and_vllm_context_dirs_always_exist(tmp_path, monkeypatch):
    """The Dockerfile COPYs them unconditionally."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert (staged.ctx / "wheels").is_dir() and (staged.ctx / "vllm-src").is_dir()


def test_a_pinned_weights_revision_reaches_snapshot_download(tmp_path, monkeypatch):
    """Recording a revision achieves nothing unless pull actually requests it — the gap
    that let an author's weights and a consumer's differ silently."""
    from tt_kernel import container_cli

    seen = {}
    monkeypatch.setattr(container_cli, "snapshot_download", None, raising=False)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **k: seen.update(k) or "/w")
    from tt_kernel.manifest import WeightsRef
    container_cli._download_weights(
        WeightsRef(repo="org/M", revision="abc123", ignore_patterns=["*.pt"]))
    assert seen["revision"] == "abc123"
    assert seen["ignore_patterns"] == ["*.pt"]


def test_a_globbed_vllm_wheel_path_resolves(tmp_path, monkeypatch):
    """Wheel names carry version and platform tags, so authors write dist/vllm-*.whl."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "vllm-0.24.0+empty-cp312-cp312-linux_x86_64.whl").write_text("w")
    staged = build.stage(
        _manifest_file(tmp_path, metal, runtime=_rt(vllm={"wheel": str(dist / "vllm-*.whl")})),
        out_root=tmp_path / "out")
    assert (staged.ctx / "wheels" / "vllm-0.24.0+empty-cp312-cp312-linux_x86_64.whl").is_file()


def test_a_wheel_pattern_matching_nothing_is_an_error(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    with pytest.raises(BuildError, match="no wheel matches"):
        build.stage(_manifest_file(tmp_path, metal,
                                   runtime=_rt(vllm={"wheel": str(tmp_path / "vllm-*.whl")})),
                    out_root=tmp_path / "out")


def test_the_source_commits_are_passed_as_build_args(tmp_path, monkeypatch):
    """So `docker inspect <digest-tagged image>` can still answer which commits built it."""
    _no_network(monkeypatch)
    metal = _fake_metal(tmp_path)
    staged = build.stage(_manifest_file(tmp_path, metal), out_root=tmp_path / "out")
    assert staged.build_args["MODEL_TT_METAL_SHA"] == staged.built["tt_metal"]["sha"]
    assert staged.build_args["MODEL_PLUGIN_SHA"] == staged.built["plugin"]["sha"]
    # describe() is empty when the tree carries no release tag to describe from — a real
    # checkout has one, this fixture does not. Passed through either way, never None.
    assert staged.build_args["MODEL_TT_METAL_DESCRIBE"] == (
        staged.built["tt_metal"]["describe"] or "")


# ------------------------------------------------ the card must not assume a vLLM stack
#
# The quickstart paragraph used to hardcode "an OpenAI-compatible server" for every kind.
# A diffusion transformer has no tokens and no KV cache, so there is no completions API to
# be compatible with -- the server is the model's own ASGI app. Telling a FLUX.2 consumer
# to point an OpenAI client at it is a wrong instruction shipped to every such model.


def _dit_manifest():
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw["kind"] = "tt-dit-server"
    raw["runtime"] = {"app": "models.tt_dit.server.flux2.app:app"}
    raw.pop("serve_profiles", None)
    raw.pop("default_profile", None)
    raw["serve"] = {"hardware": "p150x4", "mesh_device": "P150x4", "port": 8000}
    return ContainerManifest.model_validate(raw)


def test_a_diffusion_card_does_not_claim_an_openai_api():
    """It must never read as OpenAI-compatible.

    This used to assert the string "OpenAI" was absent entirely. The card now says the
    opposite out loud -- "**not** an OpenAI-compatible chat API" -- because silence left
    readers of a dit card to assume the usual endpoint and discover otherwise from a 404;
    the published vision/robotics cards state the negation for the same reason. So the
    check is that no POSITIVE claim survives, not that the word is missing.
    """
    card = build.render_model_card(_dit_manifest(), _built())
    assert "an OpenAI-compatible server" not in card
    assert "not** an OpenAI-compatible chat API" in card
    assert "the model's own HTTP server" in card
    # exactly one mention, and it is the negation — an ADDITIVE positive claim (an
    # "OpenAI Python client" snippet, say) would otherwise slip past the two asserts above
    assert card.count("OpenAI") == 1


def test_a_diffusion_card_points_at_author_notes_only_when_there_are_some():
    """"See the author's notes above" on a card with no author notes is a dead end; a dit
    bundle published without a `card:` block then offered no guidance at all on the
    payload the server expects."""
    from tt_kernel.container_manifest import ContainerManifest

    bare = build.render_model_card(_dit_manifest(), _built())
    assert "author's notes" not in bare
    assert "`GET /docs`" in bare and "`code/`" in bare

    raw = json.loads(json.dumps(BASE))
    raw["kind"] = "tt-dit-server"
    raw["runtime"] = {"app": "models.tt_dit.server.flux2.app:app"}
    raw.pop("serve_profiles", None)
    raw["serve"] = {"hardware": "p150x4", "mesh_device": "P150x4", "port": 8000}
    raw["card"] = {"usage": "POST /predict with a base64 image."}
    with_notes = build.render_model_card(ContainerManifest.model_validate(raw), _built())
    caps = with_notes[with_notes.index("## Capabilities"):with_notes.index("## Expected")]
    assert "See the author's notes for the payload it expects." in caps
    assert caps.index("See the author's notes") < caps.index("POST /predict")


def test_a_vllm_card_still_says_openai_compatible():
    assert "an OpenAI-compatible server" in _card()


def test_a_diffusion_profile_table_omits_the_capacity_columns():
    """`max_num_seqs`/`max_model_len` configure a continuous-batching engine a dit server
    does not have, so a diffusion card rendered them as two columns of empty cells."""
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw["kind"] = "tt-dit-server"
    raw["runtime"] = {"app": "models.tt_dit.server.flux2.app:app"}
    raw["serve"] = {"port": 8000}
    raw["serve_profiles"] = [
        {"name": "p150x4", "hardware": "p150x4", "mesh_device": "P150x4"},
        {"name": "p300x2", "hardware": "p300x2", "mesh_device": "P300x2"},
    ]
    raw["default_profile"] = "p150x4"
    card = build.render_model_card(ContainerManifest.model_validate(raw), _built())
    assert "## Serving profiles" in card
    assert "max_num_seqs" not in card
    assert "max_model_len" not in card
    assert "| profile | hardware | mesh |" in card


def test_an_llm_profile_table_keeps_the_capacity_columns():
    profiles = [
        {"name": "p150x2", "hardware": "p150x2", "mesh_device": "P150x2",
         "max_num_seqs": 8, "max_model_len": 65536},
        {"name": "p150x4", "hardware": "p150x4", "mesh_device": "P150x4",
         "max_num_seqs": 32, "max_model_len": 131072},
    ]
    card = _card(serve_profiles=profiles, default_profile="p150x4")
    assert "| profile | hardware | mesh | max_num_seqs | max_model_len |" in card
    assert "| 32 | 131072 |" in card


def test_every_kind_describes_the_server_it_starts():
    """The card reads SERVER_DESC off the launcher, so a new kind that forgets it would
    render an AttributeError rather than a card."""
    from tt_kernel.launchers import KINDS

    for name, launcher in KINDS.items():
        desc = getattr(launcher, "SERVER_DESC", None)
        assert desc, f"kind {name} has no SERVER_DESC"
        assert not desc.endswith("."), f"{name}: SERVER_DESC is a clause, not a sentence"


def test_every_kind_declares_whether_it_is_openai_compatible():
    """The card branches on this FACT, never on the SERVER_DESC prose: rewording the
    prose once made every vllm-fork card contradict itself with the whole suite green."""
    from tt_kernel.launchers import KINDS

    for name, launcher in KINDS.items():
        flag = getattr(launcher, "OPENAI_COMPATIBLE", None)
        assert isinstance(flag, bool), f"kind {name} has no boolean OPENAI_COMPATIBLE"
        # The two must agree, or one card sentence contradicts the next: a kind
        # declaring SERVER_DESC "an OpenAI-compatible transcription server" with
        # OPENAI_COMPATIBLE False renders "exposes an OpenAI-compatible transcription
        # server, **not** an OpenAI-compatible chat API".
        assert ("OpenAI" in launcher.SERVER_DESC) == flag, (
            f"{name}: SERVER_DESC and OPENAI_COMPATIBLE disagree")
    assert KINDS["tt-dit-server"].OPENAI_COMPATIBLE is False
    assert KINDS["vllm-plugin"].OPENAI_COMPATIBLE is True
    assert KINDS["vllm-fork"].OPENAI_COMPATIBLE is True


def test_the_card_documents_the_port_serve_opens_not_the_manifests_bind_port():
    """BASE pins serve.port: 8000, which is what the image binds under bare `docker run`.
    `tt-model serve` -- the command the card prints -- ignores it and opens DEFAULT_PORT,
    so rendering the manifest port would document an endpoint those commands never open."""
    from tt_kernel.manifest import DEFAULT_PORT

    card = _card()
    assert f"port {DEFAULT_PORT}" in card
    assert "port 8000" not in card
    assert "next free port" in card


def test_the_card_does_not_keep_its_own_copy_of_the_default_port():
    """The default moved 8000 -> 20000 in manifest.DEFAULT_PORT and the card was the one
    site left behind, publishing a port consumers could not reach. It must read the
    constant, not restate it."""
    import json as _json

    from tt_kernel.container_manifest import ContainerManifest
    from tt_kernel.manifest import DEFAULT_PORT

    raw = _json.loads(_json.dumps(BASE))
    raw["serve"].pop("port", None)
    card = build.render_model_card(ContainerManifest.model_validate(raw), _built())
    assert f"port {DEFAULT_PORT}" in card
    assert "port 8000" not in card
    # serve walks upward past a busy port, so an unpinned port must not read as a promise
    assert "next free port" in card


def test_the_manifest_bind_port_never_reaches_the_card():
    """Superseded an earlier test that asserted a pinned port was stated verbatim -- that
    encoded the bug: it documented 8000 while serve opened 20000."""
    import json as _json

    from tt_kernel.container_manifest import ContainerManifest

    raw = _json.loads(_json.dumps(BASE))
    raw["serve"]["port"] = 9999
    card = build.render_model_card(ContainerManifest.model_validate(raw), _built())
    assert "9999" not in card


# ------------------------------------------------------------------- hardware tags
#
# hub.search filters on repo tags, so a package that tags no board cannot be found by
# "what runs on my box". v5/v6 have always tagged their mesh topology; the container path
# tagged none, leaving every v5.1 package invisible to that query.


def _tags_of(card: str) -> list:
    """The `tags:` list from the frontmatter, parsed as the YAML it is.

    This used to scan for lines starting with "- ", which was fine while `tags` was the
    only key. The frontmatter now also carries `base_model:`, whose items are list
    entries too, so that scan would report the weights repo as a tag.
    """
    import yaml

    return list(yaml.safe_load(card.split("---")[1])["tags"])


def test_the_card_tags_the_board_the_model_was_authored_for():
    tags = _tags_of(_card())          # BASE declares one profile, hardware p150x4
    assert "p150x4" in tags
    # unchanged vocabulary still present
    assert {"blackhole", "vllm-plugin", "tt-model-container"} <= set(tags)


def test_hardware_inherited_from_the_flat_serve_block_is_still_tagged():
    """The trap: serve_profiles entries inherit `hardware` from `serve:`, so the raw
    profile reads None and a naive implementation tags nothing for exactly the
    single-profile manifests this exists to cover."""
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw["serve"]["hardware"] = "p300x2"          # the qwen3 shape: flat serve, no profiles
    raw["serve"]["mesh_device"] = "P300x2"
    raw["serve"]["max_num_seqs"] = 32
    raw["serve"]["max_model_len"] = 131072
    raw.pop("serve_profiles", None)
    raw.pop("default_profile", None)
    m = ContainerManifest.model_validate(raw)
    # Nothing to read raw: a flat `serve:` stores NO profile object at all -- `default` is
    # synthesized on resolve. (The wire manifest materialises it with hardware=None, so a
    # raw read is empty-or-None depending on which end you are holding; both tag nothing.)
    assert m.serve_profiles == []
    assert m.resolve_profile(m.profile_names()[0]).hardware == "p300x2"
    assert "p300x2" in _tags_of(build.render_model_card(m, _built()))


def test_every_profile_is_tagged_not_only_the_default():
    """One image serves all profiles; tagging only the default would hide the model from
    owners of the other board it was authored for."""
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw["serve"].pop("hardware", None)
    raw["serve"].pop("mesh_device", None)
    raw["serve_profiles"] = [
        {"name": "p150x2", "hardware": "p150x2", "mesh_device": "P150x2"},
        {"name": "p150x4", "hardware": "p150x4", "mesh_device": "P150x4"},
    ]
    raw["default_profile"] = "p150x4"
    tags = _tags_of(build.render_model_card(
        ContainerManifest.model_validate(raw), _built()))
    assert "p150x2" in tags and "p150x4" in tags


def test_a_board_label_is_tagged_lowercase():
    """v5 writes `mesh_topology.lower()`; the two paths must not diverge on case, or the
    same board becomes two tags on the Hub."""
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw["serve_profiles"][0]["hardware"] = "P150x4"
    tags = _tags_of(build.render_model_card(
        ContainerManifest.model_validate(raw), _built()))
    assert "p150x4" in tags and "P150x4" not in tags
