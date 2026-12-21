# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`docker run` composition and launcher argv — the whole serve path, offline.

These are golden-string tests on purpose. Every flag here was expensive to learn (the
hugepages mount regex, the tool-parser pairing, the legacy runner's joined args), so the
tests assert the exact bytes rather than a shape: a silent change to any of them is a
boot failure ten minutes later on hardware.
"""

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from tt_kernel import container
from tt_kernel.container_manifest import ContainerManifest, ContainerManifestError
from tt_kernel.launchers import LauncherError, launcher_for
from tt_kernel.manifest import Manifest

from test_container_manifest import BASE, FORK


def _wire(**over) -> Manifest:
    raw = json.loads(json.dumps(BASE))
    raw.update(over)
    m = ContainerManifest.model_validate(raw)
    m.validate_semantics()
    return m.to_wire(
        image_tag="tt-model/my-model:abc123",
        tt_metal_version="0.72.1",
        tt_kernel_version="0.1.0",
        hostname="h",
        created_at="2026-01-01T00:00:00+00:00",
    )


# ------------------------------------------------------------------ docker run


def _run_argv(m, **kw):
    profile = m.container.resolve_profile()
    launcher = launcher_for(m.container.kind)
    return container.compose_run(
        m, profile,
        launcher.serve_argv(m, profile),
        launcher.serve_env(m, profile),
        hf_home_dir=Path("/home/u/.cache/huggingface"),
        cache_dir=Path("/home/u/.cache/tt-model/my-model/cache"),
        weight_cache_dir=Path("/home/u/.cache/tt-model/my-model/weights"),
        tensor_cache_dir=Path("/home/u/.cache/tt-model/my-model/tensors"),
        include_hf_token=False,
        **kw,
    )


def test_the_container_runs_as_the_host_user():
    """Everything it writes lands in bind mounts the host user owns (HF cache, kernel
    cache), so it must write AS that user. A baked-in uid cannot work — 1000 and 1001 are
    both common — and a mismatch fails as Permission denied from the JIT, minutes in."""
    import os

    argv = _run_argv(_wire())
    assert argv[argv.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"


def test_a_rootless_daemon_runs_the_container_as_uid_0(tmp_path):
    """Rootless docker maps the invoking user to container uid 0, so `--user <host uid>`
    there selects an identity that maps back out to an unrelated subuid owning none of the
    bind mounts: the HF cache download dies with PermissionError early in the boot."""
    argv = _run_argv(_wire(), rootless=True)
    assert argv[argv.index("--user") + 1] == "0:0"


def test_container_user_is_the_host_uid_only_without_a_userns():
    import os

    assert container.container_user(rootless=False) == f"{os.getuid()}:{os.getgid()}"
    assert container.container_user(rootless=True) == "0:0"


def test_compose_run_never_probes_the_daemon(monkeypatch):
    """Composition stays pure: `serve --print` must work on a host with no docker, so the
    mode is resolved by the caller and defaults to the rootful answer."""
    def boom(*a, **k):
        raise AssertionError("compose_run must not shell out")

    monkeypatch.setattr(container, "_run", boom)
    argv = _run_argv(_wire())
    assert "--user" in argv


def test_the_rootless_probe_reads_the_daemons_own_security_options(monkeypatch):
    """Asked of the daemon, not inferred from the context name or DOCKER_HOST."""
    import subprocess

    def fake(cmd, **kw):
        assert cmd[:2] == ["docker", "info"]
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(container, "_run", fake)
    out = "[name=seccomp,profile=builtin name=rootless name=cgroupns]"
    assert container.docker_is_rootless() is True
    out = "[name=apparmor name=seccomp,profile=builtin name=cgroupns]"
    assert container.docker_is_rootless() is False


def test_the_rootless_probe_is_false_when_docker_is_missing(monkeypatch):
    """`serve --print` skips the host preflight so it works anywhere, and probes the mode
    unconditionally — so the probe must not shell out to a docker that is not installed."""
    def boom(*a, **k):
        raise AssertionError("_run must not be called when docker is missing")

    monkeypatch.setattr(container.shutil, "which", lambda *_: None)
    monkeypatch.setattr(container, "_run", boom)
    assert container.docker_is_rootless() is False


def test_the_rootless_probe_survives_a_docker_that_cannot_be_executed(monkeypatch):
    """On PATH but not runnable: subprocess raises rather than returning a code."""
    monkeypatch.setattr(container.shutil, "which", lambda *_: "/usr/bin/docker")
    monkeypatch.setattr(container, "_run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    assert container.docker_is_rootless() is False


def test_the_rootless_probe_is_false_when_docker_is_unreachable(monkeypatch):
    """`serve --print` probes unconditionally and has to work with no daemon at all."""
    import subprocess

    monkeypatch.setattr(container, "_run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "no"))
    assert container.docker_is_rootless() is False


def test_mount_sources_are_created_as_the_host_user(tmp_path):
    """Otherwise the docker daemon creates them as ROOT and the container cannot write."""
    m = _wire()
    hf, cache = tmp_path / "hf", tmp_path / "c" / "cache"
    container.ensure_mount_sources(m, hf_home_dir=hf, cache_dir=cache)
    assert hf.is_dir() and cache.is_dir()


def test_compose_run_creates_nothing(tmp_path):
    """`serve --print` must not touch the filesystem — composition stays pure."""
    m = _wire()
    hf, cache = tmp_path / "hf", tmp_path / "c" / "cache"
    container.compose_run(m, m.container.resolve_profile(), ["x"], {},
                          hf_home_dir=hf, cache_dir=cache, include_hf_token=False)
    assert not hf.exists() and not cache.exists()


def test_the_hugepages_mount_is_verbatim():
    """umd regex-matches /proc/mounts for exactly `/dev/hugepages-1G`; a subdirectory or
    a different dst silently fails that match and device-open fails minutes later."""
    argv = _run_argv(_wire())
    i = argv.index("--mount")
    assert argv[i + 1] == "type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G"


def test_the_device_and_ipc_flags_are_present():
    argv = _run_argv(_wire())
    assert argv[argv.index("--device") + 1] == "/dev/tenstorrent"
    assert argv[argv.index("--ipc") + 1] == "host"


def test_the_hf_cache_is_mounted_read_write_and_pointed_at_by_HF_HOME():
    """Model classes snapshot_download at load time and --trust-remote-code writes to
    HF_MODULES_CACHE, so a read-only mount breaks serving, not just downloading."""
    argv = _run_argv(_wire())
    assert "/home/u/.cache/huggingface:/hf" in argv       # no :ro suffix
    assert "HF_HOME=/hf" in argv


def test_pinned_weights_keep_HF_MODEL_as_the_repo_id():
    """tt_transformers names the model after HF_MODEL's last path component."""
    m = _wire(weights={"repo": "org/Weights-7B", "revision": "deadbeef"})
    assert "HF_MODEL=org/Weights-7B" in _run_argv(m)


def test_the_kernel_cache_is_persisted_on_the_host():
    argv = _run_argv(_wire())
    assert "/home/u/.cache/tt-model/my-model/cache:/cache" in argv
    assert "TT_METAL_CACHE=/cache" in argv


def test_the_converted_weight_cache_is_persisted_on_the_host():
    """Without this the container reconverts tens of GB on every start: FLUX.2 measured
    8-9 minutes cold against 40 seconds once warm. tt_dit reads TT_DIT_CACHE_DIR and
    silently skips caching when it is unset, so the miss produced no error at all."""
    argv = _run_argv(_wire())
    assert "/home/u/.cache/tt-model/my-model/weights:/weight-cache" in argv
    assert "TT_DIT_CACHE_DIR=/weight-cache" in argv


def test_the_tensor_cache_is_persisted_on_the_host():
    """#84: tt_transformers writes device-layout weights to its TT_CACHE_PATH. Unmounted,
    that path lands in the container's writable layer, which `docker rm` on every `stop`
    discards — so the cache is cold on EVERY boot, not just the first, and every `serve`
    regenerates it. Persist it on the host like the other two caches."""
    argv = _run_argv(_wire())
    assert "/home/u/.cache/tt-model/my-model/tensors:/tensor-cache" in argv
    assert "TT_CACHE_PATH=/tensor-cache" in argv


def test_every_cache_mount_has_a_variable_pointing_at_it():
    """The failure mode this guards is a mount nothing reads. A cache dir with no
    variable aimed at it is not a slow cache, it is no cache, and it looks fine in
    `docker inspect`."""
    argv = _run_argv(_wire())
    dests = {v.split(":", 1)[1] for i, v in enumerate(argv)
             if i and argv[i - 1] == "--volume"}
    envs = " ".join(argv)
    for dest in dests:
        assert f"={dest}" in envs, f"{dest} is mounted but no env var points at it"


def test_the_weight_cache_source_is_created_before_run(tmp_path):
    """docker creates a missing bind source as ROOT, and the container runs as the host
    user, so an uncreated dir fails as Permission denied minutes into a boot."""
    m = _wire()
    container.ensure_mount_sources(
        m,
        hf_home_dir=tmp_path / "hf",
        cache_dir=tmp_path / "cache",
        weight_cache_dir=tmp_path / "weights",
        tensor_cache_dir=tmp_path / "tensors",
    )
    assert (tmp_path / "weights").is_dir()
    assert (tmp_path / "tensors").is_dir()  # #84: created as host user, not root by docker


def test_the_port_is_published_from_the_profile():
    argv = _run_argv(_wire())
    assert argv[argv.index("--publish") + 1] == "8000:8000"


def test_the_container_is_named_per_model_and_profile():
    argv = _run_argv(_wire())
    assert argv[argv.index("--name") + 1] == "tt-model-my-model-p150x4"


def test_the_image_is_the_last_thing_before_the_command():
    argv = _run_argv(_wire())
    assert "tt-model/my-model:abc123" in argv
    assert argv.index("tt-model/my-model:abc123") < argv.index("vllm")


def test_hf_token_is_passed_by_NAME_never_by_value(monkeypatch):
    """`--print` displays this argv and `ps` shows it; the value must not be in it."""
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    m = _wire()
    argv = container.compose_run(
        m, m.container.resolve_profile(), ["x"], {},
        hf_home_dir=Path("/h"), cache_dir=Path("/c"),
    )
    assert "--env" in argv and "HF_TOKEN" in argv
    assert "hf_secret" not in " ".join(argv)


def test_no_hf_token_flag_when_the_env_has_none(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    m = _wire()
    argv = container.compose_run(
        m, m.container.resolve_profile(), ["x"], {},
        hf_home_dir=Path("/h"), cache_dir=Path("/c"),
    )
    assert "HF_TOKEN" not in argv


def test_compose_run_is_deterministic():
    """Env ordering must not wobble, or --print output churns between runs."""
    assert _run_argv(_wire()) == _run_argv(_wire())


def test_a_non_container_manifest_is_refused():
    m = Manifest(schema_version="5", name="n", tt_metal_version="v", arch="blackhole",
                 producer={"tt_kernel_version": "0.1.0", "created_at": "now"})
    with pytest.raises(container.ContainerError, match="not a container package"):
        container.image_ref(m)


# ------------------------------------------------------------------ registry pluggability


def test_an_hf_hosted_image_runs_its_local_tag_and_needs_no_docker_pull():
    m = _wire()
    assert container.image_ref(m) == "tt-model/my-model:abc123"
    assert container.compose_pull(m) is None


def test_a_registry_hosted_image_runs_and_pulls_by_reference():
    m = _wire(image={"registry": "ghcr.io/tenstorrent"})
    assert container.image_ref(m) == "ghcr.io/tenstorrent/my-model:abc123"
    assert container.compose_pull(m) == [
        "docker", "pull", "ghcr.io/tenstorrent/my-model:abc123"]


# ------------------------------------------------------------------ launcher argv


def test_plugin_serve_argv_golden():
    m = _wire()
    p = m.container.resolve_profile()
    assert launcher_for("vllm-plugin").serve_argv(m, p) == [
        "vllm", "serve", "org/Weights-7B",
        "--max-model-len", "131072",
        "--max-num-seqs", "32",
        "--block-size", "64",
        "--port", "8000",
    ]


def test_the_plugin_kind_hands_the_mesh_over_in_the_environment():
    m = _wire()
    env = launcher_for("vllm-plugin").serve_env(m, m.container.resolve_profile())
    assert env["MESH_DEVICE"] == "P150x4"
    assert env["HF_MODEL"] == "org/Weights-7B"


def test_fork_serve_argv_golden():
    m = _wire(**FORK)
    p = m.container.resolve_profile()
    assert launcher_for("vllm-fork").serve_argv(m, p) == [
        "python", "-m", "models.common.readiness_check.run_vllm_server",
        "--stages", "serve",
        "--model-dir", "models/common",
        "--hf-model", "org/Weights-7B",
        "--mesh-device", "(1, 4)",
        "--max-num-seqs", "32",
        "--max-model-len", "131072",
        "--block-size", "64",
        "--port", "8000",
    ]


def test_the_fork_forwards_the_mesh_as_a_grid_not_as_MESH_DEVICE():
    """The readiness runner takes --mesh-device; it does not read a MESH_DEVICE env var."""
    m = _wire(**FORK)
    p = m.container.resolve_profile()
    assert "MESH_DEVICE" not in launcher_for("vllm-fork").serve_env(m, p)
    assert "(1, 4)" in launcher_for("vllm-fork").serve_argv(m, p)


# The fourth kind, as an override: `_wire(**HTTP)`.
HTTP = {
    "kind": "http-server",
    "runtime": {
        "command": [
            "python", "models/demos/my_model/tools/server.py",
            "--host", "{host}", "--port", "{port}",
        ],
    },
    "serve": {"port": 8000},
    "serve_profiles": [
        {"name": "p300x2", "hardware": "p300x2", "mesh_device": "(1, 4)",
         "max_model_len": 131072},
    ],
}


def test_http_server_serve_argv_golden():
    """The command is recorded verbatim except for the two placeholders every serve
    moves; profile args ride after it."""
    m = _wire(**{**HTTP, "serve": {"port": 8000, "args": ["--allocated-context", "131072"]}})
    p = m.container.resolve_profile()
    assert launcher_for("http-server").serve_argv(m, p) == [
        "python", "models/demos/my_model/tools/server.py",
        "--host", "0.0.0.0", "--port", "8000",
        "--allocated-context", "131072",
    ]


def test_http_server_reads_the_ready_line_from_the_manifest():
    m = _wire(**HTTP)
    assert launcher_for("http-server").ready_probe(m) == '"event": "ready"'
    m = _wire(**{**HTTP, "runtime": {**HTTP["runtime"], "ready_line": "listening on"}})
    assert launcher_for("http-server").serve_argv(m, m.container.resolve_profile())
    assert launcher_for("http-server").ready_probe(m) == "listening on"


def test_http_server_env_is_the_profile_env_verbatim_when_nothing_is_pinned():
    """This kind adds nothing of its own to the env except the weights pin, and BASE pins
    no revision."""
    m = _wire(**{**HTTP, "serve": {"port": 8000, "env": {"QWEN38_LANES": "1"}}})
    env = launcher_for("http-server").serve_env(m, m.container.resolve_profile())
    assert env == {"QWEN38_LANES": "1"}


def test_http_server_gets_the_pinned_weights_revision():
    """Like tt-dit-server: this kind's server downloads its own weights, so the manifest's
    pin has to arrive in the environment or it does not arrive at all."""
    from tt_kernel.manifest import WEIGHTS_REVISION_ENV

    m = _wire(**{**HTTP, "weights": {"repo": "org/Weights-7B", "revision": "c" * 40}})
    env = launcher_for("http-server").serve_env(m, m.container.resolve_profile())
    assert env[WEIGHTS_REVISION_ENV] == "c" * 40


AUX = {"auxiliary_weights": [{"repo": "org/drafter", "revision": "d" * 40}, "org/adapter"]}


@pytest.mark.parametrize("kind", [{}, FORK, HTTP], ids=["vllm-plugin", "vllm-fork", "http-server"])
def test_every_kind_gets_the_auxiliary_weight_pins(kind):
    """Model code loads its own aux checkpoints, so the pins must reach it in the env."""
    from tt_kernel.manifest import AUXILIARY_WEIGHTS_ENV

    m = _wire(**{**kind, **AUX})
    env = launcher_for(m.container.kind).serve_env(m, m.container.resolve_profile())
    assert env[AUXILIARY_WEIGHTS_ENV] == f"org/drafter@{'d' * 40},org/adapter"


def test_no_auxiliary_weights_means_no_auxiliary_variable():
    from tt_kernel.manifest import AUXILIARY_WEIGHTS_ENV

    m = _wire()
    assert AUXILIARY_WEIGHTS_ENV not in launcher_for(m.container.kind).serve_env(
        m, m.container.resolve_profile())


def test_http_server_does_not_need_engine_settings():
    """No engine, no max_num_seqs/block_size requirement — hardware and mesh are the
    whole contract."""
    from tt_kernel.launchers import required_serve_fields
    assert required_serve_fields("http-server") == ("hardware", "mesh_device")
    m = _wire(**HTTP)  # profiles carry neither max_num_seqs nor block_size
    assert m.container.resolve_profile().hardware == "p300x2"


def test_http_server_without_a_command_is_refused():
    with pytest.raises(ContainerManifestError, match="requires runtime.command"):
        _wire(**{**HTTP, "runtime": {}})


def test_http_server_serves_embedded_placeholders():
    """``--port={port}`` is the common authoring shape (validate() accepts it), so it must
    serve SUBSTITUTED — a literal ``--port={port}`` at boot is the failure this kind exists
    to prevent."""
    m = _wire(
        **{
            **HTTP,
            "runtime": {
                "command": [
                    "python", "models/demos/my_model/tools/server.py",
                    "--host={host}", "--port={port}",
                ]
            },
        }
    )
    p = m.container.resolve_profile()
    assert launcher_for("http-server").serve_argv(m, p) == [
        "python", "models/demos/my_model/tools/server.py",
        "--host=0.0.0.0", "--port=8000",
    ]


def test_http_server_allowlist_covers_top_level_scripts():
    """The check is not slash-gated: the common top-level ``server.py`` is under the same
    must-ship contract as a nested one."""
    cmd = ["python", "server.py", "--port", "{port}"]
    with pytest.raises(ContainerManifestError, match="no allowlist entry"):
        _wire(**{**HTTP, "runtime": {"command": cmd}})
    m = _wire(
        **{**HTTP, "source": {**BASE["source"], "code": ["server.py"]}, "runtime": {"command": cmd}}
    )
    assert launcher_for("http-server").serve_argv(m, m.container.resolve_profile())[1] == "server.py"


def test_http_server_allowlist_covers_shell_launchers():
    """``bash serve.sh`` is a real launch shape; serve.sh must ship too."""
    cmd = ["bash", "serve.sh", "--port", "{port}"]
    with pytest.raises(ContainerManifestError, match="no allowlist entry"):
        _wire(**{**HTTP, "runtime": {"command": cmd}})
    m = _wire(
        **{
            **HTTP,
            "source": {**BASE["source"], "code": ["models/common", "serve.sh"]},
            "runtime": {"command": cmd},
        }
    )
    assert launcher_for("http-server").serve_argv(m, m.container.resolve_profile())[1] == "serve.sh"


def test_http_server_with_an_unknown_placeholder_is_refused():
    bad = ["python", "s.py", "--port", "{port}", "--mesh", "{mesh}"]
    with pytest.raises(ContainerManifestError, match="unknown placeholder"):
        _wire(**{**HTTP, "runtime": {"command": bad}})


def test_http_server_without_a_port_placeholder_is_refused():
    bad = ["python", "s.py", "--listen", "8080"]
    with pytest.raises(ContainerManifestError, match="never names \\{port\\}"):
        _wire(**{**HTTP, "runtime": {"command": bad}})


def test_http_server_script_must_be_shipped_by_the_allowlist():
    bad = ["python", "myserver/server.py", "--host", "{host}", "--port", "{port}"]
    with pytest.raises(ContainerManifestError, match="no allowlist entry ships"):
        _wire(**{**HTTP, "runtime": {"command": bad}})


def test_the_fork_ready_probe_matches_what_the_runner_actually_prints():
    """The readiness runner sends vLLM's own output to a file inside the container, so
    "Application startup complete" never reaches `docker logs`. The only ready signal
    that does is the runner's print after its /health poll succeeds — and the probe
    must match THAT line, or `serve --follow` waits its full timeout on a live server."""
    runner_line = "  Server ready after ~244s"
    probe = launcher_for("vllm-fork").ready_probe(_wire(**FORK))
    assert probe in runner_line


def test_the_fork_runs_the_runner_unbuffered():
    """The runner is PID 1 with stdout on a pipe and announces readiness with a bare
    print. Without PYTHONUNBUFFERED that line sits in Python's block buffer for as
    long as the runner lives, so `docker logs` never sees it. Must survive into the
    composed `docker run` and must stay overridable from the profile."""
    m = _wire(**FORK)
    p = m.container.resolve_profile()
    assert launcher_for("vllm-fork").serve_env(m, p)["PYTHONUNBUFFERED"] == "1"
    assert "PYTHONUNBUFFERED=1" in _run_argv(m)

    m2 = _wire(**FORK, serve={"port": 8000, "block_size": 64,
                              "env": {"PYTHONUNBUFFERED": "0"}})
    p2 = m2.container.resolve_profile()
    assert launcher_for("vllm-fork").serve_env(m2, p2)["PYTHONUNBUFFERED"] == "0"


def test_the_fork_joins_extra_server_args_into_one_string():
    """That runner takes --additional-server-args as ONE string, not loose argv."""
    m = _wire(**FORK, serve={"port": 8000, "block_size": 64,
                             "args": ["--trust-remote-code", ["--seed", "0"]]})
    argv = launcher_for("vllm-fork").serve_argv(m, m.container.resolve_profile())
    assert argv[argv.index("--additional-server-args") + 1] == "--trust-remote-code --seed 0"


def test_tool_parser_is_emitted_with_enable_auto_tool_choice():
    """vLLM hard-errors on --tool-call-parser without --enable-auto-tool-choice."""
    m = _wire(serve={"port": 8000, "block_size": 64,
                     "capabilities": {"tool_parser": "hermes"}})
    argv = launcher_for("vllm-plugin").serve_argv(m, m.container.resolve_profile())
    i = argv.index("--enable-auto-tool-choice")
    assert argv[i + 1:i + 3] == ["--tool-call-parser", "hermes"]


def test_reasoning_parser_keeps_its_underscore():
    """typer normalises '_'->'-'; '--reasoning_parser' is the spelling that survives."""
    m = _wire(serve={"port": 8000, "block_size": 64,
                     "capabilities": {"reasoning_parser": "deepseek_r1"}})
    argv = launcher_for("vllm-plugin").serve_argv(m, m.container.resolve_profile())
    assert argv[argv.index("--reasoning_parser") + 1] == "deepseek_r1"


def test_the_plugin_kind_passes_additional_config_as_json():
    m = _wire(serve={"port": 8000, "block_size": 64,
                     "additional_config": {"tt": {"k": 1}}})
    argv = launcher_for("vllm-plugin").serve_argv(m, m.container.resolve_profile())
    assert json.loads(argv[argv.index("--additional-config") + 1]) == {"tt": {"k": 1}}


def test_the_fork_lifts_the_tt_block_into_tt_config():
    m = _wire(**FORK, serve={"port": 8000, "block_size": 64,
                             "additional_config": {"tt": {"k": 1}}})
    argv = launcher_for("vllm-fork").serve_argv(m, m.container.resolve_profile())
    assert json.loads(argv[argv.index("--tt-config") + 1]) == {"k": 1}


def test_server_timeout_is_passed_when_set():
    m = _wire(**FORK, serve={"port": 8000, "block_size": 64, "server_timeout": 900})
    argv = launcher_for("vllm-fork").serve_argv(m, m.container.resolve_profile())
    assert argv[argv.index("--server-timeout") + 1] == "900"


# ------------------------------------------------------------------ kind validation


def test_an_unknown_kind_is_refused():
    with pytest.raises(LauncherError, match="unsupported kind"):
        launcher_for("tensorrt")


def test_neither_kind_is_called_plain_vllm():
    """runtime.kind="vllm" already means the fork in a v4 manifest; reusing the bare word
    here would give one field two meanings depending on which schema you read."""
    from tt_kernel.launchers import KINDS

    assert "vllm" not in KINDS
    # the two vLLM arrangements are both named for what they ARE, not for their age
    assert {"vllm-fork", "vllm-plugin"} <= set(KINDS)


def test_the_plugin_kind_requires_a_plugin_source():
    raw = json.loads(json.dumps(BASE))
    del raw["runtime"]["plugin"]
    with pytest.raises(ContainerManifestError, match="requires runtime.plugin"):
        ContainerManifest.model_validate(raw).validate_semantics()


def test_the_fork_kind_refuses_a_runtime_plugin_block():
    raw = json.loads(json.dumps(BASE))
    raw.update(json.loads(json.dumps(FORK)))
    raw["runtime"]["plugin"] = {"repo": "x", "ref": "y"}
    with pytest.raises(ContainerManifestError, match="takes no runtime.plugin"):
        ContainerManifest.model_validate(raw).validate_semantics()


def test_extra_models_dir_must_be_covered_by_the_code_allowlist():
    raw = json.loads(json.dumps(BASE))
    raw["runtime"]["extra_models_dir"] = "models/not_shipped"
    with pytest.raises(ContainerManifestError, match="not covered by source.code"):
        ContainerManifest.model_validate(raw).validate_semantics()


def test_an_unknown_runtime_key_is_refused():
    raw = json.loads(json.dumps(BASE))
    raw["runtime"]["nonsense"] = 1
    with pytest.raises(ContainerManifestError, match="does not understand runtime.nonsense"):
        ContainerManifest.model_validate(raw).validate_semantics()


def test_model_dir_must_be_covered_by_the_code_allowlist():
    """Otherwise the launcher looks for a directory that never entered the image."""
    raw = json.loads(json.dumps(BASE))
    raw.update(json.loads(json.dumps(FORK)))
    raw["runtime"]["model_dir"] = "models/not_shipped"
    with pytest.raises(ContainerManifestError, match="not covered by source.code"):
        ContainerManifest.model_validate(raw).validate_semantics()


# ------------------------------------------------------------------ stop semantics


def test_reset_mesh_runs_tt_smi_from_the_image_not_the_host():
    """A container consumer has no host tt-smi; the image already carries one."""
    argv = container.compose_reset_mesh("tt-model/x:1")
    assert argv[:4] == ["docker", "run", "--rm", "--device"]
    assert argv[argv.index("--entrypoint") + 1] == "tt-smi"
    assert argv[-3:] == ["tt-model/x:1", "-r", "all"]


def _fake_docker(monkeypatch, *, running_state, exit_code, devices_label="",
                 inspect_rc=0, now_claimed=None, in_use=None, hostname=""):
    """``now_claimed`` is what the pre-reset re-scan should report as taken by someone
    else -- i.e. a serve that grabbed the chip in the gap after the container was removed.
    ``in_use`` is what ``chips_in_use`` says about the host's other chips (default: all held,
    so the reset stays scoped to the container's own chips)."""
    calls = []

    class R:
        def __init__(self, stdout="", rc=0):
            self.stdout, self.returncode = stdout, rc

    def fake(argv, **kw):
        calls.append(argv)
        joined = " ".join(argv)
        if argv[:3] == ["docker", "ps", "-q"]:
            return R("someone-else\n" if now_claimed else "")
        if argv[:2] == ["docker", "inspect"] and "--format" not in argv:
            return R(json.dumps([{
                "Id": "someone-else",
                "HostConfig": {"IpcMode": "host", "Devices": [
                    {"PathOnHost": f"/dev/tenstorrent/{d}"} for d in (now_claimed or ())]},
            }]))
        # stop() reads running + the devices label in ONE format string, so match by
        # substring rather than exact element equality and answer with both fields.
        if "{{.State.Running}}" in joined:
            if inspect_rc:
                return R("", inspect_rc)   # `no such container`
            return R(f"{running_state}\t{devices_label}")
        if "{{.State.ExitCode}}" in joined:
            return R(exit_code)
        if "{{.Config.Hostname}}" in joined:
            return R(f"{hostname}\n")
        return R()

    monkeypatch.setattr(container, "_run", fake)
    monkeypatch.setattr(container, "all_device_ids", lambda dev_root=None: [0, 1, 2, 3])
    monkeypatch.setattr(container, "chips_in_use", lambda chips: {
        c: "held" for c in chips if in_use is None or c in in_use})
    return calls


def _reset_devices(calls):
    reset = next(c for c in calls if "--entrypoint" in c)
    return [reset[i + 1].split(":")[0] for i, a in enumerate(reset) if a == "--device"]


def test_a_clean_sigterm_stop_does_not_reset_the_mesh(monkeypatch):
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="0")
    outcome = container.stop("c", image="img")
    assert outcome.clean is True and outcome.reset == "not_needed"
    assert not any("--entrypoint" in c for c in calls)
    stop_cmd = next(c for c in calls if c[:2] == ["docker", "stop"])
    assert stop_cmd[stop_cmd.index("--timeout") + 1] == str(container.STOP_TIMEOUT_S)


def test_the_grace_period_is_the_callers(monkeypatch):
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="0")
    container.stop("c", image="img", grace_s=container.STOP_TIMEOUT_UNREADY_S)
    stop_cmd = next(c for c in calls if c[:2] == ["docker", "stop"])
    assert stop_cmd[stop_cmd.index("--timeout") + 1] == str(container.STOP_TIMEOUT_UNREADY_S)


def test_on_reset_names_the_chips_just_before_the_reset_runs(monkeypatch):
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="2,3", in_use={1})
    seen = []

    def on_reset(chips):
        seen.append((chips, any("--entrypoint" in c for c in calls)))
    container.stop("c", image="img", on_reset=on_reset)
    assert seen == [([0, 2, 3], False)]


def test_on_reset_is_not_called_when_nothing_is_reset(monkeypatch):
    seen = []
    _fake_docker(monkeypatch, running_state="true", exit_code="0")
    container.stop("c", image="img", on_reset=seen.append)
    _fake_docker(monkeypatch, running_state="true", exit_code="137", devices_label="0,1",
                 now_claimed=[1])
    container.stop("c", image="img", on_reset=seen.append)
    assert seen == []


def test_the_chips_left_out_carry_the_reason(monkeypatch):
    _fake_docker(monkeypatch, running_state="true", exit_code="137", devices_label="2,3")
    outcome = container.stop("c", image="img")
    assert outcome.why_left_out == {0: "held", 1: "held"}


def test_the_reset_command_is_the_whole_board_reset_stop_runs():
    assert container.reset_command("img:1") == shlex.join(container.compose_reset_mesh("img:1"))
    assert container.reset_command("img:1").endswith("--entrypoint tt-smi img:1 -r all")


class _Logs:
    """A ``docker logs`` stand-in: its lines, then its exit code."""

    def __init__(self, lines, rc=0):
        import io

        self.stdout, self.returncode, self.killed = io.StringIO("".join(lines)), None, False
        self._rc = rc

    def kill(self):
        self.killed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.returncode = -9 if self.killed else self._rc


@pytest.mark.parametrize("lines, rc, ready", [
    (["booting\n", "INFO: Application startup complete.\n", "GET /v1/models\n"], 0, True),
    (["booting\n", "Opening user mode device driver\n"], 0, False),
    ([], 1, True),   # no log to read (gone, or a log driver docker cannot read back)
])
def test_reached_ready_reads_the_log_for_the_ready_line(real_reached_ready, monkeypatch,
                                                         lines, rc, ready):
    monkeypatch.setattr(container.subprocess, "Popen", lambda argv, **kw: _Logs(lines, rc))
    assert container.reached_ready("c", "Application startup complete") is ready


def test_reached_ready_without_docker_assumes_ready(real_reached_ready, monkeypatch):
    def boom(argv, **kw):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(container.subprocess, "Popen", boom)
    assert container.reached_ready("c", "x") is True


def _follow(monkeypatch, script):
    """``docker logs --follow`` replaced by a real child running ``script``."""
    import subprocess as sp

    real = sp.Popen
    monkeypatch.setattr(container.subprocess, "Popen",
                        lambda argv, **kw: real(["sh", "-c", script], **kw))
    monkeypatch.setattr(container, "LOG_POLL_S", 0.05)


def test_wait_ready_gives_up_on_a_boot_the_stall_rule_calls_stuck(monkeypatch):
    _follow(monkeypatch, "echo 'info | UMD | Starting devices in cluster'; exec sleep 30")
    seen = []

    def stalled(last, silent):
        seen.append(last)
        return silent > 0.2
    res = container.wait_ready("c", "Application startup complete", timeout_s=20,
                               stalled=stalled)
    assert res.stalled and not res.ready and not res.exited
    assert res.tail == ["info | UMD | Starting devices in cluster"]
    assert set(seen) == {"info | UMD | Starting devices in cluster"}
    assert res.elapsed_s < 10


def test_wait_ready_without_a_stall_rule_waits_out_its_deadline(monkeypatch):
    _follow(monkeypatch, "echo 'info | UMD | Starting devices in cluster'; exec sleep 30")
    res = container.wait_ready("c", "ready", timeout_s=1)
    assert not res.stalled and not res.ready and not res.exited


def test_a_sigkilled_container_triggers_a_mesh_reset(monkeypatch):
    """137 means the grace period expired: the mesh was never closed, eth cores are
    dirty, and the NEXT boot fails unless it is reset now."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137")
    outcome = container.stop("c", image="img")
    assert outcome.clean is False and outcome.reset == "ran"
    assert any("--entrypoint" in c for c in calls)


def test_a_dirty_stop_resets_only_the_chips_that_container_held(monkeypatch):
    """The reset is a `tt-smi -r all` in a throwaway container, so an unscoped one would
    reset a SIBLING container's live mesh. The ids come from the label stop() reads back."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="0,1")
    assert container.stop("c", image="img").clean is False
    reset = next(c for c in calls if "--entrypoint" in c)
    assert [reset[i + 1] for i, a in enumerate(reset) if a == "--device"] == [
        "/dev/tenstorrent/0:/dev/tenstorrent/0",
        "/dev/tenstorrent/1:/dev/tenstorrent/1",
    ]
    assert "/dev/tenstorrent" not in reset  # never the whole directory


def test_a_scoped_reset_names_the_chips_it_left_out(monkeypatch):
    """A mesh spanning a reset chip and one that was not reset can fail to bring up its fabric
    (seen on a QuietBox 2), so the caller must be told which chips the reset did not cover."""
    _fake_docker(monkeypatch, running_state="true", exit_code="137", devices_label="2,3")
    outcome = container.stop("c", image="img")
    assert outcome.reset == "ran" and outcome.left_out == (0, 1)


def test_a_whole_directory_reset_leaves_no_chip_out(monkeypatch):
    _fake_docker(monkeypatch, running_state="true", exit_code="137")
    assert container.stop("c", image="img").left_out == ()


def test_a_dirty_stop_also_resets_the_chips_nothing_holds(monkeypatch):
    """A reset of chips 2,3 alone left the fabric to chips 0,1 stale, and the next 4-chip mesh
    failed (QuietBox 2, twice). When nothing holds 0 and 1 they join the reset."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="2,3", in_use={})
    outcome = container.stop("c", image="img")
    assert outcome.reset == "ran" and outcome.also_reset == (0, 1) and outcome.left_out == ()
    assert _reset_devices(calls) == [f"/dev/tenstorrent/{i}" for i in range(4)]


def test_a_dirty_stop_never_resets_a_chip_something_may_hold(monkeypatch):
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="2,3", in_use={1})
    outcome = container.stop("c", image="img")
    assert outcome.also_reset == (0,) and outcome.left_out == (1,)
    assert _reset_devices(calls) == ["/dev/tenstorrent/0", "/dev/tenstorrent/2",
                                     "/dev/tenstorrent/3"]


def test_a_chip_taken_since_the_removal_is_not_reset_under_the_new_owner(monkeypatch):
    """Removing the container releases its chips, so a serve can grab one before the reset
    runs. Resetting then would wipe a LIVE mesh -- skipping is the recoverable failure."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="0,1", now_claimed=[1])
    outcome = container.stop("c", image="img")
    assert outcome.clean is False and outcome.reset == "skipped"
    assert not any("--entrypoint" in c for c in calls), "reset a chip someone else now holds"


def test_a_chip_still_free_at_teardown_is_reset_as_usual(monkeypatch):
    """The skip must be narrow: an unrelated container holding a DIFFERENT chip is no
    reason to leave our own dirty mesh unrecovered."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="0", now_claimed=[3])
    assert container.stop("c", image="img").clean is False
    reset = next(c for c in calls if "--entrypoint" in c)
    assert reset[reset.index("--device") + 1] == "/dev/tenstorrent/0:/dev/tenstorrent/0"


def test_a_malformed_devices_label_falls_back_instead_of_narrowing_the_reset(monkeypatch):
    """Dropping the unparsable tokens would reset chip 0 and leave chip 1 dirty. The
    whole-directory fallback is over-broad but never leaves a chip unrecovered."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137",
                         devices_label="0,garbage")
    assert container.stop("c", image="img").clean is False
    reset = next(c for c in calls if "--entrypoint" in c)
    assert reset[reset.index("--device") + 1] == "/dev/tenstorrent"


def test_a_dirty_stop_without_a_devices_label_falls_back_to_the_whole_directory(monkeypatch):
    """A container from before the label existed (or one started by hand) still has to be
    recoverable -- there is no id to scope to, so the old behaviour is the fallback."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137")
    assert container.stop("c", image="img").clean is False
    reset = next(c for c in calls if "--entrypoint" in c)
    assert reset[reset.index("--device") + 1] == "/dev/tenstorrent"


def test_a_failed_tt_smi_reset_is_reported_as_still_dirty(monkeypatch):
    """#107: the reset can run and still not recover the device, but it can also just fail
    (nonzero exit / timeout). stop() must distinguish 'ran' from 'failed' -- the mesh is
    definitely still dirty in the second case, and the caller says 'reboot', not 'attempted'."""
    _fake_docker(monkeypatch, running_state="true", exit_code="137", devices_label="0")
    monkeypatch.setattr(container, "reset_mesh", lambda image, device_ids=None: False)
    outcome = container.stop("c", image="img")
    assert outcome.clean is False and outcome.reset == "failed"


def test_a_dirty_stop_without_an_image_cannot_reset(monkeypatch):
    """No image to run tt-smi from -> the dirty mesh could not be reset at all; report it as
    unrecovered rather than silently returning as if nothing needed doing."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137", devices_label="0")
    outcome = container.stop("c")  # no image
    assert outcome.clean is False and outcome.reset == "failed"
    assert not any("--entrypoint" in c for c in calls)


def test_an_uninspectable_container_is_still_stopped_and_removed(monkeypatch):
    """A failed inspect means "we could not read its state", not "there is nothing there":
    the stop and the removal still have to run, just without a scoped reset to aim."""
    calls = _fake_docker(monkeypatch, running_state="true", exit_code="137", inspect_rc=1)
    assert container.stop("c", image="img").clean is True
    assert any(c[:2] == ["docker", "stop"] for c in calls)
    assert any(c[:2] == ["docker", "rm"] for c in calls)
    assert not any("--entrypoint" in c for c in calls)


def test_an_already_stopped_container_is_just_removed(monkeypatch):
    calls = _fake_docker(monkeypatch, running_state="false", exit_code="")
    assert container.stop("c", image="img").clean is True
    assert any(c[:3] == ["docker", "rm", "c"] for c in calls)
    assert not any("--entrypoint" in c for c in calls)


#: Real names from p06t08: three stops of X-VLA servers that had not finished booting.
_OURS = ("sm_segment.0f277dcce1f2.1003.cea50000.0", "sm_segment.0f277dcce1f2.1003.11110000.0")
_SIBLING = "sm_segment.db176bf11593.1003.20eb0000.0"


def _shm(monkeypatch, tmp_path):
    monkeypatch.setattr(container, "SHM_DIR", tmp_path)
    for f in (*_OURS, _SIBLING, "TT_UMD_LOCK.CHIP_IN_USE_0_PCIe"):
        (tmp_path / f).write_bytes(b"")
    return tmp_path


@pytest.mark.parametrize("exit_code", ["0", "137"])
def test_a_stop_unlinks_the_mpi_segments_the_server_left_in_dev_shm(monkeypatch, tmp_path,
                                                                    exit_code):
    """A server that never became ready exits on SIGTERM (or is killed) without MPI_Finalize,
    so its 16 MB Open MPI segments stayed in the host's RAM-backed /dev/shm after every stop.
    Only this container's go: a sibling's segments and UMD's chip locks stay."""
    shm = _shm(monkeypatch, tmp_path)
    _fake_docker(monkeypatch, running_state="true", exit_code=exit_code, devices_label="0",
                 hostname="0f277dcce1f2")
    monkeypatch.setattr(container, "reset_mesh", lambda image, device_ids=None: True)
    container.stop("c", image="img")
    assert sorted(p.name for p in shm.iterdir()) == ["TT_UMD_LOCK.CHIP_IN_USE_0_PCIe", _SIBLING]


def _fake_rm(monkeypatch, *, hostname, rm_rc=0):
    calls = []

    def fake(argv, **kw):
        calls.append(argv)
        rm = argv[:2] == ["docker", "rm"]
        return SimpleNamespace(stdout="" if rm else f"{hostname}\n", returncode=rm_rc if rm else 0)

    monkeypatch.setattr(container, "_run", fake)
    return calls


def test_removing_an_exited_container_unlinks_its_mpi_segments(monkeypatch, tmp_path):
    """A boot that crashed leaves an exited container; the next serve or `rm` removes it."""
    shm = _shm(monkeypatch, tmp_path)
    calls = _fake_rm(monkeypatch, hostname="0f277dcce1f2")
    assert container.remove("c", force=True) is True
    assert ["docker", "rm", "--force", "c"] in calls
    assert not any((shm / f).exists() for f in _OURS) and (shm / _SIBLING).exists()


def test_a_container_that_was_not_removed_keeps_its_segments(monkeypatch, tmp_path):
    shm = _shm(monkeypatch, tmp_path)
    _fake_rm(monkeypatch, hostname="0f277dcce1f2", rm_rc=1)
    assert container.remove("c") is False
    assert all((shm / f).exists() for f in _OURS)


@pytest.mark.parametrize("hostname", ["", "qb2-120-p06t08", "0f277dcce1f2*", "../0f277dcce1f2"])
def test_only_a_hostname_docker_picked_names_segments_to_unlink(monkeypatch, tmp_path, hostname):
    """Not docker's default (the short id): it could be the host's own name, whose segments
    belong to live MPI processes, or a glob."""
    shm = _shm(monkeypatch, tmp_path)
    (shm / "sm_segment.qb2-120-p06t08.1003.1.0").write_bytes(b"")
    container.remove_mpi_segments(hostname)
    assert len(list(shm.iterdir())) == 5


# ------------------------------------------------------------------ host preflight
#
# Every check here exists because the UNCHECKED failure is late and unrecognisable. The
# hugepages one is the worst: umd regex-matches /proc/mounts, so a wrong mount point
# fails silently and the container dies on device open, minutes into a boot.

GOOD_MOUNTS = (
    "proc /proc proc rw,relatime 0 0\n"
    "hugetlbfs /dev/hugepages-1G hugetlbfs rw,mode=777,pagesize=1024M 0 0\n"
)


def _pf(tmp_path, monkeypatch, *, version="29.5.3", mounts=GOOD_MOUNTS, devices=True,
        need_devices=True, rootless=False, dev_mode=0o666):
    monkeypatch.setattr(container, "_docker_version", lambda: version)
    m = tmp_path / "mounts"
    m.write_text(mounts)
    dev = tmp_path / "tenstorrent"
    if devices:
        dev.mkdir(exist_ok=True)  # callers may preflight the same host twice
        # stand-ins for the char devices: preflight only ever stats them
        for n in ("0", "1"):
            node = dev / n
            node.touch()
            node.chmod(dev_mode)
    # passed explicitly so the suite never asks a real daemon for its mode
    return container.preflight(need_devices=need_devices, proc_mounts=m, dev_root=dev,
                               rootless=rootless)


def _fail_names(reqs):
    return [r.name for r in container.preflight_failures(reqs)]


def test_a_healthy_host_passes_everything(tmp_path, monkeypatch):
    assert _fail_names(_pf(tmp_path, monkeypatch)) == []


def test_missing_docker_is_reported_with_the_group_hint(tmp_path, monkeypatch):
    reqs = _pf(tmp_path, monkeypatch, version=None)
    bad = container.preflight_failures(reqs)
    assert [r.name for r in bad] == ["docker"]
    assert "docker` group" in bad[0].fix


def test_docker_too_old_is_refused_with_the_reason(tmp_path, monkeypatch):
    """< 25 does not emit an OCI layout from `docker save`, which only shows up after a
    multi-hour build otherwise."""
    bad = container.preflight_failures(_pf(tmp_path, monkeypatch, version="24.0.7"))
    assert [r.name for r in bad] == ["docker"]
    assert "OCI layout" in bad[0].fix and "skopeo" in bad[0].fix


def test_docker_25_is_accepted(tmp_path, monkeypatch):
    assert _fail_names(_pf(tmp_path, monkeypatch, version="25.0.0")) == []


def test_absent_tt_devices_are_reported(tmp_path, monkeypatch):
    bad = container.preflight_failures(_pf(tmp_path, monkeypatch, devices=False))
    assert "tt devices" in [r.name for r in bad]
    assert "tt-kmd" in next(r for r in bad if r.name == "tt devices").fix


def test_hugepages_mounted_at_the_wrong_path_is_caught(tmp_path, monkeypatch):
    """This is the failure this whole check exists for."""
    wrong = "hugetlbfs /dev/hugepages hugetlbfs rw,pagesize=2M 0 0\n"
    bad = container.preflight_failures(_pf(tmp_path, monkeypatch, mounts=wrong))
    assert "hugepages" in [r.name for r in bad]
    assert "/proc/mounts" in next(r for r in bad if r.name == "hugepages").fix


def test_a_hugepages_subdirectory_does_not_count(tmp_path, monkeypatch):
    sub = "hugetlbfs /dev/hugepages-1G/sub hugetlbfs rw 0 0\n"
    assert "hugepages" in _fail_names(_pf(tmp_path, monkeypatch, mounts=sub))


def test_a_non_hugetlbfs_mount_at_the_path_does_not_count(tmp_path, monkeypatch):
    tmpfs = "tmpfs /dev/hugepages-1G tmpfs rw 0 0\n"
    assert "hugepages" in _fail_names(_pf(tmp_path, monkeypatch, mounts=tmpfs))


def test_byte_moving_operations_do_not_require_a_card(tmp_path, monkeypatch):
    """pull and push work fine on a machine with no hardware attached."""
    reqs = _pf(tmp_path, monkeypatch, devices=False, mounts="", need_devices=False)
    assert [r.name for r in reqs] == ["docker"]
    assert _fail_names(reqs) == []


def test_serve_preflights_but_print_does_not(tmp_path, monkeypatch):
    """--print composes a command without running it, so it must work anywhere — on a
    laptop with no card, for instance."""
    from tt_kernel import container_cli

    called = []
    monkeypatch.setattr(container_cli, "require_host",
                        lambda **k: called.append(k) or (_ for _ in ()).throw(
                            container_cli.ContainerCliError("no host")))
    m = _wire()
    container_cli.serve_container(m, print_only=True)   # must not raise
    assert called == []

# ------------------------------------------------------ HF_HUB_CACHE outside HF_HOME
#
# snapshot_download resolves through huggingface_hub's HF_HUB_CACHE, which honours both
# HF_HOME and HF_HUB_CACHE; the mount was derived from HF_HOME alone. A user who points
# HF_HUB_CACHE at a scratch disk therefore had the host download to one place and the
# container look in another, and the model silently re-downloaded the weights.

HF = Path("/home/u/.cache/huggingface")


def test_the_hub_cache_is_not_mounted_twice_when_it_sits_inside_hf_home():
    """Default and HF_HOME-only setups: /hf already contains hub/, so nothing is added."""
    argv = _run_argv(_wire(), hub_cache_dir=HF / "hub")
    assert "HF_HUB_CACHE=/hf-hub" not in argv
    assert "/hf-hub" not in " ".join(argv)


def test_an_unpinned_hub_cache_follows_hf_home_rather_than_the_environment():
    """Purity: pinning hf_home_dir pins the whole story, so composition must not read the
    developer's real HF_HUB_CACHE."""
    assert "HF_HUB_CACHE=/hf-hub" not in _run_argv(_wire())


def test_a_hub_cache_outside_hf_home_is_mounted_and_pointed_at():
    argv = _run_argv(_wire(), hub_cache_dir=Path("/mnt/big/hub"))
    assert "/mnt/big/hub:/hf-hub" in argv
    assert "HF_HUB_CACHE=/hf-hub" in argv
    assert "HF_HOME=/hf" in argv  # still carries the token store


def test_hub_cache_reads_the_huggingface_hub_constant(monkeypatch, tmp_path):
    """Resolved by asking the library, not by re-deriving HF_HOME/HF_HUB_CACHE precedence."""
    import huggingface_hub.constants as c
    monkeypatch.setattr(c, "HF_HUB_CACHE", str(tmp_path / "elsewhere"), raising=False)
    assert container.hub_cache() == tmp_path / "elsewhere"


def test_ensure_mount_sources_creates_the_hub_dir_too(tmp_path):
    """Every bind-mount source must exist first, or the daemon creates it as ROOT and the
    container -- running as the host user -- cannot write it."""
    hub = tmp_path / "scratch" / "hub"
    container.ensure_mount_sources(_wire(), hf_home_dir=tmp_path / "hf",
                                   cache_dir=tmp_path / "c",
                                   weight_cache_dir=tmp_path / "w", hub_cache_dir=hub)
    assert hub.is_dir()


def test_a_symlinked_hub_cache_is_judged_by_where_it_lands(tmp_path):
    """Spelling must not decide it: a symlink INTO HF_HOME needs no second mount."""
    real = tmp_path / "hf" / "hub"
    real.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    m = _wire()
    argv = container.compose_run(
        m, m.container.resolve_profile(), ["srv"], {},
        hf_home_dir=tmp_path / "hf", cache_dir=tmp_path / "c",
        weight_cache_dir=tmp_path / "w", hub_cache_dir=link, include_hf_token=False)
    assert "HF_HUB_CACHE=/hf-hub" not in argv


# ------------------------------------------------------------------ free-port walk


def test_pick_free_port_skips_a_real_listener():
    """20000 busy -> 20001 (or the next free one): the increment is real, not cosmetic."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy = s.getsockname()[1]
        got = container.pick_free_port(busy, attempts=10)
        assert got > busy
        assert container.port_is_free(got)


def test_pick_free_port_returns_the_preferred_port_when_free():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    # the socket is closed, so the port is free again
    assert container.pick_free_port(free, attempts=10) == free


def test_pick_free_port_gives_up_with_the_fix_in_the_message(monkeypatch):
    monkeypatch.setattr(container, "port_is_free", lambda p: False)
    with pytest.raises(container.ContainerError, match="--port"):
        container.pick_free_port(20000, attempts=3)


def test_compose_run_defaults_to_20000_when_the_profile_names_no_port():
    m = _wire()
    profile = m.container.resolve_profile().model_copy(update={"port": None})
    argv = container.compose_run(m, profile, ["srv"], {},
                                 hf_home_dir=Path("/hf"), cache_dir=Path("/c"),
                                 weight_cache_dir=Path("/w"), include_hf_token=False)
    assert argv[argv.index("--publish") + 1] == "20000:20000"


# ------------------------------------------------------- rootless host preflight
#
# Under a rootless daemon the container's identity is the invoking user with a single gid
# mapping — the host's supplementary groups are NOT carried in. So the usual
# `root:tenstorrent 0660` device story, which a rootful run handles via group membership,
# leaves every board unopenable. Unchecked, that lands as a device-open failure minutes
# into a boot, which is exactly what this preflight exists to prevent.


def _as_stranger(monkeypatch):
    """Judge paths as an identity that owns neither the file nor its group, which is how
    a 0660 root:tenstorrent node looks from inside a rootless container."""
    import os

    monkeypatch.setattr(os, "getuid", lambda: os.stat(".").st_uid + 1)
    monkeypatch.setattr(os, "getgid", lambda: os.stat(".").st_gid + 1)


def test_the_daemon_mode_is_reported_in_the_docker_row(tmp_path, monkeypatch):
    """Not a pass/fail of its own, but it decides what --user must be."""
    plain = _pf(tmp_path, monkeypatch)
    assert next(r for r in plain if r.name == "docker").detail == "29.5.3"
    rootless = _pf(tmp_path, monkeypatch, rootless=True)
    assert next(r for r in rootless if r.name == "docker").detail == "29.5.3 (rootless)"


def test_world_accessible_devices_pass_under_rootless(tmp_path, monkeypatch):
    """tt-kmd's shipped udev rule is MODE="0666", so a standard host just works."""
    _as_stranger(monkeypatch)
    assert _fail_names(_pf(tmp_path, monkeypatch, rootless=True, dev_mode=0o666)) == []


def test_group_only_devices_are_refused_under_rootless(tmp_path, monkeypatch):
    _as_stranger(monkeypatch)
    bad = container.preflight_failures(
        _pf(tmp_path, monkeypatch, rootless=True, dev_mode=0o660))
    assert [r.name for r in bad] == ["tt devices"]
    fix = bad[0].fix
    # the reflex fix is group membership, and it does NOT work here — say so
    assert "supplementary groups are NOT mapped" in fix
    assert "setfacl -m u:$USER:rw /dev/tenstorrent/*" in fix
    assert 'MODE="0666"' in fix and "udevadm" in fix


def test_group_only_devices_still_pass_under_a_rootful_daemon(tmp_path, monkeypatch):
    """No regression: group membership is a perfectly good answer without a userns, and
    this check must not start failing hosts that have always worked."""
    _as_stranger(monkeypatch)
    assert _fail_names(_pf(tmp_path, monkeypatch, rootless=False, dev_mode=0o660)) == []


def test_a_single_unreachable_board_fails_and_is_named(tmp_path, monkeypatch):
    """umd opens every node, so one unreachable board is a failed boot, not a small mesh."""
    _as_stranger(monkeypatch)
    monkeypatch.setattr(container, "_docker_version", lambda: "29.5.3")
    mounts = tmp_path / "mounts"
    mounts.write_text(GOOD_MOUNTS)
    dev = tmp_path / "tenstorrent"
    dev.mkdir()
    for name, mode in (("0", 0o666), ("1", 0o660)):
        node = dev / name
        node.touch()
        node.chmod(mode)
    bad = container.preflight_failures(container.preflight(
        need_devices=True, proc_mounts=mounts, dev_root=dev, rootless=True))
    assert [r.name for r in bad] == ["tt devices"]
    assert bad[0].detail == "1 not accessible to your uid"


def test_hugepages_unwritable_under_rootless_is_caught_with_the_mount_fix(
        tmp_path, monkeypatch):
    """tt-metal's mount unit uses mode=0777; a tightened one breaks rootless only."""
    _as_stranger(monkeypatch)
    hp = tmp_path / "hugepages-1G"
    hp.mkdir()
    hp.chmod(0o755)
    monkeypatch.setattr(container, "HUGEPAGES_MOUNT", str(hp))
    mounts = tmp_path / "m"
    mounts.write_text(f"hugetlbfs {hp} hugetlbfs rw,pagesize=1024M 0 0\n")
    monkeypatch.setattr(container, "_docker_version", lambda: "29.5.3")
    dev = tmp_path / "tenstorrent"
    dev.mkdir(exist_ok=True)
    bad = container.preflight_failures(container.preflight(
        need_devices=True, proc_mounts=mounts, dev_root=dev, rootless=True))
    assert [r.name for r in bad] == ["hugepages"]
    assert "remount,mode=0777" in bad[0].fix
    assert "dev-hugepages" in bad[0].fix


def test_userns_reachability_ignores_supplementary_groups(tmp_path, monkeypatch):
    """The rule the whole check rests on: owner bits when we own it, group bits only for
    our PRIMARY gid, otherwise other bits. os.access would consult group membership."""
    import os

    f = tmp_path / "node"
    f.touch()
    f.chmod(0o660)
    assert container._reachable_in_userns(f, mode=os.R_OK | os.W_OK) is True  # owner
    _as_stranger(monkeypatch)
    assert container._reachable_in_userns(f, mode=os.R_OK | os.W_OK) is False
    monkeypatch.setattr(os, "getgid", lambda: f.stat().st_gid)  # primary gid match
    assert container._reachable_in_userns(f, mode=os.R_OK | os.W_OK) is True


def test_a_missing_device_node_is_not_reachable(tmp_path):
    import os

    assert container._reachable_in_userns(tmp_path / "nope", mode=os.R_OK) is False


# ------------------------------- --additional-server-args must survive a shlex round-trip
#
# The readiness runner shlex.splits the joined string on the far side, so joining raw
# corrupted any value carrying spaces or quotes. Observed live: JSON reached vLLM with its
# quotes eaten -- {"temperature": 0} became {temperature: 0} -- and the process died citing
# the value, pointing an author at vLLM rather than at the joining.


def _fork_extra(**serve):
    m = _wire(**FORK, serve={"port": 8000, "block_size": 64, **serve})
    argv = launcher_for("vllm-fork").serve_argv(m, m.container.resolve_profile())
    return argv[argv.index("--additional-server-args") + 1]


def test_a_json_value_survives_the_runners_shlex_split():
    joined = _fork_extra(args=[["--override-generation-config", '{"temperature": 0}']])
    assert shlex.split(joined) == ["--override-generation-config", '{"temperature": 0}']


def test_a_value_with_spaces_stays_one_token():
    joined = _fork_extra(args=[["--chat-template", "a b c"]])
    assert shlex.split(joined) == ["--chat-template", "a b c"]


def test_ordinary_flags_are_joined_exactly_as_before():
    """shlex.quote is a no-op for tokens needing no quoting, so nothing that worked
    before changes shape -- only tokens that were already being corrupted."""
    assert _fork_extra(args=["--trust-remote-code", ["--seed", "0"]]) == \
        "--trust-remote-code --seed 0"


def test_a_capability_parser_still_round_trips():
    m = _wire(**FORK, serve={"port": 8000, "block_size": 64,
                             "capabilities": {"tool_parser": "hermes"}})
    argv = launcher_for("vllm-fork").serve_argv(m, m.container.resolve_profile())
    joined = argv[argv.index("--additional-server-args") + 1]
    assert shlex.split(joined) == ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]


def test_running_matches_the_container_name_exactly(monkeypatch):
    """`stop` without --profile asks running() for every profile's container name in turn.
    With substring matching, the p300 profile's name is found INSIDE the p300x2 container's
    name, so stop reported a clean shutdown of a container that never existed."""
    rows = "tt-model-my-model-p300x2\ttt-model/my-model:abc\tUp 2 minutes\t0.0.0.0:8010->8010/tcp\n"

    class R:
        stdout = rows

    monkeypatch.setattr(container, "_run", lambda argv, **kw: R())
    assert container.running("tt-model-my-model-p300") == []
    assert [r["name"] for r in container.running("tt-model-my-model-p300x2")] == [
        "tt-model-my-model-p300x2"
    ]
    assert [r["name"] for r in container.running()] == ["tt-model-my-model-p300x2"]


def test_the_plugin_kind_hands_vllm_the_pinned_weights_revision():
    """pull downloads the pinned sha, which leaves snapshots/<sha>/ and no refs/main in the
    HF cache. The container is offline and names the weights by repo id, so vLLM 0.26's
    argument-time snapshot_download looked for refs/main and died with
    LocalEntryNotFoundError over a complete cache (changh95/qwen3.8-27b-p150x2, 2026 Sep 25).
    The sha has to reach vLLM, not just the download."""
    sha = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    m = _wire(weights={"repo": "org/Weights-7B", "revision": sha})
    argv = launcher_for("vllm-plugin").serve_argv(m, m.container.resolve_profile())
    assert argv[:5] == ["vllm", "serve", "org/Weights-7B", "--revision", sha]


def test_the_fork_kind_forwards_the_pinned_weights_revision_to_the_server():
    sha = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    m = _wire(**FORK, weights={"repo": "org/Weights-7B", "revision": sha})
    argv = launcher_for("vllm-fork").serve_argv(m, m.container.resolve_profile())
    extra = shlex.split(argv[argv.index("--additional-server-args") + 1])
    assert extra[:2] == ["--revision", sha]


def test_an_unpinned_weights_id_adds_no_revision_flag():
    m = _wire()
    assert "--revision" not in launcher_for("vllm-plugin").serve_argv(m, m.container.resolve_profile())
    assert "--revision" not in " ".join(launcher_for("vllm-fork").serve_argv(_wire(**FORK), _wire(**FORK).container.resolve_profile()))


def test_every_kind_is_documented():
    """A registered kind missing from the launcher docstring, the container doc, the
    E2E recipe or the annotated example is invisible to authors choosing one."""
    import tt_kernel.launchers as launchers

    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "container_packages.md").read_text()
    recipe = (root / "docs" / "E2E_RECIPE_V5.1.md").read_text()
    example = (root / "examples" / "container-example.yaml").read_text()
    for kind in launchers.KINDS:
        assert f"``{kind}``" in launchers.__doc__, kind
        assert f"**`{kind}`**" in doc, kind
        assert f"`{kind}`" in recipe, kind
        assert f"#   {kind} " in example, kind
