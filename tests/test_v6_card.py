# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A v6 thin bundle carries its card metadata (the Hub task, ``pipeline_tag``) in the manifest,
as a v5.1 container package does in ``container.card``: `package-thin` records it, writes it to
the README frontmatter, and a pulled bundle answers it offline. No hardware, no network."""

import json

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, hub, localdb, packaging
from tt_kernel.manifest import (
    CardSpec,
    Deps,
    Manifest,
    Producer,
    WeightsRef,
    check_pipeline_tag,
    thin_default_pipeline_tag,
)
from tt_kernel import MANIFEST_NAME

runner = CliRunner()


def _model_py(tmp_path):
    p = tmp_path / "model.py"
    p.write_text("class C:\n    pass\n")
    return p


def _stage(tmp_path, kind="vllm", **kw):
    extra = ({"vllm_metadata": {"arch": "QwenForCausalLM", "main_class": "model:C"}}
             if kind == "vllm" else {"app": "app:app", "with_vllm": False})
    return packaging.stage_thin_package(
        tmp_path / "thin", name="m", arch="blackhole", model_py=_model_py(tmp_path),
        tt_kernel_version="0", kind=kind, weights=WeightsRef(repo="o/w"), **extra, **kw)


# --- the manifest ------------------------------------------------------------------------------

def test_vllm_kind_records_text_generation_by_default(tmp_path):
    m = _stage(tmp_path)
    assert m.deps.card.pipeline_tag == "text-generation"
    assert m.card.pipeline_tag == "text-generation"
    on_disk = Manifest.from_json((tmp_path / "thin" / MANIFEST_NAME).read_text())
    assert on_disk.card.pipeline_tag == "text-generation"


def test_dit_kind_has_no_default_task(tmp_path):
    m = _stage(tmp_path, kind="tt-dit-server")
    assert m.card is None
    # No stray field: a card-less manifest reads exactly as one written before cards existed.
    assert "card" not in json.loads((tmp_path / "thin" / MANIFEST_NAME).read_text())["deps"]


def test_explicit_task_is_normalised_and_recorded(tmp_path):
    m = _stage(tmp_path, kind="tt-dit-server", pipeline_tag=" Text-To-Image ")
    assert m.card.pipeline_tag == "text-to-image"


@pytest.mark.parametrize("bad", ["text to image", "text_to_image", "-x", "a--b", ""])
def test_malformed_task_is_refused(bad):
    with pytest.raises(ValueError):
        check_pipeline_tag(bad)


def test_bundle_published_before_cards_still_reads(tmp_path):
    raw = {"schema_version": "6", "name": "old", "tt_metal_version": "v", "arch": "blackhole",
           "producer": {"tt_kernel_version": "0", "created_at": "t"}, "deps": {"kind": "vllm"}}
    m = Manifest.from_json(json.dumps(raw))
    assert m.card is None and m.deps.card is None


def test_card_property_prefers_the_schemas_own_block():
    m = Manifest(schema_version="6", name="n", tt_metal_version="v", arch="blackhole",
                 producer=Producer(tt_kernel_version="0", created_at="t"),
                 deps=Deps(kind="tt-dit-server", app="a:b", card=CardSpec(pipeline_tag="text-to-speech")))
    assert m.card.pipeline_tag == "text-to-speech"


def test_default_table():
    assert thin_default_pipeline_tag("vllm") == "text-generation"
    assert thin_default_pipeline_tag("tt-dit-server") is None
    assert thin_default_pipeline_tag("some-future-kind") is None


# --- package-thin --------------------------------------------------------------------------------

def _argv(tmp_path, *extra, repo="me/dit"):
    return ["package-thin", repo, "--model-py", str(_model_py(tmp_path)), "--arch", "blackhole",
            "--kind", "tt-dit-server", "--app", "app:app", "--weights", "o/w",
            "--out", str(tmp_path / "out"), *extra]


@pytest.fixture
def pushed(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "push_folder", lambda *a, **k: None)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda repo_id: None)
    monkeypatch.setattr(hub, "tag_repo", lambda repo_id, tags, **k: seen.update(tags=tags, **k))
    return seen


def test_push_without_readme_writes_the_task_to_the_card(tmp_path, pushed):
    res = runner.invoke(cli.app, _argv(tmp_path, "--pipeline-tag", "text-to-image"))
    assert res.exit_code == 0, res.output
    assert pushed["pipeline_tag"] == "text-to-image"
    m = Manifest.from_json((tmp_path / "out" / MANIFEST_NAME).read_text())
    assert m.card.pipeline_tag == "text-to-image"


def test_task_is_embedded_in_an_authored_readme(tmp_path, pushed):
    readme = tmp_path / "README.md"
    readme.write_text("---\nlicense: apache-2.0\n---\n# MOSS\n\nBody kept.\n")
    res = runner.invoke(cli.app, _argv(tmp_path, "--readme", str(readme), "--pipeline-tag", "text-to-image"))
    assert res.exit_code == 0, res.output
    staged = (tmp_path / "out" / "README.md").read_text()
    assert "pipeline_tag: text-to-image" in staged
    assert "license: apache-2.0" in staged and staged.endswith("# MOSS\n\nBody kept.\n")
    assert readme.read_text().count("pipeline_tag") == 0  # the author's source file is untouched
    # The staged README carries it, so the post-push card edit does not write it again.
    assert pushed.get("pipeline_tag") is None


def test_an_authored_readmes_task_is_adopted_into_the_manifest(tmp_path, pushed):
    readme = tmp_path / "README.md"
    readme.write_text("---\npipeline_tag: text-to-image\n---\n# MOSS\n")
    res = runner.invoke(cli.app, _argv(tmp_path, "--readme", str(readme)))
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((tmp_path / "out" / MANIFEST_NAME).read_text())
    assert m.card.pipeline_tag == "text-to-image"
    assert (tmp_path / "out" / "README.md").read_bytes() == readme.read_bytes()


def test_a_flag_that_contradicts_the_readme_is_refused(tmp_path, pushed):
    readme = tmp_path / "README.md"
    readme.write_text("---\npipeline_tag: text-to-image\n---\n# MOSS\n")
    res = runner.invoke(cli.app, _argv(tmp_path, "--readme", str(readme), "--pipeline-tag", "text-to-speech"))
    assert res.exit_code != 0
    assert "contradicts" in res.output


def test_no_task_for_a_dit_bundle_is_warned_about(tmp_path, pushed):
    res = runner.invoke(cli.app, _argv(tmp_path))
    assert res.exit_code == 0, res.output
    assert "no task recorded" in res.output
    assert pushed.get("pipeline_tag") is None


# --- the Hub card edit ---------------------------------------------------------------------------

def test_tag_repo_sets_pipeline_tag_and_keeps_other_fields(monkeypatch):
    meta = {"license": "apache-2.0", "tags": ["tt-model"]}
    calls = []

    def fake_edit(repo_id, mutate, *, commit_message):
        calls.append(mutate(meta, False))
        return calls[-1]

    monkeypatch.setattr(hub, "_edit_remote_readme", fake_edit)
    assert hub.tag_repo("o/r", ["tt-model"], pipeline_tag="text-to-image") is True
    assert meta == {"license": "apache-2.0", "tags": ["tt-model"], "pipeline_tag": "text-to-image"}
    assert hub.tag_repo("o/r", ["tt-model"], pipeline_tag="text-to-image") is False  # already so


# --- a pulled bundle -----------------------------------------------------------------------------

def test_pulled_thin_bundle_reports_its_cards_task(tmp_path, monkeypatch):
    m = Manifest(schema_version="6", name="moss", tt_metal_version="v", arch="blackhole",
                 producer=Producer(tt_kernel_version="0", created_at="t"),
                 weights=WeightsRef(repo="o/w"),
                 deps=Deps(kind="tt-dit-server", app="a:b", card=CardSpec(pipeline_tag="text-to-image")))
    (tmp_path / MANIFEST_NAME).write_text(m.to_json())
    monkeypatch.setattr(localdb, "all_entries", lambda: [
        {"repo_id": "me/moss", "self_contained": True, "install_dir": str(tmp_path)}])
    (pulled,) = cli._pulled_packages()
    assert pulled.caps.task == "text-to-image"
