# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A v6 thin bundle carries the same model-card sections as a v5.1 container package
(`package-thin --card`), and every route into the catalog (`publish`, `push --publish`,
`package-thin --publish`, and a re-push that leaves a repo listed) refuses a thin bundle
whose card lacks performance or limitations. No hardware, no network."""

import yaml
from typer.testing import CliRunner

from tt_kernel import MANIFEST_NAME, TT_MODEL_CATALOG_TAG, cli, hub, packaging
from tt_kernel.manifest import Manifest, WeightsRef

runner = CliRunner()

COMPLETE = "performance: |\n  | profile | decode |\n  | --- | --- |\n  | default | 20 |\n" \
           "limitations: Text only.\n"


def _file(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def _argv(tmp_path, *extra, repo="me/thin"):
    head = ["package-thin"] + ([repo] if repo else [])
    return head + ["--model-py", str(_file(tmp_path, "model.py", "class C:\n    pass\n")),
                   "--arch", "blackhole", "--arch-name", "QwenForCausalLM",
                   "--main-class", "model:C", "--weights", "o/w",
                   "--out", str(tmp_path / "out"), *extra]


def _staged_manifest(tmp_path):
    return Manifest.from_json((tmp_path / "out" / MANIFEST_NAME).read_text())


# --- package-thin --card ----------------------------------------------------------------------

def test_card_sections_are_recorded_and_rendered(tmp_path):
    card = _file(tmp_path, "card.yaml", COMPLETE + (
        "description: A small model.\n"
        "intended_use: Chat.\n"
        "license: {id: apache-2.0}\n"))
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card), repo=None))
    assert res.exit_code == 0, res.output
    m = _staged_manifest(tmp_path)
    assert m.card.limitations == "Text only."
    assert m.card.intended_use == "Chat."
    assert m.card.pipeline_tag == "text-generation"   # the kind's default still applies
    readme = (tmp_path / "out" / "README.md").read_text()
    meta = yaml.safe_load(readme.split("---")[1])
    assert meta["license"] == "apache-2.0"
    assert meta["pipeline_tag"] == "text-generation"
    assert meta["base_model"] == ["o/w"]
    assert "## Expected performance" in readme and "| default | 20 |" in readme
    assert "## Limitations\n\nText only." in readme
    assert "## Intended use" in readme and "A small model." in readme


def test_card_file_keys_are_checked(tmp_path):
    card = _file(tmp_path, "card.yaml", "limitiations: typo\n")
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card), repo=None))
    assert res.exit_code != 0
    assert "limitiations" in res.output
    assert not (tmp_path / "out").exists()


def test_card_licence_is_checked(tmp_path):
    card = _file(tmp_path, "card.yaml", "license: {id: Apache 2.0}\n")
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card), repo=None))
    assert res.exit_code != 0
    assert "Hub licence identifier" in res.output


def test_card_task_and_summary_must_agree_with_the_flags(tmp_path):
    card = _file(tmp_path, "card.yaml", "pipeline_tag: text-to-image\nsummary: fast\n")
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card),
                                       "--pipeline-tag", "text-generation", repo=None))
    assert res.exit_code != 0 and "contradicts" in res.output
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card), "--summary", "slow",
                                       repo=None))
    assert res.exit_code != 0 and "contradicts" in res.output
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card), repo=None))
    assert res.exit_code == 0, res.output
    assert _staged_manifest(tmp_path).card.pipeline_tag == "text-to-image"
    assert hub.summary_of_readme(tmp_path / "out" / "README.md") == "fast"


def test_an_authored_readme_is_kept_and_the_sections_still_recorded(tmp_path):
    readme = _file(tmp_path, "README.md", "---\nlicense: mit\n---\n# Mine\n")
    card = _file(tmp_path, "card.yaml", COMPLETE)
    res = runner.invoke(cli.app, _argv(tmp_path, "--card", str(card), "--readme", str(readme),
                                       repo=None))
    assert res.exit_code == 0, res.output
    assert (tmp_path / "out" / "README.md").read_bytes() == readme.read_bytes()
    assert _staged_manifest(tmp_path).card.limitations == "Text only."


def test_stage_thin_package_takes_a_card_directly(tmp_path):
    from tt_kernel.manifest import CardSpec

    model = _file(tmp_path, "model.py", "class C:\n    pass\n")
    m = packaging.stage_thin_package(
        tmp_path / "thin", name="m", arch="blackhole", model_py=model, tt_kernel_version="0",
        vllm_metadata={"arch": "A", "main_class": "model:C"}, weights=WeightsRef(repo="o/w"),
        card=CardSpec(performance="p", limitations="l", pipeline_tag="text-to-image"))
    assert (m.card.performance, m.card.pipeline_tag) == ("p", "text-to-image")
    assert "## Limitations\n\nl" in (tmp_path / "thin" / "README.md").read_text()


# --- the listing gate: package-thin -----------------------------------------------------------

def _hub_calls(monkeypatch, *, listed=False):
    calls = []
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: calls.append("ensure"))
    monkeypatch.setattr(hub, "push_folder", lambda *a, **k: calls.append("upload"))
    monkeypatch.setattr(hub, "tag_repo", lambda repo_id, tags, **k: calls.append(("tag", tags)))
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: calls.append(("list", listed)))
    monkeypatch.setattr(hub, "is_listed", lambda r: listed)
    return calls


def test_package_thin_publish_refuses_a_card_with_only_a_task(tmp_path, monkeypatch):
    calls = _hub_calls(monkeypatch)
    res = runner.invoke(cli.app, _argv(tmp_path, "--publish"))
    assert res.exit_code != 0
    assert calls == []                       # refused before anything reached the Hub
    assert "performance or limitations" in res.output
    assert "package-thin --card" in res.output


def test_package_thin_publish_lists_a_complete_card(tmp_path, monkeypatch):
    calls = _hub_calls(monkeypatch)
    card = _file(tmp_path, "card.yaml", COMPLETE)
    res = runner.invoke(cli.app, _argv(tmp_path, "--publish", "--card", str(card)))
    assert res.exit_code == 0, res.output
    assert any(c[0] == "tag" and TT_MODEL_CATALOG_TAG in c[1] for c in calls if isinstance(c, tuple))


def test_package_thin_repush_of_a_listed_repo_is_gated(tmp_path, monkeypatch):
    """No staged README: the remote card, and its catalog tag, survive the upload."""
    calls = _hub_calls(monkeypatch, listed=True)
    res = runner.invoke(cli.app, _argv(tmp_path))
    assert res.exit_code != 0
    assert calls == []
    assert "re-pushing would leave me/thin listed" in res.output
    assert "tt-model unpublish me/thin" in res.output


def test_package_thin_push_of_an_unlisted_repo_is_not_gated(tmp_path, monkeypatch):
    calls = _hub_calls(monkeypatch, listed=False)
    res = runner.invoke(cli.app, _argv(tmp_path))
    assert res.exit_code == 0, res.output
    assert "upload" in calls


# --- the listing gate: push <dir> -------------------------------------------------------------

def _stage_dir(tmp_path, *extra):
    res = runner.invoke(cli.app, _argv(tmp_path, *extra, repo=None))
    assert res.exit_code == 0, res.output
    return tmp_path / "out"


def test_push_publish_refuses_a_thin_card_with_only_a_task(tmp_path, monkeypatch):
    out = _stage_dir(tmp_path)
    calls = _hub_calls(monkeypatch)
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin", "--publish"])
    assert res.exit_code != 0
    assert calls == []
    assert "cannot be listed" in res.output and "package-thin --card" in res.output


def test_push_publish_lists_a_thin_bundle_whose_card_is_complete(tmp_path, monkeypatch):
    out = _stage_dir(tmp_path, "--card", str(_file(tmp_path, "card.yaml", COMPLETE)))
    calls = _hub_calls(monkeypatch)
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin", "--publish"])
    assert res.exit_code == 0, res.output
    assert calls[-1] == ("list", True)


def test_push_refuses_a_thin_bundle_packaged_without_a_card(tmp_path, monkeypatch):
    out = _stage_dir(tmp_path)
    m = Manifest.from_json((out / MANIFEST_NAME).read_text())
    m.deps.card = None
    (out / MANIFEST_NAME).write_text(m.to_json())
    calls = _hub_calls(monkeypatch)
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin", "--publish"])
    assert res.exit_code != 0
    assert calls == []
    assert "without a model card" in res.output


def test_push_of_a_listed_repo_is_gated_only_while_the_listing_survives(tmp_path, monkeypatch):
    out = _stage_dir(tmp_path)
    calls = _hub_calls(monkeypatch, listed=True)
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin"])
    assert res.exit_code != 0 and calls == []          # no README: the listing would stay
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin", "--private"])
    assert res.exit_code == 0, res.output              # a private repo is not in the catalog
    (out / "README.md").write_text("# card without the catalog tag\n")
    calls.clear()
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin"])
    assert res.exit_code == 0, res.output              # the upload replaces the listed card
    (out / "README.md").write_text(f"---\ntags: [{TT_MODEL_CATALOG_TAG}]\n---\n# card\n")
    res = runner.invoke(cli.app, ["push", str(out), "--repo", "me/thin"])
    assert res.exit_code != 0                           # this README keeps it listed


# --- the listing gate: publish <repo> ---------------------------------------------------------

def _wire_thin(tmp_path, *extra):
    return Manifest.from_json((_stage_dir(tmp_path, *extra) / MANIFEST_NAME).read_text())


def _publish_hub(monkeypatch, wire):
    effects = []
    monkeypatch.setattr(hub, "fetch_manifest", lambda repo_id, rev: wire)
    monkeypatch.setattr(hub, "is_private", lambda repo_id: True)
    monkeypatch.setattr(hub, "set_visibility",
                        lambda repo_id, private: effects.append(("public", repo_id)))
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: effects.append(("list", repo_id, listed)))
    return effects


def test_publish_refuses_a_thin_bundle_whose_card_has_only_a_task(tmp_path, monkeypatch):
    effects = _publish_hub(monkeypatch, _wire_thin(tmp_path))
    res = runner.invoke(cli.app, ["publish", "me/thin"])
    assert res.exit_code != 0
    assert effects == []                     # a private repo was not flipped public either
    assert "performance or limitations" in res.output
    assert "package-thin --card" in res.output


def test_publish_lists_a_thin_bundle_whose_card_is_complete(tmp_path, monkeypatch):
    wire = _wire_thin(tmp_path, "--card", str(_file(tmp_path, "card.yaml", COMPLETE)))
    effects = _publish_hub(monkeypatch, wire)
    res = runner.invoke(cli.app, ["publish", "me/thin"])
    assert res.exit_code == 0, res.output
    assert effects == [("public", "me/thin"), ("list", "me/thin", True)]


def test_publish_exempts_a_thin_bundle_published_before_cards(tmp_path, monkeypatch):
    wire = _wire_thin(tmp_path)
    wire.deps.card = None
    effects = _publish_hub(monkeypatch, wire)
    res = runner.invoke(cli.app, ["publish", "me/thin"])
    assert res.exit_code == 0, res.output
    assert ("list", "me/thin", True) in effects
