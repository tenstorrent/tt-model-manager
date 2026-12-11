# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The short per-bundle summary shown next to a model in `search`.

`tt-model describe <id> <text>` writes a one-line blurb into the repo's model card
frontmatter; `search` reads it back (via `cardData`) and prints it in an aligned column.
The card is mutated in place — like the tags in test_hub_tagging.py — so setting a summary
never drops the other frontmatter fields.
"""

import json

import pytest
import yaml
from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
from typer.testing import CliRunner

from tt_kernel import SUMMARY_MAXLEN, TT_MODEL_SUMMARY_KEY, cli, container_cli, hub

runner = CliRunner()


# ------------------------------------------------------------------ hub.set_summary

class FakeCardData:
    def __init__(self, tags=None, **extra):
        self.tags = list(tags or [])
        for k, v in extra.items():
            setattr(self, k, v)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}


class FakeCard:
    last = None
    pushes = 0

    def __init__(self, data):
        self.data = data

    def push_to_hub(self, repo_id, repo_type=None):
        FakeCard.last = self.data
        FakeCard.pushes += 1


def _patch_card(monkeypatch, existing):
    import huggingface_hub
    FakeCard.last = None
    FakeCard.pushes = 0
    monkeypatch.setattr(huggingface_hub, "ModelCard",
                        type("MC", (), {"load": staticmethod(lambda repo_id: FakeCard(existing))}))
    monkeypatch.setattr(huggingface_hub, "ModelCardData", FakeCardData)


def test_set_summary_writes_field_and_keeps_other_frontmatter(monkeypatch):
    existing = FakeCardData(tags=["blackhole"], license="apache-2.0",
                            pipeline_tag="text-generation")
    _patch_card(monkeypatch, existing)

    assert hub.set_summary("me/bundle", "380 t/s/u @ 8k, multimodal") is True

    data = FakeCard.last
    assert getattr(data, TT_MODEL_SUMMARY_KEY) == "380 t/s/u @ 8k, multimodal"
    # Fields set_summary has no business touching survive.
    assert data.tags == ["blackhole"]
    assert data.license == "apache-2.0"
    assert data.pipeline_tag == "text-generation"


def test_set_summary_collapses_whitespace_to_one_line(monkeypatch):
    _patch_card(monkeypatch, FakeCardData(tags=[]))
    hub.set_summary("me/bundle", "  super   fast\nbro  ")
    assert getattr(FakeCard.last, TT_MODEL_SUMMARY_KEY) == "super fast bro"


def test_blank_summary_clears_the_field(monkeypatch):
    existing = FakeCardData(tags=["blackhole"], license="apache-2.0")
    setattr(existing, TT_MODEL_SUMMARY_KEY, "old blurb")
    _patch_card(monkeypatch, existing)

    assert hub.set_summary("me/bundle", None) is True

    assert not hasattr(FakeCard.last, TT_MODEL_SUMMARY_KEY)
    assert FakeCard.last.license == "apache-2.0"  # untouched


def test_clearing_absent_summary_is_a_noop(monkeypatch):
    existing = FakeCardData(tags=["blackhole"], license="apache-2.0")
    _patch_card(monkeypatch, existing)

    assert hub.set_summary("me/bundle", None) is False
    assert FakeCard.pushes == 0


def test_set_summary_on_card_with_no_frontmatter(monkeypatch):
    _patch_card(monkeypatch, object())  # no `.tags`, like ModelCard("")
    hub.set_summary("me/new", "first blurb")
    assert getattr(FakeCard.last, TT_MODEL_SUMMARY_KEY) == "first blurb"


def test_set_summary_missing_readme_starts_blank_on_set_and_skips_on_clear(monkeypatch):
    """EntryNotFoundError means no README yet: setting creates one, clearing is a no-op."""
    import huggingface_hub

    FakeCard.last = None
    FakeCard.pushes = 0

    class MC:
        def __init__(self, content=""):
            self.data = FakeCardData(tags=[])
            self.content = content

        @staticmethod
        def load(repo_id):
            raise EntryNotFoundError("no README.md")

        def push_to_hub(self, repo_id, repo_type=None):
            FakeCard.last = self.data
            FakeCard.pushes += 1

    monkeypatch.setattr(huggingface_hub, "ModelCard", MC)
    monkeypatch.setattr(huggingface_hub, "ModelCardData", FakeCardData)

    assert hub.set_summary("me/new", None) is False
    assert FakeCard.pushes == 0

    assert hub.set_summary("me/new", "first blurb") is True
    assert FakeCard.pushes == 1
    assert getattr(FakeCard.last, TT_MODEL_SUMMARY_KEY) == "first blurb"


@pytest.mark.parametrize("exc", [
    ConnectionError("hub 503"),
    LocalEntryNotFoundError("offline"),
])
def test_set_summary_never_wipes_readme_on_transient_load_error(monkeypatch, exc):
    """A read error must raise rather than falling back to ModelCard("") and clobbering README."""
    import huggingface_hub

    FakeCard.pushes = 0

    class MC:
        def __init__(self, content=""):
            self.data = FakeCardData(tags=[])

        @staticmethod
        def load(repo_id):
            raise exc

        def push_to_hub(self, repo_id, repo_type=None):
            FakeCard.pushes += 1

    monkeypatch.setattr(huggingface_hub, "ModelCard", MC)
    monkeypatch.setattr(huggingface_hub, "ModelCardData", FakeCardData)

    with pytest.raises(type(exc)):
        hub.set_summary("me/bundle", "new blurb")
    assert FakeCard.pushes == 0


def test_tag_repo_writes_optional_summary_in_same_push(monkeypatch):
    existing = FakeCardData(tags=["blackhole"], license="apache-2.0")
    _patch_card(monkeypatch, existing)

    hub.tag_repo("me/bundle", ["tt-model-cache", "thin"], summary="380 t/s/u @ 8k")

    assert FakeCard.pushes == 1
    assert set(FakeCard.last.tags) == {"blackhole", "tt-model-cache", "thin"}
    assert getattr(FakeCard.last, TT_MODEL_SUMMARY_KEY) == "380 t/s/u @ 8k"
    assert FakeCard.last.license == "apache-2.0"


# -------------------------------------------------------------- summary_of_card_data

def test_summary_of_card_data_reads_dict_and_carddata_and_handles_absence():
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "hi"}) == "hi"
    assert hub.summary_of_card_data(FakeCardData(**{TT_MODEL_SUMMARY_KEY: "yo"})) == "yo"
    assert hub.summary_of_card_data({}) is None
    assert hub.summary_of_card_data(None) is None
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "   "}) is None  # blank -> None
    # Hand-edited Hub frontmatter may be multi-line or accidentally non-scalar.
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "fast\n  multimodal\n"}) == "fast multimodal"
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: ["a", "b"]}) is None
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: {"k": "v"}}) is None


def test_read_and_current_summary(monkeypatch):
    class _Info:
        def __init__(self, card_data):
            self.card_data = card_data

    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {
        "model_info": staticmethod(lambda r: _Info({TT_MODEL_SUMMARY_KEY: "380 t/s/u @ 8k"}))
    })())
    assert hub.read_summary("me/fast") == "380 t/s/u @ 8k"
    assert hub.current_summary("me/fast") == "380 t/s/u @ 8k"

    def boom(r):
        raise ConnectionError("offline")

    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {"model_info": staticmethod(boom)})())
    with pytest.raises(ConnectionError):
        hub.read_summary("me/fast")
    assert hub.current_summary("me/fast") is None


def test_local_readme_summary_helpers_preserve_frontmatter_and_body(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "---\nlicense: apache-2.0\ntags:\n- blackhole\n---\n\n# Model\n\n---\nSection\n",
        encoding="utf-8",
    )
    assert hub.summary_of_readme(readme) is None

    hub.embed_summary_in_readme(readme, "  380 t/s/u\n@ 8k --- fast ")
    assert hub.summary_of_readme(readme) == "380 t/s/u @ 8k --- fast"
    text = readme.read_text(encoding="utf-8")
    assert "license: apache-2.0" in text
    assert "# Model\n\n---\nSection\n" in text

    # README with no frontmatter at all gets a clean YAML header without losing body text.
    plain = tmp_path / "PLAIN.md"
    plain.write_text("# Just markdown\n\n---\nHorizontal rule\n", encoding="utf-8")
    hub.embed_summary_in_readme(plain, "fast build")
    assert hub.summary_of_readme(plain) == "fast build"
    assert "# Just markdown\n\n---\nHorizontal rule\n" in plain.read_text(encoding="utf-8")


# ----------------------------------------------------------------------- hub.search

def test_search_carries_the_summary(monkeypatch):
    class FakeModel:
        def __init__(self, mid, summary):
            self.id = mid
            self.private = False
            self.downloads = 0
            self.card_data = {TT_MODEL_SUMMARY_KEY: summary} if summary else {}
            self.last_modified = ""

    class FakeApi:
        def list_models(self, **kwargs):
            assert kwargs.get("cardData") is True  # summary must ride on this one call
            return [FakeModel("me/fast", "380 t/s/u @ 8k"), FakeModel("me/plain", None)]

    monkeypatch.setattr(hub, "_api", lambda: FakeApi())
    out = hub.search("me")
    assert out[0]["id"] == "me/fast" and out[0]["summary"] == "380 t/s/u @ 8k"
    assert out[1]["id"] == "me/plain" and out[1]["summary"] is None


# ----------------------------------------------------------------- cli: describe/search

def test_describe_refuses_an_overlong_summary(monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(hub, "set_summary", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    res = runner.invoke(cli.app, ["describe", "me/bundle", "x" * (cli.SUMMARY_MAXLEN + 1)])
    assert res.exit_code != 0
    assert called["n"] == 0  # refused before hitting the Hub


def test_describe_refuses_bare_repo_id(monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(hub, "read_summary", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    res = runner.invoke(cli.app, ["describe", "not-a-repo-id"])
    assert res.exit_code != 0
    assert called["n"] == 0


def test_describe_omitted_text_reads_instead_of_clearing(monkeypatch):
    writes = []
    monkeypatch.setattr(hub, "set_summary", lambda *a, **k: writes.append(a))
    monkeypatch.setattr(hub, "read_summary", lambda repo_id: "380 t/s/u @ 8k, multimodal")

    res = runner.invoke(cli.app, ["describe", "me/bundle"])
    assert res.exit_code == 0, res.output
    assert res.stdout.strip() == "380 t/s/u @ 8k, multimodal"
    assert writes == []  # reading must never mutate the Hub

    monkeypatch.setattr(hub, "read_summary", lambda repo_id: None)
    res2 = runner.invoke(cli.app, ["describe", "me/bundle"])
    assert res2.exit_code == 0, res2.output
    assert "no summary set" in res2.output
    assert writes == []


def test_describe_refuses_whitespace_only_and_clear_conflict(monkeypatch):
    writes = []
    monkeypatch.setattr(hub, "set_summary", lambda *a, **k: writes.append(a))

    res_blank = runner.invoke(cli.app, ["describe", "me/bundle", "   "])
    assert res_blank.exit_code != 0
    assert "--clear" in res_blank.output

    res_conflict = runner.invoke(cli.app, ["describe", "me/bundle", "fast", "--clear"])
    assert res_conflict.exit_code != 0
    assert "conflict" in res_conflict.output
    assert writes == []


def test_describe_sets_then_clears(monkeypatch):
    calls = []

    def fake_set(repo_id, summary):
        calls.append((repo_id, summary))
        return True

    monkeypatch.setattr(hub, "set_summary", fake_set)

    assert runner.invoke(cli.app, ["describe", "me/bundle", "super fast bro"]).exit_code == 0
    assert calls[-1] == ("me/bundle", "super fast bro")

    assert runner.invoke(cli.app, ["describe", "me/bundle", "--clear"]).exit_code == 0
    assert calls[-1] == ("me/bundle", None)


def test_search_output_shows_summary_column(monkeypatch):
    monkeypatch.setattr(hub, "search", lambda *a, **k: [
        {"id": "me/fast", "private": False, "downloads": 0, "summary": "380 t/s/u @ 8k"},
        {"id": "me/plain-longer-name", "private": False, "downloads": 2, "summary": None},
    ])
    res = runner.invoke(cli.app, ["search", "me"])
    assert res.exit_code == 0
    assert "380 t/s/u @ 8k" in res.stdout
    # The id column is padded to the widest id, so the shorter id's summary still aligns.
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("me/fast"))
    assert "me/fast" + " " * (len("me/plain-longer-name") - len("me/fast")) in line


def test_search_format_aligns_visibility_and_truncates_only_when_width_capped():
    long_summary = "380 t/s/u @ 8k context with dflash2 speculative decoding and vision support"
    rows = [
        {"id": "moconnor/qwen4-35b", "private": False, "downloads": 0, "summary": long_summary},
        {"id": "moconnor/priv-model", "private": True, "downloads": 12, "summary": "short"},
    ]
    # Non-TTY (max_width=None): full summary, aligned visibility and downloads.
    full = cli._format_search_rows(rows, max_width=None)
    assert long_summary in full[0]
    assert full[0].index("downloads=") == full[1].index("downloads=")

    # Narrow TTY (max_width=80): capped to stay on one line with ellipsis.
    narrow = cli._format_search_rows(rows, max_width=80)
    assert all(len(line) <= 80 for line in narrow)
    assert "…" in narrow[0]
    assert "short" in narrow[1]


def test_search_plain_layout_unchanged_when_no_summaries():
    rows = [
        {"id": "me/a", "private": False, "downloads": 0, "summary": None},
        {"id": "me/longer", "private": True, "downloads": 4, "summary": None},
    ]
    assert cli._format_search_rows(rows) == [
        "me/a  [public]  downloads=0",
        "me/longer  [private]  downloads=4",
    ]


def test_search_json_and_hub_error_card(monkeypatch):
    monkeypatch.setattr(hub, "search", lambda *a, **k: [
        {"id": "me/fast", "private": False, "downloads": 1, "summary": "380 t/s/u @ 8k",
         "last_modified": "2026-12-10"},
    ])
    res = runner.invoke(cli.app, ["search", "me", "--json"])
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed[0]["summary"] == "380 t/s/u @ 8k"

    def offline(*a, **k):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(hub, "search", offline)
    res_err = runner.invoke(cli.app, ["search", "me"])
    assert res_err.exit_code != 0
    assert "cannot reach the Hub" in res_err.output


# --------------------------------------------------------- authoring & push preservation

def test_container_card_summary_validates_and_renders_in_frontmatter():
    from test_container_manifest import BASE
    from tt_kernel.build import render_model_card
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    raw["card"] = {"summary": "  380 t/s/u @ 8k,\nmultimodal  "}
    m = ContainerManifest.model_validate(raw)
    assert m.card.summary == "380 t/s/u @ 8k, multimodal"

    wire = m.to_wire(image_tag="tt-model/m:abc", tt_metal_version="0.72.1",
                     tt_kernel_version="0.1.0")
    assert wire.container.card.summary == "380 t/s/u @ 8k, multimodal"

    rendered = render_model_card(m, built={})
    meta = yaml.safe_load(rendered.split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "380 t/s/u @ 8k, multimodal"

    # Blank summary normalizes to None and emits no frontmatter key.
    raw_blank = json.loads(json.dumps(BASE))
    raw_blank["card"] = {"summary": "   \n  "}
    m_blank = ContainerManifest.model_validate(raw_blank)
    assert m_blank.card.summary is None
    assert TT_MODEL_SUMMARY_KEY not in yaml.safe_load(render_model_card(m_blank, built={}).split("---")[1])

    # Overlong summary is refused at manifest load, before a container build.
    raw_long = json.loads(json.dumps(BASE))
    raw_long["card"] = {"summary": "x" * (SUMMARY_MAXLEN + 1)}
    with pytest.raises(Exception, match=str(SUMMARY_MAXLEN)):
        ContainerManifest.model_validate(raw_long)


def _staged_container(tmp_path, *, repo="me/qwen", card=None):
    from test_container_manifest import BASE
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    if card is not None:
        raw["card"] = card
    m = ContainerManifest.model_validate(raw)
    wire = m.to_wire(image_tag="tt-model/my-model:abc", tt_metal_version="0.72.1",
                     tt_kernel_version="0.1.0", built={"repo": repo})
    out = tmp_path / "build" / "my-model"
    (out / "code").mkdir(parents=True, exist_ok=True)
    (out / "tt_kernel_manifest.json").write_text(wire.to_json())
    (out / "README.md").write_text("# card\n")
    blobs = out / "image" / "blobs" / "sha256"
    blobs.mkdir(parents=True, exist_ok=True)
    (out / "image" / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    (blobs / ("aa" * 8)).write_text("layer")
    return out


def test_container_push_preserves_remote_summary_unless_card_sets_one(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: calls.append(("upload",)))
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "current_summary", lambda r: "380 t/s/u @ 8k")
    monkeypatch.setattr(hub, "set_summary",
                        lambda repo_id, s: (calls.append(("set_summary", repo_id, s)), True)[1])

    # Manifest omits card.summary -> remote summary is restored after push_container.
    staged = _staged_container(tmp_path / "a", repo="me/qwen")
    res = runner.invoke(cli.app, ["push", str(staged)])
    assert res.exit_code == 0, res.output
    assert calls == [("upload",), ("set_summary", "me/qwen", "380 t/s/u @ 8k")]
    assert "kept the summary" in res.output

    # Manifest declares its own card.summary -> uploaded card wins; no restore call.
    calls.clear()
    staged_with = _staged_container(tmp_path / "b", repo="me/qwen", card={"summary": "new blurb"})
    res2 = runner.invoke(cli.app, ["push", str(staged_with)])
    assert res2.exit_code == 0, res2.output
    assert calls == [("upload",)]


def test_container_push_failed_summary_restore_warns_without_failing_push(tmp_path, monkeypatch):
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "current_summary", lambda r: "380 t/s/u @ 8k")

    def boom(repo_id, s):
        raise RuntimeError("hub 503")

    monkeypatch.setattr(hub, "set_summary", boom)
    res = runner.invoke(cli.app, ["push", str(_staged_container(tmp_path, repo="me/qwen"))])
    assert res.exit_code == 0, res.output
    assert "tt-model describe me/qwen" in res.output


def test_package_thin_summary_flag_and_readme_preservation(tmp_path, monkeypatch):
    model_py = tmp_path / "model.py"
    model_py.write_text("class M: pass\n")
    readme = tmp_path / "README.md"
    readme.write_text("---\nlicense: apache-2.0\n---\n# Qwen thin\n")

    # Overlong --summary is refused before staging.
    res_bad = runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--out", str(tmp_path / "bad"), "--summary", "x" * (SUMMARY_MAXLEN + 1),
    ])
    assert res_bad.exit_code != 0
    assert not (tmp_path / "bad").exists()

    # Staging with --readme + --summary embeds tt_model_summary into staged README.md.
    out = tmp_path / "staged"
    res_stage = runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--readme", str(readme), "--summary", "380 t/s/u @ 8k, multimodal",
        "--out", str(out),
    ])
    assert res_stage.exit_code == 0, res_stage.output
    assert hub.summary_of_readme(out / "README.md") == "380 t/s/u @ 8k, multimodal"
    assert "license: apache-2.0" in (out / "README.md").read_text()

    # Re-pushing with --readme (no --summary) preserves an existing remote summary.
    tagged = []
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "push_folder", lambda *a, **k: None)
    monkeypatch.setattr(hub, "current_summary", lambda r: "existing remote blurb")
    monkeypatch.setattr(hub, "tag_repo",
                        lambda repo_id, tags, **kw: tagged.append((repo_id, tags, kw)))

    res_push = runner.invoke(cli.app, [
        "package-thin", "me/qwen-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--readme", str(readme),
    ])
    assert res_push.exit_code == 0, res_push.output
    assert tagged[0][2] == {"summary": "existing remote blurb"}
    assert "kept the summary" in res_push.output
