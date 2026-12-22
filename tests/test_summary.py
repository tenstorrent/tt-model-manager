# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The short per-bundle summary shown next to a model in `search`.

`tt-model describe <id> <text>` writes a one-line blurb into the repo's model card
frontmatter; `search` reads it back (via `cardData`) and prints it in an aligned column.
Card mutations read README.md explicitly from the Hub at the live head commit SHA, edit
only the target key(s) in raw YAML frontmatter (preserving unrelated metadata including
multi-result `model-index`), and upload with `parent_commit`.
"""

import json
from pathlib import Path

import pytest
import yaml
from huggingface_hub import ModelCardData
from huggingface_hub.utils import (
    EntryNotFoundError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)
from rich.cells import cell_len
from typer.testing import CliRunner

from tt_kernel import SUMMARY_MAXLEN, TT_MODEL_SUMMARY_KEY, cli, container_cli, hub

runner = CliRunner()


# ------------------------------------------------------------------ fake Hub helper

def _make_fake_hub(tmp_path, monkeypatch, readme_text, *, sha="sha1", download_exc=None,
                   on_upload=None):
    """Stub ``hub._api`` with explicit README download/upload tracking."""
    state = {"readme": readme_text, "sha": sha, "downloads": [], "uploads": []}
    readme_file = tmp_path / "remote_README.md"

    class FakeApi:
        def model_info(self, repo_id, **kw):
            return type("Info", (), {"sha": state["sha"], "card_data": None})()

        def hf_hub_download(self, repo_id, filename, **kw):
            state["downloads"].append({"repo_id": repo_id, "filename": filename, **kw})
            if download_exc is not None:
                raise download_exc
            if state["readme"] is None:
                raise EntryNotFoundError("no README.md")
            readme_file.write_bytes(state["readme"].encode("utf-8"))
            return str(readme_file)

        def upload_file(self, **kw):
            if on_upload is not None:
                on_upload(state, kw)
            state["uploads"].append(kw)
            state["readme"] = kw["path_or_fileobj"].decode("utf-8")

    monkeypatch.setattr(hub, "_api", lambda: FakeApi())
    return state


# ------------------------------------------------------------------ hub.set_summary

def test_set_summary_writes_field_and_keeps_other_frontmatter(tmp_path, monkeypatch):
    initial = (
        "---\n"
        "tags:\n"
        "- blackhole\n"
        "license: apache-2.0\n"
        "pipeline_tag: text-generation\n"
        "---\n\n"
        "# My bundle\n"
    )
    state = _make_fake_hub(tmp_path, monkeypatch, initial, sha="deadbeef")

    assert hub.set_summary("me/bundle", "380 t/s/u @ 8k, multimodal") is True
    assert len(state["uploads"]) == 1
    assert state["uploads"][0]["parent_commit"] == "deadbeef"
    assert state["downloads"][0]["revision"] == "deadbeef"

    written = state["readme"]
    meta = yaml.safe_load(written.split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "380 t/s/u @ 8k, multimodal"
    assert meta["tags"] == ["blackhole"]
    assert meta["license"] == "apache-2.0"
    assert meta["pipeline_tag"] == "text-generation"
    assert written.endswith("\n\n# My bundle\n")


def test_set_summary_never_reads_local_file_matching_repo_id(tmp_path, monkeypatch):
    """Even when `repo_id` matches a real local file path like `docs/cli.md`, read the Hub."""
    assert Path("docs/cli.md").is_file()
    state = _make_fake_hub(tmp_path, monkeypatch, "---\nlicense: mit\n---\n\n# Remote card\n")

    assert hub.set_summary("docs/cli.md", "remote blurb") is True

    assert state["downloads"][0]["repo_id"] == "docs/cli.md"
    assert state["downloads"][0]["filename"] == "README.md"
    assert "# Remote card\n" in state["readme"]
    assert "Publish models" not in state["readme"]


def test_set_summary_retries_once_on_412_concurrent_commit(tmp_path, monkeypatch):
    """A concurrent edit between read and upload triggers HTTP 412; retry preserves newer body."""
    initial = "---\nlicense: mit\n---\n\n# Old body\n"

    class Conflict412(Exception):
        response = type("R", (), {"status_code": 412})()

    attempts = {"n": 0}

    def on_upload(state, kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            assert kw["parent_commit"] == "sha1"
            # Another author pushed a newer README before our upload landed.
            state["sha"] = "sha2"
            state["readme"] = "---\nlicense: mit\n---\n\n# Newer body from collaborator\n"
            raise Conflict412("412 Precondition Failed")

    state = _make_fake_hub(tmp_path, monkeypatch, initial, sha="sha1", on_upload=on_upload)

    assert hub.set_summary("me/bundle", "fast blurb") is True
    assert attempts["n"] == 2
    assert len(state["uploads"]) == 1
    assert state["uploads"][0]["parent_commit"] == "sha2"
    assert "# Newer body from collaborator\n" in state["readme"]
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "fast blurb"


def test_set_summary_preserves_multi_result_model_index_provenance(tmp_path, monkeypatch):
    """Raw YAML editing must never let ModelCardData merge multi-source model-index results."""
    initial = (
        "---\n"
        "license: apache-2.0\n"
        "model-index:\n"
        "- name: my-model\n"
        "  results:\n"
        "  - task:\n"
        "      type: text-classification\n"
        "    dataset:\n"
        "      name: imdb\n"
        "      type: imdb\n"
        "    metrics:\n"
        "    - type: accuracy\n"
        "      value: 0.91\n"
        "    source:\n"
        "      name: Source A\n"
        "      url: https://example.com/a\n"
        "  - task:\n"
        "      type: text-classification\n"
        "    dataset:\n"
        "      name: imdb\n"
        "      type: imdb\n"
        "    metrics:\n"
        "    - type: f1\n"
        "      value: 0.89\n"
        "    source:\n"
        "      name: Source B\n"
        "      url: https://example.com/b\n"
        "---\n\n"
        "# Model\n"
    )
    state = _make_fake_hub(tmp_path, monkeypatch, initial)

    assert hub.set_summary("me/bundle", "380 t/s/u @ 8k") is True
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "380 t/s/u @ 8k"
    results = meta["model-index"][0]["results"]
    assert len(results) == 2
    assert results[0]["source"]["name"] == "Source A"
    assert results[0]["metrics"][0]["type"] == "accuracy"
    assert results[1]["source"]["name"] == "Source B"
    assert results[1]["metrics"][0]["type"] == "f1"


def test_set_summary_collapses_whitespace_to_one_line(tmp_path, monkeypatch):
    state = _make_fake_hub(tmp_path, monkeypatch, "---\ntags: []\n---\n")
    hub.set_summary("me/bundle", "  super   fast\nbro  ")
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "super fast bro"


def test_blank_summary_clears_the_field_and_drops_empty_frontmatter(tmp_path, monkeypatch):
    initial = f"---\nlicense: apache-2.0\n{TT_MODEL_SUMMARY_KEY}: old blurb\n---\n\n# Body\n"
    state = _make_fake_hub(tmp_path, monkeypatch, initial)

    assert hub.set_summary("me/bundle", None) is True
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert TT_MODEL_SUMMARY_KEY not in meta
    assert meta["license"] == "apache-2.0"
    assert state["readme"].endswith("\n\n# Body\n")

    # Clearing the sole frontmatter key drops the empty header cleanly.
    solo = f"---\n{TT_MODEL_SUMMARY_KEY}: only key\n---\n\n# Body\n"
    state2 = _make_fake_hub(tmp_path, monkeypatch, solo)
    assert hub.set_summary("me/solo", None) is True
    assert state2["readme"] == "# Body\n"


def test_clearing_absent_summary_is_a_noop(tmp_path, monkeypatch):
    state = _make_fake_hub(tmp_path, monkeypatch, "---\nlicense: apache-2.0\n---\n# Body\n")

    assert hub.set_summary("me/bundle", None) is False
    assert state["uploads"] == []


def test_set_summary_on_card_with_no_frontmatter(tmp_path, monkeypatch):
    state = _make_fake_hub(tmp_path, monkeypatch, "# Plain README\n")
    assert hub.set_summary("me/new", "first blurb") is True
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "first blurb"
    assert state["readme"].endswith("\n\n# Plain README\n")


def test_set_summary_missing_readme_starts_blank_on_set_and_skips_on_clear(tmp_path, monkeypatch):
    """Remote EntryNotFoundError means no README yet: setting creates one, clearing is a no-op."""
    state = _make_fake_hub(tmp_path, monkeypatch, None)

    assert hub.set_summary("me/new", None) is False
    assert state["uploads"] == []

    assert hub.set_summary("me/new", "first blurb") is True
    assert len(state["uploads"]) == 1
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert meta[TT_MODEL_SUMMARY_KEY] == "first blurb"


@pytest.mark.parametrize("exc", [
    ConnectionError("hub 503"),
    LocalEntryNotFoundError("offline"),
])
def test_set_summary_never_wipes_readme_on_transient_load_error(tmp_path, monkeypatch, exc):
    """A read error must raise rather than falling back to a blank card and clobbering README."""
    state = _make_fake_hub(tmp_path, monkeypatch, "# Existing README\n", download_exc=exc)

    with pytest.raises(type(exc)):
        hub.set_summary("me/bundle", "new blurb")
    assert state["uploads"] == []


def test_tag_repo_writes_optional_summary_in_same_push(tmp_path, monkeypatch):
    initial = "---\ntags:\n- blackhole\nlicense: apache-2.0\n---\n\n# Body\n"
    state = _make_fake_hub(tmp_path, monkeypatch, initial)

    hub.tag_repo("me/bundle", ["tt-model-cache", "thin"], summary="380 t/s/u @ 8k")

    assert len(state["uploads"]) == 1
    meta = yaml.safe_load(state["readme"].split("---")[1])
    assert set(meta["tags"]) == {"blackhole", "tt-model-cache", "thin"}
    assert meta[TT_MODEL_SUMMARY_KEY] == "380 t/s/u @ 8k"
    assert meta["license"] == "apache-2.0"
    assert "# Body\n" in state["readme"]


# -------------------------------------------------------------- summary_of_card_data

def test_summary_of_card_data_reads_dict_and_carddata_without_to_dict():
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "hi"}) == "hi"
    assert hub.summary_of_card_data(ModelCardData(**{TT_MODEL_SUMMARY_KEY: "yo"})) == "yo"
    assert hub.summary_of_card_data({}) is None
    assert hub.summary_of_card_data(None) is None
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "   "}) is None
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "fast\n  multimodal\n"}) == "fast multimodal"
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: ["a", "b"]}) is None
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: {"k": "v"}}) is None

    # A malformed unrelated field (e.g. broken eval_results that crashes to_dict()) must not break search.
    broken = ModelCardData(**{TT_MODEL_SUMMARY_KEY: "still works"})
    broken.eval_results = ["not-an-EvalResult"]
    with pytest.raises(AttributeError):
        broken.to_dict()
    assert hub.summary_of_card_data(broken) == "still works"


def test_read_summary_and_read_summary_if_exists_distinguish_404_from_503(monkeypatch):
    class _Info:
        def __init__(self, card_data):
            self.card_data = card_data

    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {
        "model_info": staticmethod(lambda r: _Info({TT_MODEL_SUMMARY_KEY: "380 t/s/u @ 8k"}))
    })())
    assert hub.read_summary("me/fast") == "380 t/s/u @ 8k"
    assert hub.read_summary_if_exists("me/fast") == "380 t/s/u @ 8k"

    # Confirmed missing repo -> read_summary_if_exists returns None.
    def not_found(r):
        exc = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
        Exception.__init__(exc, "404")
        raise exc

    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {"model_info": staticmethod(not_found)})())
    assert hub.read_summary_if_exists("me/new-repo") is None

    # Transient 503 / offline -> raises instead of pretending no summary exists.
    def boom(r):
        raise ConnectionError("503 service unavailable")

    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {"model_info": staticmethod(boom)})())
    with pytest.raises(ConnectionError):
        hub.read_summary("me/fast")
    with pytest.raises(ConnectionError):
        hub.read_summary_if_exists("me/fast")


def test_local_readme_helpers_handle_hub_frontmatter_crlf_and_malformed_yaml(tmp_path):
    # Leading blank line before `---` is valid HF frontmatter: must not prepend a second header.
    leading = tmp_path / "LEADING.md"
    leading.write_text(
        "\n\n---\nlicense: apache-2.0\ntags:\n- blackhole\n---\n\n# Model\n\n---\nSection\n",
        encoding="utf-8",
    )
    assert hub.summary_of_readme(leading) is None
    hub.embed_summary_in_readme(leading, "  380 t/s/u\n@ 8k --- fast ")
    assert hub.summary_of_readme(leading) == "380 t/s/u @ 8k --- fast"
    text = leading.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert text.count("\n---\n") == 2  # closing fence + one horizontal rule, not a duplicate header
    assert "license: apache-2.0" in text
    assert "# Model\n\n---\nSection\n" in text

    # CRLF line endings survive round-trip.
    crlf = tmp_path / "CRLF.md"
    crlf.write_bytes(b"---\r\nlicense: mit\r\n---\r\n\r\n# Windows\r\n")
    hub.embed_summary_in_readme(crlf, "fast")
    raw_crlf = crlf.read_bytes()
    assert b"\r\n\r\n# Windows\r\n" in raw_crlf
    assert hub.summary_of_readme(crlf) == "fast"

    # Plain README with no frontmatter gets a header without losing horizontal rules; removing drops it cleanly.
    plain = tmp_path / "PLAIN.md"
    plain.write_text("# Just markdown\n\n---\nHorizontal rule\n", encoding="utf-8")
    hub.embed_summary_in_readme(plain, "fast build")
    assert hub.summary_of_readme(plain) == "fast build"
    assert "# Just markdown\n\n---\nHorizontal rule\n" in plain.read_text(encoding="utf-8")
    assert hub.remove_summary_from_readme(plain) is True
    assert plain.read_text(encoding="utf-8") == "# Just markdown\n\n---\nHorizontal rule\n"

    # Malformed YAML frontmatter raises ValueError instead of silently prepending a second header.
    bad = tmp_path / "BAD.md"
    bad.write_text("---\n: bad: [yaml\n---\n# Body\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed YAML frontmatter"):
        hub.summary_of_readme(bad)
    with pytest.raises(ValueError, match="Malformed YAML frontmatter"):
        hub.embed_summary_in_readme(bad, "fast")


# ----------------------------------------------------------------------- hub.search

def test_search_carries_the_summary(monkeypatch):
    broken_card = ModelCardData(**{TT_MODEL_SUMMARY_KEY: "survives bad eval"})
    broken_card.eval_results = ["broken"]

    class FakeModel:
        def __init__(self, mid, card_data):
            self.id = mid
            self.private = False
            self.downloads = 0
            self.card_data = card_data
            self.last_modified = ""

    class FakeApi:
        def list_models(self, **kwargs):
            assert kwargs.get("cardData") is True  # summary must ride on this one call
            return [
                FakeModel("me/fast", {TT_MODEL_SUMMARY_KEY: "380 t/s/u @ 8k"}),
                FakeModel("me/broken-eval", broken_card),
                FakeModel("me/plain", {}),
            ]

    monkeypatch.setattr(hub, "_api", lambda: FakeApi())
    out = hub.search("me")
    assert out[0]["id"] == "me/fast" and out[0]["summary"] == "380 t/s/u @ 8k"
    assert out[1]["id"] == "me/broken-eval" and out[1]["summary"] == "survives bad eval"
    assert out[2]["id"] == "me/plain" and out[2]["summary"] is None


# ----------------------------------------------------------------- cli: describe/search

@pytest.mark.parametrize("bad", [
    "x" * (SUMMARY_MAXLEN + 1),
    "fast\x07bell",
    "\x1b[31mred\x1b[0m",
    "rtl\u202espoof",
])
def test_describe_refuses_overlong_and_control_chars(monkeypatch, bad):
    called = {"n": 0}
    monkeypatch.setattr(hub, "set_summary", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    res = runner.invoke(cli.app, ["describe", "me/bundle", bad])
    assert res.exit_code != 0
    assert called["n"] == 0  # refused before hitting the Hub


def test_describe_refuses_bare_repo_id(monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(hub, "read_summary", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    res = runner.invoke(cli.app, ["describe", "not-a-repo-id"])
    assert res.exit_code != 0
    assert called["n"] == 0


def test_describe_omitted_text_reads_and_sanitizes_terminal_controls(monkeypatch):
    writes = []
    monkeypatch.setattr(hub, "set_summary", lambda *a, **k: writes.append(a))
    monkeypatch.setattr(
        hub, "read_summary",
        lambda repo_id: "\x1b[31m380 t/s/u\x1b[0m @ 8k\x07, \x1b]0;pwn\x07multimodal",
    )

    res = runner.invoke(cli.app, ["describe", "me/bundle"])
    assert res.exit_code == 0, res.output
    assert "\x07" not in res.stdout and "\x1b" not in res.stdout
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


def test_describe_sets_clears_and_supports_dash_prefixed_summaries_after_double_dash(monkeypatch):
    calls = []

    def fake_set(repo_id, summary):
        calls.append((repo_id, summary))
        return True

    monkeypatch.setattr(hub, "set_summary", fake_set)

    assert runner.invoke(cli.app, ["describe", "me/bundle", "super fast bro"]).exit_code == 0
    assert calls[-1] == ("me/bundle", "super fast bro")

    assert runner.invoke(cli.app, ["describe", "me/bundle", "--", "--clear"]).exit_code == 0
    assert calls[-1] == ("me/bundle", "--clear")

    assert runner.invoke(cli.app, ["describe", "me/bundle", "--", "-10% latency"]).exit_code == 0
    assert calls[-1] == ("me/bundle", "-10% latency")

    assert runner.invoke(cli.app, ["describe", "me/bundle", "--clear"]).exit_code == 0
    assert calls[-1] == ("me/bundle", None)


def test_search_output_shows_summary_column_and_strips_remote_controls(monkeypatch):
    monkeypatch.setattr(hub, "search", lambda *a, **k: [
        {"id": "me/fast", "private": False, "downloads": 0,
         "summary": "\x1b[31m380 t/s/u\x1b[0m\x07 @ 8k"},
        {"id": "me/plain-longer-name", "private": False, "downloads": 2, "summary": None},
    ])
    res = runner.invoke(cli.app, ["search", "me"])
    assert res.exit_code == 0
    assert "\x07" not in res.stdout and "\x1b" not in res.stdout
    assert "380 t/s/u @ 8k" in res.stdout
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("me/fast"))
    assert "me/fast" + " " * (len("me/plain-longer-name") - len("me/fast")) in line


def test_search_format_display_cells_narrow_tty_and_cjk():
    long_summary = "380 t/s/u @ 8k context with dflash2 speculative decoding and vision support"
    rows = [
        {"id": "moconnor/qwen4-35b", "private": False, "downloads": 0, "summary": long_summary},
        {"id": "moconnor/priv-model", "private": True, "downloads": 12, "summary": "short"},
    ]
    # Non-TTY (max_width=None): full summary, aligned visibility and downloads.
    full = cli._format_search_rows(rows, max_width=None)
    assert long_summary in full[0]
    assert full[0].index("downloads=") == full[1].index("downloads=")

    # Narrow TTY (max_width=80): capped to stay within 80 display cells.
    narrow = cli._format_search_rows(rows, max_width=80)
    assert all(cell_len(line) <= 80 for line in narrow)
    assert "…" in narrow[0]
    assert "short" in narrow[1]

    # 40-column TTY must NEVER widen a short summary column beyond 40 cells.
    tight_rows = [{"id": "org/name", "private": False, "downloads": 1, "summary": "fast decoder"}]
    tight = cli._format_search_rows(tight_rows, max_width=40)
    assert cell_len(tight[0]) <= 40

    # Ultra-narrow TTY omits summary column cleanly when fewer than 4 cells remain.
    tiny = cli._format_search_rows(tight_rows, max_width=30)
    assert tiny == ["org/name  [public]  downloads=1"]

    # Wide CJK characters are measured and padded by display cells, not len().
    cjk_rows = [
        {"id": "org/m1", "private": False, "downloads": 0, "summary": "高速デコーダ" * 10},
        {"id": "org/m2", "private": False, "downloads": 0, "summary": "ascii"},
    ]
    cjk_80 = cli._format_search_rows(cjk_rows, max_width=80)
    assert all(cell_len(line) <= 80 for line in cjk_80)
    assert cell_len(cjk_80[0].split("downloads=")[0]) == cell_len(cjk_80[1].split("downloads=")[0])


def test_search_plain_layout_unchanged_when_no_summaries():
    rows = [
        {"id": "me/a", "private": False, "downloads": 0, "summary": None},
        {"id": "me/longer", "private": True, "downloads": 4, "summary": None},
    ]
    assert cli._format_search_rows(rows) == [
        "me/a  [public]  downloads=0",
        "me/longer  [private]  downloads=4",
    ]


def test_search_json_errors_go_to_stderr_markup_safe_and_ctrl_c_propagates(monkeypatch):
    monkeypatch.setattr(hub, "search", lambda *a, **k: [
        {"id": "me/fast", "private": False, "downloads": 1, "summary": "380 t/s/u @ 8k",
         "last_modified": "2026-12-10"},
    ])
    res = runner.invoke(cli.app, ["search", "me", "--json"])
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed[0]["summary"] == "380 t/s/u @ 8k"

    # Offline search --json must NOT write human diagnosis to stdout.
    def offline(*a, **k):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(hub, "search", offline)
    res_err = runner.invoke(cli.app, ["search", "me", "--json"])
    assert res_err.exit_code != 0
    assert res_err.stdout == ""
    assert "cannot reach the Hub" in res_err.stderr

    # Query containing Rich-like closing tags must never raise MarkupError.
    def weird(*a, **k):
        raise RuntimeError("boom [/err]")

    monkeypatch.setattr(hub, "search", weird)
    res_markup = runner.invoke(cli.app, ["search", "[/model]"])
    assert res_markup.exit_code == 1
    assert res_markup.exception is None or isinstance(res_markup.exception, SystemExit)
    assert "[/model]" in res_markup.stderr

    # KeyboardInterrupt must propagate rather than rendering a Hub-failure card.
    def cancelled(*a, **k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(hub, "search", cancelled)
    with pytest.raises(KeyboardInterrupt):
        cli._hub(cancelled, "me", what="Search")


# --------------------------------------------------------- authoring & push preservation

def test_container_card_summary_validates_control_chars_and_renders_frontmatter():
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

    # Overlong and control-char summaries are refused at manifest load, before a container build.
    for bad in ("x" * (SUMMARY_MAXLEN + 1), "fast\x07bell", "\x1b[31mred\x1b[0m"):
        raw_bad = json.loads(json.dumps(BASE))
        raw_bad["card"] = {"summary": bad}
        with pytest.raises(Exception):
            ContainerManifest.model_validate(raw_bad)


def _staged_container(tmp_path, *, repo="me/qwen", card=None, readme_text=None):
    from test_container_manifest import BASE
    from tt_kernel.build import render_model_card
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
    (out / "README.md").write_text(
        render_model_card(m, built={}) if readme_text is None else readme_text,
        encoding="utf-8",
    )
    blobs = out / "image" / "blobs" / "sha256"
    blobs.mkdir(parents=True, exist_ok=True)
    (out / "image" / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    (blobs / ("aa" * 8)).write_text("layer")
    return out


def test_container_push_embeds_remote_summary_atomically_and_handles_retry_and_precedence(
    tmp_path, monkeypatch
):
    remote = {"summary": "380 t/s/u @ 8k"}
    uploaded_cards = []

    def fake_push(staged_dir, cmani, target):
        text = (Path(staged_dir) / "README.md").read_text(encoding="utf-8")
        uploaded_cards.append(text)
        remote["summary"] = hub.summary_of_readme(Path(staged_dir) / "README.md")

    monkeypatch.setattr(container_cli, "push_container", fake_push)
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: remote["summary"])

    # 1. Staged README omits summary -> remote summary is embedded BEFORE upload, then cleaned locally.
    staged = _staged_container(tmp_path / "a", repo="me/qwen")
    assert hub.summary_of_readme(staged / "README.md") is None
    res = runner.invoke(cli.app, ["push", str(staged)])
    assert res.exit_code == 0, res.output
    assert remote["summary"] == "380 t/s/u @ 8k"
    assert TT_MODEL_SUMMARY_KEY in uploaded_cards[-1]
    assert hub.summary_of_readme(staged / "README.md") is None  # restored locally, no cross-repo leak
    assert "kept the summary" in res.output

    # 2. Interrupted mid-upload after README landed on Hub -> retry still preserves summary.
    interrupted = {"n": 0}

    def flaky_push(staged_dir, cmani, target):
        interrupted["n"] += 1
        remote["summary"] = hub.summary_of_readme(Path(staged_dir) / "README.md")
        if interrupted["n"] == 1:
            raise container_cli.ContainerCliError("network drop after README batch")

    monkeypatch.setattr(container_cli, "push_container", flaky_push)
    res_fail = runner.invoke(cli.app, ["push", str(staged)])
    assert res_fail.exit_code != 0
    assert remote["summary"] == "380 t/s/u @ 8k"  # Hub card kept it even after interruption
    res_retry = runner.invoke(cli.app, ["push", str(staged)])
    assert res_retry.exit_code == 0, res_retry.output
    assert remote["summary"] == "380 t/s/u @ 8k"

    # 3. Hand-edited README supplying a summary wins even if manifest omits card.summary.
    monkeypatch.setattr(container_cli, "push_container", fake_push)
    staged_hand = _staged_container(
        tmp_path / "hand", repo="me/qwen",
        readme_text=f"---\n{TT_MODEL_SUMMARY_KEY}: hand-edited blurb\n---\n\n# Card\n",
    )
    res_hand = runner.invoke(cli.app, ["push", str(staged_hand)])
    assert res_hand.exit_code == 0, res_hand.output
    assert remote["summary"] == "hand-edited blurb"

    # 4. Rendered card with card.summary uploads new blurb without needing remote lookup.
    lookup_calls = {"n": 0}
    monkeypatch.setattr(hub, "read_summary_if_exists",
                        lambda r: lookup_calls.__setitem__("n", lookup_calls["n"] + 1))
    staged_card = _staged_container(tmp_path / "card", repo="me/qwen", card={"summary": "new blurb"})
    res_card = runner.invoke(cli.app, ["push", str(staged_card)])
    assert res_card.exit_code == 0, res_card.output
    assert remote["summary"] == "new blurb"
    assert lookup_calls["n"] == 0

    # 5. Manifest declares card.summary while README omits it -> refused before upload.
    staged_mismatch = _staged_container(
        tmp_path / "mismatch", repo="me/qwen", card={"summary": "new blurb"},
        readme_text="# No frontmatter\n",
    )
    res_mm = runner.invoke(cli.app, ["push", str(staged_mismatch)])
    assert res_mm.exit_code != 0
    assert TT_MODEL_SUMMARY_KEY in res_mm.output

    # 6. Transient 503 during summary lookup aborts push before overwriting README.
    def hub_503(r):
        raise ConnectionError("503 service unavailable")

    monkeypatch.setattr(hub, "read_summary_if_exists", hub_503)
    uploaded_cards.clear()
    res_503 = runner.invoke(cli.app, ["push", str(staged)])
    assert res_503.exit_code != 0
    assert uploaded_cards == []


def test_package_thin_summary_flag_staging_guards_and_atomic_preservation(tmp_path, monkeypatch):
    model_py = tmp_path / "model.py"
    model_py.write_text("class M: pass\n")
    readme = tmp_path / "README.md"
    readme.write_text("\n---\nlicense: apache-2.0\n---\n\n# Qwen thin\n")

    # Overlong --summary is refused before staging.
    res_bad = runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--out", str(tmp_path / "bad"), "--summary", "x" * (SUMMARY_MAXLEN + 1),
    ])
    assert res_bad.exit_code != 0
    assert not (tmp_path / "bad").exists()

    # Staging with --summary but neither repo_id nor --readme is refused instead of dropping it.
    res_drop = runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--out", str(tmp_path / "drop"), "--summary", "380 t/s/u",
    ])
    assert res_drop.exit_code != 0
    assert not (tmp_path / "drop").exists()

    # Staging with --readme (leading blank line) + --summary embeds cleanly with no second header.
    out = tmp_path / "staged"
    res_stage = runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--readme", str(readme), "--summary", "380 t/s/u @ 8k, multimodal",
        "--out", str(out),
    ])
    assert res_stage.exit_code == 0, res_stage.output
    assert hub.summary_of_readme(out / "README.md") == "380 t/s/u @ 8k, multimodal"
    staged_text = (out / "README.md").read_text(encoding="utf-8")
    assert staged_text.startswith("---\n")
    assert staged_text.count("---") == 2
    assert "license: apache-2.0" in staged_text

    # Re-pushing with --readme (no --summary) embeds the remote summary BEFORE push_folder.
    uploaded_readme_summary = []
    tagged = []
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "push_folder", lambda repo_id, folder, **kw:
                        uploaded_readme_summary.append(hub.summary_of_readme(Path(folder) / "README.md")))
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: "existing remote blurb")
    monkeypatch.setattr(hub, "tag_repo",
                        lambda repo_id, tags, **kw: tagged.append((repo_id, tags, kw)))

    res_push = runner.invoke(cli.app, [
        "package-thin", "me/qwen-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--readme", str(readme),
    ])
    assert res_push.exit_code == 0, res_push.output
    assert uploaded_readme_summary == ["existing remote blurb"]
    assert "kept the summary" in res_push.output

    # Transient 503 during preservation lookup aborts before upload.
    uploaded_readme_summary.clear()
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: (_ for _ in ()).throw(ConnectionError("503")))
    res_503 = runner.invoke(cli.app, [
        "package-thin", "me/qwen-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--readme", str(readme),
    ])
    assert res_503.exit_code != 0
    assert uploaded_readme_summary == []

    # Push with --summary (no --readme) emits a `--`-safe describe recovery hint if tag_repo fails.
    monkeypatch.setattr(hub, "push_folder", lambda *a, **k: None)
    monkeypatch.setattr(hub, "tag_repo", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("503")))
    res_hint = runner.invoke(cli.app, [
        "package-thin", "me/qwen-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "Qwen", "--main-class", "model:M", "--no-vllm",
        "--summary", "--clear",
    ])
    assert res_hint.exit_code == 0, res_hint.output
    assert "tt-model describe me/qwen-thin -- --clear" in res_hint.output


def _staged_v6_with_readme(tmp_path):
    from tt_kernel import packaging

    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    readme = tmp_path / "README.md"
    readme.write_text("---\n# authored by hand\nlicense: apache-2.0\ntags: [llm, qwen]\n---\n\n# Qwen v6\n")
    staged = tmp_path / "staged"
    packaging.stage_thin_package(
        staged, name="qwen-v6", arch="blackhole", model_py=model_py,
        vllm_metadata={"arch": "QwenForCausalLM", "main_class": "model:C"},
        tt_kernel_version="0.0.0", readme=readme,
    )
    return staged


def test_v6_folder_push_keeps_a_remote_summary(tmp_path, monkeypatch):
    staged = _staged_v6_with_readme(tmp_path)
    before = (staged / "README.md").read_bytes()
    uploaded = []
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "push_folder", lambda repo_id, folder, commit_message, **kw:
                        uploaded.append(hub.summary_of_readme(Path(folder) / "README.md")))
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: "existing remote blurb")

    res = runner.invoke(cli.app, ["push", str(staged), "--repo", "me/qwen-v6"])
    assert res.exit_code == 0, res.output
    assert uploaded == ["existing remote blurb"]
    assert "kept the summary" in res.output
    assert (staged / "README.md").read_bytes() == before  # staged bytes left untouched


def test_v6_folder_push_warns_when_the_summary_cannot_be_read(tmp_path, monkeypatch):
    staged = _staged_v6_with_readme(tmp_path)
    uploaded = []
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "push_folder", lambda repo_id, folder, commit_message, **kw:
                        uploaded.append(hub.summary_of_readme(Path(folder) / "README.md")))
    monkeypatch.setattr(hub, "read_summary_if_exists",
                        lambda r: (_ for _ in ()).throw(ConnectionError("503")))

    res = runner.invoke(cli.app, ["push", str(staged), "--repo", "me/qwen-v6"])
    assert res.exit_code == 0, res.output
    assert uploaded == [None]
    assert "could not read the current summary" in res.output
    assert "tt-model describe me/qwen-v6" in res.output
