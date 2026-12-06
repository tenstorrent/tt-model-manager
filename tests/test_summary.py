# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The short per-bundle summary shown next to a model in `search`.

`tt-model describe <id> <text>` writes a one-line blurb into the repo's model card
frontmatter; `search` reads it back (via `cardData`) and prints it in an aligned column.
The card is mutated in place — like the tags in test_hub_tagging.py — so setting a summary
never drops the other frontmatter fields.
"""

from tt_kernel import TT_MODEL_SUMMARY_KEY, hub
from tt_kernel import cli
from typer.testing import CliRunner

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

    def __init__(self, data):
        self.data = data

    def push_to_hub(self, repo_id, repo_type=None):
        FakeCard.last = self.data


def _patch_card(monkeypatch, existing):
    import huggingface_hub
    FakeCard.last = None
    monkeypatch.setattr(huggingface_hub, "ModelCard",
                        type("MC", (), {"load": staticmethod(lambda repo_id: FakeCard(existing))}))
    monkeypatch.setattr(huggingface_hub, "ModelCardData", FakeCardData)


def test_set_summary_writes_field_and_keeps_other_frontmatter(monkeypatch):
    existing = FakeCardData(tags=["blackhole"], license="apache-2.0",
                            pipeline_tag="text-generation")
    _patch_card(monkeypatch, existing)

    hub.set_summary("me/bundle", "380 t/s/u @ 8k, multimodal")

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

    hub.set_summary("me/bundle", None)

    assert not hasattr(FakeCard.last, TT_MODEL_SUMMARY_KEY)
    assert FakeCard.last.license == "apache-2.0"  # untouched


def test_set_summary_on_card_with_no_frontmatter(monkeypatch):
    _patch_card(monkeypatch, object())  # no `.tags`, like ModelCard("")
    hub.set_summary("me/new", "first blurb")
    assert getattr(FakeCard.last, TT_MODEL_SUMMARY_KEY) == "first blurb"


# -------------------------------------------------------------- summary_of_card_data

def test_summary_of_card_data_reads_dict_and_carddata_and_handles_absence():
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "hi"}) == "hi"
    assert hub.summary_of_card_data(FakeCardData(**{TT_MODEL_SUMMARY_KEY: "yo"})) == "yo"
    assert hub.summary_of_card_data({}) is None
    assert hub.summary_of_card_data(None) is None
    assert hub.summary_of_card_data({TT_MODEL_SUMMARY_KEY: "   "}) is None  # blank -> None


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


def test_describe_sets_then_clears(monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "set_summary", lambda repo_id, summary: calls.append((repo_id, summary)))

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
