# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`tag_repo` must not clobber a repo's existing card metadata.

`tag_repo` runs after every `package`/`package-thin` push to add the discovery tags
(arch/board/kind/`tt-model-cache`). It mutates only `tags` (and optional summary) in the
raw YAML frontmatter so unrelated fields — `license`, `pipeline_tag`, `library_name`,
`datasets`, `model-index` — survive untouched on every push, and transient read errors
raise instead of overwriting an existing README with an empty one.
"""

import yaml
from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
import pytest

from tt_kernel import hub


def _fake_hub(tmp_path, monkeypatch, readme_text, *, sha="abc123", download_exc=None):
    readme_file = tmp_path / "README.md"
    if readme_text is not None:
        readme_file.write_bytes(readme_text.encode("utf-8"))
    uploads = []

    class FakeApi:
        def model_info(self, repo_id, **kw):
            return type("Info", (), {"sha": sha, "card_data": None})()

        def hf_hub_download(self, repo_id, filename, **kw):
            if download_exc is not None:
                raise download_exc
            if readme_text is None:
                raise EntryNotFoundError("no README.md")
            return str(readme_file)

        def upload_file(self, **kw):
            uploads.append(kw)

    monkeypatch.setattr(hub, "_api", lambda: FakeApi())
    return uploads


def test_tag_repo_preserves_other_frontmatter_fields(tmp_path, monkeypatch):
    """Adding a discovery tag must not disturb license/pipeline_tag/datasets already on the card."""
    initial = (
        "---\n"
        "tags:\n"
        "- blackhole\n"
        "license: apache-2.0\n"
        "pipeline_tag: text-generation\n"
        "library_name: transformers\n"
        "datasets:\n"
        "- episod/tt-tnt-corpus\n"
        "---\n\n"
        "# Model\n"
    )
    uploads = _fake_hub(tmp_path, monkeypatch, initial)

    hub.tag_repo("episod/tt-tnt", ["tt-model-cache", "llama"])

    assert len(uploads) == 1
    assert uploads[0]["parent_commit"] == "abc123"
    written = uploads[0]["path_or_fileobj"].decode("utf-8")
    meta = yaml.safe_load(written.split("---")[1])
    assert set(meta["tags"]) == {"blackhole", "tt-model-cache", "llama"}
    assert meta["license"] == "apache-2.0"
    assert meta["pipeline_tag"] == "text-generation"
    assert meta["library_name"] == "transformers"
    assert meta["datasets"] == ["episod/tt-tnt-corpus"]
    assert "# Model\n" in written


def test_tag_repo_still_works_on_a_card_with_no_frontmatter(tmp_path, monkeypatch):
    """A brand-new repo's card has no frontmatter at all yet; tag_repo must still tag it."""
    uploads = _fake_hub(tmp_path, monkeypatch, "# Plain card\n")

    hub.tag_repo("me/new-bundle", ["tt-model-cache", "blackhole"])

    assert len(uploads) == 1
    written = uploads[0]["path_or_fileobj"].decode("utf-8")
    meta = yaml.safe_load(written.split("---")[1])
    assert set(meta["tags"]) == {"tt-model-cache", "blackhole"}
    assert "# Plain card\n" in written


@pytest.mark.parametrize("exc", [LocalEntryNotFoundError("offline"), ConnectionError("hub 503")])
def test_tag_repo_never_wipes_readme_on_transient_read_error(tmp_path, monkeypatch, exc):
    """Transient download failures must raise with zero upload rather than blanking README."""
    uploads = _fake_hub(tmp_path, monkeypatch, "# Existing README\n", download_exc=exc)

    with pytest.raises(type(exc)):
        hub.tag_repo("me/bundle", ["tt-model-cache"], summary="fast")
    assert uploads == []


_COMMENTED_CARD = (
    "---\n"
    "# keep me\n"
    "tags: [llama, tt-model-cache, tt-model-catalog]\n"
    "tt_model_summary: fast\n"
    "---\n\n"
    "# Model\n"
)


def test_set_summary_unchanged_does_not_upload(tmp_path, monkeypatch):
    uploads = _fake_hub(tmp_path, monkeypatch, _COMMENTED_CARD)
    assert hub.set_summary("o/m", "fast") is False
    assert uploads == []


def test_set_catalog_listing_already_listed_does_not_upload(tmp_path, monkeypatch):
    uploads = _fake_hub(tmp_path, monkeypatch, _COMMENTED_CARD)
    assert hub.set_catalog_listing("o/m", listed=True) is False
    assert uploads == []


def test_set_catalog_listing_adds_missing_tag(tmp_path, monkeypatch):
    uploads = _fake_hub(tmp_path, monkeypatch, "---\ntags: [llama]\n---\n")
    assert hub.set_catalog_listing("o/m", listed=True) is True
    assert len(uploads) == 1


def test_tag_repo_unchanged_does_not_upload(tmp_path, monkeypatch):
    uploads = _fake_hub(tmp_path, monkeypatch, _COMMENTED_CARD)
    assert hub.tag_repo("o/m", ["llama", "tt-model-cache"], summary="fast") is False
    assert uploads == []
