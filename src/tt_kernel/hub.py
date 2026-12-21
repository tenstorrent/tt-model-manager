# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Hugging Face Hub I/O. All storage, auth, visibility, LFS, and search live here.

Each bundle is one HF model repo (``repo_type="model"``) named ``namespace/name`` and
tagged ``tt-model-cache`` so ``search`` can filter for it.
"""

from __future__ import annotations

import glob
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm as _tqdm

from . import MANIFEST_NAME, TT_MODEL_CATALOG_TAG, TT_MODEL_SUMMARY_KEY, TT_MODEL_TAG
from .manifest import Manifest
from .packaging import METADATA_DIR, WHEELS_DIR

_REPO_TYPE = "model"


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def create_repo(repo_id: str, private: bool) -> str:
    """Create (or reuse) the model repo. Returns the repo URL."""
    from huggingface_hub import create_repo as hf_create_repo

    url = hf_create_repo(
        repo_id=repo_id, repo_type=_REPO_TYPE, private=private, exist_ok=True
    )
    return str(url)


def repo_exists(repo_id: str) -> bool:
    """Report whether the repo already exists on the Hub.

    ``push`` needs this to tell "I am creating this repo" from "I am adding a commit to
    someone's existing repo": visibility may be set from the flag in the first case, but
    must never be touched implicitly in the second (see ``cli._ensure_repo``).
    """
    from huggingface_hub import repo_exists as hf_repo_exists

    return bool(hf_repo_exists(repo_id=repo_id, repo_type=_REPO_TYPE))


def set_visibility(repo_id: str, private: bool) -> None:
    """Update repo visibility (newer hub uses update_repo_settings).

    Callers must only reach this when the user *asked* for a visibility change — flipping a
    repo public is not undoable in the sense that matters (whatever was in it was public for
    as long as it took to notice).
    """
    api = _api()
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=repo_id, repo_type=_REPO_TYPE, private=private)
    else:  # older huggingface_hub
        api.update_repo_visibility(repo_id=repo_id, repo_type=_REPO_TYPE, private=private)


class ForeignFilesError(Exception):
    """A push would overwrite files in a repo that is not (yet) a tt-model bundle."""

    def __init__(self, repo_id: str, paths: List[str]) -> None:
        self.paths = paths
        super().__init__(
            f"{repo_id} already has files that are not part of a tt-model bundle, and this push "
            f"would overwrite them: {', '.join(paths)}. Push to a new repo, rename the clashing "
            "file(s) in the bundle, or remove them from the repo first."
        )


def _foreign_overwrites(api, repo_id: str, folder: Path) -> List[str]:
    """Files ``folder`` would overwrite in a repo that has no tt-model manifest yet."""
    remote = set(api.list_repo_files(repo_id=repo_id, repo_type=_REPO_TYPE))
    if MANIFEST_NAME in remote:  # already a bundle: overwriting its files is the update
        return []
    local = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    return sorted((local & remote) - {".gitattributes"})


def push_folder(
    repo_id: str,
    folder: Path,
    commit_message: str,
    *,
    refuse_foreign: bool = False,
    replace: bool = False,
) -> None:
    """Upload an entire staged bundle folder. Large binaries go to LFS automatically.

    ``upload_folder`` takes no ``tqdm_class``, so the bridge here silences HF's writers and
    shows an indeterminate activity line rather than a byte count. An honest spinner beats
    a bar fighting our own output for the row.

    ``delete_patterns`` makes a push REPLACE ``code/`` and ``image/`` rather than merge
    into them. Without it ``upload_folder`` only ever adds, so anything the bundle stops
    shipping stays published: narrowing a ``source.code`` allowlist left the dropped files
    on the Hub, and a repo advertising ``code/`` as byte-identical to the image then
    described neither. Image blobs are content-addressed, so stale ones accumulate the
    same way after any rebuild. Top-level files are rewritten on every push, and
    ``.gitattributes`` is HF's own LFS config, so neither is swept.

    ``refuse_foreign`` raises :class:`ForeignFilesError` instead of overwriting files in a
    repo that is not a tt-model bundle yet. ``replace`` also removes stale files under the
    directories the stage ships, in a repo that is already a bundle; top-level files and
    other directories (card, LICENSE, weights, images) are never swept. ``wheels/`` and
    ``vllm_models/`` are always tt-model's to own, so ``replace`` prunes stale files under
    them even when this stage ships neither directory -- including any a human added there
    by hand. It only prunes in a repo that already carries a bundle manifest.
    """
    api = _api()
    if refuse_foreign:
        clobbered = _foreign_overwrites(api, repo_id, folder)
        if clobbered:
            raise ForeignFilesError(repo_id, clobbered)
    delete_patterns = ["code/**", "image/**"]
    if replace:
        local = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        # Dirs the stage ships, plus the ones tt-model always owns, so a bundle that stops
        # shipping wheels still loses its old ones.
        shipped_dirs = {f.split("/", 1)[0] for f in local if "/" in f} | {WHEELS_DIR, METADATA_DIR}
        remote = set(api.list_repo_files(repo_id=repo_id, repo_type=_REPO_TYPE))
        stale = [f for f in remote - local if "/" in f and f.split("/", 1)[0] in shipped_dirs]
        delete_patterns = sorted(glob.escape(f) for f in stale) if MANIFEST_NAME in remote else []
    with progress_bridge(f"Uploading to {repo_id}"):
        api.upload_folder(
            repo_id=repo_id,
            repo_type=_REPO_TYPE,
            folder_path=str(folder),
            commit_message=commit_message,
            delete_patterns=delete_patterns,
        )


def push_large_folder(repo_id: str, folder: Path, *, num_workers: int = 4) -> None:
    """Upload a container package directory, whose ``image/`` is multi-GB.

    The upload has to commit in batches, resume per file after an interruption, and skip
    blobs the Hub already has. Since the OCI layout is content-addressed, two models built
    on the same tt-metal commit share most of their layers and the second push uploads only
    what actually differs.

    On huggingface_hub 1.x that is ``upload_large_folder``. 2.0 removed it because
    ``upload_folder`` itself does all three when ``hf_xet`` is installed, so pick whichever
    the installed hub has.

    Both manage their own progress reporting and take no ``tqdm_class``, so the bridge here
    just silences HF's writers and shows one activity line.

    Neither is called with ``delete_patterns``, so unlike :func:`push_folder` this path
    cannot replace as it writes: it only adds. Anything the bundle stops shipping
    would stay published, which is not cosmetic. Narrowing a ``source.code`` allowlist
    from 651 files to 169 left all 651 on the Hub, so a repo whose card calls ``code/``
    byte-identical to the image described neither; content-addressed image blobs pile up
    the same way across rebuilds. Prune the two directories a bundle owns wholesale after
    the upload, never before, so an interrupted push cannot leave the repo empty.
    """
    api = _api()
    with progress_bridge(f"Uploading to {repo_id}"):
        if hasattr(api, "upload_large_folder"):
            api.upload_large_folder(
                repo_id=repo_id,
                repo_type=_REPO_TYPE,
                folder_path=str(folder),
                num_workers=num_workers,
            )
        else:  # huggingface_hub >= 2.0
            api.upload_folder(
                repo_id=repo_id,
                repo_type=_REPO_TYPE,
                folder_path=str(folder),
                commit_message=f"tt-model push {folder.name} (container)",
            )
    _prune_removed(repo_id, folder)


def _prune_removed(repo_id: str, folder: Path) -> None:
    """Delete files under ``code/`` and ``image/`` that the staged bundle no longer has.

    Scoped to those two directories because a bundle owns them wholesale. Top-level files
    are rewritten by every push, and ``.gitattributes`` is HF's own LFS config, so
    sweeping either would risk removing something this tool did not put there.
    """
    api = _api()
    local = {
        str(p.relative_to(folder))
        for p in folder.rglob("*")
        if p.is_file() and str(p.relative_to(folder)).split("/", 1)[0] in ("code", "image")
    }
    remote = {
        f
        for f in api.list_repo_files(repo_id=repo_id, repo_type=_REPO_TYPE)
        if f.split("/", 1)[0] in ("code", "image")
    }
    stale = sorted(remote - local)
    if not stale:
        return
    api.delete_files(
        repo_id=repo_id,
        repo_type=_REPO_TYPE,
        delete_patterns=stale,
        commit_message=f"tt-model push: drop {len(stale)} file(s) the bundle no longer ships",
    )


_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"   # OSC ... BEL / ST
    r"|\x1b\[[0-?]*[ -/]*[@-~]"            # CSI ...
    r"|\x9b[0-?]*[ -/]*[@-~]"              # 8-bit CSI ...
    r"|\x1b[@-Z\\-_]"                      # 2-byte ESC
)
_BIDI_CONTROLS = frozenset(
    "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def has_control_chars(text: str) -> bool:
    """True when ``text`` contains non-whitespace control chars (ESC, BEL, NUL, DEL, C1)."""
    return any(
        (unicodedata.category(ch) == "Cc" and ch not in ("\t", "\n", "\r"))
        or ch in _BIDI_CONTROLS
        for ch in text
    )


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI escape sequences, terminal controls, and bidi overrides for display."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    chars = [
        " " if ch in ("\t", "\n", "\r") else ch
        for ch in cleaned
        if not ((unicodedata.category(ch) == "Cc" and ch not in ("\t", "\n", "\r"))
                or ch in _BIDI_CONTROLS)
    ]
    return " ".join("".join(chars).split())


def normalize_summary(summary: Optional[object]) -> Optional[str]:
    """Collapse whitespace to a single line, or return None when blank or non-scalar."""
    if summary is None or isinstance(summary, (dict, list)):
        return None
    text = " ".join(str(summary).split())
    return text or None


def summary_of_card_data(card_data) -> Optional[str]:
    """Pull the normalized summary from a ModelInfo's ``card_data`` without calling ``to_dict``."""
    if card_data is None:
        return None
    if isinstance(card_data, dict):
        val = card_data.get(TT_MODEL_SUMMARY_KEY)
    else:
        val = getattr(card_data, TT_MODEL_SUMMARY_KEY, None)
        if val is None and hasattr(card_data, "get"):
            try:
                val = card_data.get(TT_MODEL_SUMMARY_KEY)
            except Exception:  # noqa: BLE001
                val = None
    return normalize_summary(val)


# Matches Hugging Face Hub's card frontmatter rules (leading whitespace/blank lines before
# `---`, CRLF or LF endings, empty frontmatter, optional UTF-8 BOM).
_FRONTMATTER_RE = re.compile(
    r"\A(?P<bom>\ufeff?)[ \t\r\n]*---[ \t]*(?P<nl>\r\n|\r|\n)"
    r"(?:(?P<yaml>[\s\S]*?)(?:\r\n|\r|\n))??---[ \t]*(?P<after>\r\n|\r|\n|$)"
)


def _split_frontmatter(raw: str) -> tuple[dict, str, str, str, str, bool]:
    """Split a README into ``(meta, body, nl, after, bom, had_frontmatter)``.

    Raises ``ValueError`` when frontmatter is present but its YAML is malformed or not a
    mapping, so callers never silently prepend a duplicate ``---`` header.
    """
    import yaml

    m = _FRONTMATTER_RE.match(raw)
    if not m:
        bom = "\ufeff" if raw.startswith("\ufeff") else ""
        body = raw[len(bom):]
        nl = "\r\n" if "\r\n" in body else "\n"
        return {}, body, nl, "", bom, False
    yaml_text = m.group("yaml")
    if yaml_text is None or not yaml_text.strip():
        meta: dict = {}
    else:
        try:
            parsed = yaml.safe_load(yaml_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML frontmatter: {exc}") from exc
        if parsed is None:
            meta = {}
        elif isinstance(parsed, dict):
            meta = dict(parsed)
        else:
            raise ValueError("YAML frontmatter must be a mapping.")
    return meta, raw[m.end():], m.group("nl"), m.group("after"), m.group("bom"), True


def _render_frontmatter(
    meta: dict,
    body: str,
    *,
    nl: str,
    after: str,
    bom: str,
    had_frontmatter: bool,
) -> str:
    """Re-serialize frontmatter while keeping ``body``, line endings, and unrelated keys intact."""
    import yaml

    if not meta:
        if not had_frontmatter:
            return f"{bom}{body}"
        stripped = body.lstrip("\r\n")
        return f"{bom}{stripped}" if stripped else ""
    dumped = yaml.safe_dump(
        meta, sort_keys=False, default_flow_style=False, allow_unicode=True, width=4096
    ).rstrip("\n")
    if nl != "\n":
        dumped = dumped.replace("\n", nl)
    if had_frontmatter:
        close_nl = after or nl
        return f"{bom}---{nl}{dumped}{nl}---{close_nl}{body}"
    if body:
        return f"{bom}---{nl}{dumped}{nl}---{nl}{nl}{body}"
    return f"{bom}---{nl}{dumped}{nl}---{nl}"


def summary_of_readme(path: Path) -> Optional[str]:
    """Read ``tt_model_summary`` from a local README.md's YAML frontmatter, or None."""
    try:
        raw = path.read_bytes().decode("utf-8")
    except OSError:
        return None
    meta, *_ = _split_frontmatter(raw)
    return summary_of_card_data(meta)


def embed_summary_in_readme(path: Path, summary: str) -> None:
    """Write ``tt_model_summary`` into a local README.md's YAML frontmatter in place."""
    norm = normalize_summary(summary)
    if not norm:
        return
    raw = path.read_bytes().decode("utf-8")
    meta, body, nl, after, bom, had_fm = _split_frontmatter(raw)
    meta[TT_MODEL_SUMMARY_KEY] = norm
    updated = _render_frontmatter(meta, body, nl=nl, after=after, bom=bom, had_frontmatter=had_fm)
    path.write_bytes(updated.encode("utf-8"))


def pipeline_tag_of_readme(path: Path) -> Optional[str]:
    """Read ``pipeline_tag`` from a local README.md's YAML frontmatter, or None."""
    try:
        raw = path.read_bytes().decode("utf-8")
    except OSError:
        return None
    meta, *_ = _split_frontmatter(raw)
    tag = meta.get("pipeline_tag")
    return tag.strip() if isinstance(tag, str) and tag.strip() else None


def embed_pipeline_tag_in_readme(path: Path, pipeline_tag: str) -> bool:
    """Write ``pipeline_tag`` into a local README.md's frontmatter; True when it changed."""
    raw = path.read_bytes().decode("utf-8")
    meta, body, nl, after, bom, had_fm = _split_frontmatter(raw)
    if meta.get("pipeline_tag") == pipeline_tag:
        return False
    meta["pipeline_tag"] = pipeline_tag
    updated = _render_frontmatter(meta, body, nl=nl, after=after, bom=bom, had_frontmatter=had_fm)
    path.write_bytes(updated.encode("utf-8"))
    return True


def remove_summary_from_readme(path: Path) -> bool:
    """Remove ``tt_model_summary`` from a local README.md in place. Returns True if removed."""
    try:
        raw = path.read_bytes().decode("utf-8")
    except OSError:
        return False
    meta, body, nl, after, bom, had_fm = _split_frontmatter(raw)
    if TT_MODEL_SUMMARY_KEY not in meta:
        return False
    del meta[TT_MODEL_SUMMARY_KEY]
    updated = _render_frontmatter(meta, body, nl=nl, after=after, bom=bom, had_frontmatter=had_fm)
    path.write_bytes(updated.encode("utf-8"))
    return True


def _download_remote_readme(api, repo_id: str, revision: Optional[str]) -> Optional[str]:
    """Download ``README.md`` explicitly from the Hub (never a local path of the same name).

    Returns raw UTF-8 text, or ``None`` ONLY when the Hub confirms ``README.md`` is absent.
    ``LocalEntryNotFoundError`` (offline/cache miss) and all other Hub errors raise.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    dl = getattr(api, "hf_hub_download", hf_hub_download)
    kwargs: dict = {
        "repo_id": repo_id,
        "filename": "README.md",
        "repo_type": _REPO_TYPE,
        "revision": revision,
    }
    if revision is None:
        kwargs["force_download"] = True
    try:
        local = dl(**kwargs)
    except LocalEntryNotFoundError:
        raise
    except EntryNotFoundError:
        return None
    return Path(local).read_bytes().decode("utf-8")


def _edit_remote_readme(repo_id: str, mutate, *, commit_message: str) -> bool:
    """Read README.md at live head SHA, mutate frontmatter in place, upload with parent_commit.

    Never touches local files matching ``repo_id``, never round-trips unrelated metadata
    through ``ModelCardData`` (which can corrupt ``model-index``), never starts a blank card
    on transient read failures, and retries once on HTTP 412 concurrent-commit conflict.
    """
    api = _api()
    for attempt in range(2):
        info = api.model_info(repo_id)
        sha = getattr(info, "sha", None)
        raw = _download_remote_readme(api, repo_id, sha)
        meta, body, nl, after, bom, had_fm = _split_frontmatter(raw or "")
        changed = mutate(meta, raw is None)
        if not changed:
            return False
        updated = _render_frontmatter(
            meta, body, nl=nl, after=after, bom=bom, had_frontmatter=had_fm
        )
        try:
            api.upload_file(
                path_or_fileobj=updated.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type=_REPO_TYPE,
                commit_message=commit_message,
                parent_commit=sha,
            )
            return True
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 412 and attempt == 0:
                continue
            raise
    return False


def _existing_tags(meta: dict) -> set[str]:
    raw_tags = meta.get("tags")
    if isinstance(raw_tags, str):
        return {raw_tags}
    return {str(t) for t in (raw_tags or [])}


def tag_repo(repo_id: str, tags: List[str], *, summary: Optional[str] = None,
             pipeline_tag: Optional[str] = None) -> bool:
    """Write metadata tags (and optional summary / pipeline_tag) to a repo's model card frontmatter.

    Mutates only ``tags`` (and ``tt_model_summary`` / ``pipeline_tag`` when given) in raw YAML
    frontmatter so unrelated fields — ``license``, ``model-index``, etc. — survive intact.
    Transient read failures raise instead of overwriting an existing README with an empty one.
    """
    text = normalize_summary(summary)

    def _mutate(meta: dict, _missing: bool) -> bool:
        existing = _existing_tags(meta)
        summary_same = not text or meta.get(TT_MODEL_SUMMARY_KEY) == text
        task_same = not pipeline_tag or meta.get("pipeline_tag") == pipeline_tag
        if set(tags) <= existing and summary_same and task_same:
            return False
        meta["tags"] = sorted(existing | set(tags))
        if text:
            meta[TT_MODEL_SUMMARY_KEY] = text
        if pipeline_tag:
            meta["pipeline_tag"] = pipeline_tag
        return True

    return _edit_remote_readme(repo_id, _mutate, commit_message="Update model card metadata")


def set_catalog_listing(repo_id: str, listed: bool) -> bool:
    """Add or remove the community-catalog tag on a repo's model card.

    Returns True if the card was updated, False when the tag was already in the wanted state
    (nothing is uploaded).

    Listing is a deliberate opt-in, separate from ``push``: the web catalog shows only
    repos carrying ``TT_MODEL_CATALOG_TAG``. Removing it delists the repo from the
    catalog on the next crawl (the repo and its content are untouched — tt-model only
    ever flips a pointer tag; the repo stays under its owner's governance).
    """
    def _mutate(meta: dict, missing: bool) -> bool:
        tags = _existing_tags(meta)
        if listed:
            if TT_MODEL_CATALOG_TAG in tags:
                return False
            tags.add(TT_MODEL_CATALOG_TAG)
            meta["tags"] = sorted(tags)
            return True
        if missing or TT_MODEL_CATALOG_TAG not in tags:
            return False
        tags.discard(TT_MODEL_CATALOG_TAG)
        meta["tags"] = sorted(tags)
        return True

    return _edit_remote_readme(
        repo_id,
        _mutate,
        commit_message="List in community catalog" if listed else "Remove from community catalog",
    )


def read_summary(repo_id: str) -> Optional[str]:
    """Read the repo's current summary, or None if unset. Raises on Hub errors."""
    info = _api().model_info(repo_id)
    return summary_of_card_data(getattr(info, "card_data", None))


def read_summary_if_exists(repo_id: str) -> Optional[str]:
    """Read the repo's live summary, or None only when the repo or summary is absent.

    Raises on transient/network/auth errors so a re-push never mistakes an unreachable Hub
    for "no summary" and silently erases an existing blurb.
    """
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        return read_summary(repo_id)
    except RepositoryNotFoundError:
        return None


def set_summary(repo_id: str, summary: Optional[str]) -> bool:
    """Set (or clear) the short one-line summary shown next to a bundle in ``search``.

    Edits only ``tt_model_summary`` in raw YAML frontmatter at the live head commit SHA.
    Returns True if the card was updated, False when the summary is already as requested.
    """
    text = normalize_summary(summary)

    def _mutate(meta: dict, missing: bool) -> bool:
        if text:
            if meta.get(TT_MODEL_SUMMARY_KEY) == text:
                return False
            meta[TT_MODEL_SUMMARY_KEY] = text
            return True
        if missing or TT_MODEL_SUMMARY_KEY not in meta:
            return False
        del meta[TT_MODEL_SUMMARY_KEY]
        return True

    return _edit_remote_readme(
        repo_id,
        _mutate,
        commit_message="Update search summary" if text else "Clear search summary",
    )


def is_private(repo_id: str) -> bool:
    """Report whether a repo is private (a listed catalog entry must be public)."""
    info = _api().model_info(repo_id)
    return bool(getattr(info, "private", False))


def is_listed(repo_id: str) -> bool:
    """Is this repo currently in the community catalog (carries ``TT_MODEL_CATALOG_TAG``)?

    Reads the LIVE tags. Deliberately total: any failure — the repo does not exist yet (a
    first push), the Hub is unreachable, the repo is gated — reports ``False``, so a caller
    that uses this to decide whether to PRESERVE a listing never blocks a push and never
    "restores" a listing that was never there.
    """
    try:
        tags = getattr(_api().model_info(repo_id), "tags", None) or []
        return TT_MODEL_CATALOG_TAG in tags
    except Exception:  # noqa: BLE001 — advisory only; absent/offline/gated all mean "not listed"
        return False


@dataclass(frozen=True)
class RepoState:
    """What one ``model_info`` call says about a repo: its tags, visibility and head sha."""

    tags: List[str]
    private: bool
    sha: Optional[str]
    # The Hub's own spelling of the id. The caller typed one on the command line and
    # casing is not significant there, but a verified copy records this for humans to read
    # and for a later drift check to display, so record what the repo is actually called
    # rather than what the reviewer happened to type.
    repo_id: Optional[str] = None


def repo_state(repo_id: str) -> RepoState:
    """Tags, visibility and head sha in ONE round trip — and it RAISES.

    For a decision, not a description. ``is_listed`` fails to ``False`` by design, which
    is right when the question is "should I preserve a tag across this push" and wrong
    when the question is "may this repo be verified": a network blip would then read
    as "not listed" and produce a confident, false refusal. Callers wrap this in the
    CLI's ``_hub`` so a failure renders as a diagnosis card instead.
    """
    info = _api().model_info(repo_id)
    return RepoState(
        tags=list(getattr(info, "tags", None) or []),
        private=bool(getattr(info, "private", False)),
        sha=getattr(info, "sha", None),
        repo_id=getattr(info, "id", None),
    )


# Card frontmatter keys `verify` writes onto a copy. tt-cli reads the source key to link
# a verified copy to its original, so renaming one here silently drops that link with no
# error anywhere. The weekly pin-bump checklist in tt-cli asks the reviewer to diff these.
VERIFIED_SOURCE_KEY = "tt_verified_source"
VERIFIED_REVISION_KEY = "tt_verified_revision"
VERIFIED_BY_KEY = "tt_verified_by"
VERIFIED_AT_KEY = "tt_verified_at"
_VERIFIED_KEYS = (VERIFIED_SOURCE_KEY, VERIFIED_REVISION_KEY, VERIFIED_BY_KEY, VERIFIED_AT_KEY)

# Markers bracketing the attribution block in a reviewed copy's card body. They render as
# nothing on the Hub and make the block findable, so re-recording a review REPLACES it
# rather than stacking a second one — `verify` on an already-copied source resumes by
# calling `annotate_review` again, every time.
ATTRIBUTION_MARKER = "tt-verified-attribution"
_ATTRIBUTION_RE = re.compile(
    rf"<!-- {ATTRIBUTION_MARKER} -->.*?<!-- /{ATTRIBUTION_MARKER} -->\s*", re.DOTALL
)


def duplicate_into_org(source_repo_id: str, target_repo_id: str) -> str:
    """Server-side copy of a bundle into the Tenstorrent org. Returns the new repo URL.

    ``duplicate_repo`` copies git history and LFS objects on the Hub itself, with no
    local download/upload — so verifying a multi-GB bundle is one request that moves
    no data. The copy is PRIVATE, whatever the source's visibility: it carries the
    source's catalog tag, and tt-cli counts anything in the org as verified, so a public
    copy would show as verified before its review is recorded. The caller makes it
    public as the last step. ``exist_ok=False`` so an existing target is an error the
    caller diagnoses rather than an overwrite of someone else's reviewed copy.

    Nothing is written to the source: an author's repo is never touched by a review.
    """
    url = _api().duplicate_repo(
        from_id=source_repo_id,
        to_id=target_repo_id,
        repo_type=_REPO_TYPE,
        private=True,
        exist_ok=False,
    )
    return str(url)


def _file_tree(repo_id: str, revision: Optional[str]) -> dict:
    """Every file in the repo at ``revision``, as path -> (git blob id, LFS sha256)."""
    entries = _api().list_repo_tree(
        repo_id, revision=revision, recursive=True, repo_type=_REPO_TYPE
    )
    tree = {}
    for e in entries:
        if getattr(e, "blob_id", None) is None:  # a folder
            continue
        lfs = getattr(e, "lfs", None)
        tree[e.path] = (e.blob_id, getattr(lfs, "sha256", None) if lfs else None)
    return tree


def is_copy_of(repo_id: str, source_repo_id: str, source_sha: str) -> bool:
    """Whether ``repo_id`` holds exactly the files of ``source_repo_id`` at ``source_sha``.

    Lets ``verify`` recognise its own unfinished copy, which has no review record yet.
    ``duplicate_repo`` does not keep the source's history (the copy starts with one new
    "Duplicate from" commit), but it does keep every file byte for byte, so the git blob
    ids and LFS hashes match the source at the revision copied. A copy of an older
    revision does not match, which is the point: finishing it would record a revision it
    does not contain. Compares listings only; nothing is downloaded.

    Only meaningful before the review is recorded, since recording it rewrites the card.

    Raises on Hub errors, like :func:`read_review`: "could not check" must not read as
    "not ours" (a refusal) any more than as "ours".
    """
    copy = _file_tree(repo_id, None)
    return bool(copy) and copy == _file_tree(source_repo_id, source_sha)


def read_review(repo_id: str) -> Optional[dict]:
    """The review keys on a repo's card, or None when it carries no card at all.

    Used to tell "this copy records the bundle I am about to verify" (a resumable
    half-finished run) from "this copy records a different bundle" (a name collision that
    must not be overwritten). Raises on anything other than a missing card, so a
    transient read failure can never be mistaken for "no review recorded".
    """
    from huggingface_hub import ModelCard
    from huggingface_hub.utils import EntryNotFoundError

    try:
        card = ModelCard.load(repo_id)
    except EntryNotFoundError:
        return None
    return {k: getattr(card.data, k, None) for k in _VERIFIED_KEYS}


def _attribution_block(
    source: str, revision: Optional[str], reviewer: str, reviewed_at: str
) -> str:
    """The credit line that OPENS a reviewed copy's card.

    It leads with the community author, and it goes at the top, because that is the whole
    bargain: the copy earns the Tenstorrent org's traffic, so the person whose work it is
    is the first thing a reader sees rather than a footnote under the fold.
    """
    owner = source.split("/", 1)[0]
    at = f" at `{revision[:9]}`" if revision else ""
    # "that revision" has no antecedent when the Hub reported no sha.
    snapshot = "a snapshot of that revision" if revision else "a point-in-time snapshot"
    return (
        f"<!-- {ATTRIBUTION_MARKER} -->\n"
        f"> **Published by [{owner}](https://huggingface.co/{owner})** as "
        f"[`{source}`](https://huggingface.co/{source}).\n"
        f"> Tenstorrent reviewed it{at} ({reviewer}, {reviewed_at[:10]}) and copied it here. "
        f"This is {snapshot} — later commits to the original are not covered by this "
        "review.\n"
        f"<!-- /{ATTRIBUTION_MARKER} -->\n\n"
    )


def annotate_review(
    repo_id: str,
    *,
    source: str,
    revision: Optional[str],
    reviewer: str,
    reviewed_at: str,
) -> None:
    """Record the review on the copy's card: frontmatter keys plus an attribution line.

    The record lives in the artifact rather than in a side index, so it cannot drift out
    of step with what it describes, and tt-cli reads the source key straight off the
    listing response.

    The attribution block is PREPENDED, not appended: the team agreed the community
    author is credited in the card's top line. It is also replaced rather than added to,
    so the resume path (re-running ``verify`` on a source already copied) re-records
    the review instead of stacking a second credit under the first.

    ``card.data`` is mutated in place for the reason :func:`tag_repo` documents: building
    a fresh block drops every other frontmatter field the author set (``license``,
    ``pipeline_tag``, ``base_model``). Unlike ``tag_repo`` there is deliberately no
    "start from an empty card" fallback — this writes the BODY as well, and a transient
    read failure must not replace a real README with an empty one. A copy always has the
    card it was duplicated with, so a missing card here means something is wrong.
    """
    from huggingface_hub import ModelCard

    card = ModelCard.load(repo_id)  # raises; the CLI renders it as a diagnosis card
    setattr(card.data, VERIFIED_SOURCE_KEY, source)
    setattr(card.data, VERIFIED_REVISION_KEY, revision)
    setattr(card.data, VERIFIED_BY_KEY, reviewer)
    setattr(card.data, VERIFIED_AT_KEY, reviewed_at)
    body = _ATTRIBUTION_RE.sub("", card.text).lstrip()
    card.text = _attribution_block(source, revision, reviewer, reviewed_at) + body
    card.push_to_hub(repo_id, repo_type=_REPO_TYPE)


def is_private_safe(repo_id: str) -> Optional[bool]:
    """``is_private`` that answers ``None`` instead of raising when the Hub won't say.

    Visibility reporting must never be the thing that fails a push, so callers that only
    want to *describe* the current state (``push``) use this; callers that need a real
    answer to make a decision (``publish``) use :func:`is_private` and let it raise.
    """
    try:
        return is_private(repo_id)
    except Exception:  # noqa: BLE001 — network/permission/404: "unknown", not fatal
        return None


def latest_revision(repo_id: str, revision: Optional[str] = None,
                    timeout: Optional[float] = 3.0) -> Optional[str]:
    """Best-effort commit sha for the repo at ``revision`` (default: the default-branch tip).

    ``serve`` uses this to tell an installed bundle apart from a newer published one, and
    ``pull``/install resolves it BEFORE the download so the recorded sha is exactly what was
    fetched. Returns None when the Hub can't be reached or the repo/revision isn't found — an
    update check (or recording one) must never be the thing that fails a serve or an install.

    ``timeout`` bounds the request (default 3s): a half-open network must not hang the serve
    on a check that is only advisory. ``None`` waits indefinitely (the resolve-before-download
    caller passes a longer bound, since there it is load-bearing, not advisory).
    """
    try:
        return getattr(_api().model_info(repo_id, revision=revision, timeout=timeout), "sha", None)
    except Exception:  # noqa: BLE001 — offline / 404 / timeout / permission: "unknown", never fatal
        return None


def download_bundle(repo_id: str, revision: Optional[str], dest: Optional[str] = None) -> Path:
    """Snapshot-download a bundle and return the local snapshot path.

    HF's own tqdm/xet bars are diverted into our activity row (see ``progress_bridge``) so
    only one writer ever owns the terminal.
    """
    from huggingface_hub import snapshot_download

    with progress_bridge(f"Downloading {repo_id}") as tqdm_class:
        path = snapshot_download(
            repo_id=repo_id, repo_type=_REPO_TYPE, revision=revision, local_dir=dest,
            tqdm_class=tqdm_class,
        )
    return Path(path)


def fetch_manifest(repo_id: str, revision: Optional[str]) -> Manifest:
    """Download just the manifest file and parse it (used by ``info``)."""
    from huggingface_hub import hf_hub_download

    with progress_bridge(f"Fetching manifest for {repo_id}"):
        path = hf_hub_download(
            repo_id=repo_id, repo_type=_REPO_TYPE, filename=MANIFEST_NAME, revision=revision
        )
    return Manifest.from_json(Path(path).read_text())


def search(
    query: str,
    limit: int = 50,
    catalog_only: bool = False,
    tags: Optional[List[str]] = None,
) -> List[dict]:
    """List tt-model cache repos matching a query, newest first.

    ``catalog_only`` restricts to repos opted into the community catalog (the same set the
    web frontend shows) rather than every pushed cache bundle. ``tags`` are additional repo
    tags ANDed with the base tag — e.g. an ``arch`` (``blackhole``) or a v4 ``target``
    (``p150x4``) written by ``push`` — so a consumer can ask "what runs on my box".
    """
    api = _api()
    base = TT_MODEL_CATALOG_TAG if catalog_only else TT_MODEL_TAG
    # list_models ANDs a list of filter tags; a lone string works too.
    filter_tags = [base] + [t for t in (tags or []) if t]
    results = api.list_models(
        filter=filter_tags if len(filter_tags) > 1 else base,
        search=query or None,
        # Newest first, explicitly: the Hub's default order is by trending, so a repo
        # pushed a minute ago lands below `limit` and the person who pushed it cannot
        # find it.
        sort="lastModified",
        # Pull the card metadata so the per-repo summary rides along with this one listing
        # call rather than a fetch per result.
        cardData=True,
        limit=limit,
    )
    out: List[dict] = []
    for m in results:
        out.append(
            {
                "id": getattr(m, "id", None) or getattr(m, "modelId", None),
                "private": getattr(m, "private", None),
                "downloads": getattr(m, "downloads", None),
                "summary": summary_of_card_data(getattr(m, "card_data", None)),
                "last_modified": str(getattr(m, "last_modified", "") or ""),
            }
        )
    return out


# --------------------------------------------------------------------- diagnosis
# Hub failures used to escape as a ~60-line Rich traceback (`tt-model pull <404>` and
# `tt-model info <404>` both did). Classification lives here, as a PURE function, so the
# 404/401/403/gated/offline matrix is unit-testable with no network and the CLI can render
# one card instead of a stack.
def _evidence(text: str) -> str:
    """The first line of an exception, minus tracking noise.

    huggingface_hub appends "(Request ID: Root=1-...;...)" to its HTTP errors. That is for
    a support ticket, not for the person reading their terminal, and it crowds out the
    part that matters.
    """
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line.split(" (Request ID:")[0].strip()


def _access_denied(repo_id: str, text: str) -> dict:
    return {
        "cause": "you do not have access",
        "detail": f"The Hub recognised {repo_id} but refused it for this token — it is gated, "
                  "or the token is missing, expired, or lacks read scope.",
        "evidence": _evidence(text),
        "actions": ["tt-model login", f"accept the terms at https://huggingface.co/{repo_id}"],
    }


def _not_found(repo_id: str, text: str, *, weights: bool = False) -> dict:
    if weights:
        # A WEIGHTS 404 is a different situation from a bundle 404, and the bundle wording
        # is actively wrong here on both halves. "Either the id is wrong" invites the user
        # to correct something they never typed — the weights id is the package AUTHOR's
        # pin, read out of the manifest — so a 404 means the pin went stale (renamed or
        # removed since publication), not that they mistyped. And `tt-model search` ANDs
        # the TT_MODEL_TAG into every query, so it lists tt-model bundles only and can
        # never return a plain weights repo: offering it here is advice guaranteed to
        # come back empty.
        return {
            "cause": "no such weights repo, or no access",
            "detail": f"The Hub returned 404 for {repo_id}. That id is the package author's pin, "
                      "not something you typed — so either it was renamed or removed since this "
                      "package was published, or it is private and your token cannot see it.",
            "evidence": _evidence(text),
            "actions": [f"open https://huggingface.co/{repo_id}   # does it still exist?",
                        "tt-model login                     # if it is private",
                        "otherwise the package's pin is stale — tell its author"],
        }
    return {
        "cause": "no such bundle, or no access",
        "detail": f"The Hub returned 404 for {repo_id}. Either the id is wrong, or the repo is "
                  "private and your token cannot see it — the Hub reports both the same way.",
        "evidence": _evidence(text),
        "actions": [f"tt-model search {repo_id.split('/')[-1]}   # find the right id",
                    "tt-model login                     # if it is private"],
    }


def classify_repo_id(repo_id: str) -> Optional[dict]:
    """A card for an id that cannot name a bundle, or None when the shape is fine.

    Every bundle is one Hub repo named ``namespace/name``. A bare ``kabadoo`` is asked of
    the Hub as a canonical (namespace-less) model id, which can only ever 404 — so rather
    than make the round trip and then hedge ("no such bundle, or no access"), say the
    definite thing. Pure, like :func:`classify_hub_error`, so the wording is testable.
    Callers must try their LOCAL resolutions (a manifest path, an installed record) first;
    this only judges what would be sent to the Hub.
    """
    if "/" in repo_id:
        return None
    return {
        "cause": "not a repo id",
        "detail": f"{repo_id} names no namespace. A bundle is a Hub repo written as "
                  "namespace/name (for example tenstorrent/llama-3.1-8b).",
        "evidence": "",
        "actions": [f"tt-model search {repo_id}      # find the right id",
                    "tt-model search --catalog    # bundles published for tt-model"],
    }


def classify_hub_error(exc: BaseException, repo_id: str, *, weights: bool = False) -> dict:
    """Map a huggingface_hub exception to ``{cause, detail, evidence, actions}``.

    Pure: exception in, dict out. Keys match what ``console.failure_card`` renders.

    The 404 wording is deliberately two-sided. The Hub answers 404 for *both* "no such
    repo" and "private repo you cannot see" — it will not distinguish them for an
    unauthorised caller — so asserting "it does not exist" would be a guess that sends
    the user down the wrong path half the time.

    ``weights=True`` says ``repo_id`` names the model WEIGHTS rather than a tt-model
    bundle. Same failure taxonomy, different subject: the consumer never typed a weights
    id (it is the author's pin), a weights repo is not expected to carry a manifest, and
    ``tt-model search`` cannot find one. Leaving that unsaid is how bundle-shaped advice
    ends up in front of someone whose bundle downloaded perfectly.

    Branches are ordered by the strongest evidence available: exception class first
    (``GatedRepoError``, ``EntryNotFoundError``), then status code, then message text last.
    A status code alone can't tell a missing repo from a missing file — both 404 — which is
    why ``EntryNotFoundError`` is checked before the 404 branch below rather than after it.

    Class checks use ``isinstance``, never the class NAME. huggingface_hub raises
    SUBCLASSES for the cases it can be specific about — 1.x answers a missing file with
    ``RemoteEntryNotFoundError`` and a cache miss under offline mode with
    ``LocalEntryNotFoundError``, both deriving from ``EntryNotFoundError`` — so a name
    comparison stops matching the moment the library gets more precise, with no error
    anywhere: the branch simply falls through to the repo-level 404 and tells the user
    their repo does not exist when only one file inside it is missing.
    """
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    subject = "weights repo" if weights else "bundle"
    name = type(exc).__name__
    text = str(exc)
    low = text.lower()
    status = getattr(getattr(exc, "response", None), "status_code", None)

    # Offline / DNS / TLS beats everything: an unreachable Hub also can't confirm a repo,
    # and "you are offline" is the more useful half of that pair.
    # LocalEntryNotFoundError first, and it must stay first: it is also an
    # EntryNotFoundError, so the missing-file branch below would otherwise claim an
    # offline read is a repo with no manifest.
    if (isinstance(exc, LocalEntryNotFoundError) or name == "OfflineModeIsEnabled"
            or any(k in low for k in ("no such host", "dial tcp", "i/o timeout",
                                      "tls handshake", "connection refused",
                                      "connection error", "max retries exceeded",
                                      "temporary failure in name resolution"))):
        return {
            "cause": "cannot reach the Hub",
            "detail": "The request never got a response — this looks like a network or DNS problem, "
                      f"not a missing {subject}.",
            "evidence": _evidence(text),
            "actions": ["check your connection, then re-run",
                        "HF_HUB_OFFLINE=1 tt-model list   # what is already installed"],
        }

    # Gated is decided by the exception TYPE, never by the word "gated" in the message:
    # since huggingface_hub 1.27 every Repository-Not-Found message ends with "If you are
    # trying to access a private or gated repo, make sure you are authenticated", so a
    # substring match turned every typo into "the Hub recognised X but refused it".
    if name == "GatedRepoError":
        return _access_denied(repo_id, text)

    # Before the repo-level 404 check below: a missing FILE answers 404 too, and
    # EntryNotFoundError carries that same status code. Checking status == 404 first would
    # render "this repo ships no manifest" as "no such repo, or no access" — the type is
    # the only thing that tells the two apart. Bundles only: a weights repo is never
    # expected to carry a manifest, so for weights this is left to the 404 branch below.
    if not weights and (isinstance(exc, EntryNotFoundError) or MANIFEST_NAME in text):
        return {
            "cause": "not a tt-model bundle",
            "detail": f"The repo exists but has no {MANIFEST_NAME}, so there is nothing for tt-model "
                      "to install.",
            "evidence": _evidence(text),
            "actions": ["tt-model search --catalog     # bundles published for tt-model"],
        }

    # RepositoryNotFoundError before the status checks: the Hub answers an unauthenticated
    # caller with 401 for a repo that simply does not exist, and the type is the honest signal.
    if name == "RepositoryNotFoundError" or status == 404:
        return _not_found(repo_id, text, weights=weights)

    # A bare 401 that huggingface_hub did NOT fold into RepositoryNotFoundError above is a
    # credentials problem ("Invalid credentials in Authorization header"), not a gate. This
    # used to share the gated card's "accept the terms at <repo url>" action — which sends
    # someone with an expired or missing token to go click a button that was never the
    # problem, since there is no gate to accept here at all.
    if status == 401:
        return {
            "cause": "your token was rejected",
            "detail": f"The Hub refused this request for {repo_id} with 401. The token is missing, "
                      "expired, or lacks read scope — this is about credentials, not about the "
                      "repo's terms.",
            "evidence": _evidence(text),
            "actions": ["tt-model login", "hf auth whoami   # who the Hub thinks you are"],
        }

    if status == 403:
        return {
            "cause": "not authorised",
            "detail": f"The Hub rejected this token for {repo_id}. It may lack read scope, or the "
                      "repo's terms may not be accepted for your account.",
            "evidence": _evidence(text),
            "actions": ["tt-model login", f"open https://huggingface.co/{repo_id}"],
        }

    if "not found" in low:
        return _not_found(repo_id, text, weights=weights)

    return {
        "cause": "the Hub request failed",
        "detail": f"{name} while talking to the Hugging Face Hub about {repo_id}.",
        "evidence": _evidence(text),
        "actions": ["re-run with --verbose for the full traceback"],
    }


def classify_write_error(exc: BaseException, repo_id: str, *, logged_in: bool) -> dict:
    """``classify_hub_error`` for a write to ``repo_id`` (its model card or settings).

    The read wording blames read scope or a mistyped id; a failed write is usually a
    missing login or no write access, so say that instead.
    """
    from huggingface_hub.utils import RepositoryNotFoundError

    status = getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc)
    if not logged_in and (status in (401, 403, 404) or isinstance(exc, RepositoryNotFoundError)):
        return {
            "cause": "you are not logged in",
            "detail": f"Changing {repo_id} needs a Hugging Face login with write access, "
                      "and there is no token on this machine.",
            "evidence": _evidence(text),
            "actions": ["tt-model login   # with a write token"],
        }
    if status == 401:
        return {
            "cause": "your token was rejected",
            "detail": f"The Hub refused this token for {repo_id} with 401. It is expired or "
                      "invalid.",
            "evidence": _evidence(text),
            "actions": ["tt-model login   # with a write token",
                        "hf auth whoami   # who the Hub thinks you are"],
        }
    if status == 403:
        return {
            "cause": f"you do not have write access to {repo_id}",
            "detail": f"The Hub refused to change {repo_id} for this account. The token may be "
                      "read-only, or the repo belongs to a user or org you cannot write to.",
            "evidence": _evidence(text),
            "actions": ["hf auth whoami   # the token's account, orgs and role",
                        "tt-model login   # with a write token for that namespace"],
        }
    return classify_hub_error(exc, repo_id)


def classify_copy_error(exc: BaseException, source: str, target: str) -> dict:
    """``classify_hub_error`` for ``duplicate_into_org``: a 403 is the target org refusing.

    ``verify`` has already read the source as public, so a 403 cannot be about reading it.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 403:
        org = target.split("/", 1)[0]
        return {
            "cause": f"cannot write to {org}",
            "detail": f"This token cannot create repos in the {org} org. Verifying needs a "
                      f"write token from a member of {org} with write access.",
            "evidence": _evidence(str(exc)),
            "actions": ["hf auth whoami   # the token's orgs and role",
                        f"tt-model login   # with a write token for {org}"],
        }
    return classify_hub_error(exc, source)


# ----------------------------------------------------------------- progress bridge
# huggingface_hub writes its own tqdm bars, and hf_xet writes more ("Download complete",
# "Reconstruction complete"). With our spinner or a `secho` also writing, two processes
# fought for one terminal row: bars and status text interleaved mid-line, and unterminated
# bar output survived the process and painted over the next shell prompt — at which point
# leftover bytes were handed to bash as commands. So the CLI takes sole ownership of the
# row: HF's writers are silenced and their byte counts are re-reported through our own
# activity line.
class _Sink:
    """Where the real tqdm writes its bars. Nobody reads it."""

    def write(self, *a, **k):
        return 0

    def flush(self, *a, **k):
        pass

    def isatty(self):
        return False


class _ActivityTqdm(_tqdm):
    """A REAL tqdm whose output goes to ``console.activity`` instead of the terminal.

    This subclasses tqdm rather than imitating it, and that is the whole point. The
    previous stand-in reimplemented the slice of tqdm that huggingface_hub appeared to
    use, and hub kept reaching for more of it — first ``get_lock``/``set_lock`` (via
    ``tqdm.contrib.concurrent.thread_map``), then the wrapped-iterable protocol, then
    ``format_dict`` (via the xet progress reporter). Each was an AttributeError in a
    consumer's download, and the next hub release would have found another: the reporter
    also touches ``format_desc``, ``bytes_completed``, ``total_transfer_bytes`` and more.

    Subclassing makes that class of bug structurally impossible — every attribute exists
    and stays correct, because it IS tqdm. The only thing overridden is where the display
    goes: tqdm renders into a sink, and ``display()`` updates our one activity line.
    """

    label = "Working"
    _live = {}  # id -> (n, total), so concurrent file bars can be summed

    def __init__(self, *args, **kwargs):
        # tqdm still does all its bookkeeping; it just renders somewhere nobody looks.
        kwargs["file"] = _Sink()
        kwargs["disable"] = False
        kwargs.setdefault("leave", False)
        # Set BEFORE super().__init__: tqdm calls display() from its constructor, so an
        # attribute the override reads must already exist.
        #
        # Only byte-denominated bars are worth aggregating; a "Fetching 5 files" bar has a
        # different unit and would corrupt the byte total.
        self._bytes = kwargs.get("unit") in ("B", "iB")
        super().__init__(*args, **kwargs)
        if self._bytes:
            self._publish()

    # -- the only behaviour we change -------------------------------------------------
    def display(self, *args, **kwargs):
        if getattr(self, "_bytes", False):
            self._publish()
        return True

    def update(self, n=1):
        # Publish on every update rather than leaving it to display(), which tqdm
        # throttles by mininterval — the activity line would then sit still through a
        # burst of fast chunks, which is exactly when a download looks hung.
        r = super().update(n)
        if self._bytes:
            self._publish()
        return r

    def close(self):
        # Stop publishing BEFORE closing: tqdm.close() calls display() one last time,
        # which would re-add this bar to the aggregate immediately after it was removed.
        self._bytes = False
        super().close()
        _ActivityTqdm._live.pop(id(self), None)

    # -- our own aggregation ----------------------------------------------------------
    def _publish(self):
        _ActivityTqdm._live[id(self)] = (self.n, self.total or 0)
        self._render()

    # tqdm.contrib.concurrent.thread_map's ensure_lock() calls tqdm_class.get_lock()/set_lock()
    # (and `del tqdm_class._lock`) whenever more than one file downloads concurrently --
    # snapshot_download hits this on every multi-file bundle. These must set/read the lock on
    # THIS class (mirroring tqdm.std.tqdm's own implementation) -- delegating to the real tqdm
    # class instead stores the lock there, so ensure_lock's cleanup `del tqdm_class._lock`
    # fails because _ActivityTqdm itself never got the attribute.
    #
    # The membership test is `cls.__dict__`, NOT hasattr: this class subclasses tqdm, and
    # hasattr is inheritance-aware — once anything has used the real tqdm, hasattr finds
    # ITS _lock, returns it, and installs nothing here, which is the very failure the
    # comment above describes. tqdm's own implementation can use hasattr because it is the
    # base class; a subclass cannot.
    @classmethod
    def get_lock(cls):
        if "_lock" not in cls.__dict__:
            import tqdm

            cls._lock = tqdm.std.TqdmDefaultWriteLock()
        return cls._lock

    @classmethod
    def set_lock(cls, lock):
        cls._lock = lock

    @classmethod
    def _render(cls):
        done = sum(n for n, _ in cls._live.values())
        if not done:
            return
        from . import console

        console.activity.set(f"{cls.label}  {console.fmt_bytes(done)}")


def progress_bridge(label: str):
    """Silence HF/xet progress writers and route their byte counts to the activity row.

    Returns a ``tqdm_class`` to hand to ``snapshot_download``. Use as a context manager so
    the bars are restored on every exit path — leaving them disabled would silently strip
    progress from anything else in the process.
    """
    import contextlib

    from huggingface_hub.utils import disable_progress_bars, enable_progress_bars

    from . import console

    @contextlib.contextmanager
    def _ctx():
        _ActivityTqdm.label = label
        _ActivityTqdm._live.clear()
        disable_progress_bars()
        console.activity.start(label)
        try:
            yield _ActivityTqdm
        finally:
            console.activity.stop()
            enable_progress_bars()
            _ActivityTqdm._live.clear()

    return _ctx()


# ------------------------------------------------------------------- Hub log records
class _NoteHandler(logging.Handler):
    """huggingface_hub's warnings as notes. Its own handler writes them raw to the stderr it
    saw at import, onto the spinner's row and past ``step()``'s capture."""

    def emit(self, record):
        from . import console

        text = record.getMessage()
        if "unauthenticated requests" in text:  # the Hub's warning on an anonymous download
            text = ("downloading from Hugging Face without a token, so the Hub's lower rate "
                    "limits apply; tt-model login (or HF_TOKEN) raises them")
        console.note(text.removeprefix("Warning: "), marker="!", style="warning", err=True)


def route_hub_logging() -> None:
    """Send huggingface_hub's log records through ``console`` instead of its own handler."""
    from huggingface_hub.utils import logging as _hf_logging  # noqa: F401 -- adds its handler

    root = logging.getLogger("huggingface_hub")
    for h in [h for h in root.handlers if not isinstance(h, _NoteHandler)]:
        root.removeHandler(h)
    if not root.handlers:
        root.addHandler(_NoteHandler())
