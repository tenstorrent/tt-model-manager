# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The container (v5.1) path's command implementations.

These live outside ``cli.py`` on purpose. ``cli.py`` is 2600 lines of v3/v4/v5 flow and
the constraint on this whole path is that none of it changes behaviour; keeping the
container implementations here means ``cli.py`` gains only small dispatch hooks that can
be read in one screen.

Everything user-facing is rendered through :mod:`tt_kernel.console` so the container path
looks like the rest of the tool. The modules underneath (``build``, ``container``,
``oci``, ``launchers``) stay presentation-free.
"""

from __future__ import annotations

import errno
import hashlib
import json
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import MANIFEST_NAME, compat, console, container, hub, localdb, oci
from .boot_progress import BootTracker, diagnose_boot, summarize
from .build import BuildError, build_log_path, finalize, run_build, stage
from .container_manifest import (
    ContainerManifestError,
    PERFORMANCE_COLUMNS,
    card_performance_gaps,
    card_publish_gaps,
    card_retired_notes,
    hardware_chip_count,
)
from .launchers import launcher_for
from .manifest import DEFAULT_PORT, Manifest

PHASES = ["Resolve", "Stage", "Build", "Export"]


class ContainerCliError(RuntimeError):
    """User-facing failure; the caller turns this into an exit code.

    ``diagnosis`` (cause/detail/evidence/actions, from a pure classifier) is set when the
    failure deserves a card rather than one red line; ``str(e)`` stays the full plain-text
    summary so a non-TTY run and the tests see the same facts.
    """

    def __init__(self, message: str, diagnosis: Optional[dict] = None):
        super().__init__(message)
        self.diagnosis = diagnosis


def require_host(*, need_devices: bool):
    """Fail fast on a host that cannot possibly run this, naming the fix.

    Called before anything slow. Each of these checks exists because the unchecked
    failure is late and unrecognisable — most of all the hugepages mount, which surfaces
    as a device-open error ten minutes into a boot.
    """
    reqs = container.preflight(need_devices=need_devices)
    bad = container.preflight_failures(reqs)
    if not bad:
        return reqs
    lines = []
    for r in bad:
        lines.append(f"{r.name}: {r.detail}")
        lines.append(f"  → {r.fix}")
    raise ContainerCliError("\n".join(lines))


# --------------------------------------------------------------------------- package


def card_gap_warning(gaps: List[str]) -> Optional[str]:
    """The one-line warning `package` prints for missing required card sections.

    Pure so the wording — singular/plural and all — is testable without a build.
    """
    if not gaps:
        return None
    return (
        "the model card has no " + " or ".join(f"card.{g}" for g in gaps)
        + " — a catalog listing (`tt-model publish`, `push --publish`) is refused "
        + ("without them" if len(gaps) > 1 else "without it")
    )


def card_performance_warning(gaps: List[str]) -> Optional[str]:
    """The one-line warning `package` prints when an LLM performance table is incomplete."""
    if not gaps:
        return None
    names = [g.upper() if g in ("isl", "osl", "n", "ttft", "e2el") else g for g in gaps]
    if len(gaps) == len(PERFORMANCE_COLUMNS):
        return ("card.performance has no table with the required columns ("
                + ", ".join(names) + "), one row per serving profile")
    return ("card.performance's table has no " + ", ".join(names)
            + " column" + ("s" if len(gaps) > 1 else ""))


def package_container(manifest_path: str, *, out_root: Optional[str] = None) -> Path:
    """``tt-model package --container <manifest.yaml>``.

    A cold build is 2.5-4 hours, so the log's ``tail -f`` command is printed BEFORE the
    wait starts and the build streams under an interrupt guard.
    """
    console.register_phases(PHASES)

    console.phase("Resolve")
    try:
        with console.step("reading the manifest") as st:
            staged = stage(Path(manifest_path), Path(out_root) if out_root else None)
            st.detail(f"{staged.manifest.name} · {staged.manifest.kind}")
    except (ContainerManifestError, BuildError) as e:
        raise ContainerCliError(str(e)) from None

    metal = staged.metal
    base = staged.built.get("base_image")
    if metal is None and isinstance(base, dict):
        cohost = staged.built.get("tt_cohost") or {}
        console.note(f"FROM {base['ref']} · tt-cohost {str(cohost.get('sha', '?'))[:9]}", marker="•")
    else:
        console.note(
            f"tt-metal {(metal.sha or '?')[:9]}"
            + (f" ({metal.branch})" if metal.branch else "")
            + (" (dirty tree — packaged as-is)" if metal.dirty else "")
            + f" · {metal.mode} source",
            marker="•",
        )
    if metal is not None and metal.mode == "local" and metal.pushed is False:
        # Informational, NOT a warning. The target user is a community developer on a
        # local branch or fork; the image carries the whole tree, so nothing ever has
        # to resolve this sha. Saying "push the branch to make provenance verifiable"
        # implied a requirement that does not exist and made a normal situation read
        # like a defect.
        console.note(
            "this commit is on no remote — that is fine, and expected on a local "
            "branch or fork: the image ships the tree itself, so nothing needs to "
            "fetch it. The sha is recorded for reference only.",
            marker="○", style="muted",
        )
    for key in ("vllm", "plugin"):
        pinned = staged.built.get(key)
        if isinstance(pinned, dict):
            console.note(f"{key} pinned to {str(pinned.get('sha'))[:9]}", marker="•")

    # Said now, not at publish time: this is a 2.5-4 hour build, and discovering
    # afterwards that the card is missing the two sections a listing requires means
    # editing the YAML and running all of it again. A warning only — a private or
    # experimental build has every right to skip them.
    warning = card_gap_warning(card_publish_gaps(staged.manifest.card))
    if warning:
        console.note(warning, marker="!", style="warning")
    warning = card_performance_warning(
        card_performance_gaps(staged.manifest.card, staged.manifest.kind))
    if warning:
        console.note(warning, marker="!", style="warning")
    for note in card_retired_notes(staged.manifest.card):
        console.note(f"{note} — update tt-model.yaml before these keys are removed",
                     marker="!", style="warning")

    console.phase("Stage")
    console.note(f"{len(staged.code_tree)} code path(s) → code/", marker="•")
    if staged.code_skipped:
        # Never silent: a file that vanishes on the way into the image otherwise shows up
        # as a ModuleNotFoundError from verify.sh with nothing explaining why.
        shown = ", ".join(staged.code_skipped[:5])
        more = f" (+{len(staged.code_skipped) - 5} more)" if len(staged.code_skipped) > 5 else ""
        console.note(f"skipped by the ignore list: {shown}{more}", marker="○")

    console.phase("Build")
    log_path = build_log_path(staged.manifest.name)
    console.note(f"watch from another terminal:  tail -f {log_path}", marker="→")
    try:
        run_build(staged, echo=console.raw if console.is_verbose() else None)
    except KeyboardInterrupt as e:
        raise ContainerCliError(str(e)) from None
    except BuildError as e:
        raise ContainerCliError(str(e)) from None

    console.phase("Export")
    with console.step("exporting the image as an OCI layout"):
        out = finalize(staged)
    size = sum(p.stat().st_size for p in (out / "image").rglob("*") if p.is_file())
    console.note(f"image/ {console.fmt_bytes(size)} as content-addressed blobs", marker="•")

    console.milestone(f"packaged {staged.manifest.name} → {out}")
    console.note(f"serve it locally:  tt-model serve {out / MANIFEST_NAME}", marker="→")
    console.note(f"publish it:        tt-model push {out}", marker="→")
    return out


# ------------------------------------------------------------------------------ push


def is_package_dir(path: Path) -> Optional[Manifest]:
    """The container manifest in a staged package directory, or None if it is not one."""
    mpath = Path(path) / MANIFEST_NAME
    if not mpath.is_file():
        return None
    try:
        m = Manifest.from_json(mpath.read_text())
    except ValueError:
        return None
    return m if m.is_container else None


# Generated Quickstart command lines, anchored on the command (never the old repo) so every
# push repoints correctly; the fence patterns also cover cards staged by older versions.
_QUICKSTART_CMD = re.compile(
    r"(?m)^(tt model pull |tt serve |tt-model pull  |tt-model serve )(\S+/\S+)"
)
# The generated one-line tt-model path; anchored on its fixed prefix so author prose is safe.
_QUICKSTART_INLINE = re.compile(
    r"(?m)^(Without tt-cli: `tt-model serve )[^\s`]+/[^\s`]+(`\.)$"
)


def _repoint_card_quickstart(readme: Path, new_repo: str) -> bool:
    """Point the card's Quickstart command lines at ``new_repo``; True if the file changed.

    ``render_model_card`` bakes the manifest's repo into those lines at PACKAGE time, before
    any ``push --repo`` override is known, so a push to a different repo would otherwise
    publish a card telling the reader to pull a repo that is not there (issue #109). This
    realigns them with wherever the bytes are actually going.

    It rewrites the generated command lines above; ``card.description`` and an author's
    appended ``card.quickstart`` are prose that may also name a repo, and those are left
    alone. A no-op (the lines already name ``new_repo``, or the card is absent) returns False.
    """
    if not readme.is_file():
        return False
    text = readme.read_text()
    swapped = _QUICKSTART_CMD.sub(lambda mo: mo.group(1) + new_repo, text)
    swapped = _QUICKSTART_INLINE.sub(lambda mo: mo.group(1) + new_repo + mo.group(2), swapped)
    if swapped == text:
        return False
    readme.write_text(swapped)
    return True


def push_container(staged_dir: str, manifest: Manifest, repo_id: str) -> None:
    """Upload a staged container package directory to the Hub.

    The caller owns repo creation and visibility (``_ensure_repo`` in the CLI), so this only
    moves bytes and does not touch the card's tags — ``tag_repo`` would clobber them. It does
    repoint the card's Quickstart to ``repo_id`` when a ``push --repo`` sends the package to a
    repo other than the one it was packaged for, so the published card names where it actually
    lives rather than the authored source (issue #109).
    """
    out = Path(staged_dir)
    image_dir = out / "image"
    spec = manifest.container
    assert spec is not None

    # Rendered at package time with the manifest's repo; realign it with the real target.
    # Anchored on the command, not the old repo, so it is correct on every push — including a
    # plain push after a redirected one, which must restore the canonical repo's own name.
    if _repoint_card_quickstart(out / "README.md", repo_id):
        console.note(f"repointed the card's quickstart to {repo_id}", marker="•")

    if spec.image.is_hub_hosted:
        if not (image_dir / "oci-layout").is_file():
            raise ContainerCliError(
                f"{image_dir} is not an OCI layout — re-run `tt-model package --container`. "
                "(The manifest says the image travels in this repo.)"
            )
        blobs = [p for p in (image_dir / "blobs").rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in blobs)
        console.note(
            f"image/ {console.fmt_bytes(total)} in {len(blobs)} content-addressed blobs — "
            "layers shared with another model on the same tt-metal commit upload once",
            marker="•",
        )
    else:
        console.note(
            f"image lives in {spec.image.registry}; this repo carries only a pointer "
            f"({spec.image.pull_ref}). Push the image there separately.",
            marker="•",
        )

    with console.step(f"uploading to {repo_id}"):
        hub.push_large_folder(repo_id, out)

    console.milestone(f"pushed {repo_id}")
    console.note(f"consumers:  tt-model serve {repo_id}", marker="→")


# ------------------------------------------------------------------------------ pull


def pull_dir(repo_id: str) -> Path:
    """Where a pulled package's manifest is kept, so serve/stop can find it by id."""
    return compat.cache_dir() / "pulled" / repo_id.replace("/", "__")


def _image_is_current(have: Optional[str], want: Optional[str], entry: Optional[dict]) -> bool:
    """Is the image under the tag the one this package records?

    docker's image id is the config digest on the classic store but the manifest digest on
    the containerd store, so ``have == want`` fails on every containerd host for a package
    built on a classic one (and vice versa). The id this daemon gave the image when pull
    loaded it is recorded and accepted too, as long as the package digest is unchanged.
    """
    if have is None:
        return False
    if want is None or have == want:
        return True
    return bool(entry) and entry.get("image_digest") == want \
        and entry.get("image_loaded_id") == have


def pull_container(repo_id: str, revision: Optional[str], manifest: Manifest, *,
                   no_weights: bool = False) -> None:
    """Snapshot the repo, load the image into docker, and put weights in the HOST cache."""
    spec = manifest.container
    assert spec is not None
    # pull only moves bytes: it works on a machine with no card attached
    require_host(need_devices=False)

    ref = container.image_ref(manifest)
    # Compare the image's own digest, never just the tag's presence. A published package
    # records the digest of the image it was built from, so "already loaded" means the
    # SAME image — not merely something under that name. Before tags were derived from the
    # digest a republish could reuse a tag, and a re-pull then skipped the load and served
    # the previous image while reporting success.
    want = spec.image.digest
    have = container.loaded_digest(ref)
    prior = localdb.get(repo_id)
    if want is None:
        # Published before digest identity. Everything still works — the comparison below
        # degrades to the old tag-presence test — but the protection this exists to give is
        # absent, and saying so beats leaving the limitation invisible.
        console.note(
            "this package records no image digest (published before digest identity), so "
            "\"already loaded\" is judged by tag alone; republishing it enables staleness "
            "detection",
            marker="○",
        )
    if _image_is_current(have, want, prior):
        console.note(f"image {ref} already loaded", marker="•")
    elif spec.image.is_hub_hosted:
        if have is not None and want is not None:
            console.note(
                f"{ref} is loaded but is not known to be the image this package records "
                f"({have[7:19]} vs {want[7:19]}) — reloading",
                marker="○",
            )
        with console.step(f"docker load {ref}"):
            with tempfile.TemporaryDirectory() as td:
                snapshot = hub.download_bundle(repo_id, revision, dest=td)
                oci.load(snapshot / "image", expect_tag=ref)
    else:
        # The image lives in a real registry; the repo carried only a pointer.
        argv = container.compose_pull(manifest)
        with console.step(f"docker pull {ref}"):
            container.run_checked(argv)

    dest = pull_dir(repo_id)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / MANIFEST_NAME).write_text(manifest.to_json())
    localdb.record(repo_id, {
        "repo_id": repo_id, "container": True, "image": ref,
        "revision": revision, "manifest": str(dest / MANIFEST_NAME),
        # `list` reads these: without them a container package rendered as
        # "arch=None install=None", which found it but described nothing.
        "arch": manifest.arch,
        "image_digest": spec.image.digest,
        # what THIS daemon calls the image, for _image_is_current on the next pull/serve
        "image_loaded_id": container.loaded_digest(ref),
        "profile": spec.resolved_default(),
        "profiles": spec.profile_names(),
    })

    if not no_weights:
        # The same path serve uses, so the space pre-flight, the completeness check and the
        # out-of-disk policy cannot drift between the two commands. Gated on `no_weights`
        # rather than passing it down: here it means "the user did not ask for weights", so
        # there is nothing to advise them about.
        ensure_weights(manifest, repo_id)

    console.milestone(f"pulled {repo_id}")
    console.note(f"next:  tt-model serve {repo_id}", marker="→")


def _weights_download_failed(ref, exc: BaseException) -> None:
    """Explain a failed weights fetch, without failing the pull.

    Staying non-fatal is correct: the image is already loaded, the HF cache is bind-mounted,
    and the model can fetch its own weights at first boot. But this used to report the
    exception's CLASS NAME and nothing else — "weights not downloaded (GatedRepoError)" — so
    the one case the user can actually fix was the one they were told least about. It named
    neither the repo (which is the author's pin, not something the consumer typed, so they
    have no way to guess it) nor what to do about it, and a gate is resolved by one click on
    a page whose URL we are holding.

    So reuse the same classifier the failure cards use, keyed on the WEIGHTS repo id rather
    than the package id — those are different repos, and the actionable one here is the
    weights. ``weights=True`` because the taxonomy is shared but the subject is not: the
    consumer never typed this id, so bundle advice ("the id is wrong", "tt-model search
    for it") would point them at something they cannot fix and a search that cannot match.
    Rendered as notes rather than a card because the pull has not failed.

    Defensive by design. This runs INSIDE the ``except`` that keeps the fetch non-fatal, so
    anything it raises would convert a warning into a failed pull — the opposite of the
    contract — where the one-line message it replaced could not fail at all. The classifier
    is pure and total, but that is a property to depend on deliberately, not by accident.
    """
    try:
        d = hub.classify_hub_error(exc, ref.repo_id, weights=True)
        console.note(f"weights {ref.repo_id} not downloaded — {d['cause']}: {d['detail']}",
                     marker="⚠", style="warning")
        for action in d.get("actions", ()):
            console.note(action, marker="→")
    except Exception:  # noqa: BLE001
        console.note(f"weights {getattr(ref, 'repo_id', '?')} not downloaded "
                     f"({type(exc).__name__})", marker="⚠", style="warning")
    console.note(
        "the image is loaded, so the model will try to fetch them itself at first boot "
        "(slower, inside the container, and no progress is shown here)",
    )


def _is_out_of_space(exc: BaseException) -> bool:
    """Is this failure a full disk? Checked through the ``__cause__`` chain, because
    huggingface_hub wraps the underlying ``OSError`` before it reaches us."""
    seen = 0
    e: Optional[BaseException] = exc
    while e is not None and seen < 10:
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return True
        e = e.__cause__ or e.__context__
        seen += 1
    return False


def _download_weights(ref, *, tqdm_class=None) -> Path:
    """Fetch the weights into the HOST HF cache, honouring whatever the author pinned.

    A revision is the difference between "the weights that were validated" and "whatever
    the default branch points at today", so it has to reach snapshot_download rather than
    just being recorded in the manifest.
    """
    from huggingface_hub import snapshot_download

    extra = {"tqdm_class": tqdm_class} if tqdm_class is not None else {}
    return Path(snapshot_download(
        repo_id=ref.repo_id,
        revision=ref.revision,
        allow_patterns=ref.allow_patterns,
        ignore_patterns=ref.ignore_patterns,
        **extra,
    ))


def _ensure_default_ref(snapshot: Path) -> None:
    """Give a sha-pinned snapshot a ``refs/main`` pointer when the cache has none.

    ``snapshot_download(revision=<sha>)`` writes ``snapshots/<sha>/`` and nothing under
    ``refs/``: only a branch or tag revision leaves a ref behind. The container then runs
    offline (``HF_HUB_OFFLINE=1``) and names the weights by repo id, and every loader that
    resolves that id through ``snapshot_download`` (vLLM 0.26 does so before it even parses
    its arguments) needs ``refs/main`` to find the snapshot, so it fails with
    ``LocalEntryNotFoundError`` although every byte is on disk. Point ``main`` at the pinned
    sha in that case. An existing ref is left alone: it is somebody else's cache state, and
    which snapshot ``main`` names is not this function's to change.
    """
    snaps = snapshot.parent
    if snaps.name != "snapshots" or not _safe_revision(snapshot.name):
        return
    ref_file = snaps.parent / "refs" / "main"
    if ref_file.exists():
        return
    try:
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        ref_file.write_text(snapshot.name)
    except OSError:
        return


def _cached_locally(ref) -> Optional[Path]:
    """The cached snapshot for this pin, or None when nothing resolves offline.

    Never touches the network. Used only where downloading is forbidden (``--no-weights``,
    ``--local-only``) and as the fallback when the Hub cannot be reached — NOT to decide
    whether a download is needed. That decision belongs to ``snapshot_download`` itself,
    which knows the revision's real file list; anything derived locally is a guess at it.
    """
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(
            repo_id=ref.repo_id,
            revision=ref.revision,
            allow_patterns=ref.allow_patterns,
            ignore_patterns=ref.ignore_patterns,
            local_files_only=True,
        ))
    except Exception:  # noqa: BLE001 — absent, or unresolvable offline
        return None


def has_partial_download(ref) -> bool:
    """Is there a half-fetched blob for this repo in the cache?

    The one thing about completeness that can be known locally without guessing:
    huggingface_hub writes to ``blobs/<sha>.incomplete`` and only links the snapshot name
    once the bytes are all there. It is layout-independent — safetensors, ``.bin``, GGUF,
    single-file alike — and cannot false-positive.

    Deliberately NOT a completeness check. Judging that locally means reconstructing the
    revision's file list from index files and shard-name arithmetic, and every way of doing
    that is wrong for some layout. ``snapshot_download`` has the real list, so on the paths
    where we are allowed to call it we resume unconditionally and let it decide.
    """
    d = container.hub_cache() / f"models--{ref.repo_id.replace('/', '--')}" / "blobs"
    try:
        return any(d.glob("*.incomplete"))
    except OSError:
        return False


def _pinned_weights_env(ref, profile) -> Optional[str]:
    """The serve-env variable that pins a path inside this weights repo's HF cache dir, or None.

    Two kinds of package declare ``weights``. One calls ``from_pretrained`` on the HF id
    inside the container, so a missing or partial host cache only means a slower first boot:
    the loader downloads into the same bind-mounted cache. The other pins the snapshot path
    itself into the serve env (``MISTRAL4_WEIGHTS_DIR=/hf/hub/models--org--w/snapshots/...``)
    and the loader opens that path directly. For that kind an incomplete cache is fatal --
    the engine dies on the first missing shard, after device init -- so serve has to know
    which kind it is holding. The HF cache dir name is the one stable marker of "this path
    is the weights": it is derived from the repo id, and a pin anywhere in the env that
    contains it means the model will read from the cache rather than fill it.
    """
    needle = f"models--{ref.repo_id.replace('/', '--')}"
    for key, value in sorted((getattr(profile, "env", None) or {}).items()):
        if needle in str(value):
            return key
    return None


def _revision_size(ref) -> Optional[int]:
    """Total bytes of the pinned revision on the Hub, or None when it cannot be asked.

    Only used to refuse a download that cannot fit, so None (offline, gated, an old
    huggingface_hub) must degrade to "go ahead and try" rather than to a blocked serve.
    """
    if ref.allow_patterns or ref.ignore_patterns:
        return None  # the pin is a subset; a whole-repo total would over-count
    try:
        from huggingface_hub import HfApi

        info = HfApi().repo_info(
            repo_id=ref.repo_id, revision=ref.revision,
            repo_type=getattr(ref, "repo_type", None) or "model", files_metadata=True,
        )
        return sum(f.size or 0 for f in (info.siblings or ()))
    except Exception:  # noqa: BLE001 — advisory; the download itself reports the truth
        return None


def _bytes_on_disk(ref) -> int:
    """Bytes already on disk that count toward THIS revision's download.

    Scoped to the pinned revision, deliberately: an earlier version summed every blob under
    ``models--<repo>``, so an unrelated cached revision of the same repo (an old checkpoint of
    equal size, say) was counted as "already present", collapsed ``need`` to ~0, and waved a
    download that cannot fit straight past the preflight. Two contributions, both revision-scoped:

    - the pinned snapshot's blobs, resolved through their symlinks and de-duplicated by blob so
      shared (content-addressed) shards count once and the symlink side is never double-counted;
    - any in-flight ``blobs/*.incomplete`` — bytes already fetched for a resumable download,
      not yet linked into a snapshot.
    """
    repo_dir = container.hub_cache() / f"models--{ref.repo_id.replace('/', '--')}"
    total = 0
    seen: set = set()
    snap = _pinned_snapshot_dir(repo_dir, ref.revision)
    if snap is not None:
        for f in snap.rglob("*"):
            try:
                target = f.resolve() if f.is_symlink() else f
                if target.is_file() and target not in seen:
                    seen.add(target)
                    total += target.stat().st_size
            except OSError:
                pass
    try:
        for inc in (repo_dir / "blobs").glob("*.incomplete"):
            if inc.is_file():
                total += inc.stat().st_size
    except OSError:
        pass
    return total


def _safe_revision(rev: str) -> bool:
    """Is this revision safe to use as a path component under the HF cache?

    Absolute paths and ``..`` segments only. Anything else a git ref may contain is fine --
    slashes included, since branch and PR refs are stored as nested directories.
    """
    if not rev:
        return False
    q = Path(rev)
    return not q.is_absolute() and ".." not in q.parts


def _pinned_snapshot_dir(repo_dir: Path, revision: Optional[str]) -> Optional[Path]:
    """The HF cache snapshot directory for the pinned revision, or None if not cached.

    HF stores a branch/tag under ``refs/<rev>`` pointing at a commit sha, with the files
    under ``snapshots/<sha>/``. A sha revision is used directly; ``None`` means the default
    branch (``main``). Resolving it here — rather than globbing every ``snapshots/*`` — is what
    keeps the size accounting scoped to ONE revision, so an unrelated cached checkpoint of the
    same repo cannot be counted as already-present.
    """
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    rev = revision or "main"
    # `revision` arrives from the manifest, and a hand-crafted *pulled* manifest reaches
    # `Manifest` directly without authoring validation -- the same threat `_safe_name`
    # guards in container.py. Unchecked it is worse than it looks: `..` segments read a
    # file from outside the cache and then treat its contents as a sha, and pathlib
    # REPLACES the left side when the right is absolute, so `snapshots / "/etc"` is
    # `/etc` -- which `_bytes_on_disk` would then walk in full. A ref may legitimately
    # contain slashes (`refs/pr/1`, `feature/x`), so reject traversal rather than
    # separators, and fail closed: counting nothing over-estimates what is still needed,
    # which errs toward refusing a download rather than waving one through.
    if not _safe_revision(rev):
        return None
    ref_file = repo_dir / "refs" / rev
    try:
        sha = ref_file.read_text().strip() if ref_file.is_file() else rev
    except OSError:
        sha = rev
    # The sha comes out of a file, so it is only as trustworthy as the path that found it.
    if not _safe_revision(sha):
        return None
    exact = snaps / sha
    if exact.is_dir():
        return exact
    # a short sha, or a name refs could not resolve: match a snapshot dir by prefix, but only
    # when it is unambiguous — two matches means we cannot tell which revision was pinned.
    try:
        matches = [d for d in snaps.iterdir() if d.is_dir() and d.name.startswith(sha)]
    except OSError:
        return None
    return matches[0] if len(matches) == 1 else None


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def _space_preflight(ref) -> None:
    """Refuse a weights download that the disk cannot hold, before anything else starts.

    This is the check that pays for itself. A fetch that runs out of room does not fail
    loudly — it leaves a half-populated cache that then reads as complete, so the *next*
    serve boots and dies inside the engine with the disk never mentioned. Naming the two
    numbers up front is the whole difference.
    """
    total = _revision_size(ref)
    if not total:
        return
    need = total - _bytes_on_disk(ref)
    cache = container.hub_cache()
    try:
        free = shutil.disk_usage(cache if cache.exists() else cache.parent).free
    except OSError:
        return
    if need <= free:
        return
    raise ContainerCliError(
        f"not enough disk space for the weights {ref.repo_id}: needs {_gb(need)} more, "
        f"{_gb(free)} free on the HF cache filesystem ({cache}).\n"
        f"  → free up space, or point HF_HOME/HF_HUB_CACHE at a bigger disk\n"
        f"  → the pinned revision is {_gb(total)} in total"
    )


def _weights_notice(ref, target: Optional[str]) -> None:
    """Say so when serve is about to boot without the weights on the host.

    The in-container fetch is a supported path — the HF cache is bind-mounted, so the bytes
    land on the host and are reused — but it is silent, slow, and hidden behind the readiness
    probe, which is a bad thing to discover as an unexplained multi-minute boot. Used when
    serve is not allowed to fetch them itself: ``--no-weights``, or ``--local-only`` (which
    forbids the network by definition).

    The caller has already established that the weights are missing — it consulted the cache
    to decide whether to fetch at all — so this does not re-check that. It does check
    *how*: an interrupted 100 GB fetch is a different state from one that never started, with
    a different fix (resume, not restart), and telling the user how much is already on disk
    is what stops them deleting it.
    """
    at = f"@{ref.revision[:8]}" if ref.revision else ""
    if has_partial_download(ref):
        head = (f"weights {ref.repo_id}{at}: a download was interrupted — "
                f"{_gb(_bytes_on_disk(ref))} is on disk and resumable; the model will fetch "
                f"the rest inside the container at first load (slower, and no progress is "
                f"shown here)")
        verb = "to resume it first instead"
    else:
        head = (f"weights {ref.repo_id}{at} are not in your local HF cache; the model will "
                f"download them inside the container at first load (slower, and no progress "
                f"is shown here)")
        verb = "to fetch them first instead"
    rev = f" --revision {ref.revision}" if ref.revision else ""
    hints = []
    if target:
        hints.append(f"{verb}:  tt-model pull {target} --with-weights")
    hints.append(f"or directly:  hf download {ref.repo_id}{rev}")
    console.note(head, marker="⚠", style="warning")
    for h in hints:
        console.note(h, marker="→")


def _weights_incomplete_error(ref, target: Optional[str], pinned_env: str, *,
                              fetch_error: Optional[BaseException] = None) -> ContainerCliError:
    """The refusal for a package that pins the weights path while the cache is incomplete.

    A card, not a warn row: the advisory wording ("the model will download them inside the
    container") is false for this kind of package -- the loader opens the pinned path and
    raises -- so the one line that should stop the run must not describe a fatal state as
    merely slower. Partial and absent are told apart, and the partial case says how much is
    already on disk, because the fix differs (``hf download`` resumes; nothing needs deleting).

    ``fetch_error`` is the exception from the prefetch that just failed, when there was one:
    its classification (gated, offline, no such repo) is the actual reason the cache is still
    incomplete, and its actions come first because they are what unblocks the download.
    """
    at = f"@{ref.revision[:8]}" if ref.revision else ""
    rev = f" --revision {ref.revision}" if ref.revision else ""
    cache = container.hub_cache()
    partial = has_partial_download(ref)
    if partial:
        cause = "weights download is incomplete"
        state = (f"the download of weights {ref.repo_id}{at} was interrupted: "
                 f"{_gb(_bytes_on_disk(ref))} is on disk in {cache} and the rest is missing")
    else:
        cause = "weights are not on the host"
        state = f"weights {ref.repo_id}{at} are not in the HF cache ({cache})"
    detail = (f"{state}. This package pins that snapshot's path into the container "
              f"({pinned_env} in the manifest's serve env), so the model would open it "
              f"directly and fail on the first missing shard, after device init.")
    actions: List[str] = []
    evidence = None
    if fetch_error is not None:
        try:
            d = hub.classify_hub_error(fetch_error, ref.repo_id, weights=True)
            detail += f" The fetch just attempted failed — {d['cause']}: {d['detail']}"
            actions += list(d.get("actions", ()))
        except Exception:  # noqa: BLE001 — the classifier is total, but this must not raise
            detail += f" The fetch just attempted failed ({type(fetch_error).__name__})."
        evidence = str(fetch_error).strip().splitlines()[0] if str(fetch_error).strip() else None
    resume = "   # resumes the partial download" if partial else ""
    if target:
        actions.append(f"tt-model pull {target} --with-weights{resume}")
    actions.append(f"hf download {ref.repo_id}{rev}{resume}")
    if target:
        actions.append(f"tt-model serve {target} --no-weights   # boot anyway, if you know "
                       f"the model fetches its own weights")
    diagnosis = {"cause": cause, "detail": detail, "evidence": evidence, "actions": actions}
    text = detail + "".join(f"\n  → {a}" for a in actions)
    return ContainerCliError(text, diagnosis=diagnosis)


def ensure_weights(manifest: Manifest, target: Optional[str], *,
                   local_only: bool = False, no_weights: bool = False,
                   profile=None) -> None:
    """Put the pinned weights on the host before the container starts, or explain why not.

    Resumes unconditionally rather than deciding for itself whether the cache is complete.
    That is the whole point: ``snapshot_download`` holds the revision's real file list, so it
    knows exactly which files are missing and fetches only those, while anything we derive
    locally — index files, shard-name arithmetic — is a guess at that list and is wrong for
    some layout. Complete already? It is a metadata no-op (about a second), and with the Hub
    unreachable it falls straight back to the cache. Half-finished? It resumes. Which is the
    state that started all this: a serve used to boot on 19 of 131 shards and die in the
    engine, where now it simply finishes the download first.

    ``serve`` and ``pull --with-weights`` both come through here, so a full disk, a gated repo
    and a half-finished download cannot mean different things depending on which command the
    user typed. Both render as a ``console.step()`` with HF's byte counter bridged into it —
    serve prefetches BEFORE opening its boot checklist, so nothing fights for the row.

    Downloading is skipped, with the advisory note, when the user forbade it (``no_weights``)
    or forbade the network (``local_only``).

    ``profile`` is the merged serve profile about to launch; ``serve`` passes it, ``pull``
    does not. When its env pins a path into the weights' HF cache dir
    (``_pinned_weights_env``), the model cannot fetch its own weights, so an incomplete cache
    that this function cannot fix -- the network is forbidden, or the fetch just failed -- is
    a refusal (``_weights_incomplete_error``) rather than the advisory note. ``no_weights`` is
    the escape hatch: the user has said they know better, so it stays a note.
    """
    refs = manifest.weight_refs
    if not refs:
        return
    for ref in refs:
        at = f"@{ref.revision[:8]}" if ref.revision else ""
        pinned = _pinned_weights_env(ref, profile) if profile is not None else None
        if no_weights or local_only:
            # The one place a local verdict is still needed, because fetching is off the table.
            # `.incomplete` blobs are checked too: a resolvable-but-partial snapshot would
            # otherwise read as present and cost the user the warning.
            cached = _cached_locally(ref)
            if cached is None or has_partial_download(ref):
                if pinned and not no_weights:
                    raise _weights_incomplete_error(ref, target, pinned)
                _weights_notice(ref, target)
            else:
                _ensure_default_ref(cached)
                console.note(f"weights {ref.repo_id}{at} already on host", marker="•")
            continue

        label = f"weights {ref.repo_id}{at}"
        if has_partial_download(ref):
            # "Resuming" reads as a stall otherwise, and the user is owed the reason their last
            # attempt left bytes behind here.
            label += " — resuming a partial download"
        _space_preflight(ref)

        try:
            # progress_bridge silences HF's own tqdm/xet writers and returns the tqdm_class that
            # routes their byte counts into the activity row -- the same treatment
            # `hub.download_bundle` gets. Without it this download writes bars straight to the
            # terminal, on top of whatever else owns the line.
            with console.step(label) as st, hub.progress_bridge(label) as tqdm_class:
                snapshot = _download_weights(ref, tqdm_class=tqdm_class)
                _ensure_default_ref(snapshot)
                st.detail(str(snapshot))
        except Exception as e:  # noqa: BLE001
            _weights_failed(ref, e, target, pinned=pinned)


def _weights_failed(ref, exc: BaseException, target: Optional[str], *,
                    pinned: Optional[str] = None) -> None:
    """What a failed weights fetch means. Raises for a full disk, and for a pinned path.

    Everything else stays non-fatal, as it always has on the pull path: the image is loaded
    and the model can still fetch its own weights inside the container, so a gate that is one
    click away should not also cost the user the serve.

    A full disk is the exception, and the reason this is one function rather than a rule
    written once per caller. Warning and carrying on is what left a half-populated cache that
    then read as complete to everything downstream — the failure this whole change is about.
    It has to stop the run, on serve exactly as on pull.

    ``pinned`` (the serve-env variable that pins the weights path, see
    ``_pinned_weights_env``) is the other exception: "the model can still fetch its own
    weights" is exactly what is untrue for that package, so if the cache is not whole after
    the failed fetch the boot would die in the engine. A complete cache still serves offline.
    """
    if not _is_out_of_space(exc):
        if pinned and (_cached_locally(ref) is None or has_partial_download(ref)):
            raise _weights_incomplete_error(ref, target, pinned, fetch_error=exc) from exc
        _weights_download_failed(ref, exc)
        # Falling back to the cache is only safe if the cache is whole, and here we cannot
        # ask the Hub which files that would mean. Half-fetched blobs are the one local
        # signal that needs no guessing, so when they are present say plainly that the boot
        # may still fail rather than implying the fallback is equivalent.
        if has_partial_download(ref):
            console.note(
                "the cached copy is part-way through a download and the Hub could not be "
                "reached to finish it, so the engine may still fail on a missing shard",
                marker="⚠", style="warning",
            )
        return
    retry = f"tt-model pull {target} --with-weights" if target else "the same command"
    raise ContainerCliError(
        f"ran out of disk space downloading the weights {ref.repo_id}. The partial download "
        f"is still in the HF cache and will resume.\n"
        f"  → free up space on {container.hub_cache()}, then:  {retry}"
    ) from exc


# --------------------------------------------------------------------------- refresh


def refresh_if_newer(repo_id: str, *, print_only: bool = False) -> Optional[Manifest]:
    """Re-pull a container package when the Hub has a newer revision. Returns the refreshed
    manifest, or None when nothing was done.

    Same contract as the v5/v6 refresh: opt-in, and a refresh must never leave the user
    unserved — every failure warns and returns None so the caller serves what is already
    installed.

    The image half only works because a published package records its digest: the tag alone
    could be reused across builds, so a re-pull would have skipped the load and served the
    previous image. ``pull_container`` compares digests, so an unchanged image is skipped
    and a changed one is reloaded.
    """
    entry = localdb.get(repo_id) or {}
    if entry.get("pinned"):
        return None  # the user chose a revision; do not second-guess it
    installed = entry.get("revision")
    if not installed:
        # No honest baseline to compare against (an install predating the field, or one
        # done offline). Mirrors the v5/v6 rule rather than guessing.
        return None
    if print_only:
        console.note("--refresh skipped under --print (no re-pull)", marker="○")
        return None

    # Bounded: a serve must not hang on a half-open network.
    try:
        latest = hub.latest_revision(repo_id, None, timeout=3.0)
    except Exception:  # noqa: BLE001
        latest = None
    if not latest or latest == installed:
        return None

    console.note(f"refreshing {repo_id}: {installed[:8]} → {latest[:8]}", marker="↻")
    try:
        remote = hub.fetch_manifest(repo_id, latest)
        if remote is None or not remote.is_container:
            return None
        pull_container(repo_id, latest, remote, no_weights=True)
    except Exception as e:  # noqa: BLE001
        console.note(
            f"refresh failed ({e.__class__.__name__}); serving the installed package "
            f"unchanged",
            marker="⚠", style="warning",
        )
        return None
    return load_pulled(repo_id)


# ----------------------------------------------------------------------------- serve


def load_pulled(repo_id: str) -> Optional[Manifest]:
    """The manifest of an already-pulled container package, or None."""
    path = pull_dir(repo_id) / MANIFEST_NAME
    if not path.is_file():
        return None
    entry = localdb.get(repo_id)
    if entry is not None and not entry.get("container"):
        return None  # a later v5/v6 pull re-recorded this repo; that install wins
    try:
        m = Manifest.from_json(path.read_text())
    except ValueError:
        return None
    return m if m.is_container else None


def authored_manifest_hint(target: str) -> Optional[str]:
    """If ``target`` is an AUTHORED tt-model.yaml, the message explaining what to do.

    ``serve`` takes the PUBLISHED manifest (``tt_kernel_manifest.json``) or an ``org/name``
    — never the YAML the author wrote, because an image has to be built from it first. But
    the YAML is what an author thinks of as "the manifest", so pointing serve at it is the
    obvious mistake, and without this it falls through to the Hub path and reports
    "Repo id must be in the form 'namespace/repo_name'" about a filesystem path.
    """
    p = Path(target)
    if not p.is_file() or p.suffix.lower() not in (".yaml", ".yml"):
        return None
    try:
        from .container_manifest import load_container_manifest

        m = load_container_manifest(p)
    except Exception:  # noqa: BLE001 — not an authored manifest; let the caller proceed
        return None
    return (
        f"{p} is the AUTHORING manifest, which describes how to BUILD the image — serve "
        f"needs the built package.\n"
        f"  → build it:  tt-model package --container {p}\n"
        f"  → then:      tt-model serve <out-dir>/{m.name}/{MANIFEST_NAME}\n"
        f"  → or, once published:  tt-model serve {m.repo}"
    )


def resolve_target(target: str) -> Optional[Manifest]:
    """A command target is either a local manifest path or a pulled ``org/name``."""
    p = Path(target)
    if p.is_file():
        try:
            m = Manifest.from_json(p.read_text())
        except ValueError:
            return None
        return m if m.is_container else None
    return load_pulled(target)


def parse_device_id(device_id: Optional[str], *, chip_count: int,
                    profile_name: str) -> Optional[List[int]]:
    """``--device-id`` as a validated chip list, or None when the flag was not given."""
    if device_id is None:
        return None
    try:
        ids = [int(x) for x in device_id.split(",")]
    except ValueError:
        raise ContainerCliError(
            f"--device-id must be a comma-separated list of integers, got {device_id!r}"
        ) from None
    # A duplicate (e.g. "0,0" for a 2-chip profile) passes a bare length check while actually
    # naming one physical chip twice, silently under-sizing the mesh the profile asked for.
    if any(d < 0 for d in ids) or len(set(ids)) != len(ids):
        raise ContainerCliError(
            f"--device-id must be distinct, non-negative chip indices, got {device_id!r}"
        )
    if len(ids) != chip_count:
        raise ContainerCliError(
            f"--device-id gave {len(ids)} chip(s) but profile {profile_name!r} needs "
            f"{chip_count}"
        )
    return ids


def precheck_capacity(manifest: Manifest, *, profile_name: Optional[str] = None,
                      device_id: Optional[str] = None) -> None:
    """Refuse a serve the board cannot fit, BEFORE anything slow happens.

    The authoritative check runs immediately before ``docker run``, which is correct but
    late: a first-time ``tt-model serve org/name`` auto-pulls
    the image AND the weights from ``cli.serve`` long before ``serve_container`` ever scans,
    so without this a full board costs a multi-GB (sometimes multi-hundred-GB) download for
    a serve that could never have started.

    Non-reserving, like the real check -- it holds nothing, so it can be wrong by the time
    the launch happens. That is fine: it only ever turns a late failure into an early one. Not being able to tell yet (no docker, no card) is not a refusal, but a bad
    ``--profile`` or ``--device-id`` is, for the same reason -- reporting a typo after the
    download is worse than reporting it now.
    """
    spec = manifest.container
    if spec is None:
        return
    try:
        profile = spec.resolve_profile(profile_name)
    except ValueError as e:
        raise ContainerCliError(str(e)) from None
    chip_count = hardware_chip_count(profile.hardware or "") or 1
    ids = parse_device_id(device_id, chip_count=chip_count, profile_name=profile.name)
    try:
        if ids is not None:
            container.ensure_devices_free(ids)
        else:
            container.pick_free_devices(chip_count)
    except container.DeviceScanUnavailable:
        pass


def serve_container(manifest: Manifest, *, profile_name: Optional[str] = None,
                    print_only: bool = False, follow: bool = False,
                    extra_args: Optional[List[str]] = None,
                    source: Optional[Path] = None,
                    port: Optional[int] = None,
                    target: Optional[str] = None,
                    local_only: bool = False,
                    no_weights: bool = False,
                    detach: bool = False,
                    device_id: Optional[str] = None,
                    instance: Optional[str] = None) -> None:
    """Run one serve profile, and (unless ``detach``) watch it boot.

    The boot is shown as a checklist of its landmarks -- device opened, weights loaded, KV
    cache configured, warmed up -- parsed out of the container log (never the log itself),
    and erased once the server is ready in favour of one ``✓ ready`` line and a card.

    ``source`` is the staged/pulled dir the manifest came from, used to reload the image
    from ``image/`` if docker no longer has it. ``port`` overrides the profile's port.
    ``target`` is the argument the user actually typed, so hints can be copy-pasted —
    ``manifest.name`` is NOT a valid target and telling someone to use it sends them in a
    circle. ``no_weights`` keeps the pre-flight from fetching missing weights, leaving that
    to the model inside the container. ``follow`` is accepted for compatibility; waiting is
    the default now.

    By default the container is scoped to exactly as many free chips as the profile needs
    (picked automatically, and reserved for the duration of the ``docker run`` so two
    concurrent serves cannot pick the same one) rather than the whole board — the whole
    board is what let one model's container hang a second, unrelated model forever. Pass
    ``device_id`` (comma-separated chip indices) to pin specific ones instead of auto-picking.
    """
    del follow  # the old opt-in; kept so callers written against it still work
    spec = manifest.container
    assert spec is not None
    host_reqs = None
    if not print_only:
        # --print composes a command without running it, so it must work anywhere.
        host_reqs = require_host(need_devices=True)

    # The port has to move in TWO places at once — docker's --publish mapping and the
    # server's own --port — so it cannot be a passthrough argument. Passing --port after
    # the target reaches vLLM only: the server moves, the published mapping does not, and
    # the endpoint becomes silently unreachable with no error anywhere. Refuse it and
    # name the flag that works.
    for a in (extra_args or []):
        if a == "--port" or a.startswith("--port="):
            raise ContainerCliError(
                "--port must come before the target so tt-model can publish it too: "
                "`tt-model serve --port <n> <target>`. Passed after the target it reaches "
                "only the server inside the container, while docker still publishes the "
                "manifest's port — the endpoint would be unreachable."
            )

    try:
        profile = spec.resolve_profile(profile_name)
    except ValueError as e:
        raise ContainerCliError(str(e)) from None

    # How many chips this profile needs, and which specific ones to use -- either the
    # operator's own pin, or (the default) auto-picked from what's actually free right now.
    # `hardware` is validated against `mesh_device` at package time, so this is trustworthy
    # for any manifest that made it through `tt-model package`.
    chip_count = hardware_chip_count(profile.hardware or "") or 1
    requested_device_ids = parse_device_id(device_id, chip_count=chip_count,
                                           profile_name=profile.name)

    if port is not None:
        # Override BEFORE composition, so --publish and the launcher's --port are both
        # derived from the same value and cannot diverge. Explicit means exact: a busy
        # port the user asked for by name fails (docker's "already allocated") rather
        # than silently moving the endpoint.
        profile = profile.model_copy(update={"port": port})
        # A group serves on several ports from this one: name a busy member port now, not
        # as docker's "already allocated" after the image and weights are ready.
        ports = container.published_ports(manifest, profile)
        busy = [] if print_only or len(ports) == 1 else [
            p for p in ports if not container.port_is_free(p)]
        if busy:
            raise ContainerCliError(
                f"--port {port}: this package serves on ports {', '.join(map(str, ports))}, "
                f"and {', '.join(map(str, busy))} {'is' if len(busy) == 1 else 'are'} in use. "
                "Pick another --port, or leave it out to find a free run of ports."
            )
    else:
        # No explicit --port: start at 20000 and walk upward past busy ports — 20000
        # taken → 20001 → 20002 ... — instead of failing. The manifest's own `port`
        # is deliberately NOT the seed: authors write 8000 there (vLLM's default, and
        # what the bare-docker CMD wrapper binds inside the image), which is exactly the
        # port that collides on a shared box. Under tt-model the host port is tt-model's
        # call. --print must stay pure and deterministic, so it skips the walk but still
        # prints the 20000 a real run starts from — not the manifest's 8000.
        span = container.port_span(manifest, profile)
        chosen = DEFAULT_PORT if print_only else container.pick_free_port(DEFAULT_PORT, span=span)
        if chosen != DEFAULT_PORT:
            console.note(f"port {DEFAULT_PORT} is in use; serving on {chosen} instead",
                         marker="•")
        profile = profile.model_copy(update={"port": chosen})
    if profile_name is None and len(spec.serve_profiles) > 1:
        console.note(
            f"profile {profile.name!r} (the author's default; "
            f"others: {', '.join(n for n in spec.profile_names() if n != profile.name)})",
            marker="•",
        )

    if instance:
        container.check_instance_name(instance)
    name = container.container_name(manifest, profile, instance)
    what = target or manifest.name
    if instance:
        what = f"{what} --name {instance}"
    if not print_only:
        # Both checks sit ahead of every expensive step below (the image self-heal can
        # re-pull a multi-GB image; ensure_weights can fetch hundreds of GB). is_running
        # first, so an already-running model reports THAT rather than the "not enough free
        # chips" its own container is the reason for.
        if container.is_running(name):
            raise ContainerCliError(
                f"{name} is already running. Stop it first:  tt-model stop {what}"
            )
        precheck_capacity(manifest, profile_name=profile_name, device_id=device_id)

    # An image can go missing between package and serve — `docker image prune`, or a
    # manifest edit that moved the tag. Without this, docker tries to PULL
    # "tt-model/<name>:<sha>" from Docker Hub and reports "pull access denied", which
    # names neither the cause nor the fix.
    if not print_only:
        ref = container.image_ref(manifest)
        want = spec.image.digest
        have = container.loaded_digest(ref)
        entry = localdb.get(target) if target else None
        if not _image_is_current(have, want, entry):
            layout = (Path(source) / "image") if source else None
            if layout and (layout / "oci-layout").is_file():
                with console.step(f"docker load {ref} (image was not loaded)"):
                    oci.load(layout, expect_tag=ref)
            else:
                # A PULLED package keeps only the manifest: pull_container loads the image
                # from a TemporaryDirectory and lets the multi-GB layout go, so docker's
                # store is the only local copy. An ordinary `docker image rm` / `system
                # prune` therefore leaves an installed record pointing at nothing, and the
                # self-heal above cannot fire (there is no `image/` beside the manifest).
                # Re-fetch rather than dead-ending. This is NOT an update check -- those
                # stay opt-in behind --refresh -- so it re-pulls the RECORDED revision,
                # reproducing the image this manifest describes rather than the Hub tip.
                repairable = (
                    bool(target) and not local_only and spec.image.is_hub_hosted
                    and bool(entry) and not Path(str(target)).exists()
                )
                if repairable:
                    console.note(
                        f"image {ref} is missing from docker (deleted or pruned); "
                        f"re-pulling it from {target}",
                        marker="↻",
                    )
                    pull_container(str(target), (entry or {}).get("revision"), manifest,
                                   no_weights=True)
                    if container.loaded_digest(ref) is None:
                        raise ContainerCliError(
                            f"re-pulled {target} but image {ref} is still not loaded; "
                            f"rebuild it with `tt-model package --container <manifest.yaml>`"
                        )
                else:
                    hint = target if target and "/" in str(target) else "<namespace/name>"
                    raise ContainerCliError(
                        f"image {ref} is not loaded in docker.\n"
                        f"  → if you have the staged package dir:  tt-model serve "
                        f"<dir>/{MANIFEST_NAME}\n"
                        f"  → if it was published:                 tt-model pull {hint}\n"
                        f"  → otherwise rebuild it:                tt-model package "
                        f"--container <manifest.yaml>"
                    )

    launcher = launcher_for(spec.kind)
    argv = launcher.serve_argv(manifest, profile) + list(extra_args or [])
    env = launcher.serve_env(manifest, profile)

    if print_only:
        # Best-effort device pick for display: nothing is actually launched, so there is no
        # race to protect against. A host that can't even be inspected (no docker at all,
        # which --print must keep working on) falls back to the whole-directory form -- but
        # a genuine "not enough free chips" refusal is real information about what a real
        # serve would do right now, so that one is allowed to propagate rather than be
        # papered over with a preview that doesn't reflect reality.
        preview_ids = requested_device_ids
        if preview_ids is None:
            try:
                preview_ids = container.pick_free_devices(chip_count)
            except container.DeviceScanUnavailable:
                preview_ids = None
        run_argv = container.compose_run(manifest, profile, argv, env, detach=False,
                                         device_ids=preview_ids,
                                         rootless=container.docker_is_rootless())
        # shlex.join, not " ".join: the argv carries tokens a shell would take apart --
        # chiefly the JSON of --additional-config / --tt-config and anything the author put
        # in serve.args, e.g. --override-generation-config '{"temperature": 0.6}'. Joined
        # raw, the printed line is not the command we would have run: the shell splits the
        # JSON across several words and eats its quotes. shlex.quote is a no-op on tokens
        # that need no quoting, so the ordinary flags print exactly as they always have.
        console.raw(shlex.join(run_argv))
        return

    # Resolved first -- before the weight prefetch and before `docker run` -- so a typo in
    # TT_MODEL_READY_TIMEOUT fails here, not after hours of download or with a container
    # already booting. The same figure feeds the wait AND its failure card below, so the
    # card can never quote a deadline other than the one that actually expired.
    try:
        ready_timeout_s = container.ready_timeout_s()
    except container.ContainerError as e:
        raise ContainerCliError(str(e)) from None

    # As the host user, so the daemon does not create them as root: see
    # container.ensure_mount_sources.
    container.ensure_mount_sources(manifest)

    # BEFORE the checklist, deliberately. Downloading a few hundred GB is not a boot
    # landmark, and it is the one step here that has real progress to report: as a
    # `step()` above the list it gets `hub.progress_bridge`'s byte counter and owns the
    # terminal row outright, where inside the list HF's tqdm/xet writers and the
    # checklist spinner would both be writing it. It also means a failed prefetch is
    # printed above the list, so the list's final erase cannot take the message with it.
    try:
        ensure_weights(manifest, target, local_only=local_only, no_weights=no_weights,
                       profile=profile)
    except ContainerCliError:
        # A refusal this raises deliberately (no disk for the weights; a pinned weights path
        # over an incomplete cache) is the point of the check — it must not be swallowed as
        # advisory chatter.
        raise
    except Exception:  # noqa: BLE001 — never a reason not to serve
        pass

    port = profile.port or DEFAULT_PORT
    endpoint = f"http://127.0.0.1:{port}"
    probe = launcher.ready_probe(manifest)
    tracker = BootTracker(launcher.boot_phases(manifest), probe)
    result = None
    # Everything step()-shaped (host checks, image repair, the weights prefetch) ran above:
    # a live checklist and a live step() would fight for the row, so the list opens only now.
    with console.checklist() as view:
        view.instant("host ready", _host_summary(host_reqs))
        view.instant(f"image {container.image_ref(manifest)}")
        view.begin(f"starting {name}")

        def _start(ids: Optional[List[int]]) -> None:
            # Re-checked immediately before the launch rather than trusting the check far
            # above: the gap between them covers the image self-heal and the weights
            # prefetch, which can take hours.
            if container.is_running(name):
                raise ContainerCliError(
                    f"{name} is already running. Stop it first:  tt-model stop {what}"
                )
            if container.container_exists(name):
                # Holding the name but not running: a previous start failed (a busy port,
                # usually) and left one in "Created". Refusing would make the obvious retry
                # impossible.
                view.detail(f"removed a stopped {name}")
                container.remove(name, force=True)
            run_argv = container.compose_run(manifest, profile, argv, env, detach=True,
                                             device_ids=ids,
                                             rootless=container.docker_is_rootless(),
                                             instance=instance)
            try:
                container.run_checked(run_argv)
            except container.ContainerError:
                # Leave no half-created container behind to block the next attempt.
                if container.container_exists(name) and not container.is_running(name):
                    container.remove(name, force=True)
                raise

        if requested_device_ids is not None:
            container.ensure_devices_free(requested_device_ids)
            _start(requested_device_ids)
        else:
            _start(container.pick_free_devices(chip_count))
        view.done("container started")
        if detach:
            view.close()
        else:
            view.begin("waiting for the engine", placeholder=True)
            result = container.wait_ready(name, probe, timeout_s=ready_timeout_s,
                                          on_line=_feed(tracker, view))
            if result.ready:
                if view.active:
                    view.done()
                view.clear()

    if detach:
        console.note(f"endpoint (once ready):  {endpoint}", marker="→")
        console.note(f"follow the boot:        tt-model logs {what} -f", marker="→")
        return

    assert result is not None
    if not result.ready:
        diag = diagnose_boot(tracker.evidence() or result.tail, exited=result.exited,
                             target=what, extra_args=extra_args, timeout_s=ready_timeout_s)
        raise ContainerCliError(summarize(diag, result.tail), diagnosis=diag)

    console.milestone(f"{what} ready  {console.fmt_duration(view.elapsed)}")
    card_rows = getattr(launcher, "card_rows", None)
    console.console.print(_ready_card(name, endpoint, what,
                                      card_rows(manifest, profile) if card_rows else None))


def fit_files(manifest: Manifest, profile: str, *, target: Optional[str] = None):
    """``(dir, key)`` of a group's fit check files: one set per image and group config."""
    ref = container.image_ref(manifest)
    digest = container.loaded_digest(ref)
    if digest is None:
        raise ContainerCliError(f"image {ref} is not loaded. Pull the package first:  "
                                f"tt-model pull {target or manifest.name}")
    spec = manifest.container
    assert spec is not None
    # Everything the check boots (each member's args, env and KV cap, tt_config, the profile's
    # env), at a fixed port: a change to any of it is a different group and is checked again.
    fixed = spec.resolve_profile(profile).model_copy(update={"port": DEFAULT_PORT})
    env = launcher_for(spec.kind).serve_env(manifest, fixed)
    config = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:12]
    return (container.model_cache_dir(manifest) / "fit",
            f"{fixed.name}.{digest.split(':')[-1][:12]}.{config}")


def fit_check(manifest: Manifest, *, profile_name: Optional[str], port: int, chips: Sequence[int],
              instance: str, target: Optional[str] = None) -> Dict[str, object]:
    """Boot a co-host group on ``chips`` with tt-cohost's fit check and return its verdict.

    A ``shared`` verdict is kept per image and group config, so the next deploy of the same
    group skips the trial boot; any other verdict is checked again the next time. Raises when
    tt-cohost gave no verdict about the fit (see ``_fit_verdict``).
    """
    spec = manifest.container
    assert spec is not None
    launcher = launcher_for(spec.kind)
    profile = spec.resolve_profile(profile_name).model_copy(update={"port": port})
    ref = container.image_ref(manifest)
    fit_dir, key = fit_files(manifest, profile.name, target=target)
    kept = fit_dir / f"{key}.shared.json"
    if kept.is_file():
        return {**json.loads(kept.read_text()), "cached": True}

    container.ensure_mount_sources(manifest)
    fit_dir.mkdir(parents=True, exist_ok=True)
    (fit_dir / f"{key}.group.json").write_text(json.dumps(launcher.group_config(manifest, profile)))
    out, log = fit_dir / f"{key}.verdict.json", fit_dir / f"{key}.log"
    out.unlink(missing_ok=True)
    # /cache is the model's cache dir, mounted by compose_run: the config goes in, the verdict out
    argv = launcher.fit_argv(f"/cache/fit/{key}.group.json", f"/cache/fit/{key}.verdict.json",
                             f"/cache/fit/{key}.work")
    name = container.container_name(manifest, profile, f"{instance}-fit")
    if container.container_exists(name):
        container.remove(name, force=True)
    run = container.compose_run(manifest, profile, argv, launcher.serve_env(manifest, profile),
                                detach=False, device_ids=list(chips), instance=f"{instance}-fit",
                                rootless=container.docker_is_rootless())
    rc: object
    with open(log, "w") as f:
        try:
            rc = subprocess.run(run, stdout=f, stderr=subprocess.STDOUT,
                                timeout=container.ready_timeout_s()).returncode
        except subprocess.TimeoutExpired:
            container.stop(name, image=ref)
            rc = "timeout"
    if container.container_exists(name):
        container.remove(name, force=True)
    verdict = _fit_verdict(out, rc, log, instance=instance, chips=chips)
    verdict["log"] = str(log)   # the group's own log is in {key}.work next to it
    if verdict["verdict"] == "shared":
        kept.write_text(json.dumps(verdict))
    return verdict


def _fit_verdict(out: Path, rc: object, log: Path, *, instance: str,
                 chips: Sequence[int]) -> Dict[str, object]:
    """tt-cohost's verdict, when it is one about the fit: ``shared``, or ``separate`` naming the
    member that failed. Anything else (no verdict file, a crash, a timeout, a fit module the
    image lacks, a device fault) raises with the log path, so it never sends a group to
    separate chips."""
    try:
        verdict = json.loads(out.read_text()) if out.is_file() else None
    except ValueError:
        verdict = None
    if not isinstance(verdict, dict):
        verdict = None
    failure = (verdict or {}).get("failure")
    failure = failure if isinstance(failure, dict) else {}
    chip_list = ",".join(map(str, chips))
    if verdict and (verdict.get("device_fault") or failure.get("phase") == "open"):
        # separate chips would only hide a device problem
        raise ContainerCliError(
            f"{instance}: the fit check could not use chips {chip_list} ({failure.get('error')}). "
            f"That is the device, not the fit: reset the chips (tt-smi -r) and run deploy up "
            f"again. Log: {log}")
    if rc == 0 and verdict and (verdict.get("verdict") == "shared" or (
            verdict.get("verdict") == "separate" and failure.get("member"))):
        return verdict
    text = log.read_text(errors="replace") if log.is_file() else ""
    hint = ""
    if re.search(r"No module named '?tt_cohost\.fit", text):
        why = "this image's tt-cohost has no fit check (python -m tt_cohost.fit)"
        hint = (". Serve the group without it (--placement shared) or its members on their own "
                "chips (--placement separate)")
    elif rc == "timeout":
        why = f"the fit check did not finish in {container.ready_timeout_s()} s"
    elif verdict and verdict.get("verdict") == "separate":
        why = f"the fit check names no member that failed ({verdict.get('reason')})"
    else:
        tail = [line for line in text.splitlines() if line.strip()][-1:]
        why = f"the fit check ended (exit {rc}) without a verdict" + (f": {tail[0]}" if tail else "")
    raise ContainerCliError(
        f"{instance}: {why}. deploy moves a group to separate chips only on a verdict from "
        f"tt-cohost, so it stops here{hint}. Log: {log}")


def _host_summary(reqs) -> Optional[str]:
    """`docker 28.1 · /dev/tenstorrent · hugepages` from the preflight, or nothing."""
    if not reqs:
        return None
    parts = []
    for r in reqs:
        if not getattr(r, "ok", False):
            continue
        parts.append(f"{r.name} {r.detail}" if r.name == "docker" else r.name)
    return " · ".join(parts) or None


def _feed(tracker: BootTracker, view):
    """The bridge from log lines to checklist rows: the tracker decides, the view draws."""
    def on_line(line: str) -> None:
        for ev in tracker.feed(line):
            kind = ev[0]
            if kind == "start":
                view.begin(ev[2])
            elif kind == "done":
                view.done(ev[2], ev[3] or "")
            elif kind == "progress":
                view.progress(ev[1], ev[2])
            elif kind == "detail":
                view.detail(ev[1])
    return on_line


def _ready_card(name: str, endpoint: str, target: str, rows=None):
    """The end-of-boot card: where the server is and what to do next.

    ``rows`` replaces the one-server rows for a package that serves several (a co-host
    group: one row per member, then its status endpoint)."""
    return console.ready_panel(
        name,
        rows or [
            ("endpoint", endpoint),
            ("models", f"curl {endpoint}/v1/models"),
            # `check` takes a prompt, not a package id: it asks the running server which
            # model it serves. A target here would be parsed as the prompt and "hello"
            # rejected as an unexpected argument.
            ("try", 'tt-model check "hello"'),
        ],
        footer_lines=[f"[muted]tt-model logs {target} -f   ·   tt-model stop {target}[/muted]"],
    )


# ------------------------------------------------------------------------ stop / logs


def _live_containers(manifest: Manifest, profile_name: Optional[str] = None,
                     instance: Optional[str] = None) -> List[str]:
    """Names of this package's containers that are actually RUNNING, default profile first.

    ``container.running()`` lists ``docker ps --all`` — an exited container of another
    profile matched it too, so `logs`/`stop` without --profile could pick a dead container
    over the live default. Only ``is_running`` (the inspect state field) answers "is it up".
    Named instances (``serve --name``) follow the unnamed ones unless ``instance`` picks one.
    """
    spec = manifest.container
    assert spec is not None
    if profile_name:
        order = [profile_name]
    else:
        default = spec.resolved_default()
        order = [default] + [n for n in spec.profile_names() if n != default]
    names = [container.container_name(manifest, spec.resolve_profile(n), instance) for n in order]
    live = [n for n in names if container.is_running(n)]
    if instance is None:
        named = [r for r in container.labelled_containers(model=manifest.name)
                 if r["instance"] and r["profile"] in order]
        live += [r["name"] for r in sorted(named, key=lambda r: (order.index(r["profile"]), r["instance"]))]
    return live


# The one-line step detail per StopOutcome.reset (see container.StopOutcome).
_STOP_DETAIL = {
    "not_needed": "clean shutdown",
    "ran": "killed — mesh reset ran",
    "failed": "killed — mesh reset did NOT complete",
    "skipped": "killed — reset skipped (chips reclaimed)",
}

# The dirty-teardown warning, per reset outcome. NONE of these say "the next boot is safe":
# on a force-killed teardown `tt-smi -r` does not reliably recover the device — the next boot
# then wedges on the first large host→device DMA (`could only pin N of M pages` in dmesg) until
# the HOST is rebooted (issue #107). What differs is how much we actually know:
#   - ran     -> the reset command completed, but that is not a guarantee (see above);
#   - failed  -> the reset itself did not complete, so the mesh is definitely still dirty;
#   - skipped -> we deliberately did not reset, because another container now holds these chips.
# Reporting "a reset was attempted" for the skipped/failed cases (the old behaviour) sent people
# debugging the model instead of the device — the exact failure #107 is about.
_DIRTY_STOP_WARNING = {
    "ran": (
        "the server did not exit on SIGTERM, so the mesh was left dirty; tt-smi -r ran to reset "
        "it. A force-killed teardown can still leave the device unusable until the HOST is "
        "rebooted (see issue #107) — if the next boot hangs early (dmesg: 'could only pin N of M "
        "pages'), reboot rather than retrying"
    ),
    "failed": (
        "the server did not exit on SIGTERM AND the tt-smi -r reset did not complete, so the mesh "
        "is still dirty (see issue #107). Reboot the HOST before the next boot — retrying will "
        "wedge at device open"
    ),
    "skipped": (
        "the server did not exit on SIGTERM, so its mesh was left dirty — it was NOT reset "
        "because another container has since claimed these chips and resetting would wedge THAT "
        "one (see issue #107). Stop the other container and reset, or reboot the HOST before "
        "reusing these chips"
    ),
}


def _warn_dirty_stop(reset: str, left_out: Sequence[int] = (),
                     also_reset: Sequence[int] = ()) -> None:
    console.note(_DIRTY_STOP_WARNING.get(reset, _DIRTY_STOP_WARNING["failed"]),
                 marker="⚠", style="warning")
    if also_reset:
        console.note(
            f"also reset chip(s) {', '.join(map(str, also_reset))}: nothing holds them, and a "
            "later mesh across them and these chips could otherwise fail to bring up its fabric",
            marker="↻")
    if left_out:
        console.note(
            f"chip(s) {', '.join(map(str, left_out))} were not reset with these chips (in use, "
            "or not provably free). A later mesh that uses both can fail to bring up its "
            "fabric (a hang at device open, or 'Fabric Router Sync: Timeout'); before such a "
            "mesh, reset every chip (tt-smi -r) once nothing else uses them",
            marker="⚠", style="warning")


def stop_container(manifest: Manifest, *, profile_name: Optional[str] = None,
                   instance: Optional[str] = None) -> None:
    stopped = 0
    for name in _live_containers(manifest, profile_name, instance):
        stopped += 1
        with console.step(f"stopping {name}") as st:
            outcome = container.stop(name, image=container.image_ref(manifest))
            st.detail(_STOP_DETAIL.get(outcome.reset, "killed — mesh reset"))
        if not outcome.clean:
            _warn_dirty_stop(outcome.reset, outcome.left_out, outcome.also_reset)
    if not stopped:
        console.note("nothing running", marker="○")
    else:
        console.milestone(f"stopped {stopped} container(s)")


def logs_container(manifest: Manifest, *, profile_name: Optional[str] = None,
                   follow: bool = False, target: Optional[str] = None,
                   instance: Optional[str] = None) -> int:
    for name in _live_containers(manifest, profile_name, instance):
        return container.logs(name, follow=follow)
    what = (target or manifest.name) + (f" --name {instance}" if instance else "")
    raise ContainerCliError(
        f"no running container for {manifest.name}. Start it:  tt-model serve {what}"
    )


def describe_pulled(entry: dict) -> dict:
    """One row for ``tt-model list``: what this package is, and whether it can serve NOW.

    "ready" is the column that matters — a pulled package whose image was pruned (docker
    image prune, or a manifest edit that moved the tag) still has an index entry and a
    manifest, and would fail only at `serve` with a docker error. Checking here turns that
    into something visible before you try.
    """
    ref = entry.get("image") or "?"
    want = entry.get("image_digest")
    have = container.loaded_digest(ref) if ref != "?" else None
    loaded = _image_is_current(have, want, entry)
    size = ""
    if loaded:
        out = container.run_or_empty(
            ["docker", "image", "inspect", ref, "--format", "{{.Size}}"]
        ).strip()
        if out.isdigit():
            size = console.fmt_bytes(int(out))
    return {
        "repo_id": entry.get("repo_id", "?"),
        "kind": "container",
        "arch": entry.get("arch") or "?",
        "profile": entry.get("profile") or "?",
        "image": ref.split(":")[-1],
        "size": size,
        "ready": loaded,
        "why": "" if loaded else (
            f"image {ref} is loaded but is a different build than this package records "
            f"— tt-model pull to correct it"
            if have is not None
            else f"image {ref} not loaded — tt-model pull to restore it"
        ),
    }


# --------------------------------------------------------------------------------- rm


def _tree_size(d: Path) -> str:
    """Formatted size of a directory tree, counting each file once and skipping symlinks."""
    seen = set()
    total = 0
    for f in d.rglob("*"):
        try:
            st = f.lstat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino))
            total += st.st_size
    return console.fmt_bytes(total)


def _purge_hf(repo_id: str, what: str) -> None:
    """Delete every cached revision of a repo through the hub, which owns the shared blob store."""
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.file_download import repo_folder_name
    from huggingface_hub.utils import CacheNotFound

    try:
        cache = scan_cache_dir()
    except CacheNotFound:
        return
    repo = next((r for r in cache.repos
                 if r.repo_type == "model" and r.repo_id.lower() == repo_id.lower()), None)
    if repo is None:
        # An unparseable repo lands in `warnings`, not `repos`; rmtree would orphan its shared blobs.
        folder = re.compile(re.escape(repo_folder_name(repo_id=repo_id, repo_type="model"))
                            + r"(?![^/\\])", re.IGNORECASE)
        for warning in cache.warnings:
            if folder.search(str(warning)):
                console.note(f"could not remove the cached {what} — the cache entry is "
                             f"damaged: {warning}", marker="!", style="warning")
        return
    strategy = cache.delete_revisions(*(r.commit_hash for r in repo.revisions))
    with console.step(f"removing the cached {what} ({console.fmt_bytes(strategy.expected_freed_size)})"):
        strategy.execute()
    if any(p.exists() for p in strategy.repos):
        console.note(f"could not fully remove {repo.repo_path} — check its permissions",
                     marker="!", style="warning")


def remove_container(repo_id: str, manifest: Manifest, *, keep_cache: bool = False,
                     include_weights: bool = False) -> None:
    """Undo a pull: containers, image, pulled manifest, index entry, both host caches.

    ``tt-model rm`` predates this path and could only remove a kernel-cache subtree or a
    vLLM bundle folder, so for a container package it removed the index entry, reported
    "bundle folder was already gone", and left ~10 GB of image plus the caches behind.

    The package's own snapshot in the HF cache goes too — otherwise a later pull reuses
    those blobs and never exercises the download, which is exactly what someone resetting
    to test the path is trying to avoid.

    Weights are kept unless ``include_weights``: they are shared with everything else on
    the host and are a POINTER rather than part of the package, so re-downloading tens of
    gigabytes is not what "remove this model" usually means.
    """
    spec = manifest.container
    assert spec is not None

    # 1. any containers, running or not
    stopped = 0
    names = {container.container_name(manifest, spec.resolve_profile(n)) for n in spec.profile_names()}
    names |= {r["name"] for r in container.labelled_containers(model=manifest.name, all_states=True)}
    for cname in sorted(names):
        if container.container_exists(cname):
            container.remove(cname, force=True)
            stopped += 1
    if stopped:
        console.note(f"removed {stopped} container(s)", marker="•")

    # 2. the image — only when no OTHER pulled package still points at the same tag
    ref = container.image_ref(manifest)
    if spec.image.is_hub_hosted and container.image_present(ref):
        others = [
            other for other in _other_pulled_repos(repo_id)
            if other == ref
        ]
        if others:
            console.note(f"image {ref} kept — another pulled package uses it", marker="○")
        else:
            with console.step(f"removing image {ref}"):
                container.remove_image(ref)

    # 3. tt-model's own state for this package
    shutil.rmtree(pull_dir(repo_id), ignore_errors=True)
    localdb.remove(repo_id)

    # 4. the host caches — the expensive things to rebuild, so removal is opt-out.
    #
    # All live under one per-model parent (`cache/` for JIT kernels, `weights/` for tt_dit's
    # device-layout weights, `tensors/` for tt_transformers' device-layout weights), and the
    # parent is what goes. Gate on the PARENT, not on `cache/`: a boot that converted weights
    # but never wrote a JIT cache has no `cache/` at all, and gating on it there orphaned the
    # weight tree — 105 GB for FLUX.2 — with nothing printed, because the note lived inside the
    # same branch.
    cache = container.model_cache_dir(manifest)
    weights = container.model_weight_cache_dir(manifest)
    root = cache.parent
    if keep_cache:
        # Naming only the kernel cache here understated this by two orders of magnitude:
        # the weight tree is kept too, and it is the big one.
        console.note(f"caches kept at {root} ({_tree_size(root)})", marker="○")
    elif root.exists():
        freed = _tree_size(root)
        had_weights = weights.exists()  # must be read BEFORE the tree goes
        shutil.rmtree(root, ignore_errors=True)
        console.note(
            f"caches removed ({freed}) — the next boot recompiles kernels (~10 min)"
            + (" and reconverts weights" if had_weights else ""),
            marker="•",
        )

    # 5. the package's own blobs in the HF cache, so a re-pull really downloads
    _purge_hf(repo_id, "package snapshot")

    # 6. weights, only when asked
    if manifest.weight_refs:
        if include_weights:
            for ref in manifest.weight_refs:
                _purge_hf(ref.repo_id, f"weights {ref.repo_id}")
        else:
            repos = ", ".join(ref.repo_id for ref in manifest.weight_refs)
            console.note(
                f"weights kept ({repos}) — shared with other models, "
                "and not part of this package. --include-weights removes them too",
                marker="○",
            )

    console.milestone(f"removed {repo_id}")


def _other_pulled_repos(exclude: str) -> List[str]:
    """Image refs of every OTHER pulled container package, so a shared tag is not pulled
    out from under one of them."""
    refs: List[str] = []
    root = pull_dir("x").parent
    if not root.is_dir():
        return refs
    for d in root.iterdir():
        mpath = d / MANIFEST_NAME
        if not mpath.is_file():
            continue
        try:
            m = Manifest.from_json(mpath.read_text())
        except ValueError:
            continue
        if m.container is None or d.name == exclude.replace("/", "__"):
            continue
        refs.append(container.image_ref(m))
    return refs


# ------------------------------------------------------------------------------ list


def list_containers(manifest: Optional[Manifest] = None) -> None:
    """With a manifest: that model's profiles. Without: what is on this host."""
    if manifest is not None:
        spec = manifest.container
        assert spec is not None
        default = spec.resolved_default()
        table = console.check_table()
        for n in spec.profile_names():
            p = spec.resolve_profile(n)
            console.check_row(
                table, "•", n + (" (default)" if n == default else ""),
                found=f"{p.hardware or '?'} · {p.mesh_device or '?'}",
                need=f"seqs {p.max_num_seqs} · len {p.max_model_len or '-'}",
            )
        console.print_table(table)
        return

    images = container.images()
    running = container.running()
    if not images and not running:
        console.note("no container packages on this host", marker="○")
        return
    table = console.check_table()
    for row in images:
        console.check_row(table, "•", row["image"], found=row["size"], need=row["created"])
    for row in running:
        console.check_row(table, "▶", row["name"], found=row["status"], need=row["ports"])
    console.print_table(table)
