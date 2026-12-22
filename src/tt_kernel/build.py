# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""``tt-model package --container``: manifest -> Docker image -> staged HF repo dir.

Three jobs live here:

1. **Provenance.** Resolve ``source.tt_metal`` (a local checkout or a git ref) to a
   commit sha + version and pin every git ref under ``runtime:``, so the PUBLISHED
   manifest is fully pinned even when the author wrote a path or a branch name. This is
   the point of the whole path: a plugin that moved under a validated model is the bug
   class this prevents.
2. **Staging.** Assemble the build context (Dockerfile, the ``code/`` allowlist, the
   generated install/verify scripts, the lock) and, after the build, the HF repo
   directory (manifest JSON, README, ``code/``, ``image/`` as an exploded OCI layout).
3. **The long build, survivably.** A cold build is 2.5-4 hours. Output streams live and
   tees to a log whose ``tail -f`` command is printed BEFORE the wait starts. The child
   runs in its own process group behind an interrupt guard: on a TTY the first Ctrl-C
   only *warns* and the build continues; a second within the window cancels, keeps the
   caches, and reports the resume command.

This module holds no presentation. Progress arrives through an ``echo`` callable so the
CLI owns rendering, and everything else is pure enough to test without a docker daemon.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from . import MANIFEST_NAME, TT_MODEL_SUMMARY_KEY, __version__, compat
from .container_manifest import (
    ContainerManifest,
    ContainerManifestError,
    ExtraCode,
    GitSource,
    load_container_manifest,
)
from .manifest import DEFAULT_PORT

BASE_IMAGE_DEFAULT = "ghcr.io/tenstorrent/tt-metal/tt-metalium/ubuntu-{ubuntu}-dev-amd64:latest"
#: Mounted (not copied) into a FROM-image build to install into the base image's venv.
UV_IMAGE = "ghcr.io/astral-sh/uv:0.9.26"

# tt-metal's own top-level CMakeLists.txt refuses to configure without this file, and it
# is the first thing build_metal.sh does. Checking it here turns a failure that costs a
# base-image pull plus a CMake configure into an instant, actionable one.
SUBMODULE_SENTINEL = "tt_metal/third_party/umd/CMakeLists.txt"


class BuildError(RuntimeError):
    """A packaging step that must not proceed. The message is user-facing."""


def build_log_path(name: str) -> Path:
    d = compat.cache_dir() / "build"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.log"


# ------------------------------------------------------------------- provenance


def _git(repo: Path, *args: str) -> Optional[str]:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _remote_url_containing_head(metal: Path, remote_refs: Optional[str]) -> Optional[str]:
    """Return the most relevant remote that actually contains ``HEAD``.

    A fork checkout commonly keeps upstream as ``origin`` and pushes the working
    branch to another remote.  Recording origin merely because it has that conventional
    name creates a plausible-looking but broken model-card link.  Prefer the current
    branch's tracking remote when it contains HEAD, then any containing remote, and use
    origin only as orientation when the commit has not been pushed anywhere.
    """
    remotes = (_git(metal, "remote") or "").splitlines()
    refs = {
        line.strip().lstrip("* ").split(" -> ", 1)[0]
        for line in (remote_refs or "").splitlines()
        if line.strip()
    }

    branch = _git(metal, "rev-parse", "--abbrev-ref", "HEAD")
    tracking_remote = (
        _git(metal, "config", "--get", f"branch.{branch}.remote")
        if branch and branch != "HEAD"
        else None
    )

    def contains_head(remote: str) -> bool:
        return any(ref.startswith(f"{remote}/") for ref in refs)

    candidates = []
    if tracking_remote and tracking_remote in remotes and contains_head(tracking_remote):
        candidates.append(tracking_remote)
    candidates.extend(remote for remote in remotes if contains_head(remote) and remote not in candidates)
    if "origin" in remotes and "origin" not in candidates:
        candidates.append("origin")
    candidates.extend(remote for remote in remotes if remote not in candidates)
    return _git(metal, "remote", "get-url", candidates[0]) if candidates else None


def scm_version(metal: Path) -> str:
    """The version the ttnn editable install should carry.

    tt-metal derives it with setuptools-scm against release tags only
    (``v[0-9]*.[0-9]*.[0-9]*``, dev/rc excluded). The same scheme is approximated from
    git directly so packaging does not require setuptools-scm on the host; the value is
    a label, not an API — SETUPTOOLS_SCM_PRETEND_VERSION makes the build take it as-is.
    """
    desc = _git(metal, "describe", "--tags", "--long", "--dirty",
                "--match", "v[0-9]*.[0-9]*.[0-9]*", "--exclude", "*-dev*",
                "--exclude", "*-rc*")
    if not desc:
        return "0.0.0.dev0"
    m = re.match(r"^v(\d+)\.(\d+)\.(\d+)-(\d+)-g([0-9a-f]+)(-dirty)?$", desc)
    if not m:
        return "0.0.0.dev0"
    major, minor, patch, distance, node, dirty = m.groups()
    if distance == "0":
        version = f"{major}.{minor}.{patch}"
    else:  # setuptools-scm's guess_next_dev: next patch, .devN
        version = f"{major}.{minor}.{int(patch) + 1}.dev{distance}"
    if dirty:
        version += f"+g{node}"
    return version


# NOT excluded: tests/ — tools/scaleout/fabric_manager #includes headers out of
# tests/tt_metal/test_utils, so the default build needs the tree present. It still never
# reaches the runtime image: that stage COPYs named directories only.
PLUGIN_CONTEXT_EXCLUDES = (
    ".git", "__pycache__", ".venv", "venv", "build", "dist", ".pytest_cache",
    ".mypy_cache", ".ruff_cache",
)


def _copy_plugin_tree(src: Path, dest: Path) -> None:
    """Stage a local plugin checkout, shipping what git considers part of the project.

    A hardcoded exclude list is not enough: a working plugin checkout accumulates runtime
    artifacts that dwarf the source — this was found against a real one carrying a 30 GB
    ``model_cache/`` beside 928 KB of ``src/``. The project already declares what is not
    part of it, in .gitignore, so ask git rather than guessing:

        git ls-files --cached --others --exclude-standard

    That is tracked files plus untracked-but-not-ignored ones, so uncommitted work still
    ships (the hermetic default) while ignored artifacts never do. A non-git directory
    falls back to the exclude list.
    """
    listed = subprocess.run(
        ["git", "-C", str(src), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True, text=True,
    )
    if listed.returncode != 0:
        def _ignore(dirpath, names):
            return {n for n in names
                    if n in PLUGIN_CONTEXT_EXCLUDES or n.endswith((".pyc", ".egg-info"))}

        shutil.copytree(src, dest, symlinks=True, ignore=_ignore)
        return

    dest.mkdir(parents=True, exist_ok=True)
    for rel in listed.stdout.splitlines():
        if not rel:
            continue
        parts = Path(rel).parts
        # git handles project-specific ignores; this list handles what is never wanted,
        # including in a repo that simply forgot to gitignore its __pycache__.
        if any(p in PLUGIN_CONTEXT_EXCLUDES for p in parts) or rel.endswith(".pyc"):
            continue
        f = src / rel
        if not f.is_file():  # a deleted-but-tracked path
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)


METAL_CONTEXT_EXCLUDES = (
    ".git", ".cpmcache", "python_env", "generated", "built", "models", "docs",
    "tech_reports", "tt-train", "model_tracer", ".github", "infra", "jobs",
    "releases", "dockerfile", "contributing", ".claude",
)


def _copy_metal_tree(metal: Path, dest: Path) -> None:
    def _ignore(dirpath, names):
        top = Path(dirpath) == metal  # build trees are pruned at the ROOT only:
        drop = set()                  # "build" must not eat tt_metal/.../build_*.cpp
        for n in names:
            if n in METAL_CONTEXT_EXCLUDES or n.startswith(".venv"):
                drop.add(n)
            elif top and (
                n in ("build", "venv")
                or (n.startswith("build_") and not n.endswith(".sh"))
            ):
                drop.add(n)
            elif n.endswith(".log"):
                drop.add(n)
        return drop

    shutil.copytree(metal, dest, symlinks=True, ignore=_ignore)


@dataclass
class MetalSource:
    mode: str                # "local" | "git"
    context: Path            # dir handed to --build-context metalsrc=
    origin: Optional[Path]   # the author's actual checkout (local mode); code/ stages from here
    sha: Optional[str]
    describe: Optional[str]
    dirty: bool
    scm_version: str
    git_repo: Optional[str] = None  # git mode only
    git_ref: Optional[str] = None
    # Local mode: WHERE the sha came from, recorded so a reader can orient themselves
    # — not because anything resolves it. The image ships the tree, which is what lets
    # a local branch or fork be a first-class input rather than a compromise. `pushed`
    # simply says whether the commit happens to exist on a remote too.
    remote: Optional[str] = None
    branch: Optional[str] = None
    pushed: Optional[bool] = None  # is HEAD reachable from any remote branch?


def resolve_metal_source(m: ContainerManifest, scratch: Path) -> MetalSource:
    src = m.source.tt_metal
    if isinstance(src, str):
        metal = Path(src).expanduser()
        if not (metal / "tt_metal").is_dir():
            raise BuildError(
                f"source.tt_metal: {metal} does not look like a tt-metal checkout "
                "(no tt_metal/ directory)"
            )
        if not (metal / SUBMODULE_SENTINEL).is_file():
            raise BuildError(
                f"source.tt_metal: {metal} has uninitialised git submodules "
                f"({SUBMODULE_SENTINEL} is missing), so the image's tt-metal build would "
                "fail at CMake configure. Populate them first:\n"
                f"    git -C {metal} submodule update --init --recursive"
            )

        # A FILTERED COPY becomes the build context. Handing BuildKit the raw checkout
        # would transfer the whole worktree (.git alone is ~5.7 GB, plus .cpmcache,
        # python_env and build trees) before the Dockerfile's excludes ever run. The
        # tracked source is a few hundred MB; this copy takes seconds and IS the
        # hermetic input.
        filtered = scratch / "metalsrc"
        _copy_metal_tree(metal, filtered)
        # `git branch -r --contains HEAD` is empty when the commit exists only here,
        # which is the NORMAL case for this tool: community developers package from
        # local branches and forks, and the image carries the tree, so nothing ever
        # fetches this sha. Recorded as a fact about the build, not as a problem.
        on_remote = _git(metal, "branch", "-r", "--contains", "HEAD")
        return MetalSource(
            mode="local",
            context=filtered,
            origin=metal,
            sha=_git(metal, "rev-parse", "HEAD"),
            remote=_remote_url_containing_head(metal, on_remote),
            branch=_git(metal, "rev-parse", "--abbrev-ref", "HEAD"),
            pushed=bool(on_remote),
            # tt-metal's OWN describe invocation (cmake/version.cmake), so the stub tag
            # the Dockerfile creates reproduces the exact PROJECT_VERSION.
            describe=_git(metal, "describe", "--abbrev=10", "--first-parent",
                          "--dirty=-dirty"),
            dirty=bool(_git(metal, "status", "--porcelain")),
            scm_version=scm_version(metal),
        )

    # git mode: the Dockerfile clones; metalsrc becomes an empty placeholder context.
    placeholder = scratch / "empty-metalsrc"
    placeholder.mkdir(parents=True, exist_ok=True)
    sha = resolve_git_ref(src.repo, src.ref)
    return MetalSource(
        mode="git", context=placeholder, origin=None, sha=sha, describe=None,
        dirty=False, scm_version="0.0.0.dev0", git_repo=src.repo, git_ref=sha,
    )


def resolve_git_ref(repo: str, ref: str) -> str:
    """A ref on a remote -> a commit sha. This is where "ref: main" stops being a
    moving target and becomes provenance."""
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    ls = subprocess.run(
        ["git", "ls-remote", repo, ref, f"{ref}^{{}}"], capture_output=True, text=True
    )
    if ls.returncode == 0 and ls.stdout.strip():
        # prefer the peeled tag line when present
        return ls.stdout.strip().splitlines()[-1].split("\t")[0]
    if re.fullmatch(r"[0-9a-f]{7,39}", ref):
        return ref  # short sha: not resolvable via ls-remote, trust it
    raise BuildError(
        f"could not resolve ref {ref!r} on {repo} (git ls-remote found nothing and it "
        "is not a commit sha)"
    )


# ---------------------------------------------------------------------- staging


# Dropped from inside an allowlisted path regardless of what the author wrote. Keep this
# list NARROW and keep every entry justifiable: `source.code` promises "exactly what
# ships", so anything removed here is a promise quietly broken.
#
# Only two justifications qualify:
#   - build detritus that is regenerated (caches, venvs, egg-info, logs), and
#   - model weights, which are a POINTER in this design and would otherwise silently
#     turn a 2 GB image into a 60 GB one.
#
# A blanket `readiness_*` used to live here, meant for bring-up artifacts in autoport
# directories. It also matched `models/common/readiness_check` — a real package models
# import — and produced a ModuleNotFoundError in the finished image with nothing
# anywhere explaining why. Patterns that match a plausible PACKAGE name do not belong
# here; an author who does not want a directory shipped simply does not list it.
CODE_IGNORE = (
    "__pycache__", "*.pyc", ".pytest_cache", "*.egg-info", ".venv", "venv",
    "logs", "*.log",
    "*.safetensors", "*.pt", "*.pth", "*.ckpt", "*.bin", "*.refpt",
)


def stage_code(m: ContainerManifest, metal: Path, dest: Path,
               extra_roots: "Sequence[Path]" = ()) -> "StagedCode":
    """Copy the allowlist into ``dest``, from every root, refusing missing paths.

    A missing path RAISES rather than shipping nothing: the silent miss is the failure
    mode where the image ImportErrors on a consumer long after the push looked fine.
    Returns the rendered file tree for the model card AND everything ``CODE_IGNORE``
    dropped, so a skip can be reported rather than discovered as an ImportError inside
    the finished image.

    ``extra_roots[i]`` is the resolved local tree for ``m.source.extra_code[i]`` -- already
    cloned by the caller if it was a GitSource, because staging should not decide when to
    touch the network. Everything lands in ONE ``dest`` tree regardless of which root it
    came from: the image has a single code overlay, and a file's origin stops being
    observable the moment it is copied.
    """
    if len(extra_roots) != len(m.source.extra_code):
        raise BuildError(
            f"stage_code got {len(extra_roots)} resolved extra root(s) for "
            f"{len(m.source.extra_code)} source.extra_code entries; a root that was "
            "never resolved would silently ship nothing"
        )
    groups = [(metal, m.source.code, "source.code")]
    groups += [(root, extra.paths, "source.extra_code")
               for extra, root in zip(m.source.extra_code, extra_roots)]
    return _copy_allowlist(groups, dest)


def _copy_allowlist(groups: "Sequence[tuple]", dest: Path) -> "StagedCode":
    """Copy each ``(root, paths, field)`` group into ``dest``; a missing path raises."""
    skipped: List[str] = []

    def _ignore_for(root: Path):
        """CODE_IGNORE drops, reported relative to the root being copied.

        The reported path has to be relative to ITS OWN root: a `relative_to(metal)` on a
        file that came from an extra root raises ValueError, which would turn a cosmetic
        skip report into a crash mid-stage.
        """
        def _ignore(dirpath: str, names: List[str]) -> set:
            dropped = set(shutil.ignore_patterns(*CODE_IGNORE)(dirpath, names))
            for n in sorted(dropped):
                skipped.append(str(Path(dirpath).relative_to(root) / n))
            return dropped
        return _ignore

    entries: List[str] = []

    def _copy(root: Path, rel: str, field: str) -> None:
        src = root / rel
        if not src.exists():
            raise BuildError(
                f"{field} entry {rel!r} does not exist under {root} — the "
                "allowlist names exactly what ships, so a missing entry is an error, "
                "not a skip"
            )
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(
                src, target, symlinks=False, dirs_exist_ok=True,
                ignore=_ignore_for(root),
            )
        else:
            shutil.copy2(src, target)
        entries.append(rel + ("/" if src.is_dir() else ""))

    for root, paths, field_name in groups:
        for rel in paths:
            _copy(root, rel, field_name)

    return StagedCode(tree=entries, skipped=skipped)


def _clone_for_code(repo: str, ref: str, into: Path) -> Path:
    """Partial-clone (blobless) a tree only to stage code/ from it (the image build
    re-clones)."""
    subprocess.run(
        ["git", "clone", "--filter=blob:none", repo, str(into)], check=True
    )
    subprocess.run(["git", "-C", str(into), "checkout", ref], check=True)
    return into


def _sha256_tree(root: Path) -> str:
    """A stable digest of the staged code, so the manifest records WHAT shipped."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@dataclass
class StagedCode:
    tree: List[str]        # rendered file tree, for the model card
    skipped: List[str]     # paths CODE_IGNORE dropped, so the caller can report them


@dataclass
class Staged:
    manifest: ContainerManifest
    ctx: Path                 # docker build context
    out: Path                 # HF repo staging dir
    image: str                # docker tag (provisional until retag_to_digest)
    digest: Optional[str] = None  # the image's own config digest, once built
    built: Dict[str, object] = field(default_factory=dict)
    build_args: Dict[str, str] = field(default_factory=dict)
    metal: Optional[MetalSource] = None
    code_tree: List[str] = field(default_factory=list)
    code_skipped: List[str] = field(default_factory=list)


def stage(manifest_path: Path, out_root: Optional[Path] = None) -> Staged:
    """Everything before ``docker build``: resolve, pin, and lay out the context."""
    from .launchers import launcher_for

    manifest_path = Path(manifest_path)
    m = load_container_manifest(manifest_path)
    launcher = launcher_for(m.kind)

    out = (out_root or Path.cwd() / "build") / m.name
    if out.exists():
        shutil.rmtree(out)
    ctx = out / "ctx"
    ctx.mkdir(parents=True)
    if getattr(launcher, "BUILDS_FROM_IMAGE", False):
        return stage_from_image(m, launcher, ctx, out)

    metal = resolve_metal_source(m, scratch=ctx)

    # -- pin every git ref under runtime: ------------------------------------------
    for key in ("vllm", "plugin"):
        entry = m.runtime.get(key)
        if isinstance(entry, dict) and entry.get("repo") and entry.get("ref"):
            entry["sha"] = resolve_git_ref(entry["repo"], entry["ref"])

    # -- a LOCAL plugin checkout, staged like the metal tree ---------------------------
    # v5 shipped the author's own plugin wheel; v5.1 could only clone a pushed ref, so an
    # author iterating on the plugin could not package what they were actually running.
    # The directory is always created (possibly empty) because the Dockerfile COPYs it
    # unconditionally and a missing path would fail the build for every other model.
    plugin_ctx = ctx / "plugin-src"
    plugin_entry = m.runtime.get("plugin") or {}
    plugin_path = plugin_entry.get("path") if isinstance(plugin_entry, dict) else None
    if plugin_path:
        src = Path(plugin_path).expanduser()
        if not (src / "pyproject.toml").is_file() and not (src / "setup.py").is_file():
            raise BuildError(
                f"runtime.plugin.path: {src} does not look like a python package "
                "(no pyproject.toml or setup.py)"
            )
        _copy_plugin_tree(src, plugin_ctx)
        plugin_entry["sha"] = _git(src, "rev-parse", "HEAD") or "unknown"
        plugin_entry["dirty"] = bool(_git(src, "status", "--porcelain"))
    else:
        plugin_ctx.mkdir(parents=True, exist_ok=True)

    # -- a LOCAL vLLM source tree or wheel, and any extra wheels -----------------------
    # v5 shipped the author's own vLLM wheel (--vllm-wheel) and extra wheels
    # (--extra-wheel); both directories are always created because the Dockerfile COPYs
    # them unconditionally.
    vllm_ctx = ctx / "vllm-src"
    wheels_ctx = ctx / "wheels"
    wheels_ctx.mkdir(parents=True, exist_ok=True)
    vllm_entry = m.runtime.get("vllm") or {}

    if isinstance(vllm_entry, dict) and vllm_entry.get("path"):
        src = Path(vllm_entry["path"]).expanduser()
        if not (src / "setup.py").is_file() and not (src / "pyproject.toml").is_file():
            raise BuildError(
                f"runtime.vllm.path: {src} does not look like a python package "
                "(no pyproject.toml or setup.py)"
            )
        _copy_plugin_tree(src, vllm_ctx)
        vllm_entry["sha"] = _git(src, "rev-parse", "HEAD") or "unknown"
        vllm_entry["dirty"] = bool(_git(src, "status", "--porcelain"))
    else:
        vllm_ctx.mkdir(parents=True, exist_ok=True)

    if isinstance(vllm_entry, dict) and vllm_entry.get("wheel"):
        # A wheel filename carries the version and platform tags, so authors reach for a
        # glob (`dist/vllm-*.whl`). Path().glob() rejects an absolute pattern, so split it.
        pat = Path(vllm_entry["wheel"]).expanduser()
        if any(ch in pat.name for ch in "*?["):
            found = sorted(pat.parent.glob(pat.name))
        else:
            found = [pat] if pat.is_file() else []
        if not found:
            raise BuildError(f"runtime.vllm.wheel: no wheel matches {vllm_entry['wheel']}")
        # The Dockerfile installs /ctx/wheels/vllm-*.whl, so the name must survive.
        for w in found:
            if not w.name.startswith("vllm-"):
                raise BuildError(
                    f"runtime.vllm.wheel: {w.name} must be a vllm wheel (vllm-*.whl)"
                )
            shutil.copy2(w, wheels_ctx / w.name)
        vllm_entry["wheel_name"] = found[0].name

    for extra in (m.runtime.get("wheels") or []):
        w = Path(extra).expanduser()
        if not w.is_file():
            raise BuildError(f"runtime.wheels: {w} does not exist")
        if w.name.startswith("vllm-"):
            raise BuildError(
                f"runtime.wheels: {w.name} would be picked up as the vLLM wheel; use "
                "runtime.vllm.wheel for that"
            )
        shutil.copy2(w, wheels_ctx / w.name)

    # -- code/ ----------------------------------------------------------------------
    code_dir = ctx / "code"

    # Every extra root is resolved to a local tree BEFORE staging, so stage_code never
    # decides when to touch the network and a clone failure is reported here, next to the
    # repo that caused it, rather than partway through a copy.
    temporary: List[Path] = []
    extra_roots: List[Path] = []
    try:
        for i, extra in enumerate(m.source.extra_code):
            if isinstance(extra.root, GitSource):
                # Pinned to a resolved sha BEFORE cloning, same as runtime.vllm/plugin
                # above: "ref: main" is a moving target, and the manifest should record
                # the commit that was actually staged, not the branch name that pointed
                # at it.
                extra.root.sha = resolve_git_ref(extra.root.repo, extra.root.ref)
                tmp_extra = ctx / f"extra-code-{i}"
                extra_roots.append(_clone_for_code(extra.root.repo, extra.root.sha, tmp_extra))
                temporary.append(tmp_extra)
            else:
                extra_roots.append(Path(extra.root).expanduser())

        if metal.mode == "local":
            staged_code = stage_code(m, metal.origin, code_dir, extra_roots)
        else:
            # git mode: partial-clone just to stage code/ (the image build re-clones)
            tmp = ctx / "metal-for-code"
            _clone_for_code(metal.git_repo, metal.sha, tmp)
            staged_code = stage_code(m, tmp, code_dir, extra_roots)
            temporary.append(tmp)
    finally:
        # Cleaned up even when cloning or stage_code() raises -- otherwise a failed
        # build leaves multi-GB clones sitting under ctx/ with nothing to remove them.
        for d in temporary:
            shutil.rmtree(d, ignore_errors=True)

    # -- lock ------------------------------------------------------------------------
    lock_name = m.runtime.get("lock")
    if lock_name:
        lock_src = manifest_path.parent / lock_name
        if not lock_src.exists():
            raise BuildError(f"runtime.lock names {lock_src}, which does not exist")
        shutil.copy2(lock_src, ctx / "requirements.lock")

    # -- generated scripts + the packaged docker assets --------------------------------
    header = "#!/bin/bash\nset -euxo pipefail\n"
    (ctx / "install_engine.sh").write_text(
        header + "\n".join(launcher.install_lines(m)) + "\n"
    )
    (ctx / "verify.sh").write_text(header + "\n".join(launcher.verify_lines(m)) + "\n")
    (ctx / "serve-default.sh").write_text(render_default_serve(m, launcher))
    pkg_docker = Path(__file__).parent / "docker"
    shutil.copy2(pkg_docker / "Dockerfile", ctx / "Dockerfile")
    shutil.copy2(pkg_docker / "entrypoint.sh", ctx / "entrypoint.sh")

    # -- provenance + image tag ---------------------------------------------------------
    # PROVISIONAL tag, used only to name the build output. The published tag is derived
    # from the image's own digest once it exists (see retag_to_digest): a tag taken from
    # tt-metal's HEAD is not the image's identity and is wrong in both directions — a
    # republish that changes the plugin pin, the code allowlist or a serve setting without
    # moving that sha reuses the tag, so a consumer's `pull` sees the tag present, skips
    # the load and serves the OLD image while reporting success; and any unrelated commit
    # in the metal tree mints a new 10 GB tag for byte-identical content.
    image = f"tt-model/{m.name}:build-{(metal.sha or 'dev')[:9]}"
    built: Dict[str, object] = {
        "image": image,
        # the repo the author named in the manifest, so `push <dir>` can default to it
        "repo": m.repo,
        "tt_model_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tt_metal": {
            "sha": metal.sha, "describe": metal.describe, "dirty": metal.dirty,
            "scm_version": metal.scm_version, "mode": metal.mode,
            # where the sha lives, so a consumer can actually find it
            "remote": metal.remote or metal.git_repo,
            "branch": metal.branch,
            "pushed": metal.pushed,
        },
        "code_sha256": _sha256_tree(code_dir),
    }
    for key in ("vllm", "plugin"):
        entry = m.runtime.get(key)
        if isinstance(entry, dict) and entry.get("wheel_name"):
            built[key] = {"wheel": entry["wheel_name"]}
            continue
        if isinstance(entry, dict) and entry.get("sha"):
            built[key] = {"sha": entry["sha"]}
            if entry.get("repo"):
                built[key]["repo"] = entry["repo"]
            if entry.get("path"):
                # Recorded, and flagged when uncommitted — the same honesty the metal
                # tree gets, so "pinned" never overstates what was actually shipped.
                built[key]["path"] = str(Path(entry["path"]).expanduser())
                built[key]["dirty"] = bool(entry.get("dirty"))

    # -- docker build args ---------------------------------------------------------------
    # EXTRA_MODELS_DIR is the directory the plugin SCANS for per-model
    # vllm_metadata.json files. A model may state it outright (extra_models_dir) — the
    # layouts in the wild differ — or leave it to be derived from a pip-installed
    # extension. Registering zero architectures is a silent failure, so verify.sh checks
    # the directory actually contains something.
    ext = m.runtime.get("extension")
    emd = m.runtime.get("extra_models_dir")
    if emd:
        extra_models_dir = f"/opt/tt-metal/{emd}"
    elif ext:
        extra_models_dir = f"/opt/tt-metal/{ext}/extra_models"
    else:
        extra_models_dir = ""
    build_args = {
        "BASE_IMAGE": BASE_IMAGE_DEFAULT.format(ubuntu=m.source.ubuntu),
        "UBUNTU_VERSION": m.source.ubuntu,
        "PYTHON_VERSION": m.source.python,
        "METAL_MODE": metal.mode,
        "SCM_VERSION": metal.scm_version,
        "METAL_DESCRIBE": metal.describe or "v0.0.0",
        "EXTRA_MODELS_DIR": extra_models_dir,
        # suppress builtin registration ONLY when the model brings its own registration —
        # "0" for a builtin-registry model would register zero architectures
        "TT_VLLM_BUILTIN_MODELS": "0" if extra_models_dir else "",
        "TT_MODEL_KIND": m.kind,
        "MODEL_NAME": m.name,
        "MODEL_REPO": m.repo,
        "MODEL_WEIGHTS": m.weights_repo,
        "MODEL_ARCH": m.arch,
        "MODEL_PROFILES": ",".join(m.profile_names()),
        # The tag is the image's digest, which is the right identity but tells a human
        # nothing. `docker inspect` is where someone triaging a mystery image looks, so the
        # source commits belong in the labels. org.opencontainers.image.revision is the
        # standard key for "the commit this was built from".
        "MODEL_TT_METAL_SHA": metal.sha or "",
        "MODEL_TT_METAL_DESCRIBE": metal.describe or "",
        "MODEL_PLUGIN_SHA": str(
            ((m.runtime.get("plugin") or {}).get("sha")
             or (m.runtime.get("plugin") or {}).get("version") or "")
        ),
    }
    if metal.mode == "git":
        build_args["METAL_GIT_REPO"] = metal.git_repo or ""
        build_args["METAL_GIT_REF"] = metal.git_ref or ""

    return Staged(manifest=m, ctx=ctx, out=out, image=image, built=built,
                  build_args=build_args, metal=metal, code_tree=staged_code.tree,
                  code_skipped=staged_code.skipped)


def _local_image(ref: str) -> Dict[str, object]:
    """Id, user and labels of an image on this machine; raises when it is not here."""
    r = subprocess.run(["docker", "image", "inspect", ref, "--format", "{{json .}}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise BuildError(
            f"runtime.base_image {ref} is not on this machine. Pull it first (for a "
            "published package: tt-model pull <org/name>) or build it with tt-model package"
        )
    data = json.loads(r.stdout)
    config = data.get("Config") or {}
    return {"id": data.get("Id", ""), "user": config.get("User") or "",
            "labels": config.get("Labels") or {}}


def stage_from_image(m: ContainerManifest, launcher, ctx: Path, out: Path) -> Staged:
    """Stage a kind built FROM an existing package image (``kind: cohost``): no tt-metal
    build, just tt-cohost pinned to a commit, extra packages and code on top of the base."""
    rt = m.runtime
    base = _local_image(rt["base_image"])
    cohost = rt["tt_cohost"]
    cohost["sha"] = resolve_git_ref(cohost["repo"], cohost["ref"])
    if not re.fullmatch(r"[0-9a-f]{40}", cohost["sha"]):
        raise BuildError(
            f"runtime.tt_cohost.ref {cohost['ref']!r}: use a branch, a tag or a full "
            "40-character commit sha; the image build cannot fetch a short sha"
        )

    temporary: List[Path] = []
    groups = []
    try:
        for i, entry in enumerate(rt.get("code") or []):
            extra = ExtraCode.model_validate(entry)
            if isinstance(extra.root, GitSource):
                sha = resolve_git_ref(extra.root.repo, extra.root.ref)
                root = _clone_for_code(extra.root.repo, sha, ctx / f"code-src-{i}")
                temporary.append(root)
            else:
                root = Path(extra.root).expanduser()
            groups.append((root, extra.paths, "runtime.code"))
        staged_code = _copy_allowlist(groups, ctx / "code")
    finally:
        for d in temporary:
            shutil.rmtree(d, ignore_errors=True)
    (ctx / "code").mkdir(exist_ok=True)
    # code/ ships in the repo itself; the roots are the author's paths and are not published.
    rt.pop("code", None)

    header = "#!/bin/bash\nset -euxo pipefail\n"
    (ctx / "verify.sh").write_text(header + "\n".join(launcher.verify_lines(m)) + "\n")
    (ctx / "serve-default.sh").write_text(render_default_serve(m, launcher))
    shutil.copy2(Path(__file__).parent / "docker" / "entrypoint.sh", ctx / "entrypoint.sh")
    (ctx / "Dockerfile").write_text(
        render_cohost_dockerfile(m, user=str(base["user"]), code=staged_code.tree))

    labels = base["labels"]
    image = f"tt-model/{m.name}:build-{cohost['sha'][:9]}"
    built: Dict[str, object] = {
        "image": image,
        "repo": m.repo,
        "tt_model_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_image": {"ref": rt["base_image"], "id": base["id"]},
        "tt_cohost": {"repo": cohost["repo"], "sha": cohost["sha"]},
        "code_sha256": _sha256_tree(ctx / "code"),
    }
    # The base image's labels name these commits but not their repos: the card shows them as
    # the base image's, not as an unpublished local checkout.
    revision = labels.get("org.opencontainers.image.revision")
    describe = labels.get("org.tenstorrent.tt-model.tt-metal")
    if revision or describe:
        built["tt_metal"] = {"sha": revision or describe, "describe": describe or "",
                             "in_base_image": True}
    if labels.get("org.tenstorrent.tt-model.plugin"):
        built["plugin"] = {"sha": labels["org.tenstorrent.tt-model.plugin"], "in_base_image": True}
    return Staged(manifest=m, ctx=ctx, out=out, image=image, built=built,
                  code_tree=staged_code.tree, code_skipped=staged_code.skipped)


def _git_url(repo: str) -> str:
    """``repo`` as a URL BuildKit's ``ADD`` fetches as git (it needs the ``.git`` suffix)."""
    return repo if repo.endswith(".git") or repo.startswith("git@") else repo.rstrip("/") + ".git"


def render_cohost_dockerfile(m: ContainerManifest, *, user: str, code: Sequence[str]) -> str:
    """The Dockerfile of a co-host image: ``runtime.base_image`` + tt-cohost at its pinned sha.

    ``--no-deps`` everywhere: the members share the base image's ttnn, vLLM and plugin, and
    nothing installed on top may move them.
    """
    rt = m.runtime
    cohost = rt["tt_cohost"]
    packages = " ".join(shlex.quote(p) for p in rt.get("packages") or [])
    # Only the shipped paths and their parents (COPY gives an existing parent the context's
    # mode): touching the base's own files would copy them into a new layer.
    shipped = sorted(f"/opt/tt-metal/{c.rstrip('/')}" for c in code)
    parents = sorted({"/opt/tt-metal/" + "/".join(c.rstrip("/").split("/")[:i])
                      for c in code for i in range(1, c.rstrip("/").count("/") + 1)})
    lines = [
        "# syntax=docker/dockerfile:1.7-labs",
        f"# Generated by tt-model {__version__} for {m.name} (kind {m.kind}).",
        "FROM scratch AS tt-cohost-src",
        f"ADD {_git_url(cohost['repo'])}#{cohost['sha']} /",
        "",
        f"FROM {rt['base_image']}",
        "USER root",
        f"RUN --mount=from={UV_IMAGE},source=/uv,target=/bin/uv \\",
        "    --mount=from=tt-cohost-src,target=/tmp/tt-cohost,rw \\",
        '    UV_NO_CACHE=1 uv pip install --python "$VENV/bin/python" --no-deps \\',
        f"    /tmp/tt-cohost{(' ' + packages) if packages else ''}",
    ]
    if shipped:
        lines += [
            "COPY code/ /opt/tt-metal/",
            # the context carries the author's umask; the serve uid owns nothing in the image
            f"RUN chmod -R a+rX {' '.join(shipped)} \\",
            *([f"    && chmod a+rX {' '.join(parents)} \\"] if parents else []),
            f'    && "$VENV/bin/python" -m compileall -q {" ".join(shipped)}',
        ]
    lines += [
        "COPY --chmod=0755 entrypoint.sh /usr/local/bin/entrypoint.sh",
        "COPY --chmod=0755 serve-default.sh /usr/local/bin/serve-default.sh",
        f"ENV TT_MODEL_KIND={m.kind}",
    ]
    if user:
        lines.append(f"USER {user}")
    lines += [
        "COPY --chmod=0755 verify.sh /ctx/verify.sh",
        "RUN bash /ctx/verify.sh",
        f'LABEL org.tenstorrent.tt-model="{m.name}" \\',
        f'      org.tenstorrent.tt-model.repo="{m.repo}" \\',
        f'      org.tenstorrent.tt-model.kind="{m.kind}" \\',
        f'      org.tenstorrent.tt-model.base-image="{rt["base_image"]}" \\',
        f'      org.tenstorrent.tt-model.tt-cohost="{cohost["sha"]}"',
        'ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]',
        'CMD ["/usr/local/bin/serve-default.sh"]',
    ]
    return "\n".join(lines) + "\n"


def render_default_serve(m: ContainerManifest, launcher) -> str:
    """The image's default CMD: serve the default profile, correctly configured.

    Without this the image had NO default command — ``ENTRYPOINT`` simply exec'd its
    arguments. A Docker image invites ``docker run``, but the correct invocation lived
    only in the manifest, on the host, inside tt-model: the mesh, the tt additional-config,
    the builtin-registry suppression and the launcher flags are all supplied by
    ``tt-model serve``. Run directly, the server started and emitted nonsense — no error
    anywhere. Baking the default profile's env and argv makes the image self-describing:
    a bare ``docker run`` either does the right thing or says exactly what is missing.

    tt-model still passes explicit argv, which overrides CMD, so its own path is unchanged.
    """
    from .container import published_ports

    # The wire manifest is what the launcher consumes; render a throwaway one just to
    # resolve the default profile the same way a consumer would.
    wire = m.to_wire(image_tag="unresolved", tt_metal_version="unresolved",
                     tt_kernel_version=__version__, hostname="", created_at="")
    assert wire.container is not None
    profile = wire.container.resolve_profile()
    argv = launcher.serve_argv(wire, profile)
    env = launcher.serve_env(wire, profile)

    exports = "\n".join(
        f"export {k}={shlex.quote(str(v))}" for k, v in sorted(env.items())
    )
    command = " ".join(shlex.quote(a) for a in argv)
    # every port the server listens on: one, or each member's and the status port for a group
    publish = "".join(f"      --publish {p}:{p} \\\n" for p in published_ports(wire, profile))
    return f"""#!/bin/bash
# Generated by tt-model. The default profile ({profile.name}) of this image, launched the
# way `tt-model serve` launches it. Overridden by any command passed to `docker run`.
set -euo pipefail

if [ ! -e /dev/tenstorrent ]; then
  cat >&2 <<'USAGE'
This image needs Tenstorrent devices and a specific host setup, and was started without
them. It is normally launched with:

    tt-model serve <org/name>

To run it directly, all of these are required:

    docker run --rm \\
      --device /dev/tenstorrent \\
      --ipc host \\
      --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \\
      --volume "$HOME/.cache/huggingface:/hf" \\
      --volume "<a writable dir>:/cache" \\
      --user "$(id -u):$(id -g)" \\
{publish}      <image>

The hugepages mount must be exactly /dev/hugepages-1G: umd matches that path in
/proc/mounts. Weights are NOT in this image; they are read from the mounted HF cache.
Under ROOTLESS docker use --user 0:0 instead: that daemon maps your uid to container
root, so "$(id -u)" there names an identity that owns none of the mounts.
USAGE
  exit 1
fi

{exports}

exec {command}
"""


def build_argv(staged: Staged) -> List[str]:
    argv = ["docker", "build", "--progress=plain", "--tag", staged.image]
    if staged.metal is not None:
        argv += ["--build-context", f"metalsrc={staged.metal.context}"]
    for k, v in staged.build_args.items():
        argv += ["--build-arg", f"{k}={v}"]
    argv += [str(staged.ctx)]
    return argv


# ------------------------------------------------------------- the interrupt guard

_STAGE_RE = re.compile(r"^#\d+ \[(?P<stage>[^]]+)\]")


class InterruptGuard:
    """Run a long child survivably.

    The child gets its own process group — a terminal Ctrl-C otherwise goes straight to
    it and there is nothing left to intercept. On a TTY the first SIGINT prints a warning
    (elapsed, current stage, what a cancel costs) and the work CONTINUES; only a second
    SIGINT within ``window_s`` cancels. SIGTERM, or SIGINT with no TTY (nobody there to
    press twice), cancels immediately.
    """

    def __init__(self, describe: str, window_s: float = 10.0, on_cancel_note: str = "",
                 tty: Optional[bool] = None, warn: Callable[[str], None] = None):
        self.describe = describe
        self.window_s = window_s
        self.on_cancel_note = on_cancel_note
        self.tty = sys.stdin.isatty() if tty is None else tty
        self.warn = warn or (lambda s: sys.stderr.write(s))
        self.started = time.monotonic()
        self.armed_until = 0.0
        self.cancelled = False
        self.current_stage = ""
        self._proc: Optional[subprocess.Popen] = None
        self._old: Dict[int, object] = {}

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._old[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc):
        for sig, handler in self._old.items():
            signal.signal(sig, handler)
        return False

    def spawn(self, argv: List[str], **popen_kw) -> subprocess.Popen:
        self._proc = subprocess.Popen(argv, start_new_session=True, **popen_kw)
        return self._proc

    def elapsed(self) -> str:
        s = int(time.monotonic() - self.started)
        return (f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600
                else f"{s // 60}m {s % 60:02d}s")

    def note_line(self, line: str) -> None:
        """Feed output through so the warning can name the stage being lost."""
        m = _STAGE_RE.match(line)
        if m:
            self.current_stage = m.group("stage")

    def _handle(self, sig, frame):
        now = time.monotonic()
        if sig == signal.SIGINT and self.tty and now >= self.armed_until and not self.cancelled:
            self.armed_until = now + self.window_s
            stage = f"   ·   current stage: {self.current_stage}" if self.current_stage else ""
            self.warn(
                f"\n⚠  Interrupt received — {self.describe} is STILL RUNNING.\n"
                f"     elapsed   {self.elapsed()}{stage}\n"
                f"     {self.on_cancel_note}\n"
                f"   Press Ctrl-C again within {int(self.window_s)}s to cancel, "
                f"or ignore this to continue.\n"
            )
            return
        self._cancel()

    def _cancel(self):
        self.cancelled = True
        if self._proc and self._proc.poll() is None:
            try:
                os.killpg(self._proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and self._proc.poll() is None:
                time.sleep(0.2)
            if self._proc.poll() is None:
                try:
                    os.killpg(self._proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


# ---------------------------------------------------------------------- the build


def run_build(staged: Staged, echo: Optional[Callable[[str], None]] = None) -> None:
    """``docker build``, streamed live + teed to a log, under the interrupt guard."""
    log_path = build_log_path(staged.manifest.name)
    argv = build_argv(staged)

    with open(log_path, "w") as log, InterruptGuard(
        "the build",
        on_cancel_note=("Cancelling loses this stage's remaining work. The BuildKit/"
                        "ccache/CPM caches stay warm, so a re-run resumes there."),
    ) as guard:
        log.write("+ " + " ".join(argv) + "\n")
        proc = guard.spawn(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                guard.note_line(line)
                log.write(line)
                log.flush()
                if echo:
                    echo(line.rstrip("\n"))
        finally:
            code = proc.wait()

        if guard.cancelled:
            raise KeyboardInterrupt(
                f"build cancelled after {guard.elapsed()}\n"
                f"    kept      BuildKit/ccache/CPM caches — a re-run resumes there\n"
                f"    log       {log_path}"
            )
        if code != 0:
            raise BuildError(f"docker build failed (exit {code}); full log: {log_path}")


def image_digest(image: str) -> str:
    """The image's identity — what ``docker inspect`` reports as ``.Id``.

    It changes if and only if the image changes. Everything that made the old tag
    unreliable (the plugin pin, the code allowlist, serve settings, the base image) is
    inside it. Which digest it is depends on the builder's image store (config digest on
    the classic store, manifest digest on containerd), so a consumer may report a different
    id for the same image; ``container_cli._image_is_current`` allows for that.
    """
    r = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        capture_output=True, text=True,
    )
    digest = r.stdout.strip()
    if r.returncode != 0 or not digest.startswith("sha256:"):
        raise BuildError(
            f"could not read the digest of {image}: {(r.stderr or r.stdout).strip()[:300]}"
        )
    return digest


def retag_to_digest(staged: "Staged") -> str:
    """Retag the built image by its digest and return the final tag.

    Done BEFORE the OCI export so the exported layout carries the final name — the tag a
    consumer's ``docker load`` will produce has to be the one the manifest records, or
    ``pull`` looks for an image that is present under another name.

    The provisional build tag is dropped afterwards: leaving both would make every build
    look like two images to ``docker images``.
    """
    digest = image_digest(staged.image)
    final = f"tt-model/{staged.manifest.name}:{digest.split(':', 1)[1][:12]}"
    if final != staged.image:
        r = subprocess.run(["docker", "tag", staged.image, final],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise BuildError(f"could not tag {final}: {r.stderr.strip()[:300]}")
        subprocess.run(["docker", "image", "rm", staged.image],
                       capture_output=True, text=True)
    staged.image = final
    staged.digest = digest
    staged.built["image"] = final
    staged.built["image_digest"] = digest
    return final


def freeze_from_image(image: str, *, exclude: Sequence[str] = ()) -> str:
    """The exact python env inside the built image, as a requirements lock.

    This is what turns the FIRST build of a model (which resolves live) into every later
    build being reproducible: commit the result and name it under ``runtime.lock``.

    Only what an index can serve again goes in. The launchers also install packages from
    local sources inside the image -- ttnn editable from /opt/tt-metal, the plugin
    checkout, the model's extension, local wheels -- and those carry a PEP 610
    ``direct_url.json``; their versions exist nowhere else (ttnn's scm version even moves
    with every commit of the tree), so pinning them makes the lock unsatisfiable on the
    very next rebuild. ``exclude`` names what the kind rebuilds regardless of the lock
    (vLLM's empty-target sdist build, whose ``+empty`` version is on no index either).
    """
    code = (
        "import importlib.metadata as md\n"
        "for d in sorted(md.distributions(), key=lambda d: (d.metadata['Name'] or '').lower()):\n"
        "    origin = 'local' if d.read_text('direct_url.json') is not None else 'index'\n"
        "    print(f\"{d.metadata['Name']}=={d.version}\\t{origin}\")\n"
    )
    r = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "/opt/tt-venv/bin/python", image, "-c", code],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise BuildError(f"could not freeze the image env: {r.stderr[-800:]}")
    return lock_from_freeze(r.stdout, exclude=exclude)


def _dist_key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_from_freeze(freeze: str, *, exclude: Sequence[str] = ()) -> str:
    """Turn the in-image freeze into a lock ``uv pip install -r`` can satisfy.

    Each freeze line is ``name==version`` optionally followed by a tab and ``local`` or
    ``index`` (how the distribution got there). Dropped: local-origin distributions, the
    names in ``exclude``, and any repeat of a name already emitted -- a tree that carries a
    stale egg-info beside its editable install freezes as two ttnn pins, which no resolver
    can satisfy.
    """
    skip = {_dist_key(n) for n in exclude}
    seen: set = set()
    out: List[str] = []
    for line in freeze.splitlines():
        line = line.strip()
        if not line:
            continue
        pin, _, origin = line.partition("\t")
        key = _dist_key(pin.split("==", 1)[0])
        if origin.strip() == "local" or key in skip or key in seen:
            continue
        seen.add(key)
        out.append(pin)
    return "".join(f"{pin}\n" for pin in out)


def _https_repo_url(repo: str) -> Optional[str]:
    """A git remote in any common spelling -> a browsable https URL, or None."""
    if repo.startswith("git@"):  # git@github.com:org/repo(.git)
        host, sep, path = repo[4:].partition(":")
        if not sep:
            return None
        repo = f"https://{host}/{path}"
    if repo.endswith(".git"):
        repo = repo[:-4]
    return repo.rstrip("/") if repo.startswith(("https://", "http://")) else None


def _pinned_sha(sha: str, repo: Optional[str], *, public: bool = True,
                flags: str = "") -> str:
    """A provenance cell. The sha appears ONLY as a working public link: a commit a
    reader cannot fetch (not pushed, or from a local path) is not shown at all — the
    cell says where the build came from instead."""
    url = _https_repo_url(repo) if (repo and public) else None
    if url and sha and sha != "unknown":
        cell = f"[`{sha}`]({url}/commit/{sha})"
    else:
        cell = "a local checkout — commit not published"
    return cell + (f" {flags}" if flags else "")


def _base_image_cell(sha: str, describe: Optional[str] = None) -> str:
    """A provenance cell for what the image inherits from ``runtime.base_image``."""
    named = f" (`{describe}`)" if describe and describe != sha else ""
    return f"`{sha}`{named}, from the base image"


TT_MODEL_MANAGER_URL = "https://github.com/tenstorrent/tt-model-manager"
TT_CLI_PREREQUISITES_URL = "https://github.com/tenstorrent/tt-cli/blob/main/docs/prerequisites.md"


def _card_tags(m: ContainerManifest) -> set:
    """Repo tags for a container package, including every board it declares.

    ``hub.search`` filters on these, so an untagged package cannot be found by the one
    question a consumer actually asks -- "what runs on my box". The v5 and v6 paths have
    always tagged their mesh topology; the container path tagged none, which left every
    v5.1 package invisible to that search.

    EVERY profile is tagged, not just the default: one image serves them all, and tagging
    only the default would hide a model from owners of the other board it was authored
    for. Resolved, never raw -- ``serve_profiles`` entries inherit ``hardware`` from the
    flat ``serve:`` block, so a raw read yields None for exactly the single-profile
    manifests this is meant to cover.

    Board labels say what the author VALIDATED. They are narrower than what will actually
    run: ``compare()`` gates on arch + device_count, and P150x4 and P300x2 are both a
    (1, 4) mesh, so a p300x2 package runs unwarned on a p150x4 box. Tagging the chip count
    too would say that, but it is vocabulary no consumer parses yet -- see the tt-cli
    ``_classify`` fallthrough, which files unknown tags under "arch".
    """
    from . import TT_MODEL_TAG

    tags = {TT_MODEL_TAG, m.arch, m.kind, "tt-model-container"}
    for name in m.profile_names():
        hardware = m.resolve_profile(name).hardware
        if hardware:
            tags.add(hardware.strip().lower())
    return tags


_LICENSE_NAME_SLUG_DROP = re.compile(r"[^a-z0-9.-]+")


def _license_name_slug(name: Optional[str]) -> Optional[str]:
    """``card.license.name`` as the slug the Hub's ``license_name`` field accepts.

    ``name`` is a human-readable licence title: it is what the card's License row shows a
    reader, so "MiniMax Model License Agreement" is the right thing for an author to write.
    The FRONTMATTER key of the same name is not prose — the Hub validates it server-side
    against a slug shape and rejects the README commit with ``"license_name" must only
    contain lowercase characters``. That rejection lands inside ``push``, after the
    multi-hour build and the multi-GB upload, which is the one place this must not be
    discovered; and on a ``huggingface_hub`` old enough to still have
    ``upload_large_folder``, there is no client-side YAML validation at all, so it was
    published invalid and unindexed instead of refused.

    So derive the slug rather than refusing the title: the prose stays prose where a human
    reads it, and the indexed field gets the shape the index requires.
    """
    if not name:
        return name
    slug = _LICENSE_NAME_SLUG_DROP.sub("-", name.lower()).strip("-.")
    # Collapse the runs the substitution can leave ("Apache 2.0 / MIT" -> "apache-2.0-mit").
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or None


def _flat_text(value: Optional[str]) -> Optional[str]:
    return " ".join(value.split()) if isinstance(value, str) else value


def _card_license_frontmatter(card) -> Dict[str, object]:
    """The Hub's ``license`` / ``license_name`` / ``license_link`` keys for a card."""
    if not (card and card.license):
        return {}
    data: Dict[str, object] = {"license": _flat_text(card.license.id)}
    # Only beside `other`, which is the case the Hub documents these two keys for.
    # Beside a standard id their acceptance is unverified, and the Hub would decide
    # at commit time — after the build.
    if data["license"] == "other":
        if card.license.name:
            data["license_name"] = _license_name_slug(_flat_text(card.license.name))
        if card.license.link:
            data["license_link"] = _flat_text(card.license.link)
    return data


def _card_frontmatter(m: ContainerManifest) -> List[str]:
    """The card's YAML frontmatter: the tags, plus the standard HF metadata keys.

    ``license`` / ``license_name`` / ``license_link`` / ``pipeline_tag`` / ``base_model``
    are the Hub's OWN field names, not tt-model's invention, which is the point: the Hub
    indexes them and ``huggingface_hub``'s ``ModelInfo`` hands them to any consumer
    directly. A licence buried in prose is a licence every tool has to scrape for.
    """
    import yaml

    from .launchers import default_pipeline_tag

    # Frontmatter values are emitted verbatim into YAML, so a stray newline becomes a
    # multi-line scalar in a field the Hub validates on commit. The input here is a WIRE
    # manifest another tt-model may have written, so normalise rather than trust it.
    def _flat(value: Optional[str]) -> Optional[str]:
        return " ".join(value.split()) if isinstance(value, str) else value

    card = m.card
    data: Dict[str, object] = {"tags": sorted(_card_tags(m))}
    data.update(_card_license_frontmatter(card))
    # Left unset, the Hub shows no task on the repo, so it never appears in the task
    # filter a consumer browses by. The launcher knows its own default (text generation
    # for a vLLM server, nothing for a dit server); the author can always override.
    pipeline = _flat(card.pipeline_tag if card else None) or default_pipeline_tag(m.kind, m.runtime)
    if pipeline:
        data["pipeline_tag"] = pipeline
    # Defaulted rather than required: the weights repo IS the upstream model, and stating
    # the lineage is what makes this package show up on that model's own Hub page.
    data["base_model"] = [_flat(b) for b in
                          ((card.base_model if card else None) or [m.weights_repo])]
    summary = _flat(card.summary) if card else None
    if summary:
        data[TT_MODEL_SUMMARY_KEY] = summary
    dumped = yaml.safe_dump(data, sort_keys=False, default_flow_style=False).rstrip()
    return ["---", dumped, "---", ""]


def _card_section(heading: str, body: Optional[str]) -> List[str]:
    """One ``## heading`` section, or nothing at all when the author wrote nothing."""
    if not (body or "").strip():
        return []
    return [f"## {heading}", "", body.rstrip(), ""]


def _card_required_section(heading: str, body: Optional[str], missing: str) -> List[str]:
    """A section rendered even when empty.

    Silence reads as "this model has no limitations" or "its performance was not worth
    stating". Saying the author did not provide it is both true and visible, and it is
    the same absence a catalog listing turns on (see docs/publishing.md).
    """
    text = (body or "").strip() or f"_{missing}_"
    return [f"## {heading}", "", text, ""]


def _cell(value: object) -> str:
    """One Markdown table cell: whitespace collapsed, pipes escaped.

    Author strings land here verbatim otherwise, and both failure modes were easy to hit:
    a `|` in "30B MoE | 3B active" adds a column, and a trailing newline — which every
    `>`-folded YAML scalar has, and the shipped example uses `>` for five neighbouring
    fields — ends the table mid-row and spills the remaining rows out as loose text.
    """
    return " ".join(str(value).split()).replace("|", "\\|")


def _card_at_a_glance(m: ContainerManifest) -> List[str]:
    """A scannable fact table, derived wherever the manifest already knows the answer.

    Only rows that have a value: a row reading "unknown" is worse than a shorter table.
    Deliberately no Model CI row — until that gate exists (DEVSTACK-430) any value would
    be a claim frozen at build time that no consumer could refresh.
    """
    card = m.card
    profiles = [m.resolve_profile(n) for n in m.profile_names()]
    boards = sorted({p.hardware for p in profiles if p.hardware})
    contexts = [p.max_model_len for p in profiles if p.max_model_len]
    rows = [
        ("Hardware", ", ".join(boards) if boards else None),
        ("Context", f"{max(contexts):,} tokens" if contexts else None),
        ("License", (card.license.name or card.license.id)
         if (card and card.license) else None),
    ]
    present = [(label, value) for label, value in rows if value]
    if not present:
        return []
    lines = ["## At a glance", "", "| | |", "| --- | --- |"]
    lines += [f"| {label} | {_cell(value)} |" for label, value in present]
    lines.append("")
    return lines


def _card_boards(m: ContainerManifest) -> List[str]:
    """Every board a profile targets, in profile order, once each."""
    boards: List[str] = []
    for name in m.profile_names():
        hw = m.resolve_profile(name).hardware
        if hw and hw not in boards:
            boards.append(hw)
    return boards


def _card_prerequisites(m: ContainerManifest) -> List[str]:
    """What a box needs before the Quickstart works: derived, then the author's extras."""
    boards = _card_boards(m)
    lines = [
        "## Prerequisites",
        "",
        f"- The [Tenstorrent CLI]({TT_CLI_PREREQUISITES_URL}), `tt`: `uv tool install tenstorrent` "
        "(or use tt-model alone, see the Quickstart)",
        "- Docker",
    ]
    if boards:
        lines.append("- Tenstorrent hardware: " + " or ".join(f"**{b}**" for b in boards))
    # Same list as the derived bullets: a blank line or a bare line would split it in two.
    extra = (m.card.prerequisites or "") if m.card else ""
    lines += [l if l.startswith(" ") or re.match(r"([-*]|\d+[.)]) ", l) else f"- {l}"
              for l in extra.strip().splitlines() if l.strip()]
    return lines + [""]


def _card_capabilities(m: ContainerManifest) -> List[str]:
    """The ``## Capabilities`` section: what a client actually sends.

    Derived, not authored. The endpoint shape follows from ``kind``, and the two
    capability parsers are already in the manifest because the launcher turns them into
    vLLM flags (``launchers`` -> ``--tool-call-parser`` / ``--reasoning_parser``). A card
    that omits them tells a reader the model cannot do tool calling when in fact the
    server was started for it — the most expensive kind of wrong, since the client
    silently gets prose back instead of ``tool_calls``.
    """
    from .launchers import launcher_for
    from .manifest import DEFAULT_PORT

    launcher = launcher_for(m.kind)
    lines = ["## Capabilities", ""]
    if hasattr(launcher, "card_members"):
        lines += _card_group_members(launcher.card_members(m.runtime))
    elif launcher.OPENAI_COMPATIBLE:
        lines += [
            f"The server speaks the OpenAI API at `http://127.0.0.1:{DEFAULT_PORT}/v1` "
            # Not "the port `tt serve` reported": the Quickstart offers a tt-model-only
            # path too, and a reader who took it never ran `tt serve`.
            "(or whichever port your serve command reported; chat completions, "
            f"completions, and `/v1/models`). Pass `\"model\": \"{m.weights_repo}\"` — "
            "the weights id, not this package's name.",
            "",
        ]
        lines += _capability_notes(m)
    else:
        lines += [
            f"This package exposes {launcher.SERVER_DESC} on port {DEFAULT_PORT}, "
            "**not** an OpenAI-compatible chat API — its request and response shapes are "
            "the model's own. "
            + (
                "See the author's notes for the payload it expects."
                if m.card and ((m.card.usage or "").strip()
                               or (m.card.quickstart or "").strip()
                               or (m.card.description or "").strip())
                # No author text to point at: sending the reader "above" would be a dead
                # end, so name the two places the contract actually lives.
                else "For the payload it expects, see the server's own routes (`GET /docs` "
                     "on a FastAPI app) or the model code under `code/` in this repo."
            ),
            "",
        ]
    # After the derived text: the author adds to a described endpoint (a request schema,
    # an example payload). Most needed by the kinds whose API only they can document.
    if m.card and (m.card.usage or "").strip():
        lines += [m.card.usage.rstrip(), ""]
    return lines


def _card_group_members(members) -> List[str]:
    """A co-host group's servers: each member on the serve's port plus its offset."""
    lines = [
        f"Each member is its own server. The ports below count from `{DEFAULT_PORT}`; if the "
        "serve reported another first port, shift them by the same amount.",
        "",
        "| member | port | API | `\"model\"` to send |",
        "| --- | --- | --- | --- |",
    ]
    for name, kind, offset, model in members:
        api = ("OpenAI (`/v1`: chat completions, completions, `/v1/models`)" if kind == "vllm"
               else "the model's own")
        lines.append(f"| {_cell(name)} | {DEFAULT_PORT + offset} | {api} | "
                     + (f"`{_cell(model)}`" if model else "—") + " |")
    status = DEFAULT_PORT + max(offset for _, _, offset, _ in members) + 1
    lines += [f"| status | {status} | `GET /`: each member's readiness and memory | — |", ""]
    return lines


def _capability_notes(m: ContainerManifest) -> List[str]:
    """Tool-calling and reasoning notes, qualified per profile when profiles disagree.

    Capabilities deep-merge per profile, so two profiles of one image can start the
    server with different parsers. Reading only the default and stating the result flat
    was wrong in both directions: a `tools` profile the default lacked went unmentioned,
    and a reasoning parser only the default set was claimed for every profile — directly
    under a table inviting the reader to pick a different one.
    """
    # vLLM 0.11.1 renamed `reasoning_content` to `reasoning`; 0.16.0 dropped the old name.
    ver = re.match(r"(\d+)\.(\d+)\.(\d+)", str((m.runtime.get("vllm") or {}).get("version") or ""))
    if not ver:  # a wheel, a source tree or the fork: the version is unknown here
        field = "`reasoning` (`reasoning_content` on vLLM before 0.11.1)"
    elif tuple(map(int, ver.groups())) >= (0, 11, 1):
        field = "`reasoning`"
    else:
        field = "`reasoning_content`"

    def _sentences(cap) -> List[str]:
        out = []
        if cap and cap.tool_parser:
            out.append(
                f"tool calling is enabled (`--tool-call-parser {cap.tool_parser}`): a "
                "request that passes `tools` comes back with `tool_calls` and "
                "`finish_reason: tool_calls`"
            )
        if cap and cap.reasoning_parser:
            out.append(
                f"reasoning output is separated (`--reasoning_parser "
                f"{cap.reasoning_parser}`): the thinking text arrives in "
                f"{field}, apart from `content`"
            )
        return out

    per_profile = [(name, _sentences(m.resolve_profile(name).capabilities))
                   for name in m.profile_names()]
    if all(s == per_profile[0][1] for _, s in per_profile):
        # One answer for the whole image: state it once, unqualified.
        lines = []
        for sentence in per_profile[0][1]:
            lines += [sentence[0].upper() + sentence[1:] + ".", ""]
        return lines
    # Mark the default. "On `--profile tools`: ..." reads as "only if you pass this",
    # which is the wrong answer when `tools` is what a bare `serve` already gives you —
    # the same class of mistake as claiming the default's capabilities for every profile.
    default = m.resolved_default()
    lines = []
    for name, sentences in per_profile:
        if sentences:
            where = f"On `--profile {name}`" + (" (the default)" if name == default else "")
            lines += [f"{where}: " + "; ".join(sentences) + ".", ""]
    return lines


def render_model_card(m: ContainerManifest, built: Dict[str, object]) -> str:
    """The generated README.md for the HF repo.

    The order is the reader's order: what the model is and what hardware it needs
    first, then how to run it, then (only when there is a choice) the profile table,
    then what a client actually sends (``Capabilities``), then where to report a problem,
    then provenance. Provenance names each component by its official name and shows a
    commit only as a working public link.
    """
    from . import TT_MODEL_TAG
    from .launchers import launcher_for
    from .manifest import DEFAULT_PORT

    tt_metal = built.get("tt_metal") or {}
    boards = _card_boards(m)
    title = m.name + (" on Tenstorrent " + " and ".join(boards) if boards else "")
    lines = _card_frontmatter(m) + [f"# {title}", ""]
    if m.card and (m.card.attribution or "").strip():
        lines += ["\n".join(f"> {l}".rstrip() for l in m.card.attribution.strip().splitlines()),
                  ""]
    if m.card and (m.card.description or "").strip():
        lines += [m.card.description.strip(), ""]

    # Hardware requirement, up front. One profile: the whole launch config in a
    # sentence. Several: the targets here, the details in the table below.
    profiles = [m.resolve_profile(n) for n in m.profile_names()]
    if len(profiles) == 1:
        p = profiles[0]
        detail = []
        if p.max_model_len:
            detail.append(f"{p.max_model_len:,}-token context")
        if p.max_num_seqs:
            detail.append(f"up to {p.max_num_seqs} concurrent sequences")
        lines += [
            f"Runs on Tenstorrent **{p.hardware}** (mesh `{p.mesh_device}`)"
            + (" — " + ", ".join(detail) if detail else "") + ".",
            "",
        ]
    else:
        targets = " or ".join(f"**{b}**" for b in boards)
        lines += [f"Runs on Tenstorrent {targets} — see the serving profiles below.", ""]

    weight_refs = [m.weights_ref] + m.auxiliary_weight_refs
    weight_links = [f"[`{ref.repo_id}`](https://huggingface.co/{ref.repo_id})" for ref in weight_refs]
    pins = [f" at `{ref.revision}`" if ref.revision else "" for ref in weight_refs]
    if len(weight_links) == 1:
        weight_description = f"the {weight_links[0]} weights{pins[0]}"
    else:
        count_words = {2: "both", 3: "all three", 4: "all four"}
        count = count_words.get(len(weight_links), f"all {len(weight_links)}")
        weight_description = f"{count} required checkpoints: " + ", ".join(
            link + pin for link, pin in zip(weight_links, pins))

    lines += [
        f"Packaged and published with [tt-model-manager]({TT_MODEL_MANAGER_URL}) "
        f"{built.get('tt_model_version', '')} (manifest schema {m.schema_version}).",
        "",
    ]
    lines += _card_at_a_glance(m)
    lines += _card_section("Intended use", m.card.intended_use if m.card else None)
    lines += _card_prerequisites(m)
    lines += [
        "## Quickstart",
        "",
        "```bash",
        f"tt serve {m.repo}",
        "```",
        "",
        # weight_description names every required checkpoint (one, or several for a drafter/
        # adapter model), each link already carrying its own pinned revision.
        "`tt serve` downloads the Docker image and "
        f"{weight_description}"
        + " (into your HF cache; they are not in the image), then starts "
        # DEFAULT_PORT, never the manifest's `port`. Serve deliberately ignores the
        # manifest port as a seed: authors write 8000 there for the bare-`docker run`
        # CMD, which is exactly the port that collides on a shared box.
        f"{launcher_for(m.kind).SERVER_DESC} "
        + (f"from port {DEFAULT_PORT} (or the next free run of ports, if one is busy; "
           "Capabilities lists each member's port)"
           if hasattr(launcher_for(m.kind), "card_members") else
           f"on port {DEFAULT_PORT} (or the next free port, if that one is busy)")
        + ". The first start compiles kernels for your device, which takes several minutes; "
        + ("the group" if hasattr(launcher_for(m.kind), "card_members") else "the server")
        + f" is ready when it logs `{launcher_for(m.kind).READY_LINE}`.",
        "",
        # Required by AGENTS.md invariant 1: the card must never need tt-cli.
        f"Without tt-cli: `tt-model serve {m.repo}`.",
        "",
    ]
    if m.card and m.card.quickstart:
        lines += [m.card.quickstart.rstrip(), ""]
    if len(profiles) > 1:
        # The capacity columns are a continuous-batching engine's vocabulary. A
        # `tt-dit-server` profile has neither (its launcher does not ask for them), so
        # printing the headers anyway yielded two columns of empty cells on every
        # diffusion card — a table that states nothing. Include them only when some
        # profile actually fills them.
        capacity = any(p.max_num_seqs or p.max_model_len for p in profiles)
        described = any((p.description or "").strip() for p in m.serve_profiles)
        header = ["profile", "hardware", "mesh"]
        if capacity:
            header += ["max_num_seqs", "max_model_len"]
        if described:
            header.append("description")
        lines += [
            "## Serving profiles",
            "",
            "Select a different serving profile using `--profile`.",
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        default = m.resolved_default()
        descriptions = {p.name: p.description for p in m.serve_profiles}
        for name in m.profile_names():
            p = m.resolve_profile(name)
            label = f"`{name}`" + (" *(default)*" if name == default else "")
            cells = [label, p.hardware or "", p.mesh_device or ""]
            if capacity:
                cells += [str(p.max_num_seqs or ""), str(p.max_model_len or "")]
            if described:
                cells.append(_cell(descriptions.get(name) or ""))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += _card_capabilities(m)
    card = m.card
    # Template order. The two required sections render even when empty, so their absence
    # is visible on the Hub rather than indistinguishable from "nothing to say".
    lines += _card_required_section(
        "Expected performance", card.performance if card else None,
        "Not provided by the package author.")
    lines += _card_required_section(
        "Limitations", card.limitations if card else None,
        "Not provided by the package author.")
    lines += _card_section("Licensing", card.licensing if card else None)
    lines += _card_section("Related packages", card.related if card else None)
    lines += [
        "## Feedback",
        "",
        # Unconditional: a reader who hits a problem is on THIS page, and the card is
        # the only artifact they are guaranteed to have seen. Three channels, because
        # they reach three different people: the repo's Discussions tab is the only one
        # that reaches the bundle's AUTHOR; `tt report issue` files against
        # tenstorrent/tt-cli (the tooling tracker — a broken bundle sent there never
        # reaches whoever can fix it), so it is offered for `tt` problems only;
        # support@tenstorrent.com is the address the GA plan routes product feedback to.
        # `tt report feedback` is deliberately absent: still a stub that exits UNSUPPORTED.
        f"Questions or problems with this package: open a discussion at "
        f"https://huggingface.co/{m.repo}/discussions — that is what reaches its author. "
        "A problem with the `tt` tooling itself: `tt report issue` (collects your "
        "environment and opens a prefilled issue against tenstorrent/tt-cli). Product "
        "feedback: support@tenstorrent.com.",
        "",
        "## Provenance",
        "",
        "The exact sources the image was built from — `code/` in this repo is "
        "byte-identical to the model code inside the image:",
        "",
        "| component | built from |",
        "| --- | --- |",
    ]

    # tt-metal: the commit, shown only as a working public link.
    metal_sha = str(tt_metal.get("sha") or "unknown")
    dirty_flag = "*(dirty tree — the image includes uncommitted changes)*"
    if tt_metal.get("in_base_image"):
        lines.append(f"| tt-metal | {_base_image_cell(metal_sha, tt_metal.get('describe'))} |")
    else:
        lines.append(
            "| tt-metal | "
            + _pinned_sha(metal_sha, tt_metal.get("remote"),
                          public=tt_metal.get("pushed") is not False,
                          flags=dirty_flag if tt_metal.get("dirty") else "") + " |"
        )

    # vLLM: a released version, the author's own wheel, or a pinned checkout (the cell's
    # link names the actual source — upstream release or the tenstorrent/vllm fork).
    vllm_built = built.get("vllm")
    vllm_rt = m.runtime.get("vllm") or {}
    if isinstance(vllm_built, dict) and vllm_built.get("wheel"):
        lines.append(f"| vLLM | `{vllm_built['wheel']}` — a wheel the author built |")
    elif isinstance(vllm_built, dict) and vllm_built.get("sha"):
        cell = _pinned_sha(
            str(vllm_built["sha"]), vllm_built.get("repo"),
            flags="*(dirty tree)*" if vllm_built.get("dirty") else "",
        )
        lines.append(f"| vLLM | {cell} |")
    elif vllm_rt.get("version"):
        v = vllm_rt["version"]
        lines.append(
            f"| vLLM | [`v{v}`](https://github.com/vllm-project/vllm/releases/tag/v{v}) |"
        )

    # The Tenstorrent platform plugin, by its official name — never just "plugin".
    plugin_built = built.get("plugin")
    plugin_rt = m.runtime.get("plugin") or {}
    if isinstance(plugin_built, dict) and plugin_built.get("in_base_image"):
        lines.append(f"| vllm-tt-plugin | {_base_image_cell(str(plugin_built['sha']))} |")
    elif isinstance(plugin_built, dict) and plugin_built.get("sha"):
        cell = _pinned_sha(
            str(plugin_built["sha"]), plugin_built.get("repo"),
            flags="*(dirty tree — the image includes uncommitted changes)*"
            if plugin_built.get("dirty") else "",
        )
        lines.append(f"| vllm-tt-plugin | {cell} |")
    elif plugin_rt.get("version"):
        v = plugin_rt["version"]
        lines.append(
            f"| vllm-tt-plugin | [`v{v}`](https://pypi.org/project/vllm-tt-plugin/{v}/) |"
        )

    base_built = built.get("base_image")
    if isinstance(base_built, dict) and base_built.get("ref"):
        lines.append(f"| base image | `{base_built['ref']}` (`{str(base_built.get('id', ''))[:19]}`) |")
    cohost_built = built.get("tt_cohost")
    if isinstance(cohost_built, dict) and cohost_built.get("sha"):
        lines.append(f"| tt-cohost | {_pinned_sha(str(cohost_built['sha']), cohost_built.get('repo'))} |")

    lines += [
        f"| `code/` digest | `{str(built.get('code_sha256', ''))[:16]}` (sha256, "
        "first 16 hex digits) |",
        f"| built | {built.get('created_at', '')} by tt-model {built.get('tt_model_version', '')} |",
        "",
    ]
    return "\n".join(lines) + "\n"


def render_thin_model_card(m) -> str:
    """The README.md ``package-thin --card`` stages for a v6 thin bundle.

    The author-written sections of :func:`render_model_card`, in the same order and with
    the same required-section placeholders; the container-only parts (image, provenance
    table) have no thin equivalent. Tags are added at push time by ``hub.tag_repo``.
    """
    import yaml

    card = m.card
    data: Dict[str, object] = _card_license_frontmatter(card)
    if card and card.pipeline_tag:
        data["pipeline_tag"] = _flat_text(card.pipeline_tag)
    base = (card.base_model if card else None) or ([m.weights.repo_id] if m.weights else [])
    if base:
        data["base_model"] = [_flat_text(b) for b in base]
    if card and card.summary:
        data[TT_MODEL_SUMMARY_KEY] = _flat_text(card.summary)
    lines = (["---", yaml.safe_dump(data, sort_keys=False, default_flow_style=False).rstrip(),
              "---", ""] if data else []) + [f"# {m.name}", ""]
    if card and (card.attribution or "").strip():
        lines += ["\n".join(f"> {l}".rstrip() for l in card.attribution.strip().splitlines()),
                  ""]
    if card and (card.description or "").strip():
        lines += [card.description.strip(), ""]
    lines += [
        f"Packaged and published with [tt-model-manager]({TT_MODEL_MANAGER_URL}) "
        f"{m.producer.tt_kernel_version} (manifest schema {m.schema_version}).",
        "",
    ]
    lines += _card_section("Intended use", card.intended_use if card else None)
    lines += _card_section("Prerequisites", card.prerequisites if card else None)
    lines += _card_section("Quickstart", card.quickstart if card else None)
    lines += _card_section("Usage", card.usage if card else None)
    lines += _card_required_section(
        "Expected performance", card.performance if card else None,
        "Not provided by the package author.")
    lines += _card_required_section(
        "Limitations", card.limitations if card else None,
        "Not provided by the package author.")
    lines += _card_section("Licensing", card.licensing if card else None)
    lines += _card_section("Related packages", card.related if card else None)
    return "\n".join(lines).rstrip("\n") + "\n"


def finalize(staged: Staged, *, echo: Optional[Callable[[str], None]] = None) -> Path:
    """After a successful build: freeze, export the OCI layout, write the repo dir."""
    from . import oci

    out = staged.out
    m = staged.manifest

    # requirements.lock: from the image when this build resolved live; passed through
    # unchanged when the build installed from an existing lock.
    # Identity first: the export and the manifest must both name the final tag.
    retag_to_digest(staged)

    lock = staged.ctx / "requirements.lock"
    if lock.exists():
        lock_text = lock.read_text()
    else:
        from .launchers import launcher_for
        lock_text = freeze_from_image(staged.image, exclude=launcher_for(m.kind).LOCK_EXCLUDES)
    (out / "requirements.lock").write_text(lock_text)
    m.runtime["lock"] = "requirements.lock"

    # code/ MOVES from the build context into the repo dir — the same directory the
    # image was built from, so what a reviewer reads on the Hub is byte-identical to
    # what runs.
    shutil.move(str(staged.ctx / "code"), str(out / "code"))

    if echo:
        echo("exporting image to an OCI layout (most of the repo's size)")
    oci.save(staged.image, out / "image")

    (out / "README.md").write_text(
        render_model_card(m, staged.built)
    )
    wire = m.to_wire(
        image_tag=staged.image,
        digest=staged.digest,
        tt_metal_version=str((staged.built.get("tt_metal") or {}).get("scm_version")
                             or "unknown"),
        tt_kernel_version=__version__,
        built=staged.built,
    )
    (out / MANIFEST_NAME).write_text(wire.to_json())

    shutil.rmtree(staged.ctx, ignore_errors=True)
    return out
