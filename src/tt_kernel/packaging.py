# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Assemble self-contained bundles — v5 "fat" ("package what's on your box") and v6 "thin".

A v5 bundle stages ONE running folder that carries the author's actual built artifacts: their
ttnn wheel (custom C++/LLK kernels compiled in), the empty-target base vLLM wheel, the vLLM
plugin wheel, and their modified tt-metal-community tree — plus a generated ``install.sh``/
``run.sh`` and a v5 manifest. A v6 bundle instead ships ``model.py`` + pip dependency pins and
builds the venv at install (see ``stage_thin_package``). A consumer needs only a TT card + firmware.

Weights are NEVER embedded: the manifest carries the HF repo id and ``pull`` downloads them.

This module does the filesystem staging only (no network); ``cli.package`` calls it then uploads
via ``hub`` (git-LFS handles the large wheels automatically). Kept import-light and hardware-free
so it is unit-testable offline.
"""

from __future__ import annotations

import ast
import base64
import datetime
import hashlib
import json
import re
import shlex
import shutil
import socket
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from .manifest import (
    BundledPlatform,
    Capabilities,
    CardSpec,
    Deps,
    Entrypoint,
    Manifest,
    Mesh,
    Producer,
    Resources,
    THIN_KINDS,
    VLLM_THIN_KINDS,
    Vllm,
    VllmOmni,
    check_pipeline_tag,
    thin_default_pipeline_tag,
    WEIGHTS_REVISION_ENV,
    WeightsRef,
    WheelArtifact,
)

# Where the shipped wheels and the embedded metal tree live inside the bundle.
WHEELS_DIR = "wheels"
METAL_DIR = "metal"
#: Bundle dir holding a v6 thin bundle's shipped hand-written ops tree (issue #127), put on
#: PYTHONPATH at serve. Its own top-level packages are what `model.py` imports.
EXTRA_CODE_DIR = "extra_code"
INSTALL_SCRIPT = "install.sh"
RUN_SCRIPT = "run.sh"
REQUIREMENTS = "requirements.txt"
CONSTRAINTS = "constraints.txt"
# Override file for the empty-target vLLM install (pins that keep ttnn's numpy<2 from being bumped).
VLLM_OVERRIDES = "vllm-overrides.txt"
VLLM_COMMON_REQUIREMENTS = "vllm-common.txt"
# kind="vllm-omni": the pinned vLLM-Omni common.txt, and the folder its deploy config is staged in.
VLLM_OMNI_COMMON_REQUIREMENTS = "vllm-omni-common.txt"
OMNI_DIR = "omni"

# The serving knobs run.sh passes to plain vLLM. A vllm-omni bundle's run.sh does not pass them (its
# stages are configured by the deploy config), so recording them would only mislead.
OMNI_UNUSED_RESOURCES = ("max_num_seqs", "block_size", "max_model_len", "trace_region_bytes",
                         "tt_additional_config")


def _major_minor(version: str) -> List[str]:
    """``"v0.34.0+empty"`` -> ``["0", "34"]``: the part of a vLLM version vllm-omni pins to."""
    return version.strip().lstrip("vV").split("+", 1)[0].split(".")[:2]


def omni_vllm_mismatch(omni_version: str, vllm_version: str,
                       vllm_wheel: Optional[Path] = None) -> Optional[str]:
    """Why ``vllm_version`` / ``vllm_wheel`` can't run vLLM-Omni ``omni_version``, or None.

    vLLM-Omni patches vLLM internals and supports only the vLLM release with its own major.minor;
    under any other, install.sh succeeds and the server dies at startup. So a mismatch is refused
    while staging, where the fix is one flag away.
    """
    want = _major_minor(omni_version)
    if _major_minor(vllm_version) != want:
        return (f"vllm-omni {omni_version} needs the matching vLLM: pass --vllm-version "
                f"{'.'.join(want)}.x (got {vllm_version}).")
    if vllm_wheel is not None:
        m = _WHEEL_RE.match(Path(vllm_wheel).name)
        if m is None:
            return f"--vllm-wheel {Path(vllm_wheel).name!r} is not a wheel filename."
        if _major_minor(m["ver"]) != want:
            return (f"--vllm-wheel {Path(vllm_wheel).name} is vLLM {m['ver']}, but vllm-omni "
                    f"{omni_version} needs vLLM {'.'.join(want)}.x.")
    return None
# Default upstream vLLM tag the vllm-tt-plugin builds against (empty target). Keep in step with the
# plugin's docs/install-vllm-tt.sh (tenstorrent/vllm-tt-plugin).
VLLM_VERSION = "0.25.1"
# Per-model vLLM bundle folders live under here; this dir (not the bundle root) is EXTRA_MODELS_DIR
# so the plugin's child-scan finds exactly the model metadata and not metal/, wheels/, venv/.
METADATA_DIR = "vllm_models"
# The plugin-owned metadata file at the root of each per-model folder. tt-model writes it from the
# author's entrypoint (arch + main_class); the vLLM plugin reads it at serve via EXTRA_MODELS_DIR.
VLLM_METADATA_NAME = "vllm_metadata.json"

# torch is the CPU build for Tenstorrent (never CUDA). uv's --torch-backend takes only the torch
# family (torch, torchvision, ...) from the PyTorch CPU index; everything else, certifi and requests
# included, resolves from PyPI. Needs uv >= _MIN_UV_VERSION (install.sh checks).
_TORCH_CPU = "--torch-backend cpu"
_MIN_UV_VERSION = "0.6.9"


class StagingError(RuntimeError):
    """Staging the embedded ``metal/`` tree failed part-way through.

    ``shutil.copytree`` walks the whole source before raising, so a failure (EACCES on a
    root-owned build artifact, ENOSPC mid-copy, a socket/fifo) surfaces only at the end with a
    raw traceback. This carries the offending source paths so the CLI can render the repo's
    styled error instead. ``paths`` is a list of human-readable ``"<path>: <why>"`` strings.
    """

    def __init__(self, message: str, paths: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.paths = paths or []


# Basenames excluded at EVERY depth of the metal tree (VCS, byte-caches, venvs, logs, loose
# per-type build dirs). Mirrors the pre-existing ignore_patterns list unchanged.
_METAL_IGNORE_ANYWHERE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", ".git", "venv", ".venv", "model_cache",
    "generated", "*.log", ".pytest_cache", "dist", "build_*",
)
# Regenerable multi-GB caches (~3.7/~4/~2 GB) and build output, excluded ONLY at the tree ROOT —
# mirroring tt-metal's own .gitignore anchoring (e.g. ``/python_env/``). Anchoring at the root
# keeps a tracked NESTED dir of the same basename (e.g. tt_metal/python_env/requirements-dev.txt)
# from silently vanishing. ``build`` is the ``build -> build_Release`` symlink build_metal.sh
# creates; ``built``/``built_kernels`` are tt-metal's generated kernel caches (its .gitignore).
_METAL_IGNORE_ROOT_ONLY = frozenset(
    {".cpmcache", "python_env", "tt_cache", "build", "built", "built_kernels"}
)
# Content that is never legitimate shipped content regardless of where it sits, unlike the
# location-specific patterns above — used to judge a whole resolved path, not just one directory's
# children.
_JUNK_ANYWHERE_ON_PATH = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "venv", ".venv")
# A shipped extra_code/ tree: the junk above plus byte-code and packaging metadata.
_EXTRA_CODE_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", ".pytest_cache", "venv", ".venv", "*.pyc", "*.egg-info",
)


def _metal_ignore(anchor: Path):
    """A ``copytree`` ``ignore`` callable for staging the metal tree itself: drops junk at every
    depth (``_METAL_IGNORE_ANYWHERE``) plus the regenerable root-only caches/build output
    (``_METAL_IGNORE_ROOT_ONLY``) at ``anchor`` — the top of the tree being copied — mirroring
    tt-metal's root-anchored ``.gitignore``.

    Only used for the initial metal-tree copy. A materialized escaping symlink is filtered by
    ``_METAL_IGNORE_ANYWHERE`` alone (see ``_normalize_staged_symlinks``) — its target usually
    isn't another metal checkout, so the root-only excludes don't apply there.
    """
    anchor = anchor.resolve()

    def _ignore(src, names):
        ignored = set(_METAL_IGNORE_ANYWHERE(src, names))
        if Path(src).resolve() == anchor:  # root-anchored only, mirroring tt-metal's .gitignore
            ignored |= _METAL_IGNORE_ROOT_ONLY.intersection(names)
        return ignored

    return _ignore


def _is_junk_basename(name: str) -> bool:
    """Whether ``name`` alone (VCS dirs, byte-caches, venvs, ...) matches ``_JUNK_ANYWHERE_ON_PATH``."""
    return name in _JUNK_ANYWHERE_ON_PATH(None, [name])


def _junk_component(target: Path) -> Optional[str]:
    """The first junk-named component anywhere in ``target``'s resolved path, or None.

    ``copytree``'s ``ignore=`` only ever filters *children* of a directory it walks — it never checks
    the root of a copy against the patterns — and ``copy2`` filters nothing at all. That leaves a
    symlink under an innocuous name free to reach excluded content: ``hist -> /outside/.git`` would
    materialize the repo whole, and ``gitcfg -> /outside/.git/config`` the credential file inside it.
    So classify the whole escaping path, not just its last component.
    """
    return next((part for part in target.parts if _is_junk_basename(part)), None)


def _normalize_staged_symlinks(root: Path) -> None:
    """Make the staged ``metal/`` tree self-contained after a ``symlinks=True`` copytree.

    Copying links as links (rather than following them) means the staged tree can hold links that
    dangle (their target was excluded, e.g. ``build -> build_Release``) or point OUTSIDE the tree
    (an absolute path that leaks the author's host, or a ``..`` escape). Neither belongs in a
    shipped artifact — a dereferencing copy (``cp -rL``, ``rsync -aL``, ``tar -czhf``) breaks on a
    dangling link, and ``hub.push_folder`` silently drops symlinked directories, so a ``--out``
    bundle and the same bundle after push/pull would diverge. Walk the tree and, per symlink:

    * dangling (target missing, or a symlink loop) -> drop it;
    * resolves INSIDE ``root`` -> keep it (a self-contained relative link);
    * resolves OUTSIDE ``root`` -> replace it with a real copy of the target (file or directory)
      so nothing leaks and the bundle carries the content the pre-change copytree used to embed;
    * resolves OUTSIDE ``root`` onto a directory whose materialization is already in progress
      (``outside/dir/self -> outside/dir``) -> drop it, because copying it would re-enter the same
      directory forever. See ``_materializing`` below.
    """
    root = root.resolve()
    # Outside directories whose materialization is currently in progress, innermost last. A
    # ``copytree(..., symlinks=True)`` preserves an absolute link inside the copy verbatim, so a
    # self-referential escaping directory (``outside/dir/self -> outside/dir``) hands _walk a link
    # that resolves back outside onto a directory already being copied — which is materialized
    # again, and again, writing an ever-deeper tree until the interpreter dies with a raw
    # RecursionError (defeating the StagingError wrapper) and leaving the partial copy on disk.
    # Such a link is NOT a symlink loop, so ``resolve(strict=True)`` above resolves it happily and
    # the dangling/loop guard never fires; the cycle only exists between successive copies.
    _materializing: List[Path] = []

    def _normalize_link(link: Path) -> None:
        try:
            target = link.resolve(strict=True)  # follows the chain; strict flags a missing target
        except (OSError, RuntimeError):
            link.unlink()  # dangling target or a symlink loop -> no bundle should ship it
            return
        try:
            target.relative_to(root)
            return  # inside the staged tree already: a self-contained link, keep as-is
        except ValueError:
            pass  # points outside -> materialize below so the host path never ships
        link.unlink()
        if _junk_component(target):
            # The escaping link reaches INTO junk (a `.git`, `__pycache__`, a venv, ...) under a
            # non-junk name: `hist -> /outside/.git`, or `gitcfg -> /outside/.git/config` for a
            # single file inside one. Neither copytree's ignore= (children only) nor copy2 (no
            # filtering) would catch it, so materializing would ship the excluded content anyway.
            # Drop it, exactly as if it had appeared as a normal excluded entry.
            return
        if any(active == target or active.is_relative_to(target) for active in _materializing):
            # Materializing this target would re-copy a directory whose own copy is still in
            # progress (it IS that directory, or contains it) -> unbounded recursion. A cycle
            # cannot be expressed in a self-contained tree anyway: keeping it as an in-tree link
            # would hand consumers the very cycle the dereferencing copies this pass exists to
            # protect (``cp -rL``, ``tar -czhf``) cannot walk. Drop it, as with a dangling link.
            return
        if target.is_dir():
            # Filter the materialized copy for junk at every depth (VCS, byte-caches, venvs, ...).
            # NOT the root-only build/python_env/tt_cache excludes: those are metal-tree-specific
            # assumptions (mirroring tt-metal's own root-anchored .gitignore) that don't hold for
            # an arbitrary escaping target, which usually isn't another metal checkout — applying
            # them here would silently drop real shipped content (e.g. a compiled build/kernel.so).
            shutil.copytree(target, link, symlinks=True, ignore=_METAL_IGNORE_ANYWHERE)
            _materializing.append(target)
            try:
                _walk(link)  # the fresh copy may itself carry links that escape the tree
            finally:
                _materializing.pop()
        else:
            shutil.copy2(target, link)

    def _walk(directory: Path) -> None:
        for entry in list(directory.iterdir()):  # snapshot: we mutate as we go
            if entry.is_symlink():
                _normalize_link(entry)
            elif entry.is_dir():  # a real dir (symlinks handled above, never followed)
                _walk(entry)

    _walk(root)

# A wheel filename is: {distribution}-{version}(-{build})?-{python}-{abi}-{platform}.whl
# (PEP 427). We only need the trailing three compatibility tags.
_WHEEL_RE = re.compile(r"^(?P<dist>.+?)-(?P<ver>[^-]+)(-\d[^-]*)?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$")


def host_python_tag() -> str:
    """This interpreter's CPython wheel tag, e.g. ``cp312``."""
    import sys

    return f"cp{sys.version_info.major}{sys.version_info.minor}"


# manylinux platform tags → the minimum glibc (major, minor) they require. The perennial
# ``manylinux_<major>_<minor>`` form encodes it directly; the legacy aliases are fixed points.
_LEGACY_MANYLINUX_GLIBC = {
    "manylinux1": (2, 5),
    "manylinux2010": (2, 12),
    "manylinux2014": (2, 17),
}


def glibc_floor_of_tag(platform_tag: Optional[str]) -> Optional[tuple]:
    """The minimum glibc (major, minor) a manylinux platform tag requires, or None.

    ``manylinux_2_39_x86_64`` -> (2, 39); ``manylinux2014_x86_64`` -> (2, 17). A bare
    ``linux_x86_64`` (unrepaired) or ``any`` carries no declared floor -> None (we can't
    reason about it, so it's never flagged here).
    """
    if not platform_tag:
        return None
    for legacy, floor in _LEGACY_MANYLINUX_GLIBC.items():
        if platform_tag.startswith(legacy):
            return floor
    m = re.match(r"manylinux_(\d+)_(\d+)_", platform_tag)
    return (int(m.group(1)), int(m.group(2))) if m else None


def host_glibc() -> Optional[tuple]:
    """This host's glibc (major, minor), or None if it can't be determined (e.g. musl)."""
    import platform as _platform

    try:
        _name, ver = _platform.libc_ver()
        if ver:
            parts = ver.split(".")
            return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except Exception:  # noqa: BLE001
        pass
    return None


def host_incompatible_wheels(bundled: "BundledPlatform") -> List[str]:  # noqa: F821
    """Shipped wheels whose interpreter/platform tags don't match this host.

    The shipped wheels are the author's build (e.g. cp312/manylinux_2_39_x86_64), NOT universal —
    a consumer on a different Python minor, OS, or an older glibc can't install them. Universal
    wheels (``py3-none-any`` like the plugin) are skipped. Returns human-readable reasons; empty ==
    all installable here.

    The glibc check turns the otherwise-cryptic runtime failure (``version 'GLIBC_2.39' not
    found`` at dlopen) into a clear, actionable message at pull time: the author must repackage
    on an older Ubuntu (e.g. 22.04, glibc 2.35) to serve older hosts.
    """
    import sys

    problems: List[str] = []
    host_py = host_python_tag()
    host_is_linux = sys.platform.startswith("linux")
    hg = host_glibc()
    for w in bundled.wheels:
        if not w.python_tag or w.python_tag.startswith("py") or w.abi_tag in (None, "none"):
            continue  # universal / non-CPython-pinned wheel
        name = Path(w.path).name
        if w.python_tag != host_py:
            problems.append(f"{name}: built for {w.python_tag}, host is {host_py}")
        if w.platform_tag and w.platform_tag != "any" and "linux" in w.platform_tag and not host_is_linux:
            problems.append(f"{name}: built for {w.platform_tag}, host is {sys.platform}")
        floor = glibc_floor_of_tag(w.platform_tag)
        if floor and hg and hg < floor:
            problems.append(
                f"{name}: needs glibc >= {floor[0]}.{floor[1]}, host has {hg[0]}.{hg[1]} — "
                f"the bundle must be repackaged on an older Ubuntu (e.g. 22.04, glibc 2.35) "
                f"to run on this host"
            )
    return problems


def sha256_file(path: Path, _chunk: int = 1 << 20) -> str:
    """Streaming sha256 of a file (wheels are large — don't slurp)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_chunk), b""):
            h.update(block)
    return h.hexdigest()


# Matches a "test"/"tests" path SEGMENT (bounded by "/" or the start of the path), not any
# name that merely contains those letters — "requests/__init__.py" must not match.
_WHEEL_TEST_DIR_RE = re.compile(r"(?:^|/)tests?/")


def strip_wheel_test_dirs(wheel_path: Path) -> bool:
    """Rewrite ``wheel_path`` with its own ``test(s)/`` directory removed, RECORD regenerated
    to match. Returns True if the wheel was rewritten, False if it had nothing to strip (left
    byte-for-byte untouched).

    ``pip download`` fetches a dependency wheel verbatim — its own test suite included. That
    suite has zero relation to what a bundle ships, but it still gets published: HF's secret
    scanner flagged 3 "Lob (active)" hits in a real published bundle
    (episod/tt-tnt-1024/wheels/fsspec-2026.7.0-py3-none-any.whl) — three pytest function
    names in fsspec's OWN ``fsspec/tests/abstract/{copy,get,put}.py`` that happen to be
    exactly "test_" + 35 chars, which is Lob's API-key shape. No real secret; nothing to
    rotate — but a big dependency's test suite is a standing false-positive generator for
    whatever a future scanner's regex happens to be, and it costs bundle size for nothing.
    """
    with zipfile.ZipFile(wheel_path, "r") as zin:
        infos = {i.filename: i for i in zin.infolist()}
        record_name = next((n for n in infos if n.endswith(".dist-info/RECORD")), None)
        strip = {n for n in infos if _WHEEL_TEST_DIR_RE.search(n) and n != record_name}
        if not strip:
            return False
        contents = {n: zin.read(n) for n in infos if n not in strip and n != record_name}

    record_lines = [
        f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}"
        for n, data in sorted(contents.items())
    ]
    if record_name:
        record_lines.append(f"{record_name},,")
    new_record = ("\n".join(record_lines) + "\n").encode()

    tmp_path = wheel_path.with_name(wheel_path.name + ".stripped")
    with zipfile.ZipFile(tmp_path, "w") as zout:
        for n, data in sorted(contents.items()):
            zout.writestr(infos[n], data)
        if record_name:
            zout.writestr(infos[record_name], new_record)
    tmp_path.replace(wheel_path)
    return True


def parse_wheel_tags(filename: str) -> Dict[str, Optional[str]]:
    """Extract (python_tag, abi_tag, platform_tag) from a wheel filename.

    Returns None tags for a non-conforming name rather than raising — the artifact still ships;
    it just carries no install-time compatibility gate.
    """
    m = _WHEEL_RE.match(Path(filename).name)
    if not m:
        return {"python_tag": None, "abi_tag": None, "platform_tag": None}
    return {"python_tag": m["py"], "abi_tag": m["abi"], "platform_tag": m["plat"]}


def make_wheel_artifact(src: Path, rel_path: str) -> WheelArtifact:
    """Build a WheelArtifact (path within bundle + sha + size + tags) for one wheel file."""
    tags = parse_wheel_tags(src.name)
    return WheelArtifact(
        path=rel_path,
        sha256=sha256_file(src),
        size=src.stat().st_size,
        python_tag=tags["python_tag"],
        abi_tag=tags["abi_tag"],
        platform_tag=tags["platform_tag"],
    )


# Top-level packages of the tt-metal platform/models tree: importing one never signals a custom op.
_PLATFORM_TOP_LEVEL = frozenset({"models", "ttnn", "tt_lib", "tt_metal", "tracy"})


def wheel_top_level_packages(wheel_path: Path) -> set:
    """The top-level import names a wheel provides (e.g. {"myops"}), read from the ``.whl`` zip.

    Prefers ``*.dist-info/top_level.txt`` (the wheel's own declaration); when a wheel omits it
    (some modern wheels do) falls back to the archive's top-level path segments, dropping the
    ``*.dist-info``/``*.data`` metadata dirs and ``.pth`` files and stripping a ``.py`` suffix for a
    single-module wheel. Returns an empty set for an unreadable/not-a-zip file rather than raising —
    this feeds best-effort metadata, never a hard gate.
    """
    try:
        with zipfile.ZipFile(wheel_path) as z:
            names = z.namelist()
            tl = next((n for n in names if n.endswith(".dist-info/top_level.txt")), None)
            if tl:
                return {ln.strip() for ln in z.read(tl).decode().splitlines() if ln.strip()}
    except (OSError, zipfile.BadZipFile):
        return set()
    packages = set()
    for n in names:
        seg = n.split("/", 1)[0]
        if seg.endswith((".dist-info", ".data")) or seg.endswith(".pth"):
            continue
        packages.add(seg[:-3] if seg.endswith(".py") else seg)
    return packages


def imported_top_level(py_path: Path) -> set:
    """Top-level module names imported by a Python file (absolute imports only).

    Static AST scan: ``import X`` / ``import X.y`` -> ``X``; ``from X import ...`` -> ``X`` (only
    absolute, ``level == 0`` — a relative ``from . import`` names nothing top-level). A missing file
    or a syntax error yields an empty set; detection must never fail packaging.
    """
    try:
        tree = ast.parse(py_path.read_text())
    except (OSError, SyntaxError, ValueError):
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".", 1)[0])
    return names


def _render_sfpi_validation(*, discover_ttnn: bool) -> str:
    """Render the SFPI gate for an installed TTNN wheel: missing or older SFPI fails, newer warns.

    SFPI is intentionally an external host dependency for schema-6 bundles. TT-Metal's runtime
    selector accepts any compiler found under ``ttnn/runtime/sfpi`` or ``/opt/tenstorrent/sfpi``
    without checking its version, so validate the same winning path before a JIT compile can fail
    with opaque missing-API errors. ``TT_MODEL_STRICT_SFPI=1`` makes a mismatch fatal (except under
    ``TT_MODEL_PRINT=1``); a wheel without ``tt_metal/sfpi-version`` skips the version check.
    ``PYBIN`` must name the bundle interpreter; ``TTNN_DIR`` may already be
    available in run.sh.
    """
    discover = (
        """TTNN_DIR="$("$PYBIN" -I -c 'import importlib.util,pathlib;s=importlib.util.find_spec("ttnn");assert s and s.origin;print(pathlib.Path(s.origin).resolve().parent)')"
"""
        if discover_ttnn else ""
    )
    return discover + r'''sfpi_meta="$TTNN_DIR/tt_metal/sfpi-version"
sfpi_version=""
sfpi_build=""
if [ -f "$sfpi_meta" ]; then
  sfpi_requirements="$("$PYBIN" -I - "$sfpi_meta" <<'PY'
import re
import sys
from pathlib import Path

values = {}
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    match = re.fullmatch(r"(sfpi_(?:version|build))='([0-9.]+)'", line)
    if match:
        values[match.group(1)] = match.group(2)
if set(values) != {"sfpi_version", "sfpi_build"}:
    raise SystemExit("invalid or incomplete TTNN sfpi-version metadata")
print(values["sfpi_version"], values["sfpi_build"], sep="\t")
PY
)"
  IFS=$'\t' read -r sfpi_version sfpi_build <<<"$sfpi_requirements"
  sfpi_want="${sfpi_version}[${sfpi_build}]"
else
  # An older TTNN wheel declares no SFPI version: it is unknown, so skip that check.
  printf 'note: %s not found; skipping the SFPI version check\n' "$sfpi_meta" >&2
  sfpi_want="an unknown version"
fi
local_sfpi="$TTNN_DIR/runtime/sfpi"
system_sfpi=/opt/tenstorrent/sfpi
if [ -e "$local_sfpi/compiler/bin/riscv-tt-elf-g++" ]; then
  selected_sfpi="$local_sfpi"
elif [ -e "$system_sfpi/compiler/bin/riscv-tt-elf-g++" ]; then
  selected_sfpi="$system_sfpi"
else
  printf 'SFPI missing: TTNN requires %s; install the matching external host package\n' \
    "$sfpi_want" >&2
  exit 1
fi
gxx="$selected_sfpi/compiler/bin/riscv-tt-elf-g++"
test -x "$gxx" || { printf 'SFPI compiler is not executable: %s\n' "$gxx" >&2; exit 1; }
test -r "$selected_sfpi/include/sfpi_lib.h" || {
  printf 'SFPI headers are incomplete at %s\n' "$selected_sfpi" >&2
  exit 1
}
actual="$($gxx --version | sed -n '1p')"
[ -z "$sfpi_version" ] || case "$actual" in
  *"tenstorrent/sfpi:${sfpi_version}[${sfpi_build}]"*)
    printf 'validated SFPI %s[%s] at %s\n' "$sfpi_version" "$sfpi_build" "$selected_sfpi" >&2
    ;;
  *)
    # An OLDER SFPI lacks APIs the TTNN kernels use and fails at JIT compile, so it is fatal.
    found="$(printf '%s' "$actual" | sed -n 's/.*tenstorrent\/sfpi:\([0-9.]*\).*/\1/p')"
    if [ -n "$found" ] && [ "$(printf '%s\n%s\n' "$found" "$sfpi_version" | sort -V | head -1)" = "$found" ] \
        && [ "$found" != "$sfpi_version" ] && [ "${TT_MODEL_PRINT:-0}" != "1" ]; then
      printf 'SFPI at %s is older than TTNN needs (want %s[%s], found: %s); its kernels will not compile. Install SFPI %s or newer.\n' \
        "$selected_sfpi" "$sfpi_version" "$sfpi_build" "$actual" "$sfpi_version" >&2
      exit 1
    fi
    # A newer SFPI is usually compatible, so it only warns unless TT_MODEL_STRICT_SFPI=1.
    if [ "${TT_MODEL_STRICT_SFPI:-0}" = "1" ] && [ "${TT_MODEL_PRINT:-0}" != "1" ]; then
      printf 'SFPI mismatch at %s: need %s[%s], got: %s (TT_MODEL_STRICT_SFPI=1)\n' \
        "$selected_sfpi" "$sfpi_version" "$sfpi_build" "$actual" >&2
      exit 1
    fi
    printf 'warning: SFPI at %s is not the version TTNN declares (want %s[%s], found: %s); continuing. Set TT_MODEL_STRICT_SFPI=1 to make this fatal.\n' \
      "$selected_sfpi" "$sfpi_version" "$sfpi_build" "$actual" >&2
    ;;
esac
'''


def _render_vllm_metadata_override(overrides_path: str) -> str:
    """Make vLLM's installed dependency metadata match the intentional TT override.

    vLLM 0.26 declares OpenCV >=4.13, whose wheels require numpy>=2, while TTNN 0.79 requires
    numpy<2. The empty-target TT runtime deliberately installs OpenCV 4.11 from the authored
    override file. Reconcile the installed metadata to that exact pin so dependency auditing
    reflects the runnable environment instead of retaining an impossible upstream GPU constraint.
    """
    return f'''"$PYBIN" -I - "$HERE/{overrides_path}" <<'PY'
import base64
import csv
import hashlib
import importlib.metadata
import re
import sys
from pathlib import Path

override_lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
opencv = [line.strip() for line in override_lines if line.strip().startswith("opencv-python-headless==")]
if len(opencv) != 1:
    raise SystemExit("expected one exact opencv-python-headless pin in the vLLM override file")
metadata = Path(importlib.metadata.distribution("vllm")._path) / "METADATA"
text = metadata.read_text(encoding="utf-8")
text, count = re.subn(
    r"^Requires-Dist: opencv-python-headless[^\\n]*$",
    "Requires-Dist: " + opencv[0],
    text,
    flags=re.MULTILINE,
)
if count != 1:
    raise SystemExit(f"expected one vLLM OpenCV requirement, found {{count}}")
metadata.write_text(text, encoding="utf-8")
record = metadata.parent / "RECORD"
rows = list(csv.reader(record.read_text(encoding="utf-8").splitlines()))
record_key = f"{{metadata.parent.name}}/METADATA"
payload = metadata.read_bytes()
digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
matches = 0
for row in rows:
    if row and row[0] == record_key:
        row[1] = "sha256=" + digest
        row[2] = str(len(payload))
        matches += 1
if matches != 1:
    raise SystemExit(f"expected one vLLM METADATA row in RECORD, found {{matches}}")
with record.open("w", encoding="utf-8", newline="") as output:
    csv.writer(output, lineterminator="\\n").writerows(rows)
print("reconciled vLLM dependency metadata with " + opencv[0])
PY'''


# vLLM-Omni pulls these in; each is held below its first numpy-2-only release so ttnn's numpy<2
# survives. Kept in step with tenstorrent/vllm-tt-plugin docs/install-vllm-omni.sh.
_OMNI_NUMPY1_CAPS = ("scipy<1.15", "opencv-python<4.12", "ml_dtypes<0.6")
# The packages the TT environment owns; vLLM-Omni's requirements install holds them as installed.
_OMNI_HELD_PACKAGES = ("torch", "torchvision", "numpy", "transformers")
# The headless OpenCV the vLLM override set pins (see _VLLM_OVERRIDES_TEMPLATE).
_OPENCV_HEADLESS_PIN = "opencv-python-headless==4.11.0.86"


def _render_omni_install(omni: VllmOmni, pip: str, overrides: Optional[str]) -> str:
    """install.sh lines that add vLLM-Omni to a venv that already has vLLM and the plugin.

    Mirrors tenstorrent/vllm-tt-plugin ``docs/install-vllm-omni.sh``: the PyPI wheel declares no
    vLLM dependency but its setup picked platform requirements on the build machine, so the wheel
    goes in with ``--no-deps`` and its deps come from ``requirements/common.txt`` at the matching
    tag, under the vLLM overrides and with the TT-owned packages held at their installed versions.
    """
    if omni.common_requirements:
        common_src = f'"$HERE/{omni.common_requirements}"'
        fetch = ""
    else:
        common_src = '"$OMNI_COMMON"'
        fetch = (
            'OMNI_COMMON="$(mktemp)"\n'
            'curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm-omni/'
            f'v{omni.version}/requirements/common.txt" -o "$OMNI_COMMON"\n'
        )
    override = f'--override "$HERE/{overrides}" ' if overrides else ""
    # Double quotes only: the snippet sits inside a single-quoted bash word.
    held = ", ".join(f'"{p}"' for p in _OMNI_HELD_PACKAGES)
    caps = "\n".join(_OMNI_NUMPY1_CAPS)
    return (
        f'{fetch}OMNI_CONSTRAINTS="$(mktemp)"\n'
        f'"$PYBIN" -I -c \'\nimport importlib.metadata as md\nfor name in ({held}):\n'
        f'    try:\n        print(f"{{name}}=={{md.version(name)}}")\n'
        f'    except md.PackageNotFoundError:\n        pass\n\' > "$OMNI_CONSTRAINTS"\n'
        f"cat >> \"$OMNI_CONSTRAINTS\" <<'EOF'\n{caps}\nEOF\n"
        f'{pip} --no-deps "vllm-omni=={omni.version}"\n'
        # vLLM-Omni's requirements bring the rest of the torch family (torchvision, torchaudio):
        # take those from the CPU index too, or PyPI's CUDA builds land beside the CPU torch.
        f'{pip} {_TORCH_CPU} {override}-c "$OMNI_CONSTRAINTS" -r {common_src} onnxruntime\n'
        # cosmos-guardrail pulls the GUI opencv-python, whose cv2 needs libGL and shadows the
        # headless cv2; removing it deletes the shared cv2 directory, so reinstall headless.
        'uv pip uninstall --python "$PYBIN" opencv-python || true\n'
        f'{pip} -c "$OMNI_CONSTRAINTS" --reinstall-package opencv-python-headless '
        f'"{_OPENCV_HEADLESS_PIN}"\n'
        'rm -f "$OMNI_CONSTRAINTS"' + ('\nrm -f "$OMNI_COMMON"' if fetch else "")
    )


def render_install_sh(manifest: Manifest) -> str:
    """A reproducible, isolated installer built on **uv**.

    The old installer used the host's ``python3`` and a fresh unpinned ``pip`` resolve, so the
    same bundle installed differently (or not at all) on another machine. This version is
    deterministic across machines:

    - **uv provisions the exact interpreter** (``uv venv --python <pinned>``) — the target host
      needs no matching Python; uv downloads it if absent.
    - **install is offline from the vendored wheels** when ``deps_vendored`` is set
      (``--no-index --find-links wheels/``): the full dependency closure ships in the bundle, so
      there is no PyPI/resolver drift and no network at install time. If deps aren't vendored, it
      falls back to installing the platform wheels + ``requirements.txt`` from the CPU index.
    - uv is bootstrapped into the bundle (``.uv/``) if not already on PATH — a single static binary.

    Idempotent and path-relative; takes an optional venv path as ``$1`` (default ``./venv``).
    """
    uv_version = (manifest.env or {}).get("TT_MODEL_UV_VERSION", "")
    uv_installer = (
        f"https://astral.sh/uv/{uv_version}/install.sh"
        if uv_version
        else "https://astral.sh/uv/install.sh"
    )
    # --link-mode=copy: copy wheel contents INTO the venv instead of hardlinking them from uv's
    # global cache — the installed folder must not depend on anything outside its own wall.
    if manifest.deps is not None:
        # v6 "thin": build the venv from pip dependency pins (ttnn / tt-metal-models, listed in
        # requirements) + a separate empty-target vLLM build + bundled wheels (the vllm-tt-plugin and
        # the model's generic_op wheel) installed by path. No embedded platform wheels, no metal tree.
        # (SFPI is an external box dep, not installed here.) The order is load-bearing — see below.
        d = manifest.deps
        pyver = d.python or "3.12"
        pip = (
            'uv pip install --python "$VENV/bin/python" --link-mode=copy '
            '${TT_MODEL_CONSTRAINTS_ARGS[@]+"${TT_MODEL_CONSTRAINTS_ARGS[@]}"}'
        )
        steps: List[str] = []
        # (1) Engine + models FIRST: ttnn (bundles the tt-metal runtime) and, once published,
        # tt-metal-models. This establishes torch + numpy<2 in the venv before vLLM's deps resolve.
        # Install qualified model-library wheels by path in the same transaction as their declared
        # requirements so an index artifact with the same version cannot replace the tested bytes.
        req_find_links = f'--find-links "$HERE/{d.wheels_dir}" ' if d.wheels_dir else ""
        model_wheels = " ".join(f'"$HERE/{wheel}"' for wheel in d.models_wheels)
        steps.append(
            f'{pip} {req_find_links}{_TORCH_CPU} '
            f'-r "$HERE/{d.requirements}" {model_wheels}'.rstrip()
        )
        # Check the external SFPI against the just-installed TTNN wheel before the expensive vLLM build.
        steps.append(_render_sfpi_validation(discover_ttnn=True))
        # (2) vLLM core for the plugin: STOCK upstream vLLM built with VLLM_TARGET_DEVICE=empty (NOT
        # the CUDA `vllm` on PyPI). Mirrors tenstorrent/vllm-tt-plugin docs/install-vllm-tt.sh: install
        # vLLM's common deps under the TT override set (so ttnn's numpy<2 is not bumped by opencv),
        # then vLLM itself with --no-deps. VLLM_TARGET_DEVICE is build-time only.
        if d.vllm is not None:
            v = d.vllm
            override = f'--override "$HERE/{v.overrides}" ' if v.overrides else ""
            if v.common_requirements:
                common_src = f'"$HERE/{v.common_requirements}"'
                fetch = ""
                cleanup = ""
            else:
                common_src = '"$VLLM_COMMON"'
                fetch = (
                    'VLLM_COMMON="$(mktemp)"\n'
                    f'curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/'
                    f'v{v.version}/requirements/common.txt" -o "$VLLM_COMMON"\n'
                )
                cleanup = '\nrm -f "$VLLM_COMMON"'
            common_install = f'{fetch}{pip} {override}-r {common_src}{cleanup}'
            if v.wheel:
                # Prebuilt empty-target wheel (stock vLLM built empty, NOT the fork): install by path.
                core = f'{pip} --no-deps "$HERE/{v.wheel}"'
            else:
                # Build stock upstream vLLM from source with the empty target.
                core = (
                    f'VLLM_TARGET_DEVICE={v.target_device} {pip} '
                    f'--no-deps --no-binary vllm vllm=={v.version}'
                )
            steps.append(common_install)
            steps.append(core)
        # (3) The vllm-tt-plugin + any generic_op wheels, installed BY PATH, AFTER vLLM. The plugin's
        # pyproject omits vllm on purpose, so this never re-resolves the empty-target build.
        if d.wheels:
            bundled = " ".join(f'"$HERE/{w}"' for w in d.wheels)
            find_links = f'--find-links "$HERE/{d.wheels_dir}" ' if d.wheels_dir else ""
            steps.append(f'{pip} {find_links}{bundled}')
        # (3b) vLLM-Omni for kind="vllm-omni", on top of vLLM + the plugin (the plugin's
        # docs/install-vllm-omni.sh runs after its install-vllm-tt.sh the same way).
        if d.omni is not None:
            steps.append(_render_omni_install(d.omni, pip, d.vllm.overrides if d.vllm else None))
        if d.vllm is not None and d.vllm.overrides:
            steps.append(_render_vllm_metadata_override(d.vllm.overrides))
        if d.omni is not None:
            # vLLM-Omni's documented install leaves pins it does not use unmet (the GUI opencv of
            # an optional guardrail, numpy>=2 of an image library), and the TT environment cannot
            # meet them without breaking ttnn's numpy<2. Report them; do not fail the install.
            steps.append(
                'uv pip check --python "$PYBIN" || '
                'echo "install.sh: dependency conflicts above are the ones vLLM-Omni\'s own '
                'install leaves on a TT environment (numpy<2); continuing" >&2'
            )
        else:
            steps.append('uv pip check --python "$PYBIN"')
        # (4) Sanity checks, LAST — the venv is complete, so these run against the real installed
        # deps (e.g. `import <ops pkg>`, or assert ttnn.__version__ is in the validated range). A
        # failing check fails install (the script runs under `set -e`), which is the point.
        # The shipped ops tree is only on PYTHONPATH via run.sh, so put it there for the checks too.
        verify_pp = (f'PYTHONPATH="$HERE/{d.extra_code_dir.strip("/")}${{PYTHONPATH:+:$PYTHONPATH}}" '
                     if d.extra_code_dir else "")
        for stmt in d.verify:
            steps.append(f'{verify_pp}"$VENV/bin/python" -c {shlex.quote(stmt)}')
        install = "\n".join(steps)
        deps_note = "v6 thin: ttnn/tt-metal-models (index) + empty-target vLLM + plugin/ops wheels (by path)"
    else:
        b = manifest.bundled
        pyver = (b.python if b and b.python else "3.12")
        vendored = bool(b and b.deps_vendored)
        pip5 = 'uv pip install --python "$VENV/bin/python" --link-mode=copy'
        no_index = f'--no-index --find-links "$HERE/{WHEELS_DIR}" ' if vendored else ""

        if b and b.vllm_wheel is not None:
            # Same conflict v6 thin's Deps.vllm.overrides already solves: ttnn needs numpy<2,
            # vLLM's own deps want opencv-python-headless>=4.13 (numpy>=2 only) — one combined
            # install of ttnn + this vLLM wheel together is a real ResolutionImpossible.
            # --no-index/--find-links only changes WHERE packages come from, not whether the
            # resolver checks vLLM's declared opencv floor against ttnn's numpy<2, so both the
            # vendored and network paths need the same sequencing: (1) ttnn/plugin/extra wheels
            # together (their own deps are fine), (2) vLLM's OWN deps — vendored: already
            # resolved into wheels/ by _vendor_dependencies, just installed from there; network:
            # fetched from the pinned upstream tag's requirements/common.txt under the override
            # so the opencv/numpy pin isn't clobbered — (3) the vLLM wheel itself with --no-deps
            # so its declared floor is never checked, (4) the bundle's own requirements.txt.
            other = [w for w in (b.ttnn_wheel, *b.extra_wheels, b.plugin_wheel) if w is not None]
            other_wheels = " ".join(f'"$HERE/{w.path}"' for w in other)
            steps = [f'{pip5} {no_index}{other_wheels}']
            if not vendored:
                # Vendored: vLLM's own deps were already resolved into wheels/ by the (also
                # fixed) _vendor_dependencies — nothing to fetch, the requirements.txt install
                # below picks them up from --find-links.
                override = f'--override "$HERE/{b.vllm_overrides}" ' if b.vllm_overrides else ""
                steps.append(
                    'VLLM_COMMON="$(mktemp)"\n'
                    f'curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/'
                    f'v{VLLM_VERSION}/requirements/common.txt" -o "$VLLM_COMMON"\n'
                    f'{pip5} {override}-r "$VLLM_COMMON"\n'
                    'rm -f "$VLLM_COMMON"'
                )
            steps.append(f'{pip5} --no-deps {no_index}"$HERE/{b.vllm_wheel.path}"')
            if vendored:
                steps.append(f'{pip5} {no_index}-r "$HERE/{REQUIREMENTS}"')
            else:
                steps.append(
                    f'{pip5} {_TORCH_CPU} -r "$HERE/{REQUIREMENTS}"'
                )
            install = "\n".join(steps)
        else:
            plat_wheels = " ".join(f'"$HERE/{w.path}"' for w in (b.wheels if b else []))
            if vendored:
                install = f'{pip5} {no_index}{plat_wheels} -r "$HERE/{REQUIREMENTS}"'
            else:
                install = (
                    f'{pip5} {plat_wheels} && \\\n'
                    f'  {pip5} {_TORCH_CPU} -r "$HERE/{REQUIREMENTS}"'
                )
        deps_note = (
            "offline, from the vendored wheels (reproducible, no network)" if vendored else
            "from the CPU index (deps not vendored — pass --vendor-deps for offline)"
        )
    caches_note = (
        "caches (run.sh points TT_CACHE_PATH/... here; HF weights go to the shared HF cache)"
        if manifest.is_thin else "caches/weights (run.sh points HF_HOME/TT_CACHE_PATH/... here)"
    )
    hf_outside = ", the HF weights," if manifest.is_thin else ""
    return f"""#!/usr/bin/env bash
# Install this self-contained TT model package into an isolated, reproducible venv (via uv).
# Usage: ./{INSTALL_SCRIPT} [venv-path]   (default: ./venv)
# Deps: {deps_note}
#
# HERMETIC INSTALL: everything the model needs to SERVE ends up UNDER this folder — the pinned
# interpreter (in .python/), the venv (with package contents copied in), and at serve time the
# {caches_note}. After this runs, serving depends
# on nothing outside the folder except the TT device, system libc{hf_outside} and the exact externally managed
# SFPI version declared by TTNN. Only THIS install step reaches the network (to fetch the interpreter
# and, unless --vendor-deps, the pip deps).
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
VENV="${{1:-$HERE/venv}}"
PYVER="{pyver}"
UVVER="{uv_version}"

# uv provisions the selected interpreter and applies the staged dependency closure. When the
# bundle declares TT_MODEL_UV_VERSION, reject a different host uv and bootstrap that exact release.
if ! command -v uv >/dev/null 2>&1 || \
   {{ [ -n "$UVVER" ] && [ "$(uv --version 2>/dev/null | awk '{{print $2}}')" != "$UVVER" ]; }}; then
  export UV_INSTALL_DIR="$HERE/.uv"
  curl -LsSf {uv_installer} | sh >/dev/null 2>&1
  export PATH="$HERE/.uv:$PATH"
fi
# --torch-backend (CPU torch only from the PyTorch index) needs uv >= {_MIN_UV_VERSION}.
if [ "$(printf '%s\\n%s\\n' "{_MIN_UV_VERSION}" "$(uv --version | awk '{{print $2}}')" | sort -V | head -n1)" != "{_MIN_UV_VERSION}" ]; then
  echo "error: uv >= {_MIN_UV_VERSION} is required (found $(uv --version)); upgrade uv." >&2
  exit 1
fi

# Keep the interpreter, its executable links, and uv's potentially large build/download cache
# INSIDE the bundle rather than silently filling the host's ~/.local and ~/.cache.  The cache is
# installation-only and is removed after a successful install.
export UV_PYTHON_INSTALL_DIR="$HERE/.python"
export UV_PYTHON_BIN_DIR="$HERE/.python/bin"
export UV_CACHE_DIR="$HERE/.uv-cache"
uv python install "$PYVER"
uv venv --relocatable --python "$PYVER" "$VENV"
PYBIN="$VENV/bin/python"
TT_MODEL_CONSTRAINTS_ARGS=()
if [ -f "$HERE/{CONSTRAINTS}" ]; then
  TT_MODEL_CONSTRAINTS_ARGS=(--constraint "$HERE/{CONSTRAINTS}")
fi
{install}
# The uv cache is install-only; drop it so it does not sit in the bundle beside the venv.
rm -rf "$UV_CACHE_DIR"
echo "installed into $VENV (python $PYVER, interpreter under $HERE/.python)"
"""


def _omni_cmd_line(manifest: Manifest, weights: str, weights_rev: Optional[str]) -> str:
    """run.sh's ``CMD=(...)`` for kind="vllm-omni": ``vllm serve <weights> --omni`` + the stages.

    The model argument is ``"$HF_MODEL"`` (the weights repo unless the operator overrides it with
    a local checkpoint); ``--served-model-name`` keeps the weights repo as the id clients send
    either way. Stage settings (batch size, model length, devices, ``additional_config``)
    live in the deploy
    config, per stage, so the plain-vLLM knobs the "vllm" kind composes (``--max_num_seqs``,
    ``--block_size``, ``--additional-config``) are not added here. Revision pins, parsers, and the
    author's ``extra_args`` are.
    """
    omni = manifest.deps.omni
    if omni is None or not (omni.pipeline_class or omni.deploy_config):
        raise ValueError(
            'render_run_sh: kind="vllm-omni" requires deps.omni with a pipeline_class '
            "and/or a deploy_config."
        )
    if not weights:
        raise ValueError('render_run_sh: kind="vllm-omni" requires weights (the model to serve).')
    # Each entry is ONE already-shell-quoted bash word. The model is "$HF_MODEL", which run.sh
    # defaults to the weights repo: an operator can point it at a local checkpoint instead.
    # The served id stays the weights repo, so a local checkpoint does not rename the model clients
    # address (vLLM would otherwise report the operator's path in /v1/models).
    words = [*(shlex.quote(a) for a in ("-m", "vllm.entrypoints.cli.main", "serve")),
             '"$HF_MODEL"', "--omni", "--served-model-name", shlex.quote(weights)]
    if omni.deploy_config:
        # Bundle-relative, so it must expand $HERE: the variable part stays outside the quotes.
        words += ["--deploy-config", f'"$HERE"/{shlex.quote(omni.deploy_config.strip("/"))}']
    if omni.pipeline_class:
        words += ["--custom-pipeline-args",
                  shlex.quote(json.dumps({"pipeline_class": omni.pipeline_class}))]
    extra: List[str] = []
    if weights_rev:
        extra += ["--revision", weights_rev, "--tokenizer-revision", weights_rev]
    cap = manifest.capabilities
    if cap is not None:
        if cap.tool_parser:
            extra += ["--enable-auto-tool-choice", "--tool-call-parser", cap.tool_parser]
        if cap.reasoning_parser:
            extra += ["--reasoning_parser", cap.reasoning_parser]
    res = manifest.resources
    if res and res.extra_args:
        extra += [str(a) for a in res.extra_args]
    words += [shlex.quote(a) for a in extra]
    return f'CMD=("$PYBIN" {" ".join(words)} "$@")'


def render_run_sh(manifest: Manifest) -> str:
    """A standalone launcher that wires the engine env and serves the model.

    Sets the non-obvious env this stack needs (LD_PRELOAD of _ttnncpp.so; TT_METAL_HOME at the
    installed ttnn; EXTRA_MODELS_DIR at this folder so the plugin finds vllm_metadata.json; the
    mesh from ``mesh.topology`` and, when the manifest declares them, ``mesh.fabric`` /
    ``resources.trace_region_bytes`` via ``--additional-config``) plus any model-specific
    ``manifest.env``, then launches the
    serving front end: vLLM's OpenAI server for ``deps.kind == "vllm"`` (v5 fat has no ``kind``
    concept and is always this case), or ``deps.app`` directly with uvicorn for any other v6 thin
    ``kind`` (e.g. ``"tt-dit-server"`` — see ``Deps.kind``'s docstring). Works with only tt-model
    absent — ``tt-model serve`` is the managed path, this is the raw one.
    """
    is_dit_kind = manifest.deps is not None and manifest.deps.kind not in VLLM_THIN_KINDS
    is_omni_kind = manifest.deps is not None and manifest.deps.kind == "vllm-omni"
    # v6 weights go in the shared HF cache so an update or a second bundle reuses them.
    hf_home_line = (
        'export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"  # shared HF cache'
        if manifest.is_thin else
        'export HF_HOME="${HF_HOME:-$HERE/.hf}"                  # HF weights + hub cache'
    )
    weights = manifest.weights.repo_id if manifest.weights else ""
    mesh_device = (manifest.mesh.topology if manifest.mesh and manifest.mesh.topology else "") or ""
    author_env = dict(manifest.env or {})
    # Chips: the operator's TT_METAL_VISIBLE_DEVICES, else the first N of a TT_VISIBLE_DEVICES
    # grant (from whatever scheduler launched us), else the author's --env value, else 0..N-1.
    # The grant is narrowed to the chips used (the vLLM plugin sizes its mesh from what is
    # visible). One visible chip of a multi-chip Blackhole board is a CUSTOM cluster that
    # tt-metal refuses to open without a mesh graph descriptor, so a 1-chip Blackhole bundle
    # under a grant gets ttnn's own P150 one unless something already set it.
    nchips = max(int(manifest.device_count or 1), 1)
    first_n = ",".join(str(i) for i in range(nchips))
    default_chips = author_env.pop("TT_METAL_VISIBLE_DEVICES", None) or first_n
    single_chip_desc = "" if nchips != 1 or manifest.arch != "blackhole" else """
    _P150_MGD="$TTNN_DIR/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto"
    if [ -z "${TT_MESH_GRAPH_DESC_PATH:-}" ] && [ -f "$_P150_MGD" ]; then
      export TT_MESH_GRAPH_DESC_PATH="$_P150_MGD"
    fi"""
    chips_block = f"""NCHIPS={nchips}
if [ -z "${{TT_METAL_VISIBLE_DEVICES:-}}" ]; then
  if [ -n "${{TT_VISIBLE_DEVICES:-}}" ]; then
    IFS=, read -ra _GRANT <<< "$TT_VISIBLE_DEVICES"
    if [ "${{#_GRANT[@]}}" -lt "$NCHIPS" ]; then
      echo "run.sh: this model needs $NCHIPS chip(s) but TT_VISIBLE_DEVICES grants ${{#_GRANT[@]}} ($TT_VISIBLE_DEVICES)" >&2
      exit 1
    fi
    TT_VISIBLE_DEVICES="$(IFS=,; echo "${{_GRANT[*]:0:$NCHIPS}}")"
    export TT_VISIBLE_DEVICES
    TT_METAL_VISIBLE_DEVICES="{first_n}"{single_chip_desc}
  else
    TT_METAL_VISIBLE_DEVICES="{default_chips}"
  fi
fi
export TT_METAL_VISIBLE_DEVICES
"""
    extra_env = "".join(
        f'export {k}="{v}"\n' for k, v in author_env.items()
    )
    # The tt_transformers adapter reads HF_MODEL from the env (not vLLM's --model).
    hf_export = ""
    weights_rev = manifest.weights.revision if manifest.weights else None
    if weights:
        hf_export = f'export HF_MODEL="${{HF_MODEL:-{weights}}}"\n'
        if weights_rev:
            hf_export += (
                f'export {WEIGHTS_REVISION_ENV}='
                f'"${{{WEIGHTS_REVISION_ENV}:-{weights_rev}}}"\n'
            )
    weight_prefetch = ""
    if weights and not is_dit_kind:
        weight_prefetch = r'''# Resolve pinned weights before vLLM opens the device.
resolved_hf_model="$("$PYBIN" - "$HF_MODEL" __TT_WEIGHT_REVISION_ARG__ "${TT_AUXILIARY_WEIGHTS:-}" __TT_WEIGHT_PATTERNS_ARG__ <<'PY'
import json
import os
import re
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def resolve(spec, revision="", patterns=None):
    local = Path(spec).expanduser()
    if local.is_dir():
        return str(local.resolve())
    if not revision and "@" in spec:
        spec, revision = spec.rsplit("@", 1)
    path = snapshot_download(
        spec,
        revision=revision or None,
        local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
        **(patterns or {}),
    )
    if revision and re.fullmatch(r"[0-9a-fA-F]{40}", revision) and Path(path).name != revision:
        raise SystemExit(f"resolved {spec} to {Path(path).name}, expected {revision}")
    return path


target = resolve(sys.argv[1], sys.argv[2], json.loads(sys.argv[4]))
for auxiliary in filter(None, (item.strip() for item in sys.argv[3].split(","))):
    resolve(auxiliary)
print(target)
PY
)"
export HF_MODEL="$resolved_hf_model"
export MODEL_WEIGHTS_DIR="$resolved_hf_model"
'''
        revision_arg = '"${TT_MODEL_WEIGHTS_REVISION:-}"' if weights_rev else '""'
        # The same allow/ignore patterns `pull --with-weights` passes (runtime.download_weights).
        patterns = {
            "allow_patterns": manifest.weights.allow_patterns,
            "ignore_patterns": manifest.weights.ignore_patterns,
        }
        weight_prefetch = weight_prefetch.replace(
            "__TT_WEIGHT_REVISION_ARG__", revision_arg
        ).replace("__TT_WEIGHT_PATTERNS_ARG__", shlex.quote(json.dumps(patterns)))
    # The TT vLLM backend REQUIRES a supported batch size and a concrete block_size (its default
    # of 256 / None both fail), so always emit them — from the manifest's resources, with the
    # known-good tt_transformers defaults when unset.
    res = manifest.resources
    max_num_seqs = (res.max_num_seqs if res and res.max_num_seqs else 32)
    block_size = (res.block_size if res and res.block_size else 64)
    serving_args = ["--max_num_seqs", str(max_num_seqs), "--block_size", str(block_size)]
    if weights_rev:
        serving_args.extend(["--revision", weights_rev, "--tokenizer-revision", weights_rev])
    if res and res.max_model_len:
        serving_args.extend(["--max_model_len", str(res.max_model_len)])
    # Tool/reasoning parsers, if the manifest declares them. Same vLLM flag spelling the
    # container path uses (see launchers._capability_argv): vLLM's FlexibleArgumentParser
    # normalizes '_'->'-', so '--tool_parser' would become the nonexistent '--tool-parser';
    # the real flag is '--tool-call-parser', and vLLM hard-errors on it without
    # '--enable-auto-tool-choice'. '--reasoning_parser' normalizes to the valid '--reasoning-parser'.
    cap = manifest.capabilities
    if cap is not None:
        if cap.tool_parser:
            serving_args.extend(["--enable-auto-tool-choice", "--tool-call-parser", cap.tool_parser])
        if cap.reasoning_parser:
            serving_args.extend(["--reasoning_parser", cap.reasoning_parser])
    if res and res.extra_args:
        serving_args.extend(str(a) for a in res.extra_args)
    # Fabric + trace region for the TT backend, rendered into --additional-config as JSON — the
    # same shape the v5.1 CONTAINER path emits (see launchers.VllmPluginLauncher.serve_argv). Without
    # this, run.sh only ever exported MESH_DEVICE and left fabric off, so a v6 thin bundle authored
    # for a multi-chip mesh (mesh.fabric = FABRIC_1D...) ran fabric-OFF and could not form its mesh —
    # even though the manifest declared it (issue #86). Single-chip bundles set neither field and are
    # byte-for-byte unchanged (no empty --additional-config).
    tt_cfg: Dict[str, object] = dict(res.tt_additional_config) if res else {}
    if manifest.mesh and manifest.mesh.fabric:
        tt_cfg["fabric_config"] = manifest.mesh.fabric
    if res and res.trace_region_bytes:
        tt_cfg["trace_region_size"] = res.trace_region_bytes
    if tt_cfg:
        # json has only double-quoted keys/values, so shlex.quote wraps the whole blob in single
        # quotes cleanly — one argv token when this string is spliced into the CMD=() array below.
        serving_args.extend(["--additional-config", json.dumps({"tt": tt_cfg})])
    # PYTHONPATH: a v5 fat bundle embeds the modified metal tree at metal/; a v6 thin bundle gets
    # tt_transformers/TTTv2 from the installed wheels and only needs its own model.py on the path
    # (bundle root, or deps.model_dir). This is the one serve-time difference between the regimes.
    if manifest.deps is not None:
        md = (manifest.deps.model_dir or ".").strip("/")
        entries = ["$HERE" if md in ("", ".") else f"$HERE/{md}"]
        # A shipped ops tree (issue #127) goes on the path ahead of model_dir so its packages
        # resolve for model.py's imports.
        if manifest.deps.extra_code_dir:
            entries.insert(0, f"$HERE/{manifest.deps.extra_code_dir.strip('/')}")
        pythonpath_entry = ":".join(entries)
    else:
        pythonpath_entry = f"$HERE/{METAL_DIR}"
    # The actual serve command. kind="vllm" (default; the only case for v5 fat, which has no kind
    # concept) launches vLLM's OpenAI server as before. Any other v6 thin kind has no tokens/KV-
    # cache/continuous batching to hand vLLM, so it serves `deps.app` directly with uvicorn instead
    # — matching what the same-named v5.1 CONTAINER kind's TtDitServerLauncher.serve_argv() does.
    if is_dit_kind:
        # deps.app is author-controlled and ends up inside a bash array literal below — quote it
        # as a shell word (not just wrapped in "..."; double quotes don't stop $()/backtick command
        # substitution or embedded-quote breakout) rather than interpolating it raw.
        if not manifest.deps.app:
            raise ValueError(
                f'render_run_sh: kind={manifest.deps.kind!r} requires deps.app (a '
                '"module:attribute" ASGI target), got None/empty.'
            )
        cmd_line = (
            f'CMD=("$PYBIN" -m uvicorn --host 0.0.0.0 --port "${{PORT:-8000}}" '
            f'--lifespan on {shlex.quote(manifest.deps.app)} "$@")'
        )
    elif is_omni_kind:
        cmd_line = _omni_cmd_line(manifest, weights, weights_rev)
        # CMD above expands "$HF_MODEL" while it is still the repo id (that is what --print shows).
        # vLLM-Omni pipelines load from the path they are given, and some (Flux3) accept only a
        # local folder, so rebuild CMD once the weights are resolved to the snapshot on disk.
        if weight_prefetch:
            weight_prefetch += (
                "# Serve the resolved snapshot: vLLM-Omni loads from the path it's given.\n"
                f"{cmd_line}\n"
            )
    else:
        # Quote every author-controlled token independently before embedding it in the bash array.
        # In particular, repeated ``extra_args`` are argv, not a shell fragment: whitespace,
        # semicolons, command substitutions, and glob characters remain literal.
        argv = ["-m", "vllm.entrypoints.openai.api_server", "--model", weights, *serving_args]
        cmd_line = f'CMD=("$PYBIN" {" ".join(shlex.quote(a) for a in argv)} "$@")'
    return f"""#!/usr/bin/env bash
# Serve this model on TT hardware. Assumes ./{INSTALL_SCRIPT} has been run.
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
VENV="${{VENV:-$HERE/venv}}"
PYBIN="$VENV/bin/python"

# Locate ttnn WITHOUT importing it — importing loads _ttnn.so, which is exactly what needs the
# LD_PRELOAD below (chicken-and-egg). find_spec resolves the path without executing the module.
TTNN_DIR="$("$PYBIN" -c 'import importlib.util,os;print(os.path.dirname(importlib.util.find_spec("ttnn").origin))')"
export TT_METAL_RUNTIME_ROOT="$TTNN_DIR"
{_render_sfpi_validation(discover_ttnn=False)}
# _ttnncpp.so lives in ttnn.libs/ for an auditwheel-repaired (portable) wheel, or build/lib/ for a
# raw one; preload it to avoid the glibc "static TLS block" error on late dlopen.
# Prefer the auditwheel-vendored copy in *.libs/ (that's the one _ttnn.so actually loads via
# RPATH); fall back to build/lib for a raw (unrepaired) wheel — e.g. the plain `ttnn` PyPI wheel
# a v6 thin bundle installs, which isn't auditwheel-repaired at all.
# `|| true` on each probe: under `set -e -o pipefail`, a `ls <no-match> | head -1` pipe fails
# (pipefail surfaces ls's nonzero exit) and set -e would kill the script on THIS line, before the
# fallback below — or the deliberate `:?` error a few lines down — ever runs.
LD_PRELOAD="$(ls "$TTNN_DIR"/../*.libs/_ttnncpp*.so 2>/dev/null | head -1)" || true
[ -n "$LD_PRELOAD" ] || LD_PRELOAD="$(ls "$TTNN_DIR"/build/lib/_ttnncpp*.so 2>/dev/null | head -1)" || true
export LD_PRELOAD="${{LD_PRELOAD:?could not locate _ttnncpp.so in the ttnn install}}"
export TT_METAL_HOME="$TTNN_DIR"
# EXTRA_MODELS_DIR is a PARENT of per-model bundle folders; the plugin scans its children for
# each vllm_metadata.json (so the metadata lives in {METADATA_DIR}/<model>/, not the bundle root).
export EXTRA_MODELS_DIR="$HERE/{METADATA_DIR}"
export TT_VLLM_BUILTIN_MODELS=0
# Do NOT set VLLM_PLUGINS: it is an ALLOW-LIST — setting it suppresses the vllm.general_plugins
# group, so the model's tool/reasoning-parser overrides would silently not load. The TT platform
# + model registry load via entry points without it.
export PYTHONPATH="{pythonpath_entry}:${{PYTHONPATH:-}}"   # resolves the adapter/model imports
export MESH_DEVICE="${{MESH_DEVICE:-{mesh_device}}}"
{chips_block}# HERMETIC RUNTIME: keep every cache/home INSIDE the folder wall (a v6 bundle's HF weights excepted),
# so serving writes and reads nothing else outside it (the ttnn tensor cache even DEFAULTS to a
# hard-coded /mnt/... path upstream — a classic other-machine leak we must override). Each is
# overridable if the operator sets it.
{hf_home_line}
export TT_CACHE_PATH="${{TT_CACHE_PATH:-$HERE/.tt_cache}}"    # ttnn weight/tensor cache
export TT_CACHE_HOME="${{TT_CACHE_HOME:-$HERE/.tt_cache}}"    # override upstream's /mnt/... default
export XDG_CACHE_HOME="${{XDG_CACHE_HOME:-$HERE/.cache}}"     # generic catch-all (triton, etc.)
export TT_METAL_CACHE="${{TT_METAL_CACHE:-$HERE/.cache}}"     # compiled TT-Metal kernels
export TRITON_CACHE_DIR="${{TRITON_CACHE_DIR:-$HERE/.cache/triton}}"
export TORCHINDUCTOR_CACHE_DIR="${{TORCHINDUCTOR_CACHE_DIR:-$HERE/.cache/inductor}}"
# ttnn.CONFIG defaults to $HOME/.cache/ttnn and reads only TTNN_CONFIG_OVERRIDES (not XDG).
if [ -z "${{TTNN_CONFIG_OVERRIDES:-}}" ]; then
  export TTNN_CONFIG_OVERRIDES="{{\\"cache_path\\": \\"$HERE/.cache/ttnn\\", \\"model_cache_path\\": \\"$HERE/.cache/ttnn/models\\"}}"
fi
{hf_export}{extra_env}{cmd_line}
# TT_MODEL_PRINT=1 (set by `tt-model serve --print`) echoes the fully-resolved command+env
if [ "${{TT_MODEL_PRINT:-0}}" = "1" ]; then
  printf 'LD_PRELOAD=%s TT_METAL_HOME=%s EXTRA_MODELS_DIR=%s MESH_DEVICE=%s HF_MODEL=%s\n  ' \\
    "$LD_PRELOAD" "$TT_METAL_HOME" "$EXTRA_MODELS_DIR" "$MESH_DEVICE" "${{HF_MODEL:-}}"
  printf '%q ' "${{CMD[@]}}"; echo  # shell-quoted so the printed command pastes back intact
  exit 0
fi
{weight_prefetch}exec "${{CMD[@]}}"
"""


def stage_package(
    staged: Path,
    *,
    name: str,
    arch: str,
    ttnn_wheel: Path,
    metal_dir: Path,
    vllm_metadata: dict,
    tt_kernel_version: str,
    vllm_wheel: Optional[Path] = None,
    plugin_wheel: Optional[Path] = None,
    extra_wheels: Optional[List[Path]] = None,
    weights: Optional[WeightsRef] = None,
    device_count: int = 1,
    mesh: Optional[Mesh] = None,
    env: Optional[Dict[str, str]] = None,
    resources: Optional[Resources] = None,
    tt_metal_version: str = "unknown",
    firmware_min: Optional[str] = None,
    python_version: Optional[str] = None,
    deps_vendored: bool = False,
) -> Manifest:
    """Materialize the running-folder layout under ``staged`` and return the v5 manifest.

    Copies the author's wheels into ``wheels/``, the modified metal tree into ``metal/``, writes
    ``vllm_metadata.json`` (the EXTRA_MODELS_DIR contract), the generated ``install.sh``/``run.sh``,
    a ``requirements.txt`` (from the metal tree if present), and ``tt_kernel_manifest.json``.
    No network.
    """
    staged.mkdir(parents=True, exist_ok=True)
    wheels_root = staged / WHEELS_DIR
    wheels_root.mkdir(exist_ok=True)

    def _copy_wheel(src: Path) -> WheelArtifact:
        dest = wheels_root / src.name
        shutil.copy2(src, dest)
        return make_wheel_artifact(dest, f"{WHEELS_DIR}/{src.name}")

    ttnn_art = _copy_wheel(ttnn_wheel)
    if python_version is None and ttnn_art.python_tag and ttnn_art.python_tag.startswith("cp"):
        digits = ttnn_art.python_tag[2:]
        python_version = f"{digits[0]}.{digits[1:]}" if len(digits) >= 2 else None
    vllm_art = _copy_wheel(vllm_wheel) if vllm_wheel else None
    plugin_art = _copy_wheel(plugin_wheel) if plugin_wheel else None
    extra_arts = [_copy_wheel(w) for w in (extra_wheels or [])]

    # A v5 fat bundle shipping a vLLM wheel hits the exact numpy/opencv conflict v6 thin's
    # Deps.vllm.overrides already solves: ttnn needs numpy<2, vLLM's own deps want
    # opencv-python-headless>=4.13 (numpy>=2 only). Ship the same override file so
    # render_install_sh can sequence around it instead of one combined, unsatisfiable install.
    vllm_overrides_rel: Optional[str] = None
    if vllm_art is not None:
        (staged / VLLM_OVERRIDES).write_text(_VLLM_OVERRIDES_TEMPLATE)
        vllm_overrides_rel = VLLM_OVERRIDES

    # Embed the author's modified metal-community tree (skip caches/venvs/artifacts).
    # symlinks=True: copy links as links instead of following them. A built tt-metal
    # checkout normally has dangling symlinks; following them (the default) makes
    # copytree raise. The root-anchored excludes (.cpmcache/python_env/tt_cache/build/...)
    # are regenerable multi-GB caches + build output — embedding them defeats the point
    # of shipping wheels. _normalize_staged_symlinks then makes the tree self-contained.
    try:
        shutil.copytree(metal_dir, staged / METAL_DIR, symlinks=True,
                        ignore=_metal_ignore(metal_dir))
        # Make the staged tree self-contained: drop dangling links, materialize any that escape it.
        # Inside the try (not after it) so its own unlink/copy2/copytree failures — EACCES/ENOSPC,
        # or a shutil.Error from the recursive copy — surface as a StagingError with context too,
        # rather than the raw traceback this function exists to prevent.
        _normalize_staged_symlinks(staged / METAL_DIR)
    except shutil.Error as exc:  # per-entry failures accumulated across the whole walk
        details = []
        for item in (exc.args[0] if exc.args else []):
            try:
                src_p, _dst, why = item
                details.append(f"{src_p}: {why}")
            except (TypeError, ValueError):
                details.append(str(item))
        raise StagingError(
            f"Failed to stage the embedded metal tree from {metal_dir}.", details
        ) from exc
    except OSError as exc:  # EACCES/ENOSPC, and SpecialFileError (socket/fifo) — both OSError
        where = getattr(exc, "filename", None) or metal_dir
        raise StagingError(
            f"Failed to stage the embedded metal tree from {metal_dir}: {exc}", [str(where)]
        ) from exc

    # requirements.txt: prefer the metal tree's, else a minimal note.
    req_src = metal_dir / "requirements.txt"
    if req_src.is_file():
        shutil.copy2(req_src, staged / REQUIREMENTS)
    else:
        (staged / REQUIREMENTS).write_text("# add pip deps here (torch is installed CPU-only)\n")

    # The plugin's EXTRA_MODELS_DIR contract: it scans the *children* of EXTRA_MODELS_DIR for a
    # vllm_metadata.json in each. So the metadata goes in a per-model SUBFOLDER under METADATA_DIR
    # (which run.sh points EXTRA_MODELS_DIR at) — NOT the bundle root, where it would be missed.
    safe_key = name.replace("/", "__")
    model_bundle = staged / METADATA_DIR / safe_key
    model_bundle.mkdir(parents=True, exist_ok=True)
    (model_bundle / VLLM_METADATA_NAME).write_text(json.dumps(vllm_metadata, indent=2))

    bundled = BundledPlatform(
        ttnn_wheel=ttnn_art,
        vllm_wheel=vllm_art,
        plugin_wheel=plugin_art,
        extra_wheels=extra_arts,
        metal_dir=METAL_DIR,
        python=python_version,
        deps_vendored=deps_vendored,
        requirements=REQUIREMENTS,
        install_script=INSTALL_SCRIPT,
        run_script=RUN_SCRIPT,
        firmware_min=firmware_min,
        vllm_overrides=vllm_overrides_rel,
    )
    entrypoint = Entrypoint(
        **{"class": vllm_metadata["main_class"], "arch_name": vllm_metadata["arch"]}
    )
    manifest = Manifest(
        schema_version="5",
        name=name,
        tt_metal_version=tt_metal_version,
        arch=arch,
        device_count=device_count,
        producer=Producer(
            tt_kernel_version=tt_kernel_version,
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            hostname=socket.gethostname(),
        ),
        weights=weights,
        entrypoint=entrypoint,
        mesh=mesh,
        env=env or {},
        resources=resources,
        bundled=bundled,
    )

    # Generated scripts (run.sh reads the manifest's weights/mesh/env).
    (staged / INSTALL_SCRIPT).write_text(render_install_sh(manifest))
    (staged / RUN_SCRIPT).write_text(render_run_sh(manifest))
    for s in (INSTALL_SCRIPT, RUN_SCRIPT):
        # Owner read/write only (0o600), NO execute bit: these scripts are always invoked as
        # `bash <script>` (runtime.install_self_contained / _serve_self_contained / the docs), so
        # they never need to be executable — least privilege (Cycode SAST: permissive file assignment).
        (staged / s).chmod(0o600)

    (staged / "tt_kernel_manifest.json").write_text(manifest.to_json())
    return manifest


# Placeholder requirements for a v6 thin bundle when the author doesn't supply one. Reflects the
# issue #29 plan exactly; the not-yet-published deps are commented TODOs the lab uncomments/pins
# once TTTv2 and the models wheel land (M0).
_THIN_REQUIREMENTS_TEMPLATE = """\
# v6 thin bundle — per-model venv dependency pins (see issue #29).
# SFPI + firmware are EXTERNAL box deps (installer-managed) and are NOT listed here.
#
# The models tree (incl. tt_transformers) is packaged as `tt-metal-models`, which pins ttnn
# exactly (tt-metal-models==X => ttnn==X). In progress upstream: tenstorrent/tt-metal#54478
# (pip/apt/dnf). Once published, this ONE pin pulls the matching ttnn transitively:
# tt-metal-models==<X>     # TODO: pin once published (#29 M0 / tt-metal#54478)
#
ttnn>=0.77                 # engine (PyPI today; bundles the tt-metal runtime). Until tt-metal-models
                           # lands you pin ttnn directly; after, tt-metal-models pulls the exact ttnn.
#
# vLLM is NOT pinned here. It is stock upstream vLLM built with VLLM_TARGET_DEVICE=empty and is
# installed by install.sh in its own ordered step (mirroring tenstorrent/vllm-tt-plugin's
# docs/install-vllm-tt.sh) — NOT the CUDA `vllm` on PyPI. The `vllm-tt-plugin` (the integration)
# ships as a bundled wheel (--plugin-wheel). Don't add `vllm` to this file: a resolvable pin would
# silently pull the CUDA wheel and clobber the empty-target build.
#
# <your-model>-ops==<Z>    # optional: your generic_op custom-op wheel (ship it via --ops-wheel)
"""

# The empty-target vLLM install applies these overrides to vLLM's requirements/common.txt so the
# tt-metal env's numpy<2 is not upgraded (opencv is vLLM's only numpy-2 puller and no TT-registered
# model uses its video path). Kept verbatim in step with tenstorrent/vllm-tt-plugin docs/vllm-overrides.txt.
_VLLM_OVERRIDES_TEMPLATE = """\
# vLLM dependency overrides for the empty-target (TT) build — see tenstorrent/vllm-tt-plugin.
# ttnn needs numpy<2; vLLM's common.txt wants opencv-python-headless>=4.13 which needs numpy>=2.
# Pin opencv to the last numpy-1 release (its video path is unused by TT models) and hold numpy<2
# (fixed by the tt-metal/ttnn env this runs inside). Revisit on a vLLM bump or if a model gains video.
opencv-python-headless==4.11.0.86
numpy>=1.24.4,<2
"""

# Template for a kind="tt-dit-server" thin bundle with no author-supplied --requirements: the same
# base HTTP stack the v5.1 container schema's TtDitServerLauncher.DEFAULT_PACKAGES ships, plus a
# TODO placeholder for the model's own deps — mirroring _THIN_REQUIREMENTS_TEMPLATE's own shape.
_THIN_DIT_REQUIREMENTS_TEMPLATE = """\
# v6 thin bundle, kind="tt-dit-server" — per-model venv dependency pins (see issue #29).
# SFPI + firmware are EXTERNAL box deps (installer-managed) and are NOT listed here.
#
# The models tree (incl. tt_transformers) is packaged as `tt-metal-models`, which pins ttnn
# exactly (tt-metal-models==X => ttnn==X). In progress upstream: tenstorrent/tt-metal#54478
# (pip/apt/dnf). Once published, this ONE pin pulls the matching ttnn transitively:
# tt-metal-models==<X>     # TODO: pin once published (#29 M0 / tt-metal#54478)
#
ttnn>=0.77                 # engine (PyPI today; bundles the tt-metal runtime). Until tt-metal-models
                           # lands you pin ttnn directly; after, tt-metal-models pulls the exact ttnn.
#
# No tokens/KV-cache/continuous batching for this kind, so no vLLM step — run.sh serves `app`
# directly with uvicorn. Base HTTP stack (matches launchers.TtDitServerLauncher.DEFAULT_PACKAGES —
# an explicit pin here for a package below wins over that default, same as the container kind):
fastapi
uvicorn
pydantic>=2
pillow
#
# <your-model-deps>==<Z>   # whatever this model needs beyond the HTTP stack (diffusers, timm, ...)
"""


def _merge_default_packages(requirements_text: str, defaults: tuple) -> str:
    """Appends any package in ``defaults`` not already named in ``requirements_text`` (matched by
    NAME, not full spec, so an author's own version pin still wins) — the same filtering
    ``launchers.TtDitServerLauncher.install_lines()`` applies to its own ``DEFAULT_PACKAGES``,
    reused here so an author-supplied ``--requirements`` file for a "tt-dit-server" kind still gets
    the base HTTP stack without needing to remember it."""
    existing_names = set()
    for line in requirements_text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        name = re.split(r"[<>=!~\[; ]", stripped, maxsplit=1)[0].strip().lower()
        if name:
            existing_names.add(name)
    missing = [
        p for p in defaults
        if re.split(r"[<>=!~\[; ]", p, maxsplit=1)[0].strip().lower() not in existing_names
    ]
    if not missing:
        return requirements_text
    sep = "" if requirements_text.endswith("\n") else "\n"
    footer = "\n".join(missing)
    return (
        f"{requirements_text}{sep}"
        f"# --- base HTTP stack every tt-dit-server kind needs (see launchers.TtDitServerLauncher) ---\n"
        f"{footer}\n"
    )


# Top-level names a v6 thin bundle writes itself; the runner may not take one of them.
THIN_RESERVED_NAMES = (REQUIREMENTS, INSTALL_SCRIPT, RUN_SCRIPT, VLLM_OVERRIDES,
                       "tt_kernel_manifest.json", WHEELS_DIR, METADATA_DIR,
                       VLLM_OMNI_COMMON_REQUIREMENTS, OMNI_DIR)


_EXACT_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*===?\s*([^\s;,#]+)")


def pinned_ttnn_version(requirements_text: str) -> Optional[str]:
    """The exact ttnn version a requirements file pins (``ttnn==X``, else ``tt-metal-models==X``)."""
    pins: Dict[str, str] = {}
    for line in requirements_text.splitlines():
        m = _EXACT_PIN.match(line.split("#", 1)[0].strip())
        if m:
            pins[re.sub(r"[-_.]+", "-", m.group(1).lower())] = m.group(2)
    return pins.get("ttnn") or pins.get("tt-metal-models")


def stage_thin_package(
    staged: Path,
    *,
    name: str,
    arch: str,
    model_py: Optional[Path],
    tt_kernel_version: str,
    kind: str = "vllm",
    vllm_metadata: Optional[dict] = None,
    app: Optional[str] = None,
    requirements: Optional[Path] = None,
    constraints: Optional[Path] = None,
    plugin_wheel: Optional[Path] = None,
    extra_wheels: Optional[List[Path]] = None,
    models_wheels: Optional[List[Path]] = None,
    extra_code: Optional[Path] = None,
    verify: Optional[List[str]] = None,
    vllm_wheel: Optional[Path] = None,
    vllm_common_requirements: Optional[Path] = None,
    vllm_version: str = VLLM_VERSION,
    with_vllm: bool = True,
    weights: Optional[WeightsRef] = None,
    device_count: int = 1,
    mesh: Optional[Mesh] = None,
    env: Optional[Dict[str, str]] = None,
    resources: Optional[Resources] = None,
    capabilities: Optional[Capabilities] = None,
    readme: Optional[Path] = None,
    provenance: Optional[Path] = None,
    python_version: str = "3.12",
    tt_metal_version: str = "unknown",
    omni_version: str = "0.34.0",
    omni_pipeline_class: Optional[str] = None,
    omni_deploy_config: Optional[Path] = None,
    omni_common_requirements: Optional[Path] = None,
    pipeline_tag: Optional[str] = None,
) -> Manifest:
    """Materialize a v6 "thin" bundle (issue #29) and return its manifest.

    Ships: ``model.py`` (the runner), a ``requirements.txt`` of index pins (ttnn / tt-metal-models),
    the ``vllm_metadata.json`` (EXTRA_MODELS_DIR contract), generated ``install.sh``/``run.sh``, and
    — in ``wheels/`` — the **bundled wheels installed by path**: the ``vllm-tt-plugin``
    (``--plugin-wheel``, the vLLM integration) and any ``generic_op`` custom-op wheels
    (``extra_wheels``). ``models_wheels`` are installed by exact path in the requirements
    transaction so the qualified model-library artifact cannot be replaced by an index candidate.

    vLLM core is installed by ``install.sh`` as **stock upstream vLLM built with
    ``VLLM_TARGET_DEVICE=empty``** (the plugin's ``docs/install-vllm-tt.sh`` path — NOT the CUDA
    ``vllm`` on PyPI, NOT a fork). We ship a ``vllm-overrides.txt`` (numpy<2 / opencv pins) so that
    step doesn't clobber ttnn's numpy; the upstream ``common.txt`` is fetched at install unless the
    author bundles a pinned copy. Pass ``vllm_wheel`` to ship a prebuilt empty-target wheel (stock
    vLLM built empty) for a hermetic install instead of building from source. ``with_vllm=False``
    packages a non-vLLM model (no vLLM step). NO embedded ttnn wheel, NO metal tree —
    ttnn/tt-metal-models resolve from the index at install. Weights stay a pointer.

    ``kind="vllm"`` (the default) is everything above. ``kind="tt-dit-server"`` packages a model
    with no tokens/KV-cache/continuous batching instead: no ``vllm_metadata.json``, no
    ``Manifest.entrypoint``, no vLLM install step regardless of ``with_vllm`` — ``app`` (an
    ``"module:attribute"`` ASGI target, REQUIRED for this kind) is what ``run.sh`` serves with
    uvicorn directly. Matches what the same-named v5.1 CONTAINER kind already does (see
    ``launchers.TtDitServerLauncher``) — its ``DEFAULT_PACKAGES`` base HTTP stack
    (fastapi/uvicorn/pydantic/pillow) is merged into ``requirements.txt`` here the same way: an
    author-supplied version of one of them wins, a missing one is appended.

    ``kind="vllm-omni"`` installs everything ``"vllm"`` does plus vLLM-Omni (``omni_version``), and
    ``run.sh`` serves ``vllm serve <weights> --omni`` with ``omni_pipeline_class`` (a diffusion
    pipeline class the bundle ships, e.g. in ``extra_code``) and/or ``omni_deploy_config`` (a YAML
    staged under ``omni/``). ``vllm_metadata`` is optional for this kind: pass it when a stage runs
    a model registered through ``EXTRA_MODELS_DIR``. ``model_py`` may be None for this kind alone,
    since its code can arrive entirely through ``extra_code``.

    ``pipeline_tag`` (the Hub task) is recorded in ``deps.card``; omitted, it is the kind's default.

    NOTE (draft): reflects the #29 plan; fully functional once tt-metal-models publishes so the
    ttnn/tt-metal-models pins are real. This applies to BOTH kinds equally — kind="tt-dit-server"
    unblocks the non-vLLM SERVING mechanism, not the underlying ttnn/tt-metal-models wheel
    publish this whole schema is still waiting on.
    """
    if kind not in THIN_KINDS:
        raise ValueError(f'kind={kind!r} is not supported; use one of {THIN_KINDS}.')
    task = check_pipeline_tag(pipeline_tag) if pipeline_tag else thin_default_pipeline_tag(kind)
    if kind != "vllm-omni" and (omni_pipeline_class or omni_deploy_config
                                or omni_common_requirements):
        raise ValueError(f'kind={kind!r} does not take vLLM-Omni options; use kind="vllm-omni".')
    if model_py is None and kind != "vllm-omni":
        raise ValueError(f'kind={kind!r} requires model_py.')
    if kind == "vllm-omni":
        if app is not None:
            raise ValueError('kind="vllm-omni" serves vLLM, not an ASGI app; do not pass app.')
        if not with_vllm:
            raise ValueError('kind="vllm-omni" runs on vLLM; with_vllm must stay True.')
        if not (omni_pipeline_class or omni_deploy_config):
            raise ValueError('kind="vllm-omni" requires omni_pipeline_class and/or '
                             'omni_deploy_config (the stage layout to serve).')
        if omni_pipeline_class and (":" in omni_pipeline_class or "." not in omni_pipeline_class):
            raise ValueError(f'omni_pipeline_class={omni_pipeline_class!r} must be a '
                             '"module.path.Class" (dotted, as vLLM-Omni\'s --custom-pipeline-args '
                             'takes it).')
        if omni_deploy_config is not None and not Path(omni_deploy_config).is_file():
            raise ValueError(f"omni_deploy_config {str(omni_deploy_config)!r} is not a file")
        if weights is None:
            raise ValueError('kind="vllm-omni" requires weights (the model vLLM-Omni serves).')
        mismatch = omni_vllm_mismatch(omni_version, vllm_version, vllm_wheel)
        if mismatch:
            raise ValueError(mismatch)
        unused = [f for f in OMNI_UNUSED_RESOURCES
                  if resources is not None and getattr(resources, f) not in (None, {})]
        if unused:
            raise ValueError(f'kind="vllm-omni" run.sh does not pass resources {unused}; set stage '
                             'settings in the omni deploy config.')
    elif kind == "vllm":
        if vllm_metadata is None:
            raise ValueError('kind="vllm" requires vllm_metadata (main_class + arch).')
        if app is not None:
            raise ValueError('app is only used by non-vllm kinds; kind="vllm" does not take one.')
    else:
        if app is None:
            raise ValueError(f'kind={kind!r} requires app ("module:attribute" ASGI target).')
        if ":" not in app:
            raise ValueError(
                f'app={app!r} must be a "module.path:attribute" ASGI target (missing ":") — '
                'e.g. "gradio_app.asgi:app".'
            )
        if vllm_metadata is not None:
            raise ValueError(f'kind={kind!r} serves no vLLM; do not pass vllm_metadata.')
        if with_vllm:
            raise ValueError(f'kind={kind!r} serves no vLLM; pass with_vllm=False.')

    staged.mkdir(parents=True, exist_ok=True)

    # Documentation is part of the tested artifact, not something synthesized during upload.
    # Copy bytes verbatim so a later ``tt-model push`` can upload the exact reviewed directory.
    if readme is not None:
        shutil.copy2(readme, staged / "README.md")
    if provenance is not None:
        try:
            provenance_value = json.loads(provenance.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"provenance must be a readable JSON object: {exc}") from exc
        if not isinstance(provenance_value, dict):
            raise ValueError("provenance must contain a JSON object")
        shutil.copy2(provenance, staged / "PROVENANCE.json")

    # The runner, copied to the bundle root under its own name so `--main-class <module>:<Class>`
    # resolves it via PYTHONPATH=$HERE at serve time. It must not shadow a file tt-model writes.
    if model_py is not None and Path(model_py).name in THIN_RESERVED_NAMES:
        raise ValueError(
            f"model_py {Path(model_py).name!r} has the same name as a file the bundle generates "
            f"({', '.join(THIN_RESERVED_NAMES)}); rename the runner."
        )
    staged.mkdir(parents=True, exist_ok=True)
    if model_py is not None:
        shutil.copy2(model_py, staged / Path(model_py).name)

    # A shipped ops tree (issue #127): copy its CONTENTS into extra_code/ so its own top-level
    # packages sit directly on PYTHONPATH (run.sh adds $HERE/extra_code ahead of the bundle root).
    # Raise on a missing source rather than silently ship nothing — mirrors build.stage_code.
    extra_code_rel: Optional[str] = None
    if extra_code is not None:
        src = Path(extra_code)
        if not src.is_dir():
            raise ValueError(f"extra_code {str(src)!r} is not a directory")
        shutil.copytree(src, staged / EXTRA_CODE_DIR, dirs_exist_ok=True, symlinks=True,
                        ignore=_EXTRA_CODE_IGNORE)
        _normalize_staged_symlinks(staged / EXTRA_CODE_DIR)
        extra_code_rel = EXTRA_CODE_DIR

    # requirements.txt: the author's index pins, or a #29 template with TODO lines to fill —
    # kind="tt-dit-server" gets its own template (base HTTP stack instead of vLLM notes), and an
    # author-supplied file for that kind still gets the base HTTP stack merged in (name-deduped —
    # an explicit pin wins), matching TtDitServerLauncher's own DEFAULT_PACKAGES filtering.
    if kind in VLLM_THIN_KINDS:
        if requirements is not None:
            shutil.copy2(requirements, staged / REQUIREMENTS)
        else:
            (staged / REQUIREMENTS).write_text(_THIN_REQUIREMENTS_TEMPLATE)
    else:
        from .launchers import TtDitServerLauncher

        if requirements is not None:
            text = _merge_default_packages(
                Path(requirements).read_text(), TtDitServerLauncher.DEFAULT_PACKAGES
            )
        else:
            text = _THIN_DIT_REQUIREMENTS_TEMPLATE
        (staged / REQUIREMENTS).write_text(text)

    # An optional fully resolved constraints file freezes the transitive environment without
    # extending the schema-6 wire format. Older consumers already execute the generated installer,
    # so the staged artifact remains compatible with unmodified manager releases.
    if constraints is not None:
        shutil.copy2(constraints, staged / CONSTRAINTS)

    # Bundled wheels -> wheels/, installed BY PATH: the vllm-tt-plugin (the vLLM integration — we
    # ship no custom vLLM fork), then any generic_op custom-op wheels. These are the things not on a
    # pinnable index; ttnn/tt-metal-models still come from requirements.txt.
    deps_wheels: List[str] = []
    ordered = [w for w in (plugin_wheel, *(extra_wheels or [])) if w is not None]
    if ordered:
        wheels_root = staged / WHEELS_DIR
        wheels_root.mkdir(exist_ok=True)
        for w in ordered:
            shutil.copy2(w, wheels_root / Path(w).name)
            deps_wheels.append(f"{WHEELS_DIR}/{Path(w).name}")

    # Auto-record which shipped custom-op (generic_op) wheels model.py actually imports, as
    # metadata (Deps.custom_ops). The wheels still ship + install via `deps_wheels` above no matter
    # what — this is a derived, labeled subset for discovery/provenance, not an install list. The
    # plugin wheel is infrastructure, not a model custom op, so only `extra_wheels` are candidates.
    # An op reached purely by ttnn.generic_op("name", ...) with no Python import is not detected.
    imported = imported_top_level(model_py) if model_py is not None else set()
    custom_ops: List[str] = [
        f"{WHEELS_DIR}/{Path(w).name}"
        for w in (extra_wheels or [])
        if (wheel_top_level_packages(w) - _PLATFORM_TOP_LEVEL) & imported
    ]

    # Qualified model-library wheels installed by exact path during the requirements transaction.
    models_deps_wheels: List[str] = []
    for w in models_wheels or []:
        wheels_root = staged / WHEELS_DIR
        wheels_root.mkdir(exist_ok=True)
        shutil.copy2(w, wheels_root / Path(w).name)
        models_deps_wheels.append(f"{WHEELS_DIR}/{Path(w).name}")

    # vLLM core: stock upstream vLLM built empty-target (see Vllm). Ship the override file (numpy<2 /
    # opencv pin) so the common-deps install doesn't bump ttnn's numpy; the upstream common.txt is
    # fetched at install. An optional prebuilt empty-target wheel avoids building from source.
    vllm_spec: Optional[Vllm] = None
    if with_vllm:
        (staged / VLLM_OVERRIDES).write_text(_VLLM_OVERRIDES_TEMPLATE)
        vllm_rel: Optional[str] = None
        if vllm_wheel is not None:
            wheels_root = staged / WHEELS_DIR
            wheels_root.mkdir(exist_ok=True)
            shutil.copy2(vllm_wheel, wheels_root / Path(vllm_wheel).name)
            vllm_rel = f"{WHEELS_DIR}/{Path(vllm_wheel).name}"
        common_rel: Optional[str] = None
        if vllm_common_requirements is not None:
            shutil.copy2(vllm_common_requirements, staged / VLLM_COMMON_REQUIREMENTS)
            common_rel = VLLM_COMMON_REQUIREMENTS
        vllm_spec = Vllm(
            version=vllm_version,
            overrides=VLLM_OVERRIDES,
            common_requirements=common_rel,
            wheel=vllm_rel,
        )

    # vllm_metadata.json in the per-model subfolder under vllm_models/ (EXTRA_MODELS_DIR contract).
    # Only the "vllm" kind registers this way — kind="tt-dit-server" has no vLLM plugin to register
    # with; run.sh serves `app` directly instead (see render_run_sh).
    entrypoint: Optional[Entrypoint] = None
    if kind in VLLM_THIN_KINDS and vllm_metadata is not None:
        safe_key = name.replace("/", "__")
        model_bundle = staged / METADATA_DIR / safe_key
        model_bundle.mkdir(parents=True, exist_ok=True)
        (model_bundle / VLLM_METADATA_NAME).write_text(json.dumps(vllm_metadata, indent=2))
        entrypoint = Entrypoint(
            **{"class": vllm_metadata["main_class"], "arch_name": vllm_metadata["arch"]}
        )

    # kind="vllm-omni": stage the deploy config and the pinned vLLM-Omni requirements.
    omni_spec: Optional[VllmOmni] = None
    if kind == "vllm-omni":
        deploy_rel: Optional[str] = None
        if omni_deploy_config is not None:
            (staged / OMNI_DIR).mkdir(exist_ok=True)
            shutil.copy2(omni_deploy_config, staged / OMNI_DIR / Path(omni_deploy_config).name)
            deploy_rel = f"{OMNI_DIR}/{Path(omni_deploy_config).name}"
        omni_common_rel: Optional[str] = None
        if omni_common_requirements is not None:
            shutil.copy2(omni_common_requirements, staged / VLLM_OMNI_COMMON_REQUIREMENTS)
            omni_common_rel = VLLM_OMNI_COMMON_REQUIREMENTS
        omni_spec = VllmOmni(
            version=omni_version,
            common_requirements=omni_common_rel,
            pipeline_class=omni_pipeline_class,
            deploy_config=deploy_rel,
        )

    deps = Deps(
        python=python_version,
        requirements=REQUIREMENTS,
        wheels=deps_wheels,
        models_wheels=models_deps_wheels,
        custom_ops=custom_ops,
        wheels_dir=(WHEELS_DIR if (deps_wheels or models_deps_wheels
                                    or (vllm_spec and vllm_spec.wheel)) else None),
        vllm=vllm_spec,
        model_dir=".",
        extra_code_dir=extra_code_rel,
        verify=list(verify or []),
        kind=kind,
        app=app,
        omni=omni_spec,
        card=CardSpec(pipeline_tag=task) if task else None,
    )
    manifest = Manifest(
        schema_version="6",
        name=name,
        tt_metal_version=tt_metal_version,
        arch=arch,
        device_count=device_count,
        producer=Producer(
            tt_kernel_version=tt_kernel_version,
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            hostname=socket.gethostname(),
        ),
        weights=weights,
        entrypoint=entrypoint,
        mesh=mesh,
        env=env or {},
        resources=resources,
        capabilities=capabilities,
        deps=deps,
    )

    (staged / INSTALL_SCRIPT).write_text(render_install_sh(manifest))
    (staged / RUN_SCRIPT).write_text(render_run_sh(manifest))
    for s in (INSTALL_SCRIPT, RUN_SCRIPT):
        # Owner read/write only (0o600), NO execute bit: these scripts are always invoked as
        # `bash <script>` (runtime.install_self_contained / _serve_self_contained / the docs), so
        # they never need to be executable — least privilege (Cycode SAST: permissive file assignment).
        (staged / s).chmod(0o600)

    (staged / "tt_kernel_manifest.json").write_text(manifest.to_json())
    return manifest


__all__ = [
    "WHEELS_DIR",
    "CONSTRAINTS",
    "METAL_DIR",
    "sha256_file",
    "parse_wheel_tags",
    "make_wheel_artifact",
    "strip_wheel_test_dirs",
    "wheel_top_level_packages",
    "imported_top_level",
    "host_python_tag",
    "host_incompatible_wheels",
    "render_install_sh",
    "render_run_sh",
    "stage_package",
    "stage_thin_package",
    "pinned_ttnn_version",
    "StagingError",
]
