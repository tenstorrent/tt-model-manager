# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""``tt-model`` command-line interface."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import click
import typer
from rich.cells import cell_len
from typer.core import TyperGroup

from . import console
from . import (
    MANIFEST_NAME,
    SUMMARY_MAXLEN,
    TT_MODEL_CATALOG_TAG,
    TT_MODEL_SUMMARY_KEY,
    TT_MODEL_TAG,
    TT_ORG,
    __version__,
)
from . import (
    auth, compat, container, hub, localdb, metal,
    packaging, probe, runtime,
)
from .manifest import (
    DEFAULT_PORT,
    THIN_KINDS,
    check_thin_profiles,
    Capabilities,
    CardSpec,
    CompatibilityReport,
    Manifest,
    Mesh,
    Resources,
    ThinProfile,
    WeightsRef,
    check_pipeline_tag,
    compare,
    thin_default_pipeline_tag,
)

def _did_you_mean(argv: List[str]) -> Optional[str]:
    """Suggest a corrected command line for a slipped word.

    `tt-model pull serve <id>` produced a bare "Got unexpected extra argument(s)". Both
    tokens are real command names and the trailing one looks like a repo id, so the intent
    is recoverable — and a CLI that can name the fix should.

    Pure (argv in, string or None out) so the matrix is testable without invoking Click.
    """
    commands = {c.name for c in app.registered_commands if c.name} | {
        (c.name or (c.callback.__name__ if c.callback else None))
        for c in app.registered_commands
    }
    commands = {c.replace("_", "-") for c in commands if c}
    # Click passes us the args after the program name.
    words = [a for a in argv if not a.startswith("-")]
    if len(words) < 3:
        return None
    first, second = words[0], words[1]
    if first in commands and second in commands and first != second:
        # Two command names in a row: the user typed one too many. The later one usually
        # carries the intent (`pull serve X` reads as "serve X"), and the rest follows it.
        rest = " ".join(words[2:])
        return f"tt-model {second} {rest}".strip()
    return None


def _usage_error_classes():
    """Every UsageError class that can reach us.

    Typer (>=0.16) vendors its own click fork, so a usage error raised while parsing a
    subcommand is `typer._click.exceptions.UsageError` and is NOT a subclass of
    `click.UsageError`. Catching only the latter silently matched nothing. Collect both,
    tolerating either being absent so a Typer/click upgrade degrades to "no hint" rather
    than an import error.
    """
    classes = [click.UsageError]
    try:  # pragma: no cover - depends on the installed Typer layout
        from typer._click.exceptions import UsageError as TyperUsageError

        classes.append(TyperUsageError)
    except Exception:  # noqa: BLE001
        pass
    return tuple(dict.fromkeys(classes))


_USAGE_ERRORS = _usage_error_classes()


class _SuggestingGroup(TyperGroup):
    """Adds a "Did you mean" line to Click's usage errors where we can infer one.

    Both hooks are needed: an unknown command fails in resolve_command, while
    `pull serve <id>` resolves `pull` fine and then fails on extra arguments inside
    make_context, which happens under invoke.
    """

    def _augment(self, exc, args):
        hint = _did_you_mean([a for a in args])
        if hint and "Did you mean" not in (exc.message or ""):
            exc.message = f"{exc.message}\n\nDid you mean:  {hint}"
        return exc

    def resolve_command(self, ctx, args):
        try:
            return super().resolve_command(ctx, args)
        except _USAGE_ERRORS as exc:
            raise self._augment(exc, list(args))

    def invoke(self, ctx):
        # Snapshot the argv BEFORE delegating: TyperGroup.invoke does `ctx.args = []` and
        # `ctx._protected_args = []` before the make_context call that raises, so reading
        # them from the except block yields nothing.
        argv = [*getattr(ctx, "_protected_args", []), *ctx.args]
        try:
            return super().invoke(ctx)
        except _USAGE_ERRORS as exc:
            raise self._augment(exc, argv)


app = typer.Typer(
    name="tt-model",
    help="Publish and pull self-contained tt-metal model bundles over Hugging Face Hub.",
    no_args_is_help=True,
    add_completion=False,
    # Typer enables these by default, which turned every unhandled exception into a
    # ~60-line syntax-highlighted stack with source frames from httpx and
    # huggingface_hub. A traceback is not a user-facing error message; the handlers
    # below render a diagnosis card instead. `--verbose` puts the traceback back.
    pretty_exceptions_enable=False,
    cls=_SuggestingGroup,
)


def _version_cb(value: bool) -> None:
    if value:
        console.raw(__version__)
        raise typer.Exit()


@app.callback()
def _main(
    ctx: typer.Context,
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Show full per-step output instead of the collapsed summary (and restore tracebacks).",
    ),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colour and styling."),
    version: bool = typer.Option(
        False, "--version", callback=_version_cb, is_eager=True,
        help="Print the tt-model version and exit.",
    ),
) -> None:
    """Publish, pull, and serve precompiled tt-metal model bundles."""
    console.set_verbose(verbose)
    if no_color:
        console.set_no_color(True)
        # Click styles independently of our console module, and every not-yet-converted
        # `typer.secho` goes through it. ctx.color is the documented way to force it off
        # on a TTY (NO_COLOR alone does not reach click's resolve_color_default).
        ctx.color = False
        os.environ.setdefault("NO_COLOR", "1")


def _err(msg: str) -> "typer.Exit":
    typer.secho(msg, fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def _fail_card(name: str, diagnosis: dict, *, consequence: Optional[str] = None) -> "typer.Exit":
    """Render a diagnosis dict as a card on stderr and return the Exit to raise.

    Mirrors ``_err``'s contract (print, return an Exit) so call sites read the same, but
    surfaces cause/evidence/consequence/next-steps instead of one red line. The diagnosis
    itself is built by a pure classifier (e.g. ``hub.classify_hub_error``) so the wording
    matrix is testable without a network.
    """
    console.err_console.print(
        console.failure_card(name, diagnosis, consequence=consequence), style=None
    )
    return typer.Exit(code=1)


def _hub(op, repo_id: str, *, what: str, consequence: Optional[str] = None,
         classify=None):
    """Run a Hub call, turning any failure into a diagnosis card instead of a traceback.

    Every Hub entry point used to be unguarded, so a 404 escaped as a Rich stack — from
    ``pull`` (download_bundle) and ``info`` (fetch_manifest) alike. Wrapping at the call
    site rather than inside ``hub`` keeps that module free of CLI concerns and lets each
    caller name what it was doing and whether the run can continue.
    """
    try:
        return op()
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 — classified and re-raised as an Exit
        if console.is_verbose():
            raise
        diagnosis = (classify or hub.classify_hub_error)(exc, repo_id)
        raise _fail_card(what, diagnosis, consequence=consequence)


def _classify_write(exc: BaseException, repo_id: str) -> dict:
    """``hub.classify_write_error`` with the local login state filled in."""
    return hub.classify_write_error(exc, repo_id, logged_in=auth.has_token())


def _require_repo_id(repo_id: str, *, what: str, consequence: Optional[str] = None) -> None:
    """Refuse an id that cannot name a Hub bundle (no ``namespace/``) before asking the Hub.

    Call this only after every LOCAL resolution has been tried — a bare name may be an
    installed record or a manifest path — and right before the first Hub request.
    """
    card = hub.classify_repo_id(repo_id)
    if card is not None:
        raise _fail_card(what, card, consequence=consequence)


def _routine(msg: str, fg: str = typer.colors.GREEN) -> None:
    """A confirmation worth printing on its own, but not inside a phase.

    Within a phase the collapsed `✓ Phase k/N` line IS the confirmation, so these fold;
    `--verbose` brings them back, and a standalone `pull`/`info` (no phase) still prints
    them. Failures and actionable warnings must never route through here.
    """
    if console.show_detail():
        typer.secho(msg, fg=fg)


def _print_report(report: CompatibilityReport) -> None:
    if report.compatible:
        _routine("✓ compatible with the local environment")
        return
    # Never folded: an incompatibility is why the user is watching, and the next line the
    # install prints is a refusal that only makes sense next to it.
    console.note("compatibility issues", marker="!", style="warning")
    for i in report.issues:
        style = "error" if i.fatal else "warning"
        tag = "FATAL" if i.fatal else "warn"
        console.note(f"[{tag}] {i.field}: bundle={i.expected!r} local={i.detected!r}",
                     marker=" ", style=style)


def _ensure_repo(repo_id: str, private: Optional[bool]) -> None:
    """Make sure ``repo_id`` exists, without ever changing visibility as a side effect.

    ``private`` is tri-state:

    - ``None``  — the user said nothing. A NEW repo is created **private** (tt-model's safe
      default: a bundle can point at proprietary weights, so we never make something public by
      omission). An EXISTING repo keeps whatever visibility it already has — a push is a
      *content* operation and must never silently flip visibility.
    - ``True`` / ``False`` — the user passed ``--private`` / ``--public`` and means it. We honour
      it and print what changed, so a visibility flip is never invisible.

    Listing in the community catalog is a separate axis, gated by the callers (``--publish``
    requires an explicit ``--public``), so this function never reasons about the catalog.
    """
    private_on_create = True if private is None else private  # private by default
    if not hub.repo_exists(repo_id):
        console.note(f"creating repo {repo_id} ({'private' if private_on_create else 'public'})",
                     marker="•")
        hub.create_repo(repo_id, private=private_on_create)
        return

    # The repo already exists and belongs to whoever set its visibility.
    if private is None:
        console.note(f"repo {repo_id} exists; leaving its visibility unchanged", marker="•")
        return

    want = "private" if private else "public"
    if hub.is_private_safe(repo_id) is private:
        console.note(f"repo {repo_id} exists and is already {want}", marker="•")
        return
    hub.set_visibility(repo_id, private=private)
    console.note(f"Changed visibility of {repo_id} to {want} (as requested)",
                 marker="!", style="warning")


# -------------------------------------------------------------------------- start
def _ensure_portable_wheel(wheel: Path, *, repair: bool, plat: Optional[str] = None) -> Path:
    """Make the ttnn wheel self-contained with auditwheel: vendor its external libs (libtracy/
    libmpi/libhwloc/libnuma/...) and rewrite RPATH to $ORIGIN. Without this the shipped .so's load
    from the author's build tree / host and fail on another machine (the #1 cross-machine bug).
    Skips an already-portable (manylinux-tagged) wheel; --no-repair ships the raw wheel with a loud
    warning.

    ``plat`` optionally forces an auditwheel target policy (e.g. ``manylinux_2_28_x86_64``).
    auditwheel already auto-picks the LOWEST glibc the wheel's symbols permit, so this can only
    ASSERT a floor, not lower one: if the wheel was compiled against a newer glibc than ``plat``
    allows, auditwheel errors — which is the point (fail at package time, on the author's box,
    instead of at every consumer). To actually broaden compatibility, build the ttnn wheel on the
    OLDEST target OS (e.g. Ubuntu 22.04, glibc 2.35); then it repairs to manylinux_2_35 and runs
    on both 22.04 and 24.04."""
    if "manylinux" in wheel.name:
        return wheel  # already repaired/portable
    if not repair:
        console.note(
            "--no-repair: shipping the ttnn wheel as-is. Its .so RPATH likely points at your "
            "build tree and external libs aren't vendored, so it will probably fail on another "
            "machine. Only use this if you know the wheel is already portable.",
            marker="!", style="warning",
        )
        return wheel
    if importlib.util.find_spec("auditwheel") is None:
        raise _err("auditwheel is required to make the ttnn wheel portable (vendors libtracy/"
                   "libmpi/libnuma/libhwloc and rewrites RPATH to $ORIGIN). Install it with "
                   "`pip install auditwheel patchelf`, or re-run with --no-repair to ship as-is.")
    outdir = Path(tempfile.mkdtemp(prefix="tt-model-repair-"))
    plat_note = f" targeting {plat}" if plat else ""
    console.note(f"repairing the ttnn wheel for portability (auditwheel: vendor libs + "
                 f"$ORIGIN RPATH){plat_note}", marker="•")
    cmd = [sys.executable, "-m", "auditwheel", "repair", str(wheel), "-w", str(outdir)]
    if plat:
        cmd += ["--plat", plat]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        hint = ""
        if plat:
            hint = (f" If it reports the wheel requires a newer glibc than {plat} allows, the ttnn "
                    "wheel was built on too-new an OS — rebuild it on the oldest target (e.g. "
                    "Ubuntu 22.04, glibc 2.35) to reach that floor.")
        raise _err(f"auditwheel repair failed (exit {exc.returncode}). The build tree the wheel was "
                   "built from must be present so auditwheel can find the external libs to vendor; "
                   f"or re-run with --no-repair.{hint} See the output above.")
    repaired = sorted(outdir.glob("ttnn-*.whl"))
    if not repaired:
        raise _err("auditwheel produced no wheel; re-run with --no-repair or repair manually.")
    console.milestone(f"portable ttnn wheel: {repaired[0].name}")
    return repaired[0]


def _vendor_dependencies(bundle_dir: Path, manifest: Manifest) -> None:
    """Download the full dependency closure as wheels into the bundle for offline, reproducible
    install. Runs on the author's box (cp312/linux == the bundle's pinned target); the consumer
    then installs with ``--no-index`` so there is no PyPI/resolver drift or network at install."""
    req = bundle_dir / (manifest.bundled.requirements or "requirements.txt")
    wheels = bundle_dir / packaging.WHEELS_DIR
    if not req.is_file():
        console.note("no requirements.txt to vendor", marker="!", style="warning")
        return
    console.note("vendoring dependency wheels for offline install (torch/transformers/...)",
                 marker="•")
    # uv has no `pip download` and uv-created venvs ship no pip, so use an ephemeral SEEDED venv
    # (uv venv --seed includes pip), pinned to the bundle's target Python so the downloaded wheels
    # match the consumer's interpreter/platform.
    pyver = (manifest.bundled.python if manifest.bundled and manifest.bundled.python else None)
    dl_env = Path(tempfile.mkdtemp(prefix="tt-model-dl-"))
    try:
        venv_cmd = ["uv", "venv", "--seed"]
        if pyver:
            venv_cmd += ["--python", pyver]
        venv_cmd.append(str(dl_env))
        subprocess.run(venv_cmd, check=True)
        pip = dl_env / "bin" / "pip"
        cpu_index = "https://download.pytorch.org/whl/cpu"
        vllm_wheel = manifest.bundled.vllm_wheel if manifest.bundled else None
        if vllm_wheel is None:
            # No vLLM wheel shipped: resolve everything together as before — there is no
            # ttnn-vs-vLLM opencv/numpy conflict to sequence around.
            platform_wheels = sorted(str(w) for w in wheels.glob("*.whl"))
            subprocess.run(
                [str(pip), "download", *platform_wheels, "-r", str(req), "-d", str(wheels),
                 "--only-binary=:all:", "--extra-index-url", cpu_index],
                check=True,
            )
        else:
            # Same conflict render_install_sh's bundled/vLLM branch sequences around: ttnn needs
            # numpy<2, vLLM's own deps want opencv-python-headless>=4.13 (numpy>=2 only) — one
            # combined `pip download` of ttnn + this vLLM wheel together is a real
            # ResolutionImpossible (reproduced directly: this is the exact failure `tt-model
            # package --vendor-deps` hit staging tt-tnt as a v5 fat bundle).
            #
            # (1) Everything EXCEPT the vLLM wheel, resolved together with the bundle's own
            # requirements.txt — their own deps are fine, no opencv/numpy involved.
            vllm_path = bundle_dir / vllm_wheel.path
            other_wheels = sorted(
                str(w) for w in wheels.glob("*.whl") if w.resolve() != vllm_path.resolve()
            )
            subprocess.run(
                [str(pip), "download", *other_wheels, "-r", str(req), "-d", str(wheels),
                 "--only-binary=:all:", "--extra-index-url", cpu_index],
                check=True,
            )
            # (2) vLLM's OWN runtime deps (torch/transformers/pydantic/...), fetched from the
            # pinned upstream tag's requirements/common.txt — with its opencv line replaced by
            # the same numpy<2-compatible pin render_install_sh's override applies, so this
            # resolve never sees vLLM's declared opencv>=4.13 floor at all.
            common_url = (
                f"https://raw.githubusercontent.com/vllm-project/vllm/"
                f"v{packaging.VLLM_VERSION}/requirements/common.txt"
            )
            with urllib.request.urlopen(common_url, timeout=30) as resp:
                common_text = resp.read().decode()
            filtered = "\n".join(
                line for line in common_text.splitlines() if "opencv" not in line.lower()
            )
            common_req = dl_env / "vllm-common.txt"
            common_req.write_text(f"{filtered}\n{packaging._VLLM_OVERRIDES_TEMPLATE}\n")
            subprocess.run(
                [str(pip), "download", "-r", str(common_req), "-d", str(wheels),
                 "--only-binary=:all:", "--extra-index-url", cpu_index],
                check=True,
            )
            # Name these in the bundle's OWN requirements.txt too: install.sh's vendored path
            # installs from `-r requirements.txt --no-index --find-links wheels/` with no
            # network fetch, so the packages just downloaded above (torch/transformers/...)
            # must be NAMED there or that final step installs nothing beyond what --no-deps
            # left out on purpose. Non-vendored install.sh re-fetches common.txt itself instead.
            existing_req = req.read_text() if req.is_file() else ""
            sep = "" if existing_req.endswith("\n") or not existing_req else "\n"
            req.write_text(f"{existing_req}{sep}{filtered}\n{packaging._VLLM_OVERRIDES_TEMPLATE}\n")
            # (3) The vLLM wheel itself, --no-deps — its declared opencv floor is never checked.
            subprocess.run(
                [str(pip), "download", "--no-deps", str(vllm_path), "-d", str(wheels)],
                check=True,
            )
        # A vendored dependency wheel ships its own test suite verbatim — no relation to this
        # bundle, and a standing false-positive generator for a secret scanner's regex (fsspec's
        # own pytest function names tripped one on a real published bundle). Strip test(s)/ dirs
        # from every downloaded wheel, skipping the platform wheels we shipped ourselves (they're
        # the author's own build, not a `pip download`, and this bundle's actual behavior).
        skip = {(bundle_dir / w.path).resolve() for w in (manifest.bundled.wheels if manifest.bundled else [])}
        for whl in sorted(wheels.glob("*.whl")):
            if whl.resolve() in skip:
                continue
            if packaging.strip_wheel_test_dirs(whl):
                console.note(f"stripped test dir(s) from {whl.name}")
    except subprocess.CalledProcessError as exc:
        raise _err(f"dependency vendoring failed (exit {exc.returncode}). "
                   "Re-run with --no-vendor-deps to install deps from the index instead.")
    finally:
        shutil.rmtree(dl_env, ignore_errors=True)


def _classify_wheels(wheels_dir: Path) -> dict:
    """Auto-classify the .whl files in a dir by distribution name prefix.

    "Package what's on your box": the author collects their built wheels in one dir and tt-model
    sorts them — ``ttnn-*`` -> the engine, ``vllm-*`` (not the plugin) -> base vLLM,
    ``vllm_tt_plugin-*`` -> the plugin, everything else -> extras.
    """
    found: dict = {"ttnn": None, "vllm": None, "plugin": None, "extra": []}
    for whl in sorted(wheels_dir.glob("*.whl")):
        low = whl.name.lower()
        if low.startswith("ttnn-"):
            found["ttnn"] = whl
        elif low.startswith(("vllm_tt_plugin-", "vllm-tt-plugin-")):
            found["plugin"] = whl
        elif low.startswith("vllm-"):
            found["vllm"] = whl
        else:
            found["extra"].append(whl)
    return found


def _load_thin_profiles(path: str) -> List[ThinProfile]:
    """Read ``package-thin --profiles``: a YAML (or JSON) list of serve profiles.

    A mapping or list in ``extra_args`` is written as one JSON token, so a JSON-valued vLLM flag
    needs no quoting in YAML.
    """
    import yaml

    p = Path(path).expanduser()
    if not p.is_file():
        raise _err(f"--profiles {path!r} is not a file.")
    try:
        data = yaml.safe_load(p.read_text())
    except yaml.YAMLError as exc:
        raise _err(f"--profiles {path}: not valid YAML: {exc}")
    if not isinstance(data, list) or not all(isinstance(d, dict) for d in data):
        raise _err(f"--profiles {path}: expected a list of profiles (each a mapping with a name).")
    known = set(ThinProfile.model_fields)
    out: List[ThinProfile] = []
    for i, d in enumerate(data):
        unknown = sorted(set(d) - known)
        if unknown:
            raise _err(f"--profiles {path}: profile {d.get('name', i)!r} has unknown key(s) "
                       f"{', '.join(map(str, unknown))}; allowed: {', '.join(ThinProfile.model_fields)}.")
        d = dict(d)
        if isinstance(d.get("env"), dict):
            d["env"] = {str(k): str(v) for k, v in d["env"].items()}
        if isinstance(d.get("extra_args"), list):
            d["extra_args"] = [json.dumps(a) if isinstance(a, (dict, list)) else str(a)
                               for a in d["extra_args"]]
        if d.get("mesh") is not None:
            d["mesh"] = str(d["mesh"])
        try:
            out.append(ThinProfile.model_validate(d))
        except ValueError as exc:
            raise _err(f"--profiles {path}: profile {d.get('name', i)!r}: {exc}")
    return out


@app.command(rich_help_panel="Publish models")
def package(
    repo_id: Optional[str] = typer.Argument(
        None, help="Target HF repo namespace/name to push to. Omit (with --out) to only stage locally."
    ),
    container_manifest: Optional[str] = typer.Option(
        None, "--container", help="Package as a CONTAINER (v5.1): path to a tt-model.yaml. "
        "The whole authoring interface is that one file, so every other flag here is "
        "ignored. The consumer then needs only Docker + a TT card."
    ),
    from_metal: Optional[str] = typer.Option(
        None, "--from-metal", help="Path to your modified tt-metal-community tree (embedded as metal/)."
    ),
    ttnn_wheel: Optional[str] = typer.Option(
        None, "--ttnn-wheel", help="Your built ttnn wheel (custom kernels compiled in). "
        "Required unless --wheels-dir supplies one."
    ),
    vllm_wheel: Optional[str] = typer.Option(None, "--vllm-wheel", help="The empty-target base vLLM wheel."),
    plugin_wheel: Optional[str] = typer.Option(None, "--plugin-wheel", help="The vllm_tt_plugin wheel."),
    extra_wheel: Optional[List[str]] = typer.Option(
        None, "--extra-wheel", help="Additional wheel to ship (repeatable)."
    ),
    wheels_dir: Optional[str] = typer.Option(
        None, "--wheels-dir", help="Dir of .whl files, auto-classified by filename (ttnn-*, vllm-*, "
        "vllm_tt_plugin-*). Explicit --*-wheel flags override the auto-picked one."
    ),
    metadata: Optional[str] = typer.Option(
        None, "--metadata", help="Path to a vllm_metadata.json (arch + main_class) to ship. "
        "Or pass --arch-name and --main-class."
    ),
    arch_name: Optional[str] = typer.Option(
        None, "--arch-name", help="HF architecture name for vllm_metadata (e.g. LlamaForCausalLM)."
    ),
    main_class: Optional[str] = typer.Option(
        None, "--main-class", help="Adapter as module:Class for vllm_metadata "
        "(e.g. generator_vllm:LlamaForCausalLM)."
    ),
    arch: Optional[str] = typer.Option(None, "--arch", help="TT arch (blackhole|wormhole_b0). Detected if omitted."),
    name: Optional[str] = typer.Option(None, "--name", help="Bundle name (defaults to the repo/metal-dir name)."),
    weights: Optional[str] = typer.Option(
        None, "--weights", help="HF model repo id for the weights (a POINTER — weights are not embedded)."
    ),
    weights_revision: Optional[str] = typer.Option(None, "--weights-revision"),
    mesh_topology: Optional[str] = typer.Option(
        None, "--mesh", help="Device topology / MESH_DEVICE (e.g. P150, N300, 1x4)."
    ),
    device_count: int = typer.Option(1, "--device-count", help="Number of devices the model uses."),
    max_num_seqs: Optional[int] = typer.Option(
        None, "--max-num-seqs", help="vLLM max concurrent sequences (TT backend needs a supported "
        "batch; defaults to 32 in the launcher if unset)."
    ),
    block_size: Optional[int] = typer.Option(
        None, "--block-size", help="vLLM paged-attention block size (TT backend requires it; "
        "defaults to 64 in the launcher if unset)."
    ),
    max_model_len: Optional[int] = typer.Option(
        None, "--max-model-len", help="vLLM max context length (bounds KV-cache allocation)."
    ),
    env: Optional[List[str]] = typer.Option(
        None, "--env", help="KEY=VALUE serving env, overlaid at run time (repeatable)."
    ),
    firmware_min: Optional[str] = typer.Option(None, "--firmware-min", help="Minimum card firmware/driver version."),
    vendor_deps: bool = typer.Option(
        True, "--vendor-deps/--no-vendor-deps", help="Vendor the full dependency closure "
        "(torch/transformers/... as wheels) into the bundle so install is offline + reproducible "
        "across machines. --no-vendor-deps installs deps from the CPU index instead (smaller, "
        "needs network, less reproducible)."
    ),
    python_version: Optional[str] = typer.Option(
        None, "--python", help="Pinned interpreter (major.minor) uv provisions on the consumer "
        "(default: derived from the ttnn wheel tag, e.g. cp312 -> 3.12)."
    ),
    repair_wheel: bool = typer.Option(
        True, "--repair/--no-repair", help="Run auditwheel on the ttnn wheel so it is portable "
        "(vendors external libs + $ORIGIN RPATH). --no-repair ships the raw wheel (likely fails "
        "on another machine)."
    ),
    manylinux: Optional[str] = typer.Option(
        None, "--manylinux", help="auditwheel target policy, e.g. manylinux_2_28_x86_64. Asserts a "
        "glibc floor: repair fails if the wheel needs a newer glibc. To serve older hosts (Ubuntu "
        "22.04 = glibc 2.35 as well as 24.04), build the ttnn wheel on the OLDEST target OS. Default: "
        "auditwheel auto-picks the lowest glibc the wheel allows (= the build host's glibc)."
    ),
    out: Optional[str] = typer.Option(
        None, "--out", help="Stage the running folder here (kept even without a push target)."
    ),
    summary: Optional[str] = typer.Option(
        None, "--summary", help=f"Short one-line blurb shown next to the model in `search` "
        f"(<= {SUMMARY_MAXLEN} chars)."
    ),
    private: Optional[bool] = typer.Option(
        None, "--private/--public", help="Repo visibility, applied when the repo is CREATED "
        "(default: private); an existing repo is left as-is unless you pass the flag."),
    publish: bool = typer.Option(
        False, "--publish", help="Also list the pushed repo in the community catalog. Implies --public "
        "(the catalog is a public index); use --public alone to make the repo public but NOT listed."),
) -> None:
    """Package what's on your box into ONE self-contained (v5) bundle and (optionally) push it.

    Snapshots your *built* artifacts — your ttnn wheel (custom C++/LLK kernels compiled in), the
    empty-target base vLLM wheel, the vLLM plugin wheel — plus your modified tt-metal-community
    tree, and writes a generated ``install.sh``/``run.sh`` + a v5 manifest. Weights are a POINTER
    (the HF repo id in ``--weights``), never embedded. A consumer then needs only a TT card +
    firmware: ``tt-model pull`` installs the wheels + weights, ``tt-model serve`` runs it.
    """
    # --- container (v5.1): a wholly separate path. Everything below is v5 and untouched.
    if container_manifest:
        from . import container_cli

        try:
            container_cli.package_container(container_manifest, out_root=out)
        except container_cli.ContainerCliError as e:
            raise _err(str(e))
        return

    if not from_metal:
        raise _err(
            "--from-metal is required to package a v5 bundle "
            "(or pass --container <tt-model.yaml> to build a container package instead)."
        )

    if publish and private is True:  # explicit --private contradicts --publish
        raise _err("--publish and --private conflict: a catalog listing is public by definition. "
                   "Use --publish alone (it makes the repo public), or --public without --publish "
                   "to make the repo public but NOT listed.")
    if publish:
        private = False  # --publish implies --public: a listed repo is public by definition
    if repo_id is None and not out:
        raise _err("Nothing to do: pass a target repo_id to push, or --out to stage locally.")
    summary_text = _validate_summary(summary, flag="--summary")
    if repo_id is None and summary_text:
        raise _err("--summary requires a target repo_id (it is written to the Hub card on push).")

    metal_dir = Path(from_metal).expanduser()
    if not metal_dir.is_dir():
        raise _err(f"--from-metal {from_metal!r} is not a directory.")

    # Resolve wheels: --wheels-dir auto-classify, then explicit flags override.
    picked = {"ttnn": None, "vllm": None, "plugin": None, "extra": []}
    if wheels_dir:
        wd = Path(wheels_dir).expanduser()
        if not wd.is_dir():
            raise _err(f"--wheels-dir {wheels_dir!r} is not a directory.")
        picked = _classify_wheels(wd)
    if ttnn_wheel:
        picked["ttnn"] = Path(ttnn_wheel).expanduser()
    if vllm_wheel:
        picked["vllm"] = Path(vllm_wheel).expanduser()
    if plugin_wheel:
        picked["plugin"] = Path(plugin_wheel).expanduser()
    if extra_wheel:
        picked["extra"] = [Path(p).expanduser() for p in extra_wheel]

    if not picked["ttnn"]:
        raise _err("No ttnn wheel found. Pass --ttnn-wheel <path> (your built engine wheel with "
                   "your kernels), or --wheels-dir <dir> containing a ttnn-*.whl.")
    for label, p in (("ttnn", picked["ttnn"]), ("vllm", picked["vllm"]), ("plugin", picked["plugin"])):
        if p is not None and not p.is_file():
            raise _err(f"{label} wheel {str(p)!r} does not exist.")
    picked["ttnn"] = _ensure_portable_wheel(picked["ttnn"], repair=repair_wheel, plat=manylinux)

    # vllm_metadata: an authored file, or synthesized from --arch-name/--main-class.
    if metadata:
        vmeta = json.loads(Path(metadata).expanduser().read_text())
        if not vmeta.get("arch") or not vmeta.get("main_class"):
            raise _err(f"{metadata} must set both 'arch' and 'main_class'.")
    elif arch_name and main_class:
        vmeta = {"arch": arch_name, "main_class": main_class}
    else:
        raise _err("Provide the serving entrypoint: --metadata <vllm_metadata.json>, or both "
                   "--arch-name and --main-class.")

    # TT arch (for the compiled-kernel gate) — explicit or detected.
    resolved_arch = arch or metal.detect_device(arch_override=arch).arch
    if not resolved_arch:
        raise _err("Could not detect arch. Pass --arch (blackhole | wormhole_b0 | ...).")

    weights_block = WeightsRef(repo_id=weights, revision=weights_revision) if weights else None
    env_map: dict = {}
    for kv in env or []:
        if "=" not in kv:
            raise _err(f"--env expects KEY=VALUE, got {kv!r}.")
        k, v = kv.split("=", 1)
        env_map[k] = v
    mesh = Mesh(devices=device_count, topology=mesh_topology) if mesh_topology else None
    resources = Resources(
        max_num_seqs=max_num_seqs, block_size=block_size, max_model_len=max_model_len
    ) if (max_num_seqs or block_size or max_model_len) else None
    bundle_name = name or (repo_id.split("/")[-1] if repo_id else metal_dir.name)

    def _stage(staged: Path) -> Manifest:
        return packaging.stage_package(
            staged,
            name=bundle_name,
            arch=resolved_arch,
            ttnn_wheel=picked["ttnn"],
            vllm_wheel=picked["vllm"],
            plugin_wheel=picked["plugin"],
            extra_wheels=picked["extra"],
            metal_dir=metal_dir,
            vllm_metadata=vmeta,
            tt_kernel_version=__version__,
            weights=weights_block,
            device_count=device_count,
            mesh=mesh,
            env=env_map,
            resources=resources,
            tt_metal_version=metal.resolve_version() or "unknown",
            firmware_min=firmware_min,
            python_version=python_version,
            deps_vendored=vendor_deps,
        )

    def _report(m: Manifest, where: Path) -> None:
        console.milestone(f"staged self-contained bundle {m.name} at {where}", wrap=False)
        console.note(f"wheels: {', '.join(Path(w.path).name for w in m.bundled.wheels)}", marker="•")
        console.note(f"arch registration: {m.entrypoint.arch_name}  ->  {m.entrypoint.cls}",
                     marker="•")
        if m.weights:
            console.note(f"weights (pointer): {m.weights.repo_id}", marker="•")

    if out:
        upload_from = Path(out).expanduser()
        if upload_from.exists():
            shutil.rmtree(upload_from)
    else:
        upload_from = Path(tempfile.mkdtemp(prefix="tt-model-pkg-")) / "bundle"
    try:
        manifest = _stage(upload_from)
    except packaging.StagingError as e:
        detail = "\n".join(f"  - {p}" for p in e.paths)
        raise _err(f"{e}" + (f"\n{detail}" if detail else "")) from e
    if vendor_deps:
        _vendor_dependencies(upload_from, manifest)
    _report(manifest, upload_from)
    if repo_id is None:
        console.note("no push target — staged only")
        return

    # Push (git-LFS handles the large wheels automatically).
    tags = [TT_MODEL_TAG, manifest.arch, "vllm", "self-contained"]
    if mesh_topology:
        tags.append(mesh_topology.lower())
    if publish:
        tags.append(TT_MODEL_CATALOG_TAG)
    _ensure_repo(repo_id, private)  # private by default; never flips an existing repo silently
    total_mb = sum(w.size for w in manifest.bundled.wheels) / 1e6
    with console.step(f"uploading to {repo_id} (~{total_mb:.0f} MB of wheels via LFS)"):
        hub.push_folder(repo_id, upload_from,
                        commit_message=f"tt-model package {manifest.name} (self-contained)")
    try:
        if summary_text:
            hub.tag_repo(repo_id, tags, summary=summary_text)
        else:
            hub.tag_repo(repo_id, tags)
    except Exception as exc:  # tagging is best-effort
        console.note(f"could not write tags: {exc}", marker="!", style="warning")
        if summary_text:
            console.note(
                f"set the summary with: tt-model describe {repo_id} -- {shlex.quote(summary_text)}",
                marker="→", wrap=False,
            )
    console.milestone(f"pushed self-contained bundle {repo_id}")
    console.note(f"anyone:  tt-model pull {repo_id} && tt-model serve {repo_id}", marker="→",
                 wrap=False)


# ------------------------------------------------------------------- package-thin (v6)
@app.command(name="package-thin", rich_help_panel="Publish models",
             short_help="Package a v6 thin bundle (model.py + pip pins).")
def package_thin(
    repo_id: Optional[str] = typer.Argument(None, help="HF target namespace/name (omit + --out to stage only)."),
    model_py: str = typer.Option(..., "--model-py", help="Path to the model.py / run.py runner."),
    kind: str = typer.Option(
        "vllm", "--kind", help='Serving front end run.sh launches: "vllm" (default; needs '
        '--metadata or --arch-name/--main-class) or "tt-dit-server" (no tokens/KV-cache/'
        "continuous batching — needs --app instead, serves it directly with uvicorn; matches "
        "the same-named v5.1 CONTAINER kind)."),
    asgi_app: Optional[str] = typer.Option(
        None, "--app", help='"module:attribute" ASGI target run.sh serves with uvicorn. '
        'Required for --kind tt-dit-server; not used by --kind vllm.'),
    requirements: Optional[str] = typer.Option(
        None, "--requirements", help="requirements.txt of pip pins (stock ttnn and the model's deps). "
        "Omitted => a template that pins stock ttnn."),
    constraints: Optional[str] = typer.Option(
        None, "--constraints", help="Optional fully resolved constraints file applied to every "
        "dependency-resolving install step."),
    plugin_wheel: Optional[str] = typer.Option(
        None, "--plugin-wheel", help="The vllm-tt-plugin wheel — the vLLM integration (we no longer "
        "ship a custom vLLM fork); shipped in wheels/ and installed by path."),
    ops_wheel: Optional[List[str]] = typer.Option(
        None, "--ops-wheel", help="A generic_op custom-op wheel to ship in wheels/ (repeatable). Only these wheels "
             "are scanned for deps.custom_ops; --models-wheel is not."),
    extra_code: Optional[str] = typer.Option(
        None, "--extra-code", help="A directory of hand-written pure-Python model ops to ship with "
        "the bundle (issue #127) — its top-level packages go on PYTHONPATH ahead of the runner. For "
        "code that composes stock ttnn ops; NOT for a new C++ ttnn op or a forked build."),
    verify: Optional[List[str]] = typer.Option(
        None, "--verify", help="A python -c statement run at the end of install.sh, after the venv "
        "is built (repeatable). Use to sanity-import the shipped code or assert the ttnn version it "
        "was validated against; a failing check fails the install."),
    models_wheel: Optional[List[str]] = typer.Option(
        None, "--models-wheel", help="A qualified model-library wheel staged and installed by "
        "exact path rather than resolved from an index. Repeatable."),
    vllm_wheel: Optional[str] = typer.Option(
        None, "--vllm-wheel", help="Optional PREBUILT empty-target vLLM wheel (stock vLLM built with "
        "VLLM_TARGET_DEVICE=empty — NOT the CUDA vllm, NOT a fork). Ships in wheels/ for a hermetic "
        "install; omit and install.sh builds vLLM from source per the plugin's install-vllm-tt.sh."),
    vllm_common_requirements: Optional[str] = typer.Option(
        None, "--vllm-common-requirements", help="Pinned copy of upstream vLLM common.txt. "
        "Staged into the bundle so installation does not fetch mutable dependency input."),
    vllm_version: str = typer.Option(
        packaging.VLLM_VERSION, "--vllm-version", help="Upstream vLLM tag the plugin builds against "
        "(empty target)."),
    with_vllm: bool = typer.Option(
        True, "--vllm/--no-vllm", help="Install vLLM (empty target) for the vllm-tt-plugin. "
        "--no-vllm packages a non-vLLM model (no vLLM step)."),
    arch: Optional[str] = typer.Option(None, "--arch", help="TT arch (blackhole|wormhole_b0); detected if omitted."),
    arch_name: Optional[str] = typer.Option(None, "--arch-name", help="HF architecture -> vllm_metadata."),
    main_class: Optional[str] = typer.Option(None, "--main-class", help='"module:Class" the plugin loads.'),
    metadata: Optional[str] = typer.Option(None, "--metadata", help="Authored vllm_metadata.json instead of --arch-name/--main-class."),
    weights: Optional[str] = typer.Option(None, "--weights", help="HF weights repo id (pointer, never embedded)."),
    weights_revision: Optional[str] = typer.Option(None, "--weights-revision"),
    weights_allow: Optional[List[str]] = typer.Option(
        None, "--weights-allow", help="Glob limiting what the weights prefetch downloads "
        "(repeatable). Needed when the weights repo is the bundle repo itself, so the prefetch "
        "does not also pull wheels/ and vllm_models/."),
    weights_ignore: Optional[List[str]] = typer.Option(
        None, "--weights-ignore", help="Glob excluded from the weights prefetch (repeatable)."),
    mesh_topology: Optional[str] = typer.Option(None, "--mesh", help='Device topology, e.g. "P150" / "1x4".'),
    mesh_fabric: Optional[str] = typer.Option(None, "--mesh-fabric", help="TT fabric configuration, e.g. FABRIC_1D."),
    device_count: int = typer.Option(1, "--device-count"),
    python_version: str = typer.Option("3.12", "--python", help="Pinned interpreter (uv provisions)."),
    tt_metal_version: Optional[str] = typer.Option(
        None, "--tt-metal-version", help="Record this TT-Metalium version in the manifest. "
        "Default: the exact ttnn pin in --requirements, else this host's."),
    max_num_seqs: Optional[int] = typer.Option(None, "--max-num-seqs"),
    block_size: Optional[int] = typer.Option(None, "--block-size"),
    max_model_len: Optional[int] = typer.Option(None, "--max-model-len"),
    trace_region_bytes: Optional[int] = typer.Option(None, "--trace-region-bytes"),
    tool_parser: Optional[str] = typer.Option(None, "--tool-parser"),
    reasoning_parser: Optional[str] = typer.Option(None, "--reasoning-parser"),
    extra_arg: Optional[List[str]] = typer.Option(
        None, "--extra-arg", help="One additional vLLM argv token (repeat once per token)."),
    tt_config_json: Optional[str] = typer.Option(
        None, "--tt-config-json", help='JSON object merged into --additional-config {"tt": ...}.'),
    env: Optional[List[str]] = typer.Option(None, "--env", help="KEY=VALUE serving env (repeatable)."),
    profiles_file: Optional[str] = typer.Option(
        None, "--profiles", help="YAML list of serve profiles (name, description, device_count, "
        "mesh, fabric, env, extra_args); each overrides the bundle-level values above and inherits "
        "the rest. `tt-model serve <id> --profile <name>` picks one."),
    default_profile: Optional[str] = typer.Option(
        None, "--default-profile", help="The profile run.sh launches when none is asked for "
        "(default: the first in --profiles)."),
    readme: Optional[str] = typer.Option(None, "--readme", help="Authored model card staged verbatim as README.md."),
    pipeline_tag: Optional[str] = typer.Option(
        None, "--pipeline-tag", help="The Hugging Face task the model serves (text-generation, "
        "text-to-image, text-to-speech, ...). Recorded in the manifest's card and written to "
        "the README frontmatter, so the Hub, `check`, and tools reading the pulled bundle agree. "
        "Default: an authored --readme's pipeline_tag, else the kind's (text-generation for "
        "vllm; none for tt-dit-server, whose task only you know)."),
    provenance: Optional[str] = typer.Option(
        None, "--provenance", help="JSON object staged verbatim as PROVENANCE.json."),
    name: Optional[str] = typer.Option(None, "--name"),
    summary: Optional[str] = typer.Option(
        None, "--summary", help=f"Short one-line blurb shown next to the model in `search` "
        f"(<= {SUMMARY_MAXLEN} chars)."
    ),
    out: Optional[str] = typer.Option(None, "--out", help="Stage the bundle here (kept even without a push target)."),
    private: Optional[bool] = typer.Option(
        None, "--private/--public", help="Repo visibility, applied when the repo is CREATED "
        "(default: private); an existing repo is left as-is unless you pass the flag."),
    publish: bool = typer.Option(
        False, "--publish", help="Also list the pushed repo in the community catalog. Implies --public "
        "(the catalog is a public index); use --public alone to make the repo public but NOT listed."),
) -> None:
    """Package a v6 THIN bundle (issue #29): ship ``model.py`` + pip
    dependency pins (stock ttnn) + optional ``generic_op`` wheels. The per-model
    venv is built from those pins at install — NOT from an embedded ttnn wheel or a metal tree.
    Weights stay a pointer; SFPI is an external box dep.
    """
    if publish and private is True:  # explicit --private contradicts --publish
        raise _err("--publish and --private conflict: a catalog listing is public by definition. "
                   "Use --publish alone (it makes the repo public), or --public without --publish "
                   "to make the repo public but NOT listed.")
    if publish:
        private = False  # --publish implies --public: a listed repo is public by definition
    if repo_id is None and not out:
        raise _err("Nothing to do: pass a repo_id to push, or --out to stage locally.")
    summary_text = _validate_summary(summary, flag="--summary")
    if repo_id is None and summary_text and not readme:
        raise _err("--summary needs a target repo_id (to write on push) or --readme "
                   "(to embed into the staged README.md).")
    model_path = Path(model_py).expanduser()
    if not model_path.is_file():
        raise _err(f"--model-py {model_py!r} is not a file.")
    if model_path.name in packaging.THIN_RESERVED_NAMES:
        raise _err(f"--model-py {model_path.name!r} has the same name as a file the bundle "
                   "generates; rename the runner.")
    if kind not in THIN_KINDS:
        raise _err(f"--kind {kind!r} is not supported; use one of {THIN_KINDS}.")
    vmeta: Optional[dict] = None
    if kind == "vllm":
        if asgi_app:
            raise _err("--app is only used by non-vllm kinds; --kind vllm does not take one.")
        if metadata:
            vmeta = json.loads(Path(metadata).expanduser().read_text())
            if not vmeta.get("arch") or not vmeta.get("main_class"):
                raise _err(f"{metadata} must set both 'arch' and 'main_class'.")
        elif arch_name and main_class:
            vmeta = {"arch": arch_name, "main_class": main_class}
        else:
            raise _err("Provide the serving entrypoint: --metadata, or both --arch-name and --main-class.")
    else:
        if not asgi_app:
            raise _err(f"--kind {kind!r} needs --app (a \"module:attribute\" ASGI target).")
        if ":" not in asgi_app:
            raise _err(
                f"--app {asgi_app!r} must be a \"module.path:attribute\" ASGI target (missing ':') "
                "— e.g. \"gradio_app.asgi:app\"."
            )
        if metadata or arch_name or main_class:
            raise _err(f"--kind {kind!r} serves no vLLM; --metadata/--arch-name/--main-class don't apply.")
        # No tokens/KV-cache/continuous batching for this kind — nothing for vLLM to do, so the
        # vLLM install step is force-disabled regardless of --vllm/--no-vllm (mirrors the same-named
        # v5.1 container kind, which never exposes vLLM options at all).
        with_vllm = False
    resolved_arch = arch or metal.detect_device(arch_override=arch).arch
    if not resolved_arch:
        raise _err("Could not detect arch. Pass --arch (blackhole | wormhole_b0 | ...).")
    if (weights_allow or weights_ignore) and not weights:
        raise _err("--weights-allow/--weights-ignore need --weights.")
    weights_block = WeightsRef(
        repo_id=weights,
        revision=weights_revision,
        allow_patterns=weights_allow or None,
        ignore_patterns=weights_ignore or None,
    ) if weights else None
    tt_config: dict = {}
    if tt_config_json:
        try:
            parsed_tt_config = json.loads(tt_config_json)
        except json.JSONDecodeError as exc:
            raise _err(f"--tt-config-json must be valid JSON: {exc}")
        if not isinstance(parsed_tt_config, dict):
            raise _err("--tt-config-json must contain a JSON object.")
        reserved = {"fabric_config", "trace_region_size"}.intersection(parsed_tt_config)
        if reserved:
            flags = ", ".join(sorted(reserved))
            raise _err(f"--tt-config-json cannot set reserved field(s) {flags}; use the dedicated flags.")
        tt_config = parsed_tt_config
    env_map: dict = {}
    for kv in env or []:
        if "=" not in kv:
            raise _err(f"--env expects KEY=VALUE, got {kv!r}.")
        k, v = kv.split("=", 1)
        env_map[k] = v
    mesh = Mesh(devices=device_count, topology=mesh_topology, fabric=mesh_fabric) \
        if (mesh_topology or mesh_fabric) else None
    if default_profile and not profiles_file:
        raise _err("--default-profile needs --profiles.")
    serve_profiles = _load_thin_profiles(profiles_file) if profiles_file else []
    try:
        check_thin_profiles(serve_profiles, default_profile, kind=kind,
                            device_count=device_count, mesh=mesh)
    except ValueError as exc:
        raise _err(f"--profiles: {exc}")
    resources = Resources(
        max_num_seqs=max_num_seqs, block_size=block_size, max_model_len=max_model_len,
        trace_region_bytes=trace_region_bytes, tt_additional_config=tt_config,
        extra_args=list(extra_arg or []),
    ) if (max_num_seqs or block_size or max_model_len or trace_region_bytes
          or tt_config or extra_arg) else None
    capabilities = Capabilities(tool_parser=tool_parser, reasoning_parser=reasoning_parser) \
        if (tool_parser or reasoning_parser) else None
    readme_path = Path(readme).expanduser() if readme else None
    provenance_path = Path(provenance).expanduser() if provenance else None
    constraints_path = Path(constraints).expanduser() if constraints else None
    common_path = Path(vllm_common_requirements).expanduser() if vllm_common_requirements else None
    for label, path in (
        ("--constraints", constraints_path),
        ("--vllm-common-requirements", common_path),
        ("--readme", readme_path),
        ("--provenance", provenance_path),
    ):
        if path is not None and not path.is_file():
            raise _err(f"{label} {str(path)!r} is not a file.")
    bundle_name = name or (repo_id.split("/")[-1] if repo_id else model_path.stem)
    # The manifest's card is the task's one source; an authored README must agree with it.
    task: Optional[str] = None
    if pipeline_tag:
        try:
            task = check_pipeline_tag(pipeline_tag)
        except ValueError as exc:
            raise _err(f"--pipeline-tag: {exc}")
    readme_task = hub.pipeline_tag_of_readme(readme_path) if readme_path else None
    if readme_task:
        try:
            readme_task = check_pipeline_tag(readme_task)
        except ValueError as exc:
            raise _err(f"{readme_path}: {exc}")
        if task and task != readme_task:
            raise _err(f"--pipeline-tag {task} contradicts {readme_path.name}'s pipeline_tag "
                       f"{readme_task}; give one (the manifest and the card must agree).")
        task = task or readme_task

    if out:
        staged = Path(out).expanduser()
        if staged.exists():
            shutil.rmtree(staged)
    else:
        staged = Path(tempfile.mkdtemp(prefix="tt-model-thin-")) / "bundle"
    manifest = packaging.stage_thin_package(
        staged, name=bundle_name, arch=resolved_arch, model_py=model_path,
        kind=kind, vllm_metadata=vmeta, app=asgi_app, tt_kernel_version=__version__,
        requirements=Path(requirements).expanduser() if requirements else None,
        constraints=constraints_path,
        plugin_wheel=Path(plugin_wheel).expanduser() if plugin_wheel else None,
        extra_wheels=[Path(w).expanduser() for w in (ops_wheel or [])],
        extra_code=Path(extra_code).expanduser() if extra_code else None,
        verify=list(verify or []),
        models_wheels=[Path(w).expanduser() for w in (models_wheel or [])],
        vllm_wheel=Path(vllm_wheel).expanduser() if vllm_wheel else None,
        vllm_common_requirements=common_path,
        vllm_version=vllm_version, with_vllm=with_vllm,
        weights=weights_block, device_count=device_count, mesh=mesh, env=env_map,
        serve_profiles=serve_profiles, default_profile=default_profile,
        resources=resources, capabilities=capabilities, readme=readme_path,
        provenance=provenance_path, python_version=python_version, pipeline_tag=task,
        tt_metal_version=(
            tt_metal_version
            or packaging.pinned_ttnn_version(Path(requirements).expanduser().read_text()
                                             if requirements else "")
            or metal.resolve_version() or "unknown"
        ),
    )
    console.milestone(f"staged v6 thin bundle {manifest.name} at {staged}", wrap=False)
    console.note(f"runner: {model_path.name}   deps: {manifest.deps.requirements}"
                 + (f" + {len(manifest.deps.wheels)} bundled wheel(s)" if manifest.deps.wheels else ""),
                 marker="•")
    if manifest.deps.custom_ops:
        console.note(f"custom ops: {len(manifest.deps.custom_ops)} generic_op wheel(s), "
                     "auto-recorded from model.py imports", marker="•")
    unrecorded_ops = [Path(w).name for w in (ops_wheel or [])
                      if f"{packaging.WHEELS_DIR}/{Path(w).name}" not in manifest.deps.custom_ops]
    if unrecorded_ops:
        console.note(f"--ops-wheel not recorded as a custom op ({model_path.name} imports none of "
                     f"its op packages; shipped and installed regardless): "
                     f"{', '.join(unrecorded_ops)}", marker="!", style="warning")
    if manifest.deps.models_wheels:
        console.note(f"local pins: {len(manifest.deps.models_wheels)} models wheel(s) installed by path",
                     marker="•")
    if with_vllm:
        vspec = manifest.deps.vllm
        if vspec and vspec.wheel:
            console.note(f"vLLM: prebuilt empty-target wheel {Path(vspec.wheel).name} "
                         "(installed by path)", marker="•")
        else:
            console.note(f"vLLM: stock v{vspec.version if vspec else vllm_version} built "
                         "empty-target at install (--vllm-wheel ships a prebuilt one for a "
                         "hermetic install)", marker="•")
    if with_vllm and not plugin_wheel:
        console.note("no --plugin-wheel given: the vllm serve path needs vllm-tt-plugin in the "
                     "bundle (the vLLM integration; we no longer ship a custom vLLM fork).",
                     marker="!", style="warning")
    if manifest.entrypoint is not None:
        console.note(f"arch registration: {manifest.entrypoint.arch_name}  ->  "
                     f"{manifest.entrypoint.cls}", marker="•")
    else:
        console.note(f"serves: {manifest.deps.app}  (uvicorn, kind={manifest.deps.kind})")
    if manifest.weights:
        console.note(f"weights (pointer): {manifest.weights.repo_id}", marker="•")
    card_task = manifest.card.pipeline_tag if manifest.card else None
    if card_task:
        console.note(f"task: {card_task}", marker="•")
    else:
        console.note(f"no task recorded: --kind {kind} has no default; pass --pipeline-tag "
                     "(e.g. text-to-image) so the Hub and tools know what the model does.",
                     marker="!", style="warning")
    if manifest.thin_profiles:
        default_name = manifest.default_thin_profile()
        console.note("serve profiles: " + ", ".join(
            p.name + (" (default)" if p.name == default_name else "")
            for p in manifest.thin_profiles), marker="•")
    staged_readme = staged / "README.md"
    local_readme_summary: Optional[str] = None
    if staged_readme.is_file():
        try:
            local_readme_summary = hub.summary_of_readme(staged_readme)
        except ValueError as exc:
            raise _err(f"Cannot read {staged_readme}: {exc}")
    if summary_text and staged_readme.is_file():
        try:
            hub.embed_summary_in_readme(staged_readme, summary_text)
        except ValueError as exc:
            raise _err(f"Cannot update {staged_readme}: {exc}")
        local_readme_summary = summary_text
    # Only a stated task rewrites an authored README; a kind's default leaves it byte-identical.
    if task and staged_readme.is_file():
        try:
            hub.embed_pipeline_tag_in_readme(staged_readme, task)
        except ValueError as exc:
            raise _err(f"Cannot update {staged_readme}: {exc}")
    if repo_id is None:
        console.note("no push target — staged only")
        return

    tags = [TT_MODEL_TAG, manifest.arch, manifest.deps.kind, "thin"]
    if mesh_topology:
        tags.append(mesh_topology.lower())
    if publish:
        tags.append(TT_MODEL_CATALOG_TAG)
    # Uploading a local README.md overwrites the remote card; inherit a remotely set summary
    # INTO the staged README before push_folder so the replacement is atomic and survives retries.
    prev_summary: Optional[str] = None
    if not summary_text and staged_readme.is_file() and local_readme_summary is None:
        prev_summary = _hub(
            lambda: hub.read_summary_if_exists(repo_id),
            repo_id, what="Package", consequence="Nothing was uploaded.",
        )
        if prev_summary:
            hub.embed_summary_in_readme(staged_readme, prev_summary)
    _ensure_repo(repo_id, private)  # private by default; never flips an existing repo silently
    try:
        with console.step(f"uploading to {repo_id}"):
            hub.push_folder(repo_id, staged, refuse_foreign=True, replace=True,
                            commit_message=f"tt-model package-thin {manifest.name} (v6 thin)")
    except hub.ForeignFilesError as e:
        raise _err(str(e))
    if prev_summary:
        console.note(f"kept the summary for {repo_id}", marker="•")
    summary_for_tag = summary_text if not staged_readme.is_file() else None
    # Without a staged README, the card edit carries the task.
    task_for_tag = card_task if not staged_readme.is_file() else None
    try:
        if summary_for_tag or task_for_tag:
            hub.tag_repo(repo_id, tags, summary=summary_for_tag, pipeline_tag=task_for_tag)
        else:
            hub.tag_repo(repo_id, tags)
    except Exception as exc:  # tagging is best-effort
        console.note(f"could not write tags: {exc}", marker="!", style="warning")
        if summary_for_tag:
            console.note(
                f"set the summary with: tt-model describe {repo_id} -- {shlex.quote(summary_for_tag)}",
                marker="→", wrap=False,
            )
    console.milestone(f"pushed v6 thin bundle {repo_id}")
    console.note(f"anyone:  tt-model pull {repo_id} && tt-model serve {repo_id}", marker="→",
                 wrap=False)


# ---------------------------------------------------------------------------- pull
@app.command(rich_help_panel="Get models")
def pull(
    repo_id: str = typer.Argument(..., help="Source repo as namespace/name[@revision]."),
    force: bool = typer.Option(False, "--force", help="Install despite non-fatal mismatches."),
    arch: Optional[str] = typer.Option(None, "--arch", help="Override arch detection."),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="Where to install the bundle / download weights."),
    with_weights: bool = typer.Option(
        False, "--with-weights", help="Also download the HF weights now (default: skip — the "
        "model class fetches them from the HF id at load)."
    ),
) -> None:
    """Download a self-contained bundle and install it into its own venv.

    Every bundle is self-contained (v5 fat or v6 thin): ``pull`` fetches it, then runs its
    ``install.sh`` to build the per-model venv (the engine + serving stack). The box needs only a
    TT card + firmware. Pass ``--with-weights`` to fetch the HF weights now instead of at load.
    """
    repo_id, revision = _split_revision(repo_id)
    _require_repo_id(repo_id, what="Pull", consequence="Nothing was installed.")
    # Resolve the requested revision to a concrete sha BEFORE downloading, then fetch exactly that
    # sha — so the install records the commit it actually holds (not one a push may have moved to
    # between the download and a later query). None => Hub unreachable; fall back to plain download.
    resolved = hub.latest_revision(repo_id, revision, timeout=None)
    with tempfile.TemporaryDirectory() as td:
        snapshot = _hub(lambda: hub.download_bundle(repo_id, resolved or revision, dest=td),
                        repo_id, what="Pull",
                        consequence="Nothing was installed.")
        manifest_path = snapshot / MANIFEST_NAME
        if not manifest_path.is_file():
            raise _err(f"{repo_id} is not a tt-model bundle (no {MANIFEST_NAME}).")
        manifest = Manifest.from_json(manifest_path.read_text())

        # A container (v5.1) package: the image goes to docker, the weights to the host
        # HF cache, and none of the venv machinery below applies.
        if manifest.is_container:
            from . import container_cli

            try:
                # `--with-weights` is opt-IN here, matching the surrounding command:
                # the model fetches weights from the HF id at load anyway, into the same
                # host cache the container bind-mounts.
                container_cli.pull_container(repo_id, resolved or revision, manifest,
                                             no_weights=not with_weights)
            except (container_cli.ContainerCliError, container.ContainerError) as e:
                raise _err(str(e))
            return
        if not manifest.has_own_venv:
            raise _err(f"{repo_id} is not a self-contained bundle (schema {manifest.schema_version}).")
        _install_self_contained(
            repo_id, snapshot, manifest, force=force, arch=arch,
            models_dir=models_dir, with_weights=with_weights,
            revision=revision, resolved_revision=resolved,
        )


def _gate_compat_and_wheels(manifest, *, force, arch, verb: str) -> None:
    """Shared install/refresh gate: a fatal incompatibility is refused, non-fatal warnings need
    ``--force``, and a v5-fat bundle's shipped wheels are checked against this interpreter/platform.
    ``verb`` ("install"/"refresh") only shapes the error text.
    """
    report = compare(manifest, metal.local_env(arch_override=arch))
    _print_report(report)
    if report.has_fatal:
        raise _err(f"Refusing to {verb}: fatal incompatibility (see above).")
    if report.issues and not force:
        raise _err(f"Refusing to {verb}: re-run with --force to override the warnings above.")
    # v5 fat: the shipped wheels are the author's build (cp312/linux_x86_64), not universal — verify
    # their tags. v6 thin ships no platform wheels (its deps resolve via pip at install), so skip.
    if manifest.bundled is not None:
        bad = packaging.host_incompatible_wheels(manifest.bundled)
        if bad:
            for b in bad:
                typer.secho(f"  ! {b}", fg=typer.colors.YELLOW)
            if not force:
                raise _err("Shipped wheel(s) not built for this interpreter/platform; "
                           "--force to attempt anyway (likely to fail at pip install).")


def _materialize_and_record(
    repo_id, snapshot, manifest, *, dest: Path, with_weights,
    revision=None, resolved_revision=None, verb: str = "installed",
) -> Optional[Path]:
    """Copy the staged ``snapshot`` to ``dest``, build its venv, optionally fetch weights, and
    record the install — WITHOUT destroying a working install until the new one is proven good.

    When an install already exists at ``dest`` (an update, a ``--force`` reinstall, or a
    ``--refresh``) it is renamed aside first and dropped only once the venv build, any weight
    fetch, and ``localdb.record`` all succeed. ANY failure rmtrees the half-built new tree and
    moves the original back, so a re-install that breaks leaves the user exactly where they started;
    a failed FIRST install (no prior tree) just removes its own partial tree and writes no record.

    A venv is not relocatable — its scripts and ``pyvenv.cfg`` hardcode absolute paths — so the
    interpreter is always built AT the final ``dest``; renaming the OLD tree aside (rather than
    building the new one in a sibling and moving it in) gives the same safety without moving a built
    venv. Returns the weights path if one was fetched, else ``None``.
    """
    aside = dest.parent / f"{dest.name}.old-{os.getpid()}"
    if aside.exists():
        shutil.rmtree(aside)
    dest.parent.mkdir(parents=True, exist_ok=True)
    moved_aside = False
    if dest.exists():
        os.rename(dest, aside)  # move the working install aside — restored on any failure below
        moved_aside = True
    try:
        shutil.copytree(snapshot, dest)
        typer.echo("Installing shipped wheels + deps into a fresh venv (downloads torch/deps) ...")
        try:
            venv_python = runtime.install_self_contained(dest, dest / "venv")
        except subprocess.CalledProcessError as exc:
            raise _err(f"install.sh failed (exit {exc.returncode}). See output above.")
        except FileNotFoundError as exc:
            raise _err(str(exc))

        weights_path: Optional[Path] = None
        if with_weights and manifest.weights:
            # A user who pre-staged weights keeps them across a reinstall (resumable from the HF
            # cache) instead of silently dropping them and refetching at load time.
            typer.echo(f"Downloading weights {manifest.weights.repo_id} ...")
            shared = runtime.uses_shared_hf_cache(dest, thin=manifest.is_thin)
            weights_path = runtime.download_weights(
                manifest.weights, runtime.serve_hub_cache(dest, thin=shared))

        run_script = dest / ((manifest.bundled.run_script if manifest.bundled else None) or "run.sh")
        localdb.record(repo_id, {
            "repo_id": repo_id,
            "self_contained": True,  # "has its own venv" — true for v5 fat and v6 thin; serve runs run.sh
            "install_dir": str(dest),
            "bundle_path": str(dest),  # holds vllm_metadata.json (== EXTRA_MODELS_DIR entry)
            "python": str(venv_python),
            "run_script": str(run_script),
            "arch": manifest.arch,
            "weights": manifest.weights.repo_id if manifest.weights else None,
            "weights_path": str(weights_path) if weights_path else None,
            # The exact commit sha we downloaded (resolved by the caller before the fetch), so
            # `serve` can tell this install apart from a newer published revision. `pinned` means
            # the user asked for a specific @revision — don't nag them to update off that choice.
            "revision": resolved_revision,
            "pinned": revision is not None,
        })
    except BaseException:  # noqa: BLE001 — roll back: drop the half-built new tree, restore original
        shutil.rmtree(dest, ignore_errors=True)
        if moved_aside:
            os.rename(aside, dest)
        raise
    if moved_aside:
        shutil.rmtree(aside, ignore_errors=True)  # new install proven good; drop the old copy
    typer.secho(f"✓ {verb} self-contained bundle -> {dest}", fg=typer.colors.GREEN)
    return weights_path


def _install_self_contained(
    repo_id, snapshot, manifest, *, force, arch, models_dir, with_weights,
    revision=None, resolved_revision=None,
) -> None:
    """Install a bundle that builds its OWN venv — v5 fat (embedded wheels) or v6 thin (pip pins):
    materialize it, run its ``install.sh`` to build the venv, (optionally) weights, and record it so
    ``serve`` runs from that venv. Consumer needs only a TT card + firmware (+ SFPI for v6). No host
    tt-metal/vLLM is required or touched.

    An update over an existing install goes through the same non-destructive stage-aside/rollback as
    ``--refresh`` (``_materialize_and_record``), so a failed re-install never wipes a working one.

    ``resolved_revision`` is the concrete commit sha the caller resolved BEFORE the download and
    then fetched — recorded verbatim so the pin matches exactly what is on disk (querying it here,
    after the download, could record a sha a mid-flight push had already moved past). ``revision``
    is the user's original request, kept only to mark a deliberate ``@revision`` pin.
    """
    _gate_compat_and_wheels(manifest, force=force, arch=arch, verb="install")

    dest = runtime.resolve_models_dir(models_dir, repo_id)
    prev = localdb.get(repo_id) or {}
    if dest.exists() and (dest / "venv").exists() and not force:
        # Reuse when up to date — or when we couldn't resolve the current tip (offline): we must
        # not wipe a working install just because the check failed. A KNOWN-newer revision falls
        # through and updates in place, so a plain `pull` updates a stale bundle (no --force, which
        # would also skip the compat/wheel gates above). --force forces a reinstall regardless.
        if resolved_revision is None or prev.get("revision") == resolved_revision:
            typer.secho(
                f"✓ already installed and up to date at {dest} — reusing it (your local edits to "
                f"run.sh etc. are kept). Re-run with --force to reinstall.", fg=typer.colors.GREEN)
            return
        old = (prev.get("revision") or "?")[:8]
        typer.secho(f"↻ updating {repo_id}: {old} → {resolved_revision[:8]}", fg=typer.colors.CYAN)

    weights_path = _materialize_and_record(
        repo_id, snapshot, manifest, dest=dest, with_weights=with_weights,
        revision=revision, resolved_revision=resolved_revision, verb="installed",
    )
    if not weights_path and manifest.weights:
        typer.secho(f"  (weights fetched at serve time from {manifest.weights.repo_id}; "
                    "pass --with-weights to pre-download)", fg=typer.colors.CYAN)
    typer.secho(f"  Serve:  tt-model serve {repo_id}", fg=typer.colors.CYAN)


def _warn_if_update_available(repo_id: str, entry: dict) -> None:
    """Best-effort: tell the user a newer bundle revision has been published.

    ``serve`` reuses an already-installed self-contained bundle as-is; without this it would
    silently keep serving the installed version even after the author pushed a new one. So we
    compare the recorded install revision against the Hub's current tip and print an advisory
    (never blocking — a serve must not depend on the Hub being reachable).

    Skips when the install was pinned to an explicit ``@revision`` (the user chose that
    version) or when no install revision was recorded (an older install predating this check,
    or an offline install), since there is then no honest baseline to compare against.
    """
    if entry.get("pinned"):
        return
    installed = entry.get("revision")
    if not installed:
        return
    latest = hub.latest_revision(repo_id)  # 3s timeout: advisory, must not hang a serve
    if latest and latest != installed:
        typer.secho(
            f"There is an update to {repo_id} "
            f"(installed {installed[:8]}, latest {latest[:8]}). "
            f"You should consider pulling:  tt-model pull {repo_id}",
            fg=typer.colors.YELLOW,
            err=True,
        )


def _refresh_install(
    repo_id, snapshot, manifest, *, force, arch, dest: Path, with_weights,
    revision=None, resolved_revision=None,
) -> None:
    """Install a refreshed bundle over an existing one WITHOUT destroying the working install until
    the new one is proven good. The compat/wheel gate and the stage-aside/rollback materialize are
    shared with ``_install_self_contained``'s update path (see ``_materialize_and_record``); this
    just installs at the caller-provided ``dest`` (the existing install's recorded dir).
    """
    _gate_compat_and_wheels(manifest, force=force, arch=arch, verb="refresh")
    _materialize_and_record(
        repo_id, snapshot, manifest, dest=dest, with_weights=with_weights,
        revision=revision, resolved_revision=resolved_revision, verb="refreshed",
    )


def _refresh_self_contained(
    repo_id: str, entry: dict, *, force: bool, arch: Optional[str],
    revision: Optional[str], print_only: bool,
) -> None:
    """Opt-in (``serve --refresh``): if the Hub tip is newer than the installed revision, re-pull
    and re-install the bundle IN PLACE before serving, so a republished source doesn't get served
    with stale launch params.

    Safe and non-fatal by construction — a refresh must never leave the user unserved:

    - Skips a pinned install and one with no recorded ``revision`` (no honest baseline), mirroring
      the advisory: never wipe an install we can't compare.
    - Bounds the tip resolution with the same short timeout the advisory uses — a half-open network
      must not hang a serve.
    - Under ``--print`` does nothing at all (no Hub request, no rmtree, no rebuild) so the printed
      command stays side-effect-free and pasteable; it just notes on stderr that it was skipped.
    - Installs into ``entry["install_dir"]`` (honoring a custom ``--models-dir``) via the
      non-destructive ``_refresh_install`` (stage/rollback), and threads an explicit ``@revision``
      through so ``serve id@rev --refresh`` installs exactly that rev and re-pins it.
    - Wraps the whole download+install so ANY failure (network, missing manifest, wrong schema,
      compat/wheel gate, failed rebuild) warns once and returns — control then falls back to
      serving the still-intact installed bundle.
    """
    if entry.get("pinned"):
        return
    installed = entry.get("revision")
    if not installed:
        # No recorded baseline (every install predating the revision field, or an offline install):
        # there is no honest version to compare against, so never wipe/rebuild it.
        return
    if print_only:
        # --print must stay side-effect-free and its stdout a pasteable command: do NOT hit the
        # Hub, rmtree, or rebuild. Just say (on stderr) that the refresh would run under a real serve.
        typer.secho("○ --refresh skipped under --print (no re-pull/rebuild); printing the "
                    f"installed bundle's command. Run `tt-model serve {repo_id} --refresh` to "
                    "actually refresh.", fg=typer.colors.CYAN, err=True)
        return
    latest = hub.latest_revision(repo_id, revision, timeout=3.0)  # bounded: a serve must not hang
    if not latest or latest == installed:
        return
    dest = Path(entry.get("install_dir") or runtime.resolve_models_dir(None, repo_id))
    typer.secho(f"↻ refreshing {repo_id}: {installed[:8]} → {latest[:8]}", fg=typer.colors.CYAN)
    try:
        with tempfile.TemporaryDirectory() as td:
            snapshot = hub.download_bundle(repo_id, latest, dest=td)
            manifest_path = snapshot / MANIFEST_NAME
            if not manifest_path.is_file():
                raise _err(f"{repo_id} is not a tt-model bundle (no {MANIFEST_NAME}).")
            mani = Manifest.from_json(manifest_path.read_text())
            if not mani.has_own_venv:
                raise _err(f"{repo_id} is not a self-contained bundle (schema {mani.schema_version}).")
            _refresh_install(
                repo_id, snapshot, mani, force=force, arch=arch, dest=dest,
                with_weights=bool(entry.get("weights_path")),
                revision=revision, resolved_revision=latest,
            )
    except BaseException as exc:  # noqa: BLE001 — a refresh must never be fatal to the serve
        if console.is_verbose():
            raise
        why = "" if isinstance(exc, typer.Exit) else f" ({type(exc).__name__})"
        typer.secho(f"! refresh of {repo_id} failed{why}; serving the installed bundle as-is.",
                    fg=typer.colors.YELLOW, err=True)


# serve writes the server's PID here (inside the install folder) so `tt-model stop` can find it.
SERVE_PID_FILE = ".serve.pid"
# A detached server's output, beside its PID file; `tt-model logs` reads it.
SERVE_LOG_FILE = ".serve.log"
# How long `serve --detach` watches run.sh before returning, to report one that dies at once.
DETACH_GRACE_S = 2.0
_SERVE_FILE_RE = re.compile(r"\.serve(?:\.([a-z0-9][a-z0-9-]*))?\.(?:pid|log)")


def _serve_file(entry: dict, instance: Optional[str], name: str) -> Path:
    """``name`` (the pid or log file) of a bundle server: ``.serve.<instance>.pid`` when named."""
    return _install_root(entry) / (name.replace(".serve.", f".serve.{instance}.", 1)
                                   if instance else name)


def _bundle_instances(entry: dict) -> List[str]:
    """The instances with a pid or log file in this install ("" is the unnamed one)."""
    try:
        found = {m.group(1) or "" for m in map(_SERVE_FILE_RE.fullmatch,
                                                (p.name for p in _install_root(entry).iterdir())) if m}
    except OSError:
        return []
    return sorted(found)


def _what(entry: dict, instance: Optional[str]) -> str:
    """How the user names this server on the command line: ``org/m`` or ``org/m --name b``."""
    return f"{entry.get('repo_id')}{f' --name {instance}' if instance else ''}"


def _install_root(entry: dict) -> Path:
    """The install folder serve and stop both key the PID file on (run.sh may be nested in it)."""
    return Path(entry.get("install_dir") or entry.get("bundle_path")
                or Path(entry.get("run_script") or "").parent)


def _installed_manifest(entry: dict) -> Optional[Manifest]:
    """The manifest an installed v5/v6 bundle was installed from, or None when unreadable."""
    try:
        return Manifest.from_json((_install_root(entry) / MANIFEST_NAME).read_text())
    except (OSError, ValueError):
        return None


def _bundle_profile(entry: dict, repo_id: str, *, profile: Optional[str]) -> Optional[str]:
    """``serve --profile`` for a v5/v6 bundle: the profile to launch, checked against the bundle.

    A bundle without serve profiles has one launch config, so the flag is ignored there; say so
    rather than drop it silently.
    """
    mani = _installed_manifest(entry)
    profiled = mani is not None and bool(mani.thin_profiles)
    if profile and not profiled:
        console.note(f"--profile applies only to container packages and v6 bundles with serve "
                     f"profiles; {repo_id} has one launch config, so it was ignored", marker="•")
    if not profiled or profile is None:
        return None
    if profile not in [p.name for p in mani.thin_profiles]:
        raise _err(f"{repo_id} has no serve profile named {profile!r}; it has: "
                   f"{', '.join(p.name for p in mani.thin_profiles)}. See `tt-model profiles {repo_id}`.")
    return profile


def _serve_self_contained(entry: dict, *, print_only: bool, extra_args: Optional[List[str]] = None,
                          profile: Optional[str] = None, detach: bool = False,
                          foreground: bool = False, device_id: Optional[str] = None,
                          instance: Optional[str] = None) -> None:
    """Serve a v5 self-contained bundle by running its own ``run.sh`` in its own venv.

    ``run.sh`` wires the engine env (LD_PRELOAD of _ttnncpp.so, TT_METAL_HOME, EXTRA_MODELS_DIR,
    fabric-off) and launches the OpenAI server from the bundle's venv — no host stack involved.
    ``profile`` picks one of a v6 bundle's serve profiles (run.sh reads ``TT_MODEL_PROFILE``).
    The server runs in its own session with its output in ``SERVE_LOG_FILE``; serve watches the
    boot until ready, unless ``detach`` (return at once) or ``foreground`` (attach, as run.sh).
    ``device_id`` pins its chips; otherwise free ones are picked (see ``_bundle_chips``).
    ``instance`` names one of several servers of this install, each with its own pid and log.
    """
    run_script = entry.get("run_script")
    if not run_script or not Path(run_script).is_file():
        raise _err(f"Self-contained bundle for {entry.get('repo_id')} is missing its run.sh "
                   f"({run_script}). Re-run `tt-model pull {entry.get('repo_id')}`.")
    argv = ["bash", str(run_script), *(extra_args or [])]
    if instance:
        try:
            container.check_instance_name(instance)
        except container.ContainerError as e:
            raise _err(str(e))
    if not print_only:
        running = _bundle_server(entry, instance)
        if running:
            what = _what(entry, instance)
            raise _err(f"{what} is already being served ({running['name']}). Stop it first:  "
                       f"tt-model stop {what}   (or serve another instance with --name <name>)")
    env = {**os.environ, **({"TT_MODEL_PROFILE": profile} if profile else {}),
           **_bundle_chips(entry, profile=profile, device_id=device_id, print_only=print_only)}
    typer.secho(f"[vLLM self-contained: {entry.get('repo_id')}"
                f"{f' (profile {profile})' if profile else ''} via {run_script}]",
                fg=typer.colors.CYAN)
    if print_only:
        # run.sh resolves the interpreter/LD_PRELOAD/paths at runtime; ask it to echo the fully
        # resolved command + env instead of the bare `bash run.sh` line.
        subprocess.run(argv, env={**env, "TT_MODEL_PRINT": "1"})
        return
    # run.sh execs the server, so the PID bash writes here is the server's own.
    pid_file = _serve_file(entry, instance, SERVE_PID_FILE)
    argv = ["bash", "-c", 'echo $$ > "$0" && exec "$@"', str(pid_file), *argv]
    if detach:
        _start_detached(entry, argv, env, extra_args or [], instance=instance)
        return
    if not foreground:
        _serve_and_watch(entry, argv, env, extra_args or [], instance=instance)
        return
    try:
        raise typer.Exit(code=subprocess.run(argv, env=env).returncode)
    except KeyboardInterrupt:
        raise typer.Exit(code=130)
    finally:
        pid_file.unlink(missing_ok=True)


def _bundle_chips(entry: dict, *, profile: Optional[str], device_id: Optional[str],
                  print_only: bool) -> dict:
    """The env that places a bundle server on its chips: ``--device-id``, else free ones.

    The fence is ``TT_VISIBLE_DEVICES``, which run.sh narrows to the chips it needs (and the
    device driver honours); ``container.CLAIM_ENV`` lets the next serve see them as taken. A
    caller that set the chips in its own env (an operator, a scheduler) is left alone.
    """
    from . import container_cli

    repo = entry.get("repo_id")
    mani = _installed_manifest(entry)
    name = None
    count = None
    if mani is not None:
        name = profile or os.environ.get("TT_MODEL_PROFILE") or mani.default_thin_profile()
        try:
            count = (mani.with_thin_profile(name) if name else mani).device_count
        except ValueError:  # an unknown TT_MODEL_PROFILE: run.sh refuses it with the list
            count = mani.device_count
        count = max(count or 1, 1)
    ids = None
    if device_id is not None:
        try:
            ids = container_cli.parse_device_id(
                device_id, chip_count=count or len(device_id.split(",")),
                profile_name=name or "default")
        except container_cli.ContainerCliError as e:
            raise _err(str(e))
    elif os.environ.get("TT_VISIBLE_DEVICES") or os.environ.get("TT_METAL_VISIBLE_DEVICES") \
            or count is None:
        return {}
    try:
        if ids is None:
            ids = container.pick_free_devices(count, docker_optional=True)
        elif not print_only:
            container.ensure_devices_free(ids, docker_optional=True)
    except container.DeviceScanUnavailable:
        if ids is None:
            return {}  # no card to place on: the server reports that itself
    except container.ContainerError as e:
        if print_only:
            return {}
        raise _err(f"{repo}: {e}")
    hugepages = container.free_hugepages_1g()
    if not print_only and hugepages is not None and hugepages < len(ids):
        raise _err(f"{repo} needs {len(ids)} free 1G hugepage(s), one per chip, but only "
                   f"{hugepages} are free. Stop another model server first (`tt-model ps`).")
    chips = ",".join(map(str, ids))
    return {"TT_VISIBLE_DEVICES": chips, container.CLAIM_ENV: chips}


def _last_port(argv: List[str]) -> str:
    """The value of the last ``--port`` in ``argv`` (argparse last-wins), or ""."""
    port = ""
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            port = argv[i + 1]
        elif a.startswith("--port="):
            port = a.split("=", 1)[1]
    return port


def _spawn_logged(log_file: Path, argv: List[str], env: dict) -> subprocess.Popen:
    """Start ``argv`` in its own session with its output in ``log_file``."""
    with open(log_file, "wb") as log:
        return subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def _start_detached(entry: dict, argv: List[str], env: dict, extra_args: List[str], *,
                    instance: Optional[str] = None) -> None:
    """Start ``argv`` in its own session, output to the install's log, and return once it runs."""
    import time

    what = _what(entry, instance)
    log_file = _serve_file(entry, instance, SERVE_LOG_FILE)
    proc = _spawn_logged(log_file, argv, env)
    deadline = time.monotonic() + DETACH_GRACE_S
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if proc.returncode is not None:
        _serve_file(entry, instance, SERVE_PID_FILE).unlink(missing_ok=True)
        tail = log_file.read_text(errors="replace").splitlines()[-20:]
        raise _err("\n".join([f"{what} exited at once (exit code {proc.returncode}):", *tail,
                               f"Full log: {log_file}"]))
    chips = f", chips {env[container.CLAIM_ENV]}" if container.CLAIM_ENV in env else ""
    console.milestone(f"started {what} in the background (pid {proc.pid}{chips})")
    port = _last_port(extra_args)
    if port:
        console.note(f"endpoint (once ready):  http://127.0.0.1:{port}", marker="→", wrap=False)
    console.note(f"follow the boot:        tt-model logs {what} -f", marker="→", wrap=False)
    console.note(f"stop it:                tt-model stop {what}", marker="→", wrap=False)


def _bundle_launcher(mani: Optional[Manifest]):
    """The container launcher matching a bundle's serving kind: its boot phases, ready line, card."""
    from .launchers import KINDS

    kind = mani.deps.kind if mani is not None and mani.deps is not None else "vllm"
    return KINDS.get(kind) or KINDS["vllm-plugin"]


def _wait_ready_log(log_file: Path, alive, probe: str, timeout_s: int,
                    on_line=None) -> "container.ReadyResult":
    """Follow ``log_file`` until ``probe`` appears, ``alive()`` turns false, or ``timeout_s`` passes."""
    import time
    from collections import deque

    started = time.monotonic()
    tail: deque = deque(maxlen=40)
    buf = ""
    with open(log_file, errors="replace") as f:  # universal newlines: tqdm's \r ends a line too
        while True:
            exited = not alive()  # before the read, so the last output is seen
            chunk = f.read()
            *lines, buf = (buf + chunk).split("\n")
            for line in lines:
                tail.append(line)
                if on_line is not None:
                    on_line(line)
                if probe in line:
                    return container.ReadyResult(True, False, list(tail)[-20:],
                                                 time.monotonic() - started)
            if exited:
                return container.ReadyResult(False, True, [*tail, buf][-20:],
                                             time.monotonic() - started)
            if time.monotonic() - started >= timeout_s:
                return container.ReadyResult(False, False, list(tail)[-20:],
                                             time.monotonic() - started)
            if not chunk:
                time.sleep(0.2)


def _serve_and_watch(entry: dict, argv: List[str], env: dict, extra_args: List[str], *,
                     instance: Optional[str] = None) -> None:
    """Start the server in the background and show its boot as a checklist until it is ready."""
    from . import container_cli
    from .boot_progress import BootTracker, diagnose_boot

    repo = _what(entry, instance)
    try:
        timeout_s = container.ready_timeout_s()
    except container.ContainerError as e:
        raise _err(str(e))
    mani = _installed_manifest(entry)
    launcher = _bundle_launcher(mani)
    probe = launcher.ready_probe(mani)
    tracker = BootTracker(launcher.boot_phases(mani), probe)
    log_file = _serve_file(entry, instance, SERVE_LOG_FILE)
    result = None
    try:
        with console.checklist() as view:
            view.begin(f"starting {repo}")
            proc = _spawn_logged(log_file, argv, env)
            view.done("server started", f"pid {proc.pid}" + (
                f" · chips {env[container.CLAIM_ENV]}" if container.CLAIM_ENV in env else ""))
            view.begin("waiting for the engine", placeholder=True)
            result = _wait_ready_log(log_file, lambda: proc.poll() is None, probe, timeout_s,
                                     container_cli._feed(tracker, view))
            if result.ready:
                if view.active:
                    view.done()
                view.clear()
    except KeyboardInterrupt:
        # Only the watching stopped: the server runs in its own session and keeps booting.
        console.console.print(console.notice_panel(
            "[warning]stopped watching — the server is still booting[/warning]",
            [f"[muted]follow it:  tt-model logs {repo} -f[/muted]",
             f"[muted]stop it:    tt-model stop {repo}[/muted]"],
        ))
        raise typer.Exit(code=130)
    if not result.ready:
        if result.exited:
            _serve_file(entry, instance, SERVE_PID_FILE).unlink(missing_ok=True)
        diag = diagnose_boot(tracker.evidence() or result.tail, exited=result.exited, target=repo,
                             extra_args=extra_args, timeout_s=timeout_s, noun="server")
        raise _fail_card(f"serve {repo}", diag)
    console.milestone(f"{repo} ready  {console.fmt_duration(view.elapsed)}")
    port = _last_port(extra_args) or str(DEFAULT_PORT)
    console.console.print(container_cli._ready_card(
        repo, f"http://127.0.0.1:{port}", repo, openai_compatible=launcher.OPENAI_COMPATIBLE))


def _logs_self_contained(entry: dict, target: str, *, follow: bool,
                         instance: Optional[str] = None) -> int:
    """Print a bundle server's log (``serve`` writes it); ``follow`` tails it until it exits.

    Without ``instance``, the unnamed server's log, else the first named one's."""
    import time

    if instance is None:
        instance = next(iter(_bundle_instances(entry)), "")
    target = _what({**entry, "repo_id": target}, instance)
    log_file = _serve_file(entry, instance, SERVE_LOG_FILE)
    if not log_file.is_file():
        if _bundle_server(entry, instance):
            raise _err(f"{target} is running in the foreground of the terminal that started it; "
                       "its output is there. Serve it with --detach to keep a log.")
        raise _err(f"{target} has no server log yet. Start it:  tt-model serve {target} --detach")
    try:
        with open(log_file, errors="replace") as f:
            while True:
                alive = _bundle_server(entry, instance) is not None
                if os.fstat(f.fileno()).st_size < f.tell():
                    f.seek(0)  # a new serve truncated the log
                chunk = f.read()
                if chunk:
                    console.raw(chunk, end="")
                    continue
                if not (follow and alive):
                    break
                time.sleep(0.5)
    except KeyboardInterrupt:
        return 130
    if not alive:
        console.note(f"{target} is not running; that is the output of its last run", marker="○")
    return 0


def _pid_alive(pid: int) -> bool:
    """True while ``pid`` is running (a zombie awaiting its parent's reap counts as gone)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _stop_self_contained(entry: dict, instance: Optional[str] = None) -> None:
    """SIGTERM the server(s) ``serve`` recorded for this install, SIGKILL after the grace period.

    ``instance`` stops one named server; without it, every server of this install."""
    stopped = [i for i in ([instance] if instance is not None else _bundle_instances(entry))
               if _stop_one(entry, i)]
    if not stopped:
        console.note("nothing running", marker="○")


def _stop_one(entry: dict, instance: str) -> bool:
    import signal
    import time

    install = _install_root(entry)
    pid_file = _serve_file(entry, instance, SERVE_PID_FILE)
    try:
        pid = int(pid_file.read_text().strip())
        # Guard against a recycled PID: the server's command line runs from this install.
        ours = str(install) in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except (OSError, ValueError):
        ours = False
    if not ours:
        pid_file.unlink(missing_ok=True)
        return False
    what = _what(entry, instance)
    with console.step(f"stopping {what} (pid {pid})") as st:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + container.STOP_TIMEOUT_S
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.5)
        clean = not _pid_alive(pid)
        if not clean:
            os.kill(pid, signal.SIGKILL)
        st.detail("clean" if clean else "killed")
    pid_file.unlink(missing_ok=True)
    if not clean:
        console.note("the server did not exit on SIGTERM and was killed; the chips may need a "
                     "reset before the next serve", marker="⚠", style="warning")
    console.milestone(f"stopped {what}")
    return True


def _bundle_server(entry: dict, instance: Optional[str] = None) -> Optional[dict]:
    """The running v5/v6 server ``serve`` recorded for this install (and instance), or None."""
    install = _install_root(entry)
    try:
        pid = int(_serve_file(entry, instance, SERVE_PID_FILE).read_text().strip())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except (OSError, ValueError):
        return None
    if str(install) not in " ".join(cmd) or not _pid_alive(pid):
        return None
    try:
        env = dict(kv.split("=", 1) for kv in
                   Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0") if "=" in kv)
    except OSError:
        env = {}
    return {"name": f"pid {pid}", "repo": entry.get("repo_id", "?"),
            "profile": env.get("TT_MODEL_PROFILE", "-"), "instance": instance or "",
            "chips": env.get("TT_VISIBLE_DEVICES", env.get("TT_METAL_VISIBLE_DEVICES", "")),
            "port": _last_port(cmd), "status": "running", "kind": "bundle"}


def _bundle_servers() -> List[dict]:
    """Every running v5/v6 bundle server on this host, named instances included."""
    entries = [e for e in localdb.all_entries() if e.get("self_contained")]
    return [r for e in entries for r in (_bundle_server(e, i) for i in _bundle_instances(e)) if r]


def _running_servers() -> List[dict]:
    """Every model server on this host: tt-model containers plus v5/v6 bundle servers."""
    repo_of = {}
    for e in localdb.all_entries():
        if e.get("container") and e.get("manifest"):
            try:
                repo_of[Manifest.from_json(Path(e["manifest"]).read_text()).name] = e["repo_id"]
            except (OSError, ValueError):
                pass
    rows = [{"name": r["name"], "repo": repo_of.get(r["model"], r["model"]), "profile": r["profile"],
             "instance": r["instance"], "chips": r["devices"], "port": r["port"],
             "status": r["status"], "kind": "container"} for r in container.labelled_containers()]
    rows += _bundle_servers()
    for r in rows:
        r["url"] = f"http://127.0.0.1:{r['port']}" if r["port"].isdigit() else ""
    return sorted(rows, key=lambda r: (r["repo"], r["profile"], r["instance"]))


@app.command(rich_help_panel="Run a model")
def ps(
    as_json: bool = typer.Option(False, "--json", help="Print the list as JSON."),
) -> None:
    """List the model servers running on this host, with their chips and endpoints."""
    rows = _running_servers()
    if as_json:
        console.raw(json.dumps(rows, indent=2))
        return
    if not rows:
        console.note("nothing running", marker="○")
        return
    cols = [("repo", "MODEL"), ("profile", "PROFILE"), ("instance", "NAME"), ("chips", "CHIPS"),
            ("url", "ENDPOINT"), ("status", "STATUS")]
    cells = [[h for _, h in cols]] + [[r[k] or "-" for k, _ in cols] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(cols))]
    for c in cells:
        console.raw("  " + "  ".join(v.ljust(w) for v, w in zip(c, widths)).rstrip())


@app.command(rich_help_panel="Environment")
def login(
    token: Optional[str] = typer.Option(None, help="HF token; omit for interactive login."),
) -> None:
    """Log in to Hugging Face (reuses HF's token store)."""
    from huggingface_hub.errors import DeviceCodeError

    try:
        auth.login(token=token)
    except DeviceCodeError as exc:
        console.raw()  # end HF's unterminated "Waiting for authorization..." line
        raise _err(f"Login failed: {exc}")
    me = auth.whoami()
    if me:
        typer.secho(f"Logged in as {me.get('name')}", fg=typer.colors.GREEN)
    else:
        raise _err("Login did not produce a valid identity.")


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True}, rich_help_panel="Run a model")
def serve(
    ctx: typer.Context,
    repo_id: str = typer.Argument(..., help="Bundle id (namespace/name[@rev]) to serve."),
    print_only: bool = typer.Option(False, "--print", help="Print the launch command instead of running it."),
    local_only: bool = typer.Option(False, "--local-only", help="Do not pull; require an installed bundle."),
    force: bool = typer.Option(False, "--force", help="Install despite non-fatal compatibility "
                               "warnings when the pull happens here."),
    arch: Optional[str] = typer.Option(None, "--arch", help="Override arch/machine detection."),
    no_update_check: bool = typer.Option(
        False, "--no-update-check", help="Skip the best-effort advisory check for a newer "
        "published bundle revision (that check makes one short, timeout-bounded Hub request). "
        "Ignored when --refresh is given: --refresh is the explicit opt-in and still hits the Hub."
    ),
    profile: Optional[str] = typer.Option(
        None, "--profile", help="Which serve profile to launch (default: the author's), for a "
        "container package or a v6 bundle that declares profiles. See `tt-model profiles <id>`. "
        "A bundle without profiles has one launch config, so it is ignored there, with a note."
    ),
    detach: bool = typer.Option(
        False, "--detach", help="Start the server in the background and return at once, "
        "instead of watching the boot until the server is ready. Follow the output with "
        "`tt-model logs <id> -f`."
    ),
    foreground: bool = typer.Option(
        False, "--foreground", help="For a v5/v6 bundle: run the server attached to this "
        "terminal with its raw output, until it exits or Ctrl-C stops it (for a process "
        "supervisor), instead of watching the boot and returning once it is ready."
    ),
    follow: bool = typer.Option(False, "--follow", hidden=True,
                                help="Deprecated: watching the boot is the default now."),
    no_weights: bool = typer.Option(
        False, "--no-weights", help="For a container package: don't fetch missing weights "
        "before boot. They are downloaded inside the container instead (same bind-mounted "
        "cache, but slower and with no progress shown here). Also the escape hatch for a "
        "package that pins the weights path into its serve env: serve then warns about an "
        "incomplete cache instead of refusing to boot."
    ),
    port: Optional[int] = typer.Option(
        None, "--port", help="Serve on exactly this port (default: 20000, walking up "
        "20001, 20002, ... past busy ports; the manifest's port is not used). For a "
        "container package "
        "it moves BOTH the published mapping and the server's own --port (which is why "
        "it must be a flag, not a passthrough argument); for a v5/v6 bundle it is "
        "appended to the launch command, where argparse last-wins."
    ),
    name: Optional[str] = typer.Option(
        None, "--name", help="An instance name, so the same package (and profile) can run more than once, each on its own chips and port. `stop`, `logs` and `check` take the same --name."
    ),
    device_id: Optional[str] = typer.Option(
        None, "--device-id", help="Pin specific chip indices (comma-separated, e.g. '0,1') "
        "instead of auto-picking free ones. The count must match what the profile needs. A "
        "v5/v6 bundle is fenced to its chips with TT_VISIBLE_DEVICES."
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Before serving an already-installed package, re-pull it if "
        "the Hub has a newer revision (so a republished source isn't served with stale launch "
        "params). Applies to every path: a v5/v6 bundle is re-installed, a v5.1 container "
        "package has its image reloaded when the digest differs. This is the only thing that "
        "overrides --no-update-check and hits the Hub; a refresh that fails for any reason "
        "(offline, missing manifest, failed rebuild) warns and serves the existing install "
        "unchanged. No-op when already up to date, --local-only, --print, or the install has "
        "no recorded revision."
    ),
) -> None:
    """Serve a self-contained bundle from its own venv, via its ``run.sh``.

    One command: install the bundle if needed (building its per-model venv), then run ``run.sh``,
    which wires the engine env and launches the OpenAI-compatible server. Repeat invocations skip
    the install and go straight to launch. Anything after the bundle id is passed through to vLLM.

    An installed bundle is served as-is (only an advisory warns of a newer revision). Pass
    ``--refresh`` to opt in to picking up a newer published revision before serving.
    """
    repo_id, revision = _split_revision(repo_id)
    extra_args = list(ctx.args)  # anything after the bundle id is passed through to vLLM
    if detach and foreground:
        raise _err("--detach and --foreground contradict each other; pick one.")

    # --- container (v5.1) --------------------------------------------------------------
    # A pulled package, or a local manifest path (how an author serves a build before
    # pushing it). Checked FIRST because it is the only path that resolves a filesystem
    # path as a target; everything after this is the venv path and unchanged.
    from . import container_cli

    hint = container_cli.authored_manifest_hint(repo_id)
    if hint:
        raise _err(hint)

    cmani = container_cli.resolve_target(repo_id)
    if cmani is None and not local_only and "/" in repo_id:
        try:
            remote = hub.fetch_manifest(repo_id, revision)
        except Exception:  # noqa: BLE001 — fall through to the normal path
            remote = None
        if remote is not None and remote.is_container:
            resolved = hub.latest_revision(repo_id, revision, timeout=None)
            try:
                if not print_only:
                    # BEFORE the pull, not just before the run: this auto-pull fetches the
                    # image and (unless --no-weights) the weights, so a full board would
                    # otherwise be reported only after that whole download. `remote` is the
                    # manifest this pull will install, so the check is against the right one.
                    container_cli.precheck_capacity(remote, profile_name=profile,
                                                    device_id=device_id)
                # Forward --no-weights: on a first-time `serve org/name` this auto-pull is
                # what would fetch the weights, so without it the flag was a no-op — the
                # download happened here before serve_container ever saw the flag.
                container_cli.pull_container(repo_id, resolved or revision, remote,
                                             no_weights=no_weights)
            except (container_cli.ContainerCliError, container.ContainerError) as e:
                raise _err(str(e))
            cmani = container_cli.load_pulled(repo_id)
    if cmani is not None:
        # Opt-in re-pull, only for a Hub target: a local manifest path has no revision to
        # compare against. Returns None (and warns) on any failure, leaving cmani as-is.
        if refresh and not local_only and not Path(repo_id).is_file():
            # Deliberately NOT capacity-checked first, unlike the auto-pull above. The only
            # manifest on hand here is the INSTALLED one; the candidate does not exist until
            # refresh_if_newer fetches it. Checking the stale one rejects a --profile that
            # exists only in the new revision, which is a worse outcome than the download it
            # would save -- and the saving is small, since --refresh re-pulls layers over an
            # image already present. serve_container checks the refreshed manifest.
            refreshed = container_cli.refresh_if_newer(repo_id, print_only=print_only)
            if refreshed is not None:
                cmani = refreshed
        src = Path(repo_id).parent if Path(repo_id).is_file() else \
            container_cli.pull_dir(repo_id)
        try:
            container_cli.serve_container(
                cmani, profile_name=profile, print_only=print_only, follow=follow,
                extra_args=extra_args, source=src, port=port, target=repo_id,
                local_only=local_only, no_weights=no_weights, detach=detach,
                device_id=device_id, instance=name,
            )
        except container_cli.ContainerCliError as e:
            if e.diagnosis is not None:
                raise _fail_card(f"serve {repo_id}", e.diagnosis)
            raise _err(str(e))
        except container.ContainerError as e:
            raise _err(str(e))
        except KeyboardInterrupt:
            # Only the WATCHING stopped: the container is detached and keeps booting.
            console.console.print(console.notice_panel(
                "[warning]stopped watching — the container is still booting[/warning]",
                [f"[muted]follow it:  tt-model logs {repo_id} -f[/muted]",
                 f"[muted]stop it:    tt-model stop {repo_id}[/muted]"],
            ))
            raise typer.Exit(code=130)
        return

    # Past this point --port has ALWAYS been a passthrough: `serve org/m --port 7009`
    # appended it to the launch command and argparse last-wins gave the user priority.
    # Declaring --port as an option above (which the container path needs, since the port
    # must move in two places at once) would otherwise swallow it and silently drop the
    # override. Put it back, appended, so the ordering that makes last-wins work holds.
    if port is not None:
        extra_args = extra_args + ["--port", str(port)]
    elif not any(a == "--port" or a.startswith("--port=") for a in extra_args):
        # No port named anywhere: default to 20000 and walk upward past busy ports
        # (20001, 20002, ...) instead of inheriting vLLM's 8000 and failing when it is
        # taken. PREPENDED so a passthrough --port typed after the target still wins
        # under argparse last-wins. --print keeps the deterministic default.
        chosen = DEFAULT_PORT
        if not print_only:
            # A booting bundle server has not bound its port yet: skip the ports they will take.
            held = {r["port"] for r in _bundle_servers()}
            chosen = container.pick_free_port(DEFAULT_PORT)
            while str(chosen) in held:
                chosen = container.pick_free_port(chosen + 1)
        if chosen != DEFAULT_PORT:
            console.note(f"port {DEFAULT_PORT} is in use; serving on {chosen} instead",
                         marker="•")
        extra_args = ["--port", str(chosen)] + extra_args

    # An already-installed bundle serves from its own venv. The host toolchain (ttnn/vLLM versions)
    # is irrelevant — the bundle ships/builds its own — so nothing about the host is checked.
    entry = localdb.get(repo_id)
    if entry and entry.get("self_contained"):
        if not local_only and refresh:
            # Opt-in and the ONLY thing that hits the Hub here: re-pull + re-install if a newer
            # revision exists, then serve the fresh one. It overrides --no-update-check (the
            # explicit opt-in wins) but degrades to serving the installed bundle on any failure,
            # and does nothing under --print. --local-only still suppresses it entirely.
            _refresh_self_contained(repo_id, entry, force=force, arch=arch,
                                    revision=revision, print_only=print_only)
            entry = localdb.get(repo_id) or entry  # re-read: the refresh may have updated the record
        elif not local_only and not no_update_check:
            _warn_if_update_available(repo_id, entry)
        _serve_self_contained(entry, print_only=print_only, extra_args=extra_args,
                              profile=_bundle_profile(entry, repo_id, profile=profile),
                              detach=detach, foreground=foreground, device_id=device_id,
                              instance=name)
        return

    if local_only:
        raise _err(f"{repo_id} is not installed. Run `tt-model pull {repo_id}` first "
                   "(or drop --local-only to install now).")

    # Not installed yet: install then serve. Every local resolution (manifest path, pulled
    # container, installed record) has been tried above, so the id is about to go to the Hub.
    _require_repo_id(repo_id, what="Pull", consequence="Nothing was installed.")
    resolved = hub.latest_revision(repo_id, revision, timeout=None)  # resolve before fetch
    with tempfile.TemporaryDirectory() as td:
        snapshot = _hub(lambda: hub.download_bundle(repo_id, resolved or revision, dest=td),
                        repo_id, what="Pull",
                        consequence="Nothing was installed.")
        manifest_path = snapshot / MANIFEST_NAME
        if not manifest_path.is_file():
            raise _err(f"{repo_id} is not a tt-model bundle (no {MANIFEST_NAME}).")
        mani = Manifest.from_json(manifest_path.read_text())
        if not mani.has_own_venv:
            raise _err(f"{repo_id} is not a self-contained bundle (schema {mani.schema_version}).")
        _install_self_contained(repo_id, snapshot, mani, force=force, arch=arch,
                                models_dir=None, with_weights=False,
                                revision=revision, resolved_revision=resolved)
    entry = localdb.get(repo_id)
    if entry and entry.get("self_contained"):
        _serve_self_contained(entry, print_only=print_only, extra_args=extra_args,
                              profile=_bundle_profile(entry, repo_id, profile=profile),
                              detach=detach, foreground=foreground, device_id=device_id,
                              instance=name)


# ---------------------------------------------------------------------------- check
def _discover_model(served: List[str]) -> "tuple[Optional[str], Optional[str]]":
    """Which model id to put in the request, and why — ``(model, source)``.

    The running server's own ``/v1/models`` (already probed by the caller) is authoritative:
    it is the id vLLM registered, so the request can't 404 on a stale guess. With nothing
    listening we fall back to the install record's ``weights`` — the same string ``run.sh``
    passes as ``--model`` — because ``--print`` has to work before the server is up.
    Ambiguous (several installs, no server) returns ``(None, None)`` so the caller can ask
    for ``--model``.
    """
    if served:
        return served[0], "the running server"
    installed = [e for e in localdb.all_entries() if e.get("weights")]
    if len(installed) == 1:
        return installed[0]["weights"], "the installed bundle"
    return None, None


@dataclass(frozen=True)
class _Pulled:
    """A pulled package as `check` sees it: what it serves under, and what it can do."""

    repo_id: str
    name: str
    weights: Optional[str]
    kind: str
    caps: probe.Capabilities


def _pulled_packages() -> List[_Pulled]:
    """Every pulled package whose manifest is readable, with the capabilities it declares.

    The task is the card's ``pipeline_tag``, else what the serving kind implies; tool calling
    is the (default profile's) ``tool_parser``.
    """
    from . import container_cli
    from .launchers import LauncherError, default_pipeline_tag

    pulled = []
    for e in localdb.all_entries():
        repo_id = e.get("repo_id", "")
        if e.get("container"):
            m = container_cli.load_pulled(repo_id)
            if m is None:
                continue
            spec = m.container
            kind = spec.kind
            try:
                task = default_pipeline_tag(kind, spec.runtime)
            except LauncherError:
                task = None
            task = (spec.card.pipeline_tag if spec.card else None) or task
            try:
                capabilities = spec.resolve_profile().capabilities
            except ValueError:
                capabilities = None
        elif e.get("self_contained") and e.get("install_dir"):
            try:
                m = Manifest.from_json((Path(e["install_dir"]) / MANIFEST_NAME).read_text())
            except (OSError, ValueError):
                continue
            kind = m.deps.kind if m.deps else "vllm"
            task = (m.card.pipeline_tag if m.card else None) or thin_default_pipeline_tag(kind)
            capabilities = m.capabilities
        else:
            continue
        caps = probe.Capabilities(task, bool(capabilities and capabilities.tool_parser),
                                  source=f"{repo_id}'s manifest")
        pulled.append(_Pulled(repo_id, m.name, m.weights.repo_id if m.weights else None,
                              kind, caps))
    return pulled


def _match_pulled(pulled: List[_Pulled], model_id: str) -> Optional[_Pulled]:
    """The package serving ``model_id``: its weights id, or (a dit app) its name in the id."""
    return next((p for p in pulled if model_id == p.weights or p.name in model_id), None)


def _image_path(model_id: str, data: bytes) -> Path:
    import re
    from datetime import datetime

    name = re.sub(r"[^A-Za-z0-9._-]", "-", model_id.rsplit("/", 1)[-1])
    return Path(f"{name}-{datetime.now():%Y%m%d-%H%M%S}{probe.image_suffix(data)}")


@app.command(name="check", context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
             rich_help_panel="Run a model")
def check_cmd(
    ctx: typer.Context,
    prompt: Optional[str] = typer.Argument(None, help="The prompt to send (default: one "
                                           "suited to the task)."),
    print_only: bool = typer.Option(False, "--print", help="Print the request instead of sending it."),
    model: Optional[str] = typer.Option(None, "--model", help="Model id to name in the "
                                        "request (default: ask the running server)."),
    base_url: Optional[str] = typer.Option(None, "--base-url", envvar=runtime.ENV_BASE_URL,
                                           help=f"Server root (default: {runtime.DEFAULT_BASE_URL})."),
    name: Optional[str] = typer.Option(None, "--name", help="Send to the running instance with "
                                       "this name (see `serve --name`) instead of --base-url."),
    task: Optional[str] = typer.Option(
        None, "--task", help="What the model does, as a Hugging Face pipeline tag (default: "
        "from the pulled manifest, else text-generation). Requests are sent for: "
        + ", ".join(probe.TASKS) + "; " + ", ".join(probe.HEALTH_ONLY_TASKS)
        + " only get a health check."),
    tools: Optional[bool] = typer.Option(
        None, "--tools/--no-tools", help="Offer the model a tool to call (default: when the "
        "pulled manifest declares a tool parser)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar=runtime.ENV_API_KEY,
                                          help="Sent as 'Authorization: Bearer <key>'."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Where to save a "
                                          "generated image (default: the current directory)."),
) -> None:
    """Send the model you are serving a request that suits what it does.

    A chat model gets a chat completion, one with a tool parser a tool to call, a vision
    model (image-text-to-text) a sample image, an image model a generation request whose
    image is saved to a file, an embedding model some text. Tasks it cannot exercise yet
    get a health check, and say so.

    Fills in the endpoint and the model id — which has to match what the server registered
    or the request 404s — so the last step of a bring-up is one line:
    `tt-model check "hello"`.

    Any option this command does not reserve is passed straight into the request body, so
    the whole sampling surface works without new flags:
    `tt-model check "write a haiku" --temperature 0.7 --max-tokens 200`.

    --print emits the equivalent curl instead of sending it, for a doc or a bug report.
    """
    base = _instance_base_url(name) if name else (base_url or runtime.DEFAULT_BASE_URL)
    try:
        params = runtime.parse_extra_params(list(ctx.args))
    except ValueError as exc:
        raise _err(f"{exc}\n  usage: tt-model check \"your prompt\" [--key value ...]")
    if task is not None and task not in probe.TASKS + probe.HEALTH_ONLY_TASKS:
        raise _err(f"unknown --task {task!r}; one of: "
                   + ", ".join(probe.TASKS + probe.HEALTH_ONLY_TASKS))

    # One probe, used twice: it names the model AND tells us whether anything is listening,
    # so a down server is reported as such instead of as a bare curl exit code.
    served = runtime.list_models(base)
    pulled = _pulled_packages()
    resolved, source = (model, "--model") if model else _discover_model(served)
    package = _match_pulled(pulled, resolved) if resolved else None
    if not resolved and not served and len(pulled) == 1:
        # A container package records no weights in localdb; with only one pulled, it is the one.
        package = pulled[0]
        resolved, source = package.weights or package.name, "the pulled package"
    if not resolved:
        installed = [e for e in localdb.all_entries() if e.get("weights")]
        raise _err(
            f"Can't tell which model to ask for: nothing is serving at {base} and "
            + (f"{len(installed)} bundles are installed. " if installed else "no bundle is installed. ")
            + "Start it with `tt-model serve <id>`, or pass --model <hf-id>."
        )

    declared = package.caps if package else probe.Capabilities(probe.TEXT_GENERATION)
    task_source = "--task" if task else declared.source
    task = task or declared.task
    if tools is None:
        # A manifest's tool parser only means "offer a tool" for plain chat; --tools forces it.
        tools = declared.tools and task == probe.TEXT_GENERATION
    caps = probe.Capabilities(task, tools, source=task_source)
    notes = [] if source == "--model" else [f"model id from {source}: {resolved}"]
    if caps.task is None or caps.task in probe.HEALTH_ONLY_TASKS:
        _check_health(base, served, resolved, caps, package, notes, print_only=print_only)
        return

    text = prompt if prompt is not None else probe.default_prompt(caps.task, tools=caps.tools)
    request = probe.build(caps.task, resolved, text, tools=caps.tools, params=params)
    argv = runtime.curl_argv(base, request.body, path=request.path, api_key=api_key,
                             max_time=request.timeout)
    notes.append(f"{caps.task}{' with a tool to call' if caps.tools else ''} (from {caps.source})")
    # stderr, not stdout: --print must stay pipeable into a shell and copy-pasteable as a block.
    for note in notes:
        typer.secho(f"○ {note}", fg=typer.colors.CYAN, err=True)
    if print_only:
        console.raw(runtime.render_curl(argv))
        return
    if not served:
        raise _err(f"Nothing is serving at {base}. Start it with `tt-model serve <id>`, "
                   "or use --print to just see the request.")
    if shutil.which("curl") is None:
        raise _err("curl is not on PATH. Re-run with --print and paste the command, "
                   "or install curl.")
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        typer.echo(result.stderr.rstrip(), err=True)
        raise typer.Exit(code=result.returncode)
    try:
        reply = probe.read_reply(caps.task, result.stdout, tools=caps.tools)
    except ValueError as exc:
        raise _err(f"The {caps.task} request to {base}{request.path} failed: {exc}")
    if reply.image is not None:
        path = output or _image_path(resolved, reply.image)
        path.write_bytes(reply.image)
        typer.echo(f"Saved image to {path}")
    else:
        typer.echo(reply.text)
    if not reply.ok:
        typer.secho(f"warning: {resolved} answered without calling the tool it was offered.",
                    fg=typer.colors.YELLOW, err=True)


def _check_health(base: str, served: List[str], model_id: str, caps: probe.Capabilities,
                       package: Optional[_Pulled], notes: List[str], *, print_only: bool) -> None:
    """For a task `check` cannot exercise: confirm the server answers, and say that is all."""
    if caps.task:
        why = f"`tt-model check` cannot exercise {caps.task} models yet"
    else:
        what = f"{package.repo_id} ({package.kind})" if package else model_id
        why = (f"{what} declares no task `tt-model check` can exercise; pass --task if it "
               "speaks a standard API (e.g. --task text-to-image)")
    card = f"\n  Its own routes are in its model card: https://huggingface.co/{package.repo_id}" \
        if package else ""
    message = f"{why}, so this is only a health check (GET /v1/models).{card}"
    if print_only:
        for note in notes:
            typer.secho(f"○ {note}", fg=typer.colors.CYAN, err=True)
        typer.secho(f"○ {message}", fg=typer.colors.CYAN, err=True)
        console.raw(runtime.render_curl(runtime.curl_argv(base, path="/v1/models")))
        return
    if not served:
        raise _err(f"Nothing is serving at {base}. Start it with `tt-model serve <id>`.")
    typer.echo(f"{model_id} is up at {base}.")
    typer.secho(f"warning: {message}", fg=typer.colors.YELLOW, err=True)


def _instance_base_url(instance: str) -> str:
    """``http://127.0.0.1:<port>`` of the running instance named ``instance``."""
    rows = container.labelled_containers(instance=instance) + [
        r for r in _bundle_servers() if r["instance"] == instance]
    if not rows:
        raise _err(f"No running instance named {instance!r}. Start one with "
                   f"`tt-model serve <id> --name {instance}`.")
    port = rows[0]["port"]
    if not port.isdigit():
        raise _err(f"Instance {instance!r} ({rows[0]['name']}) has no port label; "
                   "pass --base-url instead.")
    return f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------- info
@app.command(rich_help_panel="Get models")
def info(
    repo_id: str = typer.Argument(..., help="Repo as namespace/name[@revision]."),
    arch: Optional[str] = typer.Option(None, "--arch", help="Override arch detection."),
) -> None:
    """Print a bundle's manifest and its compatibility verdict vs the local env."""
    repo_id, revision = _split_revision(repo_id)
    _require_repo_id(repo_id, what="Inspect")
    manifest = _hub(lambda: hub.fetch_manifest(repo_id, revision), repo_id,
                    what="Inspect")
    console.raw(manifest.to_json())
    typer.echo("")
    report = compare(manifest, metal.local_env(arch_override=arch))
    _print_report(report)


# ---------------------------------------------------------------------------- list
@app.command(name="list", rich_help_panel="Get models")
def list_installed() -> None:
    """List locally installed bundles, and whether each can be served right now.

    The last column is the useful one: a package can be recorded as installed and still not
    be servable — a container package whose image was pruned, or a bundle whose install
    directory was removed — and without this that only surfaces as an error at ``serve``.
    """
    entries = localdb.all_entries()
    if not entries:
        typer.echo("No bundles installed.")
        return

    from . import container_cli

    rows = []
    for e in entries:
        if e.get("container"):
            rows.append(container_cli.describe_pulled(e))
            continue
        install = e.get("install_dir") or e.get("bundle_path")
        ready = bool(install) and Path(install).is_dir()
        rows.append({
            "repo_id": e.get("repo_id", "?"),
            "kind": "thin" if e.get("thin") else "bundle",
            "arch": e.get("arch") or "?",
            "profile": (e.get("revision") or "")[:8] or "-",
            "image": "-",
            "size": "",
            "ready": ready,
            "why": "" if ready else f"install dir missing ({install or 'not recorded'})",
        })

    # Laid out directly rather than through check_table: that helper truncates its columns
    # at a fixed width, which turned "container · blackhole" into "container · black…".
    w_id = max(len(r["repo_id"]) for r in rows)
    w_kind = max(len(r["kind"]) for r in rows)
    w_arch = max(len(r["arch"]) for r in rows)
    for r in rows:
        mark = "✓" if r["ready"] else "✗"
        extra = "  ".join(x for x in (
            f"image {r['image']}" if r["image"] != "-" else "",
            r["size"],
            f"profile {r['profile']}" if r["kind"] == "container" else "",
        ) if x)
        console.raw(
            f"  {mark} {r['repo_id']:<{w_id}}  {r['kind']:<{w_kind}}  "
            f"{r['arch']:<{w_arch}}  {extra}".rstrip()
        )

    unready = [r for r in rows if not r["ready"]]
    if unready:
        console.raw("")
        for r in unready:
            console.note(f"{r['repo_id']}: {r['why']}", marker="!", style="warning")


# -------------------------------------------------------------------------- search
def _cell_pad(text: str, width: int) -> str:
    return text + " " * max(0, width - cell_len(text))


def _cell_truncate(text: str, max_cells: int) -> str:
    if cell_len(text) <= max_cells:
        return text
    if max_cells <= 1:
        return "…"[:max_cells]
    out: List[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > max_cells - 1:
            break
        out.append(ch)
        used += w
    return "".join(out).rstrip() + "…"


def _format_search_rows(results: List[dict], *, max_width: Optional[int] = None) -> List[str]:
    """Format ``search`` rows with an aligned summary column when any row carries one."""
    rows = [
        (
            hub.sanitize_terminal_text(str(r.get("id") or "")),
            hub.sanitize_terminal_text(hub.normalize_summary(r.get("summary")) or ""),
            "[private]" if r.get("private") else "[public]",
            f"downloads={r.get('downloads')}",
        )
        for r in results
    ]
    sumw = max((cell_len(summary) for _, summary, _, _ in rows), default=0)
    if not sumw:
        return [f"{rid}  {vis}  {dl}" for rid, _, vis, dl in rows]
    idw = max(cell_len(rid) for rid, _, _, _ in rows)
    visw = max(cell_len(vis) for _, _, vis, _ in rows)
    dlw = max(cell_len(dl) for _, _, _, dl in rows)
    if max_width is not None:
        # Cap the summary column on narrow TTYs; omit it if not enough cells remain.
        avail = max_width - (idw + 2 + 2 + visw + 2 + dlw)
        if avail < 4:
            return [f"{rid}  {vis}  {dl}" for rid, _, vis, dl in rows]
        if avail < sumw:
            sumw = avail
    out: List[str] = []
    for rid, summary, vis, dl in rows:
        summary = _cell_truncate(summary, sumw)
        out.append(
            f"{_cell_pad(rid, idw)}  {_cell_pad(summary, sumw)}  {_cell_pad(vis, visw)}  {dl}"
        )
    return out


@app.command(rich_help_panel="Get models")
def search(
    query: str = typer.Argument("", help="Free-text query over tt-model cache repos."),
    limit: int = typer.Option(50, help="Max results."),
    catalog: bool = typer.Option(
        False, "--catalog", help="Restrict to repos listed in the community catalog "
        "(the set the web frontend shows), not every pushed bundle."
    ),
    arch: Optional[str] = typer.Option(
        None, "--arch", help="Only bundles tagged for this arch (blackhole | wormhole_b0 | ...)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Search the Hub for published tt-model bundles."""
    extra_tags = [t.lower() for t in (arch,) if t]
    results = _hub(
        lambda: hub.search(query, limit=limit, catalog_only=catalog, tags=extra_tags),
        query or "tt-model bundles",
        what="Search",
    )
    if as_json:
        console.raw(json.dumps(results, indent=2))
        return
    if not results:
        console.raw("No matching bundles found.")
        return
    max_width = shutil.get_terminal_size((120, 24)).columns if console._isatty() else None
    for line in _format_search_rows(results, max_width=max_width):
        console.raw(line)


def _refuse_a_listing_with_card_gaps(
    card: "Optional[CardSpec]", repo_id: str, *, missing_card_is_a_gap: bool, context: str
) -> None:
    """Refuse to list a bundle whose model card is missing a required section.

    The catalog's problem was never that it is empty — it is that a listing promises
    nothing: a reader cannot tell how fast a model is or where it falls short. Those two
    sections are the price of a listing, on EVERY route into the catalog: ``publish``,
    ``push --publish``, and a plain re-push of a bundle that is already listed (which
    re-applies the listing the card overwrite just dropped).

    ``card is None`` means the wire manifest predates card sections. For ``publish`` that
    is a bundle already in the wild and is exempt — there is nothing to read, which is not
    the same as nothing to say. For ``push`` the staged directory is local, re-packaging
    is one command away, and a manifest is a JSON file anyone can hand-edit, so there it
    is a gap.

    ``context`` picks the remedy: ``"publish"`` / ``"push"`` / ``"repush"``.
    """
    from .container_manifest import card_publish_gaps

    if card is None:
        if not missing_card_is_a_gap:
            return
        # Branch on context like the gaps arm below: on a re-push the repo IS listed,
        # and re-packaging means the 2.5-4h cold build, so `unpublish` has to be offered
        # too or the only remedy given is one the user cannot act on.
        if context == "repush":
            raise _err(
                f"re-pushing would leave {repo_id} listed in the catalog, but this "
                "staged directory was packaged before model cards carried their "
                "sections, so there is nothing to check.\n"
                "  → re-run `tt-model package --container <tt-model.yaml>` with a "
                f"`card:` block and push that — or `tt-model unpublish {repo_id}` "
                "first, if the listing should go."
            )
        raise _err(
            f"{repo_id} cannot be listed: this staged directory was packaged before model "
            "cards carried their sections, so there is nothing to check.\n"
            "  → re-run `tt-model package --container <tt-model.yaml>` with a `card:` "
            "block, then push again."
        )
    gaps = card_publish_gaps(card)
    if not gaps:
        return
    fields = "\n".join(f"      {g}: ..." for g in gaps)
    lead = (
        f"re-pushing would leave {repo_id} listed in the catalog with no "
        if context == "repush" else f"{repo_id} cannot be listed: its model card has no "
    )
    remedy = {
        "publish": "  then re-package, push, and run `tt-model publish` again.",
        "push": "  then re-run `tt-model package --container` and `tt-model push <dir> --publish`.",
        "repush": ("  then re-package and push again — or `tt-model unpublish "
                   f"{repo_id}` first, if the listing should go."),
    }[context]
    raise _err(
        lead + " or ".join(gaps) + " section.\n"
        "  A catalog listing is what a stranger picks a model from, so it has to say how\n"
        "  the model performs and where it falls short. Add to your tt-model.yaml:\n"
        f"    card:\n{fields}\n" + remedy
    )


def _fetch_manifest_for_listing(repo_id: str) -> "Optional[Manifest]":
    """The published manifest, for the listing gate — or None when there is none to judge.

    Fails CLOSED on everything except "the repo has no manifest file": a listing is the
    hard-to-undo step (it makes the repo public), so a network blip must not turn into a
    pass. The one exemption is a repo with no ``tt_kernel_manifest.json`` at all — that
    is not a container bundle, and the gate has nothing to say about it.

    Offline raises ``LocalEntryNotFoundError``, which *inherits* the not-found class; it
    is caught first so "cannot reach the Hub" never reads as "no manifest".
    """
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    try:
        return hub.fetch_manifest(repo_id, None)
    except LocalEntryNotFoundError as exc:
        raise _fail_card("Inspect", hub.classify_hub_error(exc, repo_id),
                         consequence="the repo was not made public and was not listed")
    except EntryNotFoundError:
        return None
    except typer.Exit:
        raise
    except (KeyboardInterrupt, SystemExit):
        # Not a Hub failure. Left to the BaseException arm below, Ctrl-C rendered as
        # "the Hub request failed / KeyboardInterrupt while talking to the Hub".
        raise
    # pydantic's ValidationError subclasses ValueError, so this one arm covers both the
    # schema gate's own ValueError and a shape mismatch.
    except ValueError as exc:
        # Fetched but unparseable: a local problem, so `classify_hub_error` would blame
        # the network for something no retry fixes. Still fails closed.
        if console.is_verbose():
            raise
        raise _fail_card(
            "Inspect",
            {"cause": "could not read the published manifest",
             "detail": f"{repo_id} has a {MANIFEST_NAME} this tt-model cannot parse — "
                       "most likely it was pushed by a newer version.",
             "evidence": str(exc).strip().splitlines()[:3],
             "actions": ["pip install -U tt-model-manager   # then publish again"]},
            consequence="the repo was not made public and was not listed")
    except BaseException as exc:  # noqa: BLE001 — classified and re-raised as an Exit
        if console.is_verbose():
            raise
        raise _fail_card("Inspect", hub.classify_hub_error(exc, repo_id),
                         consequence="the repo was not made public and was not listed")


# ----------------------------------------------------------------------- publish
@app.command(rich_help_panel="Publish models")
def publish(
    repo_id: str = typer.Argument(..., help="An already-pushed bundle as namespace/name."),
) -> None:
    """List an existing bundle in the community catalog (opt-in).

    Use this to add a bundle you pushed earlier without ``--publish``. The catalog is a public
    index, so publishing makes the repo public first: if it is private, this makes it public
    (announced) and then lists it. The catalog only ever holds a pointer to your public HF repo;
    it stores none of your content, and your repo stays under your governance. Delist with
    ``tt-model unpublish`` (delisting does not make the repo private again).

    A container package must carry the card sections a listing requires (performance and
    limitations). The check reads the published manifest, so it needs no local files, and
    it runs BEFORE the visibility change: a refusal never leaves a repo flipped public.
    """
    fetched = _fetch_manifest_for_listing(repo_id)
    if fetched is not None and getattr(fetched, "container", None) is not None:
        _refuse_a_listing_with_card_gaps(
            fetched.container.card, repo_id, missing_card_is_a_gap=False, context="publish")
    try:
        was_private = hub.is_private(repo_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(f"Could not read {repo_id} on the Hub: {exc}")
    if was_private:
        # The catalog is public by definition; publishing implies public (same as the --publish
        # flag on push). Make the visibility change loud — it is never a silent side effect.
        console.note(
            f"{repo_id} is private — making it public so it can be listed in the public catalog",
            marker="!", style="warning",
        )
        hub.set_visibility(repo_id, private=False)
    if not hub.set_catalog_listing(repo_id, listed=True):
        console.note(f"{repo_id} is already listed in the community catalog", marker="○")
        return
    console.milestone(
        f"listed {repo_id} in the community catalog (public pointer only; content stays "
        f"yours) — delist with `tt-model unpublish {repo_id}`"
    )


# --------------------------------------------------------------------- unpublish
@app.command(rich_help_panel="Publish models")
def unpublish(
    repo_id: str = typer.Argument(..., help="A listed bundle as namespace/name."),
) -> None:
    """Remove a bundle from the community catalog. The repo itself is untouched."""
    if not hub.set_catalog_listing(repo_id, listed=False):
        console.note(f"{repo_id} is not listed in the community catalog", marker="○")
        return
    console.milestone(
        f"delisted {repo_id} from the community catalog (it drops off on the next crawl) "
        "— the repo and its content are unchanged"
    )
    # No verification advisory here: a Tenstorrent copy is its own repo, so delisting the
    # original has no bearing on it. That independence is the point of the design.


# --------------------------------------------------------------------- describe
def _validate_summary(
    raw: Optional[str], *, flag: str = "summary", clear_hint: str = ""
) -> Optional[str]:
    """Collapse a summary to one line, reject control chars, and enforce ``SUMMARY_MAXLEN``."""
    if raw is None:
        return None
    if hub.has_control_chars(raw):
        raise _err(f"{flag} must not contain control characters.")
    text = hub.normalize_summary(raw)
    if not text:
        suffix = f" {clear_hint}" if clear_hint else ""
        raise _err(f"{flag} is empty.{suffix}")
    if len(text) > SUMMARY_MAXLEN:
        raise _err(
            f"{flag} is {len(text)} characters; keep it to {SUMMARY_MAXLEN} or fewer — it "
            "shares one line with the model name in `search`."
        )
    return text


@app.command(rich_help_panel="Publish models")
def describe(
    repo_id: str = typer.Argument(..., help="A pushed bundle as namespace/name."),
    summary: Optional[str] = typer.Argument(
        None, help=f"Short one-line blurb shown next to the model in `search` "
        f"(<= {SUMMARY_MAXLEN} chars). Omit to print the current summary; pass --clear to remove it."
    ),
    clear: bool = typer.Option(False, "--clear", help="Remove the summary."),
) -> None:
    """View, set, or clear the short one-line summary shown beside a bundle in `tt-model search`.

    A free-text hint — speed, modality, caveats — to help people pick a model. It lives in the
    repo's model card metadata, so you can read, change, or clear it any time without re-pushing.
    """
    _require_repo_id(repo_id, what="Describe")
    if clear and summary is not None:
        raise _err("--clear and a summary conflict: pass a summary to set it, "
                   "or --clear alone to remove it.")
    if clear:
        cleared = _hub(lambda: hub.set_summary(repo_id, None), repo_id, what="Describe",
                       classify=_classify_write)
        if cleared:
            console.milestone(f"cleared the summary for {repo_id}")
        else:
            console.note(f"no summary was set for {repo_id}", marker="○")
        return
    if summary is None:
        current = _hub(lambda: hub.read_summary(repo_id), repo_id, what="Describe")
        display = hub.sanitize_terminal_text(current) if current else ""
        if display:
            console.raw(display)
        else:
            console.note(f"no summary set for {repo_id}", marker="○")
        return
    text = _validate_summary(summary, clear_hint="Pass --clear to remove it.")
    changed = _hub(lambda: hub.set_summary(repo_id, text), repo_id, what="Describe",
                   classify=_classify_write)
    if changed:
        console.milestone(f'set the summary for {repo_id}: "{text}"')
    else:
        console.note(f"the summary for {repo_id} is already set to that; nothing changed",
                     marker="○")


# ------------------------------------------------------------------------ verify
def _review_target(manifest) -> Optional[str]:
    """The `Tenstorrent/<name>` a bundle would be copied to, or None if undecidable.

    Named after the WEIGHTS repo, not the bundle: that is the team's convention and it
    yields the canonical model name (`Tenstorrent/Qwen3-32B`) rather than an author's
    packaging slug (`someone/qwen3-32b-blackhole-v51`).
    """
    weights = getattr(manifest, "weights", None)
    repo = getattr(weights, "repo_id", None)
    if not repo or "/" not in repo:
        return None
    return f"{TT_ORG}/{repo.split('/')[-1]}"


@app.command(rich_help_panel="Publish models")
def verify(
    repo_id: str = typer.Argument(..., help="A LISTED bundle as namespace/name."),
) -> None:
    """Copy a reviewed bundle into the Tenstorrent org as verified (DX-team reviewers).

    Verified bundles are the curated subset of the community catalog: bundles we have
    looked at and expect to work on the hardware they claim, so a developer does not have
    to sift through everything published. Verifying IS the copy — a bundle under
    ``Tenstorrent/`` is verified by definition, because only the DX team can write there.
    An author cannot grant it to themselves, which is what a tag on their own repo could
    never prevent.

    The copy is server-side, so no bundle data moves, and the author's repo is never
    touched, and stays listed as unverified. The copy records what it came from and is a
    snapshot of that revision: later commits to the original are not covered.

    The copy stays private until its review is recorded and it is listed, so a run that
    fails part way leaves nothing public. Re-running finishes it.

    The bundle must already be listed (``tt-model publish``) and public. Listing is the
    AUTHOR's decision and this command never makes it for them.
    """
    import datetime as _dt

    state = _hub(lambda: hub.repo_state(repo_id), repo_id, what="Verify")
    if TT_MODEL_CATALOG_TAG not in state.tags:
        raise _err(
            f"{repo_id} is not in the community catalog, so it cannot be verified.\n"
            "  Verified bundles are a curated SUBSET of the catalog — listing is the author's\n"
            "  decision, review is ours. Ask them to run: tt-model publish " + repo_id
        )
    if state.private:
        raise _err(
            f"{repo_id} is private, so it cannot be verified — a verified bundle must be\n"
            "  one consumers can discover. The author can make it public with: "
            f"tt-model publish {repo_id}"
        )
    me = auth.whoami()
    if not me:
        raise _err("Not logged in to Hugging Face — run `tt-model login` first (the copy "
                   "records who reviewed it).")
    reviewer = str(me.get("name") or me.get("fullname") or "?")
    source = state.repo_id or repo_id  # the Hub's own casing, for the recorded source

    manifest = _hub(lambda: hub.fetch_manifest(repo_id, None), repo_id, what="Verify")
    target = _review_target(manifest)
    if not target:
        raise _err(
            f"{repo_id} names no weights repo in its manifest, so there is no name to copy\n"
            f"  it to — the convention is {TT_ORG}/<the weights repo's name>."
        )

    if not state.sha:
        # Not fatal: the review is still a valid statement about the bundle. But say so —
        # the recorded revision is what tells a later reader which commit was reviewed.
        console.note(
            f"the Hub did not report a head commit for {repo_id}, so the copy will record "
            "no source revision",
            marker="!", style="warning",
        )

    # Existing target: either this is a half-finished run to resume, or it is a different
    # bundle's copy and the name has collided. Never overwrite the latter — a reviewed
    # artifact someone may be relying on is not ours to replace silently.
    resumed = None  # None: fresh copy; else what the milestone says was done
    if _hub(lambda: hub.repo_exists(target), target, what="Verify"):
        review = _hub(lambda: hub.read_review(target), target, what="Verify") or {}
        recorded = review.get(hub.VERIFIED_SOURCE_KEY)
        recorded_rev = review.get(hub.VERIFIED_REVISION_KEY)
        if recorded and str(recorded).lower() == source.lower():
            if recorded_rev != state.sha:
                # Re-recording would claim a revision the copy's files are not.
                held = (f"at {str(recorded_rev)[:9]}" if recorded_rev
                        else "with no recorded revision")
                now = f"now at {state.sha[:9]}" if state.sha else "now at an unknown revision"
                raise _err(
                    f"{target} holds {source} {held}, but {source} is {now}.\n"
                    f"  The copy cannot be re-recorded as a revision it does not contain, so it\n"
                    f"  stays verified as it is. To verify the newer revision, delete it on the\n"
                    f"  Hub (https://huggingface.co/{target}/settings) and re-run."
                )
            resumed = "re-recorded"
            console.note(
                f"{target} already records {source} — re-recording the review rather than "
                "copying again",
                marker="○", style="muted",
            )
        elif not recorded and state.sha and _hub(
            lambda: hub.is_copy_of(target, repo_id, state.sha), target, what="Verify"
        ):
            # A run that copied but failed before recording the review.
            resumed = "finished copying"
            console.note(
                f"{target} is an unfinished copy of {source} — finishing it rather than "
                "copying again",
                marker="○", style="muted",
            )
        else:
            if recorded:
                why = f"{target} already exists, copied from {recorded}"
            elif state.sha:
                why = (f"{target} already exists and records no review, and it is not a "
                       f"copy of {repo_id} at {state.sha[:9]}")
            else:
                why = (f"{target} already exists and records no review, and with no head "
                       f"commit for {repo_id} it cannot be matched to this bundle")
            raise _err(
                f"{why}, so {repo_id} cannot take that name.\n"
                f"  The name comes from the weights repo, so two bundles of the same model\n"
                f"  collide here. If that copy is abandoned, delete it on the Hub\n"
                f"  (https://huggingface.co/{target}/settings) and re-run."
            )

    if resumed is None:
        _hub(lambda: hub.duplicate_into_org(repo_id, target), repo_id, what="Verify",
             consequence=(f"nothing was made public; if {target} was created, it is "
                          "private and unfinished — re-run to finish it"),
             classify=lambda exc, _: hub.classify_copy_error(exc, repo_id, target))
    reviewed_at = (
        _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    _hub(lambda: hub.annotate_review(target, source=source, revision=state.sha,
                                     reviewer=reviewer, reviewed_at=reviewed_at),
         target, what="Verify",
         consequence=f"{target} exists, private, with no review record — re-run to finish",
         classify=_classify_write)
    # Explicit rather than relying on the copy inheriting the tag: a source that was
    # public-but-unlisted would otherwise produce a copy nobody can find.
    _hub(lambda: hub.set_catalog_listing(target, listed=True), target, what="Verify",
         consequence=f"{target} is reviewed but private and unlisted — re-run to finish",
         classify=_classify_write)
    # Last, so the copy is only public once it is complete. The private copy still
    # carries the source's catalog tag, so someone whose token can see private org repos
    # may see it before this.
    _hub(lambda: hub.set_visibility(target, private=False), target, what="Verify",
         consequence=f"{target} is reviewed and listed but still private — re-run to finish",
         classify=_classify_write)

    console.milestone(
        f"{resumed or 'copied'} {source} to {target} as verified by "
        f"Tenstorrent" + (f" (at {state.sha[:9]})" if state.sha else "")
        + f" — it now shows in `tt model list`, and {source} stays listed as unverified; "
        f"undo with `tt-model unverify {target}`"
    )


@app.command(rich_help_panel="Publish models")
def unverify(
    repo_id: str = typer.Argument(..., help=f"A {TT_ORG}/... copy to withdraw."),
) -> None:
    """Withdraw a verified Tenstorrent copy from the catalog. The copy itself is kept.

    Delists rather than deletes: the reviewed snapshot stays where anyone who pinned it
    can still reach it. The original is unaffected. Delete the repo by hand on the Hub if
    it should be gone entirely.
    """
    if repo_id.split("/", 1)[0].lower() != TT_ORG.lower():
        raise _err(
            f"{repo_id} is not a {TT_ORG} copy.\n"
            f"  Pass the copy's id — the {TT_ORG}/... repo shown in `tt model list` —\n"
            "  not the community bundle it was made from."
        )
    removed = _hub(lambda: hub.set_catalog_listing(repo_id, listed=False), repo_id,
                   what="Unverify", classify=_classify_write)
    if not removed:
        console.note(f"{repo_id} is not listed in the community catalog; nothing changed",
                     marker="○")
        return
    console.milestone(
        f"withdrew {repo_id} from the community catalog — the repo and its reviewed "
        "content are unchanged, and the bundle it was copied from is unaffected"
    )


# ------------------------------------------------------------------------------ rm
@app.command(rich_help_panel="Maintenance")
def rm(
    repo_id: Optional[str] = typer.Argument(None, help="Installed bundle as namespace/name."),
    all_installed: bool = typer.Option(
        False, "--all", help="Remove EVERY installed bundle (what `tt-model list` shows) "
        "instead of one. Asks first unless --yes."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="With --all: skip the confirmation."),
    keep_cache: bool = typer.Option(
        False, "--keep-cache", help="For a container package: keep the host caches — JIT "
        "kernels AND converted weights — so a later pull of the same model boots fast "
        "instead of recompiling (~10 min) and reconverting. The weight cache is roughly "
        "the size of the weights themselves (105 GB for FLUX.2), so this can keep a lot."
    ),
    include_weights: bool = typer.Option(
        False, "--include-weights", help="For a container or v6 package: ALSO delete the "
        "model weights from the HF cache. They are shared with anything else that uses them and "
        "can be tens of gigabytes to re-download, so this is off by default."
    ),
) -> None:
    """Remove a locally installed bundle and its index entry — or all of them with --all.

    For a container (v5.1) package this removes the containers, the docker image, the
    pulled manifest, both host caches (JIT kernels and converted weights) and the
    package's own snapshot in the HF cache. For a v5/v6 bundle it removes the per-model
    venv and files; a v6 bundle's weights are in the shared HF cache, as a container's are.

    Weights are kept unless ``--include-weights``: they are shared with everything else on
    the host and are a pointer rather than part of the package.

    ``--all`` walks every installed bundle and applies the same removal to each; one
    bundle failing does not stop the rest, and the failures are listed at the end.
    """
    if all_installed and repo_id:
        raise _err("Give either a bundle id or --all, not both.")
    if not all_installed:
        if not repo_id:
            raise _err("Give a bundle id, or --all to remove every installed bundle.")
        entry = localdb.get(repo_id)
        if not entry:
            raise _err(f"{repo_id} is not recorded as installed.")
        _rm_one(repo_id, entry, keep_cache=keep_cache, include_weights=include_weights)
        return

    entries = localdb.all_entries()
    if not entries:
        console.note("nothing is installed", marker="○")
        return
    console.note(f"{len(entries)} installed bundle(s):", marker="•")
    for e in entries:
        console.hint(e["repo_id"])
    if not yes and not typer.confirm(
        "Remove all of them" + (" and their weights" if include_weights else "") + "?",
        default=False,
    ):
        raise _err("Aborted; nothing removed.")

    failed: List[str] = []
    for e in entries:
        rid = e["repo_id"]
        try:
            _rm_one(rid, e, keep_cache=keep_cache, include_weights=include_weights)
        except typer.Exit:
            failed.append(rid)
        except Exception as exc:  # one broken bundle must not shield the rest
            typer.secho(f"{rid}: {exc}", fg=typer.colors.RED, err=True)
            failed.append(rid)
    done = len(entries) - len(failed)
    if failed:
        raise _err(
            f"Removed {done} of {len(entries)}; failed: {', '.join(failed)}. "
            "Fix the cause and re-run `tt-model rm <id>` for each."
        )
    console.milestone(f"removed all {done} installed bundle(s)")


def _rm_one(repo_id: str, entry: dict, *, keep_cache: bool, include_weights: bool) -> None:
    """Remove ONE recorded bundle. Raises ``typer.Exit`` (already reported) on failure."""
    # --- container (v5.1) --------------------------------------------------------------
    # Checked FIRST: a container entry has no install_dir, so the venv branch below would
    # drop the index entry and report success while leaving ~10 GB of image on disk.
    if entry.get("container"):
        from . import container_cli

        cmani = container_cli.load_pulled(repo_id)
        if cmani is None:
            localdb.remove(repo_id)
            console.note("index entry removed; the pulled manifest was already gone",
                         marker="○")
            return
        try:
            container_cli.remove_container(repo_id, cmani, keep_cache=keep_cache,
                                           include_weights=include_weights)
        except (container_cli.ContainerCliError, container.ContainerError) as e:
            raise _err(str(e))
        return

    install_dir = entry.get("install_dir") or entry.get("bundle_path")
    removed = False
    weight_refs = []
    if install_dir:
        p = Path(install_dir)
        try:  # a v6 bundle's weights live in the shared HF cache, outside the folder
            m = Manifest.from_json((p / MANIFEST_NAME).read_text())
            shared = runtime.uses_shared_hf_cache(p, thin=m.is_thin)
            weight_refs = m.weight_refs if shared else []
        except (OSError, ValueError):
            pass
        if p.is_dir():
            shutil.rmtree(p)
            removed = True
    localdb.remove(repo_id)
    if removed:
        typer.secho(f"✓ Removed {repo_id} ({install_dir})", fg=typer.colors.GREEN)
    else:
        typer.secho("Index entry removed; install folder was already gone.",
                    fg=typer.colors.YELLOW)
    if weight_refs and include_weights:
        from . import container_cli

        for ref in weight_refs:
            container_cli._purge_hf(ref.repo_id, f"weights {ref.repo_id}")
    elif weight_refs:
        repos = ", ".join(ref.repo_id for ref in weight_refs)
        console.note(f"weights kept ({repos}) — shared with other models. "
                     "--include-weights removes them too", marker="○")


def _require_container(target: str):
    """Resolve a stop/logs/profiles target, or fail with the one thing to do next."""
    from . import container_cli

    hint = container_cli.authored_manifest_hint(target)
    if hint:
        raise _err(hint)
    m = container_cli.resolve_target(target)
    if m is None:
        raise _err(
            f"{target} is not a pulled container package (nor a container manifest path). "
            f"Pull it first:  tt-model pull {target}"
        )
    return m


@app.command(rich_help_panel="Run a model")
def stop(
    target: str = typer.Argument(..., help="Package or bundle: org/name, or a manifest path."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Stop only this profile."),
    name: Optional[str] = typer.Option(None, "--name", help="Stop only this instance "
                                       "(see `serve --name`); default: every instance."),
) -> None:
    """Stop a running container package or v5/v6 bundle server, SIGTERM first.

    A clean SIGTERM lets the server close the mesh on its way out. If the grace period
    expires and docker has to SIGKILL, the devices are left needing a reset — so the mesh
    is reset with tt-smi from a throwaway container, and you are told it happened.
    """
    from . import container_cli

    entry = localdb.get(target)
    if entry and entry.get("self_contained"):
        _stop_self_contained(entry, name)
        return

    try:
        container_cli.stop_container(_require_container(target), profile_name=profile,
                                     instance=name)
    except (container_cli.ContainerCliError, container.ContainerError) as e:
        raise _err(str(e))


@app.command(rich_help_panel="Run a model")
def logs(
    target: str = typer.Argument(..., help="Package or bundle: org/name, or a manifest path."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Stream new output."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Logs for this profile."),
    name: Optional[str] = typer.Option(None, "--name", help="Logs for this instance "
                                       "(see `serve --name`)."),
) -> None:
    """Show the server logs of a container package, or of a v5/v6 bundle served with --detach."""
    from . import container_cli

    entry = localdb.get(target)
    if entry and entry.get("self_contained"):
        code = _logs_self_contained(entry, target, follow=follow, instance=name)
        if code:
            raise typer.Exit(code=code)
        return

    try:
        code = container_cli.logs_container(_require_container(target),
                                            profile_name=profile, follow=follow,
                                            target=target, instance=name)
    except (container_cli.ContainerCliError, container.ContainerError) as e:
        raise _err(str(e))
    if code != 0:
        raise typer.Exit(code=code)


def _thin_manifest(target: str) -> Optional[Manifest]:
    """A v5/v6 bundle's manifest for ``profiles``: installed, a staged folder or its manifest file,
    else (for an ``org/name`` that is not a pulled container package) the one on the Hub."""
    from . import container_cli

    entry = localdb.get(target)
    if entry and entry.get("self_contained"):
        return _installed_manifest(entry)
    p = Path(target).expanduser()
    if p.is_dir():
        p = p / MANIFEST_NAME
    if p.name == MANIFEST_NAME and p.is_file():
        m = Manifest.from_json(p.read_text())
        return None if m.is_container else m
    if "/" in target and not p.exists() and container_cli.resolve_target(target) is None:
        try:
            m = hub.fetch_manifest(*_split_revision(target))
        except Exception:  # noqa: BLE001 — not on the Hub: the container path says what to do
            return None
        return None if m.is_container else m
    return None


def _print_thin_profiles(target: str, m: Manifest) -> None:
    if not m.thin_profiles:
        console.note(f"{target} declares no serve profiles; it has one launch config "
                     f"({m.device_count} chip(s)"
                     + (f", mesh {m.mesh.topology}" if m.mesh and m.mesh.topology else "") + ")",
                     marker="○")
        return
    default = m.default_thin_profile()
    table = console.check_table()
    for p in m.thin_profiles:
        e = m.with_thin_profile(p.name)
        mesh = e.mesh.topology if e.mesh and e.mesh.topology else "-"
        console.check_row(table, "•", p.name + (" (default)" if p.name == default else ""),
                          found=f"{e.device_count} chip(s) · {mesh}", need=p.description or "")
    console.print_table(table)


@app.command(rich_help_panel="Get models")
def profiles(
    target: str = typer.Argument(
        ..., help="A container package or v6 bundle: org/name, a manifest path, or a staged "
        "v6 bundle folder."
    ),
) -> None:
    """Show a model's serve profiles, and which one is the default.

    A container package's image, or a v6 bundle's install, serves every profile; pick one with
    `tt-model serve <id> --profile <name>`.
    (`tt-model list` remains the inventory of locally installed bundles.)
    """
    from . import container_cli

    try:
        thin = _thin_manifest(target)
    except ValueError as e:
        raise _err(str(e))
    if thin is not None:
        _print_thin_profiles(target, thin)
        return
    try:
        container_cli.list_containers(_require_container(target))
    except (container_cli.ContainerCliError, container.ContainerError) as e:
        raise _err(str(e))


@app.command(rich_help_panel="Publish models")
def push(
    staged_dir: str = typer.Argument(
        ..., help="The staged directory `tt-model package --container` produced."
    ),
    repo: Optional[str] = typer.Option(
        None, "--repo", help="Target repo, overriding the one recorded in the manifest."
    ),
    private: Optional[bool] = typer.Option(
        None, "--private/--public", help="Repo visibility. Applied when the repo is CREATED "
        "(default: private). For a repo that already exists, passing the flag changes its "
        "visibility and says so; omitting it leaves visibility exactly as it is."
    ),
    publish: bool = typer.Option(
        False, "--publish", help="Also list the pushed repo in the community catalog. Implies --public "
        "(the catalog is a public index); use --public alone to make the repo public but NOT listed."
    ),
) -> None:
    """Publish a CONTAINER (v5.1) package directory to the Hub.

    A container package is built first and published second, because the build is long and
    worth verifying locally before it goes anywhere — so publishing takes the staged
    directory rather than a repo id. For a v5/v6 bundle, `tt-model package <repo>` still
    both builds and pushes.

    ``--publish`` adds the community-catalog tag after the upload, exactly as
    ``tt-model publish`` would. The catalog only ever holds a pointer to your public repo.
    """
    if publish and private is True:  # explicit --private contradicts --publish
        raise _err("--publish and --private conflict: a catalog listing is public by definition. "
                   "Use --publish alone (it makes the repo public), or --public without --publish "
                   "to make the repo public but NOT listed.")
    if publish:
        private = False  # --publish implies --public: a listed repo is public by definition
    from . import container_cli

    out = Path(staged_dir).expanduser()
    # v6 exact-directory push: validate the staged manifest, then upload this directory as-is.
    # Do not call tag_repo: it rewrites README frontmatter after upload, violating byte identity.
    # A catalog mutation happens only for an explicit --publish request. v6 carries no card
    # sections (only ContainerSpec.card does), so the card-gap gate has nothing to check here.
    wire_manifest: Optional[Manifest] = None
    manifest_path = out / MANIFEST_NAME
    if manifest_path.is_file():
        try:
            wire_manifest = Manifest.from_json(manifest_path.read_text())
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise _err(f"Cannot read {manifest_path}: {exc}\n"
                       "  → re-stage it with a current tt-model, then push again.")
    if wire_manifest is not None and wire_manifest.is_thin:
        if not repo:
            raise _err("A staged v6 directory records no Hub target; pass --repo namespace/name.")
        staged_readme = out / "README.md"
        prev_summary: Optional[str] = None
        if staged_readme.is_file():
            try:
                local_summary = hub.summary_of_readme(staged_readme)
            except ValueError as exc:
                raise _err(f"Cannot read {staged_readme}: {exc}")
            if local_summary is None:
                try:
                    prev_summary = hub.read_summary_if_exists(repo)
                except Exception as exc:  # noqa: BLE001
                    console.note(f"could not read the current summary for {repo}, so this push "
                                 f"may drop it: {exc}", marker="!", style="warning")
                    console.note(f"set it again with: tt-model describe {repo} -- <summary>",
                                 marker="→", wrap=False)
        _ensure_repo(repo, private)
        # Embed only for the upload; the staged directory stays byte-identical afterwards.
        original_readme = staged_readme.read_bytes() if prev_summary else None
        if prev_summary:
            hub.embed_summary_in_readme(staged_readme, prev_summary)
        try:
            hub.push_folder(
                repo,
                out,
                commit_message=f"tt-model push {wire_manifest.name} (v6 thin)",
                refuse_foreign=True,
                replace=True,
            )
        except hub.ForeignFilesError as e:
            raise _err(str(e))
        finally:
            if original_readme is not None:
                staged_readme.write_bytes(original_readme)
        if prev_summary:
            console.note(f"kept the summary for {repo}", marker="•")
        if publish:
            try:
                hub.set_catalog_listing(repo, listed=True)
            except Exception as exc:  # noqa: BLE001
                console.note(f"uploaded {repo}, but could not list it in the catalog: {exc}",
                             marker="!", style="warning")
                console.note(f"list it with: tt-model publish {repo}", marker="→")
            else:
                console.milestone(f"listed {repo} in the community catalog")
        console.milestone(f"pushed exact staged v6 thin bundle {repo}")
        return
    cmani = container_cli.is_package_dir(out)
    if cmani is None:
        raise _err(
            f"{out} is not a staged container package (no {MANIFEST_NAME} with a container "
            "block).\n"
            "  → build one:            tt-model package --container <tt-model.yaml>\n"
            "  → for a v5/v6 bundle:   tt-model package <namespace/name>"
        )
    target = repo or (cmani.container.built or {}).get("repo")
    if not target:
        raise _err(f"{out} records no target repo; pass --repo namespace/name.")
    staged_readme = out / "README.md"
    local_summary: Optional[str] = None
    if staged_readme.is_file():
        try:
            local_summary = hub.summary_of_readme(staged_readme)
        except ValueError as exc:
            raise _err(f"Cannot read {staged_readme}: {exc}")
    manifest_summary = (
        hub.normalize_summary(cmani.container.card.summary)
        if cmani.container.card else None
    )
    if manifest_summary and staged_readme.is_file() and local_summary is None:
        raise _err(
            f"{staged_readme} omits {TT_MODEL_SUMMARY_KEY}, but {MANIFEST_NAME} sets "
            f"card.summary ({manifest_summary!r}). Re-run `tt-model package --container` "
            "or update README.md before pushing."
        )
    # Read BEFORE the upload: `push_container` re-uploads the model card `package` rendered
    # from the manifest alone, whose tag set does not include the catalog tag. Without this a
    # plain re-push (a card-only update) would overwrite the frontmatter and silently DELIST a
    # published repo — only `tt-model unpublish` should ever remove a listing (issue #96).
    was_listed = hub.is_listed(target)
    # Gate every route that can END with the repo listed: `--publish` asks for it, and a
    # plain push of a listed repo RESTORES it below. A `--private` push DELISTS it, so it
    # is excluded. Before the upload, not after — refusing once the bytes are on the Hub
    # would leave the push half-done.
    if publish or (was_listed and private is not True):
        _refuse_a_listing_with_card_gaps(
            cmani.container.card, target, missing_card_is_a_gap=True,
            context="push" if publish else "repush")
    # Preserve any remotely set summary when the outgoing README.md does not declare one, by
    # embedding it into README.md BEFORE upload so the replacement is atomic and survives retries.
    prev_summary = (
        _hub(
            lambda: hub.read_summary_if_exists(target),
            target, what="Push", consequence="Nothing was uploaded.",
        )
        if staged_readme.is_file() and local_summary is None
        else None
    )
    _ensure_repo(target, private)
    injected_summary = False
    if prev_summary and staged_readme.is_file():
        hub.embed_summary_in_readme(staged_readme, prev_summary)
        injected_summary = True
    try:
        container_cli.push_container(str(out), cmani, target)
    except container_cli.ContainerCliError as e:
        raise _err(str(e))
    finally:
        if injected_summary:
            hub.remove_summary_from_readme(staged_readme)

    # A catalog listing implies a PUBLIC repo — the same invariant the --publish/--private
    # conflict and --publish-forces-public already enforce. So `--private` on an already-listed
    # repo must NOT keep the listing (that would leave a private repo advertised in the public
    # catalog): delist it. The card `push_container` just re-uploaded already dropped the tag;
    # make it explicit and say so, rather than restoring it below. (--publish + --private is
    # rejected earlier, so `publish` is never True here.)
    if private is True and was_listed:
        try:
            hub.set_catalog_listing(target, listed=False)
        except Exception as exc:  # noqa: BLE001
            console.note(f"made {target} private, but could not remove its now-stale catalog "
                         f"listing: {exc}", marker="!", style="warning")
            console.note(f"delist it with: tt-model unpublish {target}", marker="→")
        else:
            console.note(f"made {target} private and removed it from the community catalog "
                         f"(a private repo cannot be listed)", marker="•")
    elif publish or was_listed:
        # AFTER the upload, so the tag lands on the model card `package` generated and
        # `push_container` just wrote (set_catalog_listing reloads and unions onto it,
        # rather than clobbering it the way tag_repo would). `--publish` lists it; a repo that
        # was ALREADY listed keeps its listing across the card overwrite this push just did.
        restoring = was_listed and not publish
        try:
            hub.set_catalog_listing(target, listed=True)
        except Exception as exc:  # noqa: BLE001
            # The bytes are already on the Hub; a failed tag write must not read as a
            # failed push. Say exactly what is left to do instead.
            verb = "preserve its catalog listing" if restoring else "list it in the catalog"
            console.note(f"uploaded {target}, but could not {verb}: {exc}",
                         marker="!", style="warning")
            console.note(f"re-list it with: tt-model publish {target}", marker="→")
        else:
            if restoring:
                console.note(f"kept {target} listed in the community catalog", marker="•")
            else:
                console.milestone(
                    f"listed {target} in the community catalog (pointer only; content stays "
                    f"yours) — delist with `tt-model unpublish {target}`"
                )
    if prev_summary:
        console.note(f"kept the summary for {target}", marker="•")


def _split_revision(repo_id: str) -> "tuple[str, Optional[str]]":
    """Split ``namespace/name@revision`` into (repo_id, revision|None)."""
    if "@" in repo_id:
        rid, rev = repo_id.rsplit("@", 1)
        return rid, rev
    return repo_id, None


@app.command(rich_help_panel="Maintenance")
def version() -> None:
    """Print the tt-model version."""
    typer.echo(__version__)


# -------------------------------------------------------------------------- deploy
deploy_app = typer.Typer(help="Serve several models (container packages or v6 bundles) side by "
                         "side, from one file.",
                         no_args_is_help=True)
app.add_typer(deploy_app, name="deploy", rich_help_panel="Run a model")


def _deploy_manifest(model: str) -> Manifest:
    """A deployment instance's model: an installed v5/v6 bundle, else a pulled container package."""
    entry = localdb.get(model)
    if entry and entry.get("self_contained"):
        m = _installed_manifest(entry)
        if m is None:
            raise _err(f"{model} is installed but its manifest is unreadable. "
                       f"Re-install it:  tt-model pull {model}")
        return m
    return _require_container(model)


def _deploy_plan(file: str):
    from . import deploy

    try:
        dep = deploy.load(file)
        manifests = {i.model: _deploy_manifest(i.model) for i in dep.instances}
        inventory = container.all_device_ids()
        # A deployment of bundles only needs no docker to see what is in use.
        claimed = container._claimed_devices(
            inventory, docker_optional=all(m.container is None for m in manifests.values()))
        if claimed is None:
            raise _err("could not tell which chips are in use (docker ps/inspect failed); refusing to plan")
        placements = deploy.plan(dep, manifests, inventory=inventory, claimed=claimed,
                                 boards=container.chip_boards(), port_free=container.port_is_free,
                                 free_hugepages=container.free_hugepages_1g(),
                                 ports_needed=container.port_span)
    except (deploy.DeployError, container.ContainerError) as e:
        raise _err(str(e))
    return dep, placements


def _plan_table(placements) -> None:
    cells = [["NAME", "MODEL", "PROFILE", "CHIPS", "ENDPOINT"]] + [
        [p.instance.name, p.instance.model, p.profile or "-", ",".join(map(str, p.chips)),
         f"http://127.0.0.1:{p.port}"] for p in placements]
    widths = [max(len(c[i]) for c in cells) for i in range(5)]
    for c in cells:
        console.raw("  " + "  ".join(v.ljust(w) for v, w in zip(c, widths)).rstrip())


@deploy_app.command("up")
def deploy_up(
    file: str = typer.Argument(..., help="Deployment file (YAML)."),
    print_only: bool = typer.Option(False, "--print", help="Show the placement and stop."),
    keep_going: bool = typer.Option(False, "--keep-going", help="Keep the instances that came up "
                                    "when another fails, stop the failed ones, exit 1 "
                                    "(default: stop them all)."),
) -> None:
    """Start every instance of a deployment, each on its own chips and port, and wait for all."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from . import container_cli

    dep, placements = _deploy_plan(file)
    _plan_table(placements)
    if print_only:
        return
    from .boot_progress import diagnose_boot, summarize

    started, failed, not_ready = [], [], []
    rolled_back = False
    try:
        for p in placements:
            try:
                if p.bundle:
                    _serve_self_contained(
                        localdb.get(p.instance.model), print_only=False, detach=True,
                        extra_args=[*p.instance.args, "--port", str(p.port)],
                        profile=p.profile or None, device_id=",".join(map(str, p.chips)),
                        instance=p.instance.name)
                    started.append(p)
                    continue
                container_cli.serve_container(
                    p.manifest, profile_name=p.profile, port=p.port, device_id=",".join(map(str, p.chips)),
                    instance=p.instance.name, detach=True, target=p.instance.model,
                    extra_args=p.instance.args, source=Path(p.instance.model).parent
                    if Path(p.instance.model).is_file() else container_cli.pull_dir(p.instance.model))
            except Exception as e:  # noqa: BLE001 - whatever stopped it, the rest is rolled back or kept
                why = "see above" if isinstance(e, (typer.Exit, click.exceptions.Exit)) else str(e)
                if not keep_going:
                    raise _err(f"{dep.name}: could not start {p.instance.name}: {why}") from e
                failed.append((p, f"could not start: {why}"))
                continue
            started.append(p)
        if started:
            # All at once: one instance that crashes is seen (and, without --keep-going, rolls the
            # deployment back) right away, not after another one's whole boot or timeout.
            timeout = container.ready_timeout_s()
            with console.step(f"waiting for {len(started)} instance(s) to be ready") as st, \
                    ThreadPoolExecutor(len(started)) as pool:
                try:
                    waits = {pool.submit(_deploy_wait, p, timeout): p for p in started}
                    for fut in as_completed(waits):
                        p, res = waits[fut], fut.result()
                        if res.ready:
                            continue
                        diag = diagnose_boot(res.tail, exited=res.exited, target=p.instance.model,
                                             noun="server" if p.bundle else "container")
                        failed.append((p, summarize(diag, res.tail)))
                        not_ready.append(p)
                        if not keep_going:
                            break
                except BaseException:
                    _deploy_rollback(started)   # before the pool joins: the waits end as the containers stop
                    rolled_back = True
                    raise
                if not_ready and not keep_going:
                    _deploy_rollback(started)
                    rolled_back = True
                if not_ready:
                    st.fail()
                    st.detail(f"{', '.join(p.instance.name for p in not_ready)} did not come up")
    except BaseException:  # a start error, or Ctrl-C while waiting: never leave half a deployment running
        if not rolled_back:
            _deploy_rollback(started)
        raise
    for p, why in failed:
        console.note(f"{p.instance.name}: {why}", marker="✗", style="error")
    if failed and not keep_going:
        if not rolled_back:
            _deploy_rollback(started)
        raise _err(f"{dep.name}: {', '.join(p.instance.name for p, _ in failed)} did not come up; "
                   "stopped the deployment (pass --keep-going to keep the instances that did)")
    _deploy_rollback(not_ready)   # --keep-going keeps what came up, not what is still booting or broken
    ready = [p for p in started if p not in not_ready]
    console.milestone(f"{dep.name}: {len(ready)} of {len(placements)} instance(s) ready")
    _plan_table(ready)
    if failed:
        raise _err(f"{dep.name}: {', '.join(p.instance.name for p, _ in failed)} did not come up and "
                   "were stopped; kept the rest (--keep-going)")


def _deploy_wait(p, timeout_s: int) -> "container.ReadyResult":
    """Wait for one started instance of a deployment to report ready."""
    if p.bundle:
        entry = localdb.get(p.instance.model)
        return _wait_ready_log(_serve_file(entry, p.instance.name, SERVE_LOG_FILE),
                               lambda: _bundle_server(entry, p.instance.name) is not None,
                               _bundle_launcher(p.manifest).ready_probe(p.manifest), timeout_s)
    from .launchers import launcher_for

    return container.wait_ready(p.container,
                                launcher_for(p.manifest.container.kind).ready_probe(p.manifest),
                                timeout_s=timeout_s)


def _deploy_rollback(started) -> None:
    """Stop what this deploy started, and remove the containers that already exited."""
    from . import container_cli

    for p in reversed(started):
        if p.bundle:
            _stop_self_contained(localdb.get(p.instance.model), p.instance.name)
            continue
        container_cli.stop_container(p.manifest, profile_name=p.profile, instance=p.instance.name)
        if container.container_exists(p.container) and not container.is_running(p.container):
            container.remove(p.container, force=True)


@deploy_app.command("down")
def deploy_down(file: str = typer.Argument(..., help="Deployment file (YAML).")) -> None:
    """Stop every instance of a deployment."""
    from . import container_cli, deploy

    try:
        dep = deploy.load(file)
        for inst in dep.instances:
            entry = localdb.get(inst.model)
            if entry and entry.get("self_contained"):
                _stop_self_contained(entry, inst.name)
                continue
            container_cli.stop_container(_require_container(inst.model), profile_name=inst.profile,
                                         instance=inst.name)
    except (deploy.DeployError, container_cli.ContainerCliError, container.ContainerError) as e:
        raise _err(str(e))


@deploy_app.command("status")
def deploy_status(file: str = typer.Argument(..., help="Deployment file (YAML).")) -> None:
    """Show which instances of a deployment are running, with their chips and endpoints."""
    from . import container_cli, deploy

    try:
        dep = deploy.load(file)
        # by container name (model, profile and instance), as `deploy down` stops them: an instance
        # name alone could match another deployment's server, or one started by hand with --name
        # (a bundle instance by its install and instance name)
        wanted = {}
        for i in dep.instances:
            m = _deploy_manifest(i.model)
            if m.container is None:
                wanted[("bundle", i.model, i.name)] = i.name
                continue
            wanted[container.container_name(m, m.container.resolve_profile(i.profile), i.name)] = i.name
    except (deploy.DeployError, container_cli.ContainerCliError, container.ContainerError, ValueError) as e:
        raise _err(str(e))

    def key(r):
        return ("bundle", r["repo"], r["instance"]) if r.get("kind") == "bundle" else r["name"]

    rows = [r for r in _running_servers() if key(r) in wanted]
    running = {wanted[key(r)] for r in rows}
    for r in rows:
        console.raw(f"  ✓ {r['instance']:<16} {r['repo']}  chips {r['chips'] or '-'}  {r['url'] or '-'}")
    for n in sorted(set(wanted.values()) - running):
        console.raw(f"  ○ {n:<16} not running")


def main() -> None:
    """Console-script entry point. Both ``tt-model`` and the legacy ``tt-kernel`` name map here;
    invoking via the old name still works but prints a one-line deprecation note to stderr."""
    if compat.invoked_as_legacy():
        typer.secho(
            "note: `tt-kernel` has been renamed to `tt-model`; the old command still works "
            "but is deprecated — please switch to `tt-model`.",
            fg=typer.colors.YELLOW, err=True,
        )
    app()


if __name__ == "__main__":
    main()
