# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The bundle manifest — the correctness core of tt-model.

Every shippable bundle carries its own venv (the "wall" between models) and needs only a TT
card + firmware on the box. Two schemas are supported:

- **v5 "fat"** (``bundled``): the platform artifacts the author built — *their* ttnn wheel
  (custom kernels compiled in), an empty-target vLLM wheel, the plugin wheel, and the modified
  metal tree — are embedded in the bundle and installed into a fresh venv.
- **v6 "thin"** (``deps``): the venv is built from pip dependency pins (stock ttnn)
  plus bundled wheels (the vLLM plugin + generic_op), with an empty-target vLLM build step.

Both render the same plugin-owned ``vllm_metadata.json`` (``EXTRA_MODELS_DIR`` contract) from
the shared ``entrypoint`` / ``mesh`` / ``resources`` / ``capabilities`` / ``weights`` blocks, and
both gate compatibility only on ``arch`` (fatal) + ``device_count`` (forceable): the engine that
runs is the venv's, not the host's, so no host tt-metal/version check applies.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_serializer

# Current authored schema. ``stage_package`` writes "5" and ``stage_thin_package`` writes "6";
# this is only the default for a bare ``Manifest(...)``.
SCHEMA_VERSION = "5"

# Every schema version this tt-model can read. v5 is the self-contained ("fat") schema (embedded
# platform wheels); v6 is the "thin" schema (pip-dep venv). Legacy v3 (kernel-cache/dispatch) and
# v4 (host-provisioned vLLM) are no longer supported — a bundle on any other version is refused
# outright; re-publish it with a current tt-model.
#
# v5.1 is the CONTAINER schema: the platform ships as an OCI image rather than as a venv (see
# ``container``), so the consumer needs only Docker + a TT card. It is numbered as a POINT
# release of v5 because it is the same promise — a package needing no host tt-metal — by a
# stronger mechanism, which is what left the whole number free for v6 "thin".
CONTAINER_SCHEMA = "5.1"
SUPPORTED_SCHEMAS = frozenset({"5", "5.1", "6"})


class Producer(BaseModel):
    tt_kernel_version: str
    created_at: str
    hostname: Optional[str] = None


class WeightsRef(BaseModel):
    """Where to fetch model weights from the Hub.

    The single, actionable record of which model a bundle targets: a normal HF model
    repo, downloaded separately from the bundle (skippable with ``--no-weights``).
    """

    # Aliased ``repo`` in JSON so a manifest can write the natural ``"weights": {"repo": ...}``
    # while the field stays ``repo_id`` everywhere in code.
    repo_id: str = Field(alias="repo")
    revision: Optional[str] = None
    allow_patterns: Optional[List[str]] = None
    ignore_patterns: Optional[List[str]] = None
    repo_type: str = "model"

    model_config = {"populate_by_name": True}


class WheelArtifact(BaseModel):
    """One platform wheel shipped inside a self-contained (v5) bundle.

    ``path`` is relative to the bundle repo root (e.g. ``wheels/ttnn-0.75.0-cp312-cp312-linux_x86_64.whl``)
    and is git-LFS tracked. The wheel-compatibility tags are parsed from the filename so ``pull``
    can refuse an install on an interpreter/platform the wheel was not built for — the wheels are
    the author's build (cp312/linux_x86_64), not universal.
    """

    path: str
    sha256: str
    size: int = 0
    python_tag: Optional[str] = None  # e.g. "cp312"
    abi_tag: Optional[str] = None  # e.g. "cp312"
    platform_tag: Optional[str] = None  # e.g. "linux_x86_64"


class BundledPlatform(BaseModel):
    """The self-contained ("fat") platform shipped INSIDE a v5 bundle.

    These are the actual artifacts the author built on their box — *their* ttnn wheel (custom
    C++/LLK kernels already compiled in), the empty-target base vLLM wheel, and the vLLM plugin
    wheel — embedded in the bundle via git-LFS and installed into a fresh venv by ``install_script``.
    This is what makes a package "package what's on your box": a consumer needs only a TT card +
    firmware, not a pre-provisioned tt-metal/vLLM stack. ``metal_dir`` is the author's modified
    tt-metal-community tree (the ttnn *Python* building blocks + model code), embedded alongside.
    """

    ttnn_wheel: Optional[WheelArtifact] = None
    vllm_wheel: Optional[WheelArtifact] = None
    plugin_wheel: Optional[WheelArtifact] = None
    extra_wheels: List[WheelArtifact] = Field(default_factory=list)
    metal_dir: Optional[str] = None  # embedded metal-community tree path, e.g. "metal"
    python: Optional[str] = None  # pinned interpreter (major.minor, e.g. "3.12") uv provisions
    deps_vendored: bool = False  # True => the full dependency closure is vendored in wheels/ (offline install)
    requirements: Optional[str] = None  # requirements.txt path within the bundle
    install_script: Optional[str] = None  # e.g. "install.sh"
    run_script: Optional[str] = None  # e.g. "run.sh"
    firmware_min: Optional[str] = None  # minimum card firmware/driver version, informational
    vllm_overrides: Optional[str] = None  # bundle-relative override file (opencv/numpy pins)
    # applied when installing vLLM's own deps — ttnn needs numpy<2, vLLM's requirements want
    # opencv-python-headless>=4.13 (numpy>=2 only); see packaging._VLLM_OVERRIDES_TEMPLATE. Set
    # whenever vllm_wheel is present — mirrors Deps.vllm.overrides on the v6 thin schema.

    @property
    def wheels(self) -> List[WheelArtifact]:
        """All shipped wheels in install order (platform runtime first, then plugin, then extras)."""
        ordered = [self.ttnn_wheel, self.vllm_wheel, self.plugin_wheel, *self.extra_wheels]
        return [w for w in ordered if w is not None]


class Vllm(BaseModel):
    """How a v6 thin bundle installs vLLM core for the ``vllm-tt-plugin``.

    vLLM is **not** a plain pip pin. It must be **stock upstream vLLM built with
    ``VLLM_TARGET_DEVICE=empty``** — NOT the CUDA ``vllm`` wheel on PyPI — because the ``tt``
    platform is supplied by the ``vllm-tt-plugin`` at runtime (out-of-tree platform plugin). This
    mirrors the plugin's own ``docs/install-vllm-tt.sh``: install vLLM's *common* deps under a TT
    **override set** first (so ttnn's ``numpy<2`` is not bumped to numpy 2 by opencv), then install
    vLLM itself with ``--no-deps`` — either built from source (``--no-binary vllm``) or from a
    prebuilt empty-target wheel. See tenstorrent/vllm-tt-plugin.

    The plugin wheel itself and any ``generic_op`` wheels ride in ``Deps.wheels`` (installed by path
    AFTER vLLM). ``VLLM_TARGET_DEVICE`` is a *build-time* variable only — it is never set at serve.
    """

    version: str = "0.25.1"          # upstream vllm-project/vllm tag (empty-target build)
    target_device: str = "empty"     # VLLM_TARGET_DEVICE at build; the plugin provides `tt` at runtime
    overrides: Optional[str] = None  # bundle-relative override file (opencv/numpy pins) applied to common.txt
    # bundle-relative pinned copy of vLLM's requirements/common.txt; None => fetch it from the pinned tag
    common_requirements: Optional[str] = None
    # bundle-relative PREBUILT empty-target vLLM wheel (stock vLLM built empty, NOT the fork). When set,
    # install it with --no-deps instead of building from source — a hermetic, faster install.
    wheel: Optional[str] = None


# Every value ``Deps.kind`` accepts. Kept as a single source of truth so the CLI (fail-fast, a
# clean error before any staging work happens) and ``stage_thin_package``/``render_run_sh``
# (defense-in-depth for callers that build a ``Deps`` directly) validate against the same list.
THIN_KINDS = ("vllm", "tt-dit-server")

# A thin kind's task when the author states none (as the container launchers' DEFAULT_PIPELINE_TAG).
# A tt-dit-server app's API is its author's own, so it has no default.
THIN_DEFAULT_PIPELINE_TAG: Dict[str, Optional[str]] = {"vllm": "text-generation"}

# A Hub task id's shape ("text-to-image"); not a closed list, since the Hub adds tasks.
_PIPELINE_TAG_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def thin_default_pipeline_tag(kind: str) -> Optional[str]:
    """The task a thin bundle of ``kind`` serves when its card states none, or None."""
    return THIN_DEFAULT_PIPELINE_TAG.get(kind)


def check_pipeline_tag(tag: str) -> str:
    """``tag`` normalised (trimmed, lowercased), or ValueError when it is not a Hub task id."""
    norm = tag.strip().lower()
    if not _PIPELINE_TAG_RE.fullmatch(norm):
        raise ValueError(
            f"pipeline_tag {tag!r} is not a Hugging Face task id — use the Hub's form, "
            "e.g. text-generation, text-to-image, text-to-speech."
        )
    return norm


class Deps(BaseModel):
    """v6 "thin" bundle: the per-model venv is built from pip dependency pins + bundled wheels,
    not from embedded platform wheels (see issue #29).

    ``requirements`` (a file shipped in the bundle) lists the pins — stock ``ttnn``
    from PyPI and the model's own dependencies. ``wheels_dir`` is a bundle folder of shipped wheels
    added to the install via ``--find-links``: ``wheels`` (the ``vllm-tt-plugin`` and the model's
    ``generic_op`` custom-op wheel) and ``models_wheels`` are installed BY PATH. The latter holds
    model-library wheels whose exact bytes are part of the qualified bundle. ``vllm`` describes
    the separate
    empty-target vLLM install step (see ``Vllm``) — vLLM is NOT in ``requirements`` or ``wheels``
    because it needs its own ordered build. ``model_dir`` is where ``model.py`` lives (added to
    PYTHONPATH at serve). ``extra_code_dir`` ships a tree of hand-written pure-Python model ops
    alongside ``model.py`` and is also put on PYTHONPATH (issue #127); ``verify`` holds install-time
    ``python -c`` sanity checks. SFPI and firmware are external, box-managed deps — never in here.

    ``custom_ops`` is METADATA, not an install list: at package time the tool records which of the
    shipped ``generic_op`` wheels ``model.py`` actually imports, so a reader (catalog, provenance)
    can see the model's custom ops without the author hand-maintaining a list. The wheels still
    ship and install via ``wheels`` exactly as before — ``custom_ops`` is a derived, labeled subset
    and never drives installation.

    ``kind`` picks the serving front end ``render_run_sh`` puts in ``run.sh``, mirroring the v5.1
    container schema's ``ContainerSpec.kind`` (see ``launchers.py``) so an author who has already
    published a ``tt-dit-server`` container recognizes the same term here. ``"vllm"`` (the
    default, and the only kind this schema supported before this field existed) serves
    ``vllm.entrypoints.openai.api_server`` and expects ``Manifest.entrypoint`` +
    (optionally) ``vllm``. ``"tt-dit-server"`` serves ``app`` directly with ``uvicorn`` instead —
    no vLLM engine, no ``entrypoint``/``vllm_metadata.json`` — for a model with no tokens/KV-cache/
    continuous batching (diffusion, vision-language-action, ...), matching what the same-named
    container kind already does. See issue #29 and ``docs/thin_packages.md`` for the design note
    this follows.
    """

    python: Optional[str] = None            # pinned interpreter (major.minor), uv provisions
    requirements: str = "requirements.txt"  # pip pins from an index: ttnn and the model's deps
    # Bundle-relative wheels installed BY PATH (things not on a pinnable index): the ``vllm-tt-plugin``
    # and any ``generic_op`` custom-op wheel. Installed AFTER vLLM (see ``vllm``).
    wheels: List[str] = Field(default_factory=list)
    wheels_dir: Optional[str] = None         # bundle dir holding those wheels -> also on --find-links
    # Bundle-relative model-library wheels installed by path with the requirements transaction.
    models_wheels: List[str] = Field(default_factory=list)
    # Bundle-relative paths of the shipped custom-op (``generic_op``) wheels that ``model.py``
    # imports. Auto-derived at package time (see packaging.stage_thin_package) — METADATA only,
    # for discovery/provenance. A subset of ``wheels``; it never drives installation.
    custom_ops: List[str] = Field(default_factory=list)
    # Named launch variants (see ``ThinProfile``); run.sh picks one from ``TT_MODEL_PROFILE``.
    # Empty => the bundle has one launch config, exactly as before this field existed.
    serve_profiles: List["ThinProfile"] = Field(default_factory=list)
    default_profile: Optional[str] = None    # None => the first profile
    # vLLM core install (empty-target, for the plugin). None => bundle serves no vLLM (non-vLLM model).
    vllm: Optional["Vllm"] = None
    model_dir: str = "."                     # where model.py lives (bundle root), added to PYTHONPATH
    # A bundle-relative directory of hand-written, pure-Python model ops that ride WITH the bundle
    # (issue #127) — custom attention/decode/vision code that composes stock ttnn ops but isn't in
    # ttnn/tt-metal/tt_transformers. Staged and added to PYTHONPATH ahead of model_dir at serve, so
    # `import <pkg>` resolves. NOT for new C++ ttnn ops or a forked build — that stays v5/v5.1.
    extra_code_dir: Optional[str] = None
    # Python statements run (as `python -c`) at the end of install.sh, after the venv is built — the
    # v6 analog of the container schema's `verify`. Use to sanity-import the shipped code and assert
    # the ttnn version it was validated against (the installed ttnn is only known post-install).
    verify: List[str] = Field(default_factory=list)
    kind: str = "vllm"                       # one of THIN_KINDS (see class docstring)
    # The ASGI entrypoint ("module:attribute") a "tt-dit-server" kind serves with uvicorn — the v6
    # analog of ContainerSpec.runtime["app"]. Unused (must be None) for kind="vllm".
    app: Optional[str] = None
    # The v6 analog of ContainerSpec.card. None means "cannot tell", not "no task".
    card: Optional["CardSpec"] = None

    @model_serializer(mode="wrap")
    def _omit_empty_fields(self, handler):
        """Leave ``custom_ops`` / ``card`` out when empty so a bundle carries no stray field."""
        data = handler(self)
        if not self.custom_ops:
            data.pop("custom_ops", None)
        if self.card is None:
            data.pop("card", None)
        return data


class ThinProfile(BaseModel):
    """A named launch variant of a v6 thin bundle: the same install, another chip count/mesh/env/args.

    Unset fields inherit the bundle's values. ``env`` and ``tt_additional_config`` merge over the
    bundle's (the profile wins on a shared key); ``extra_args`` replaces ``resources.extra_args``
    (``[]`` drops them). ``fabric`` defaults to the bundle's ``mesh.fabric``, except that a 1-chip
    profile runs fabric-off. The engine settings mirror ``package-thin``'s flags of the same name.
    """

    name: str
    description: Optional[str] = None
    device_count: Optional[int] = None
    mesh: Optional[str] = None               # topology, e.g. "1x1" (the bundle's --mesh)
    fabric: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    extra_args: Optional[List[str]] = None
    max_model_len: Optional[int] = None
    max_num_seqs: Optional[int] = None
    block_size: Optional[int] = None
    trace_region_bytes: Optional[int] = None
    tool_parser: Optional[str] = None
    reasoning_parser: Optional[str] = None
    tt_additional_config: Optional[Dict[str, object]] = None

    def engine_settings(self) -> Dict[str, object]:
        """The engine settings this profile sets itself, in declaration order."""
        return {k: v for k in THIN_PROFILE_ENGINE_FIELDS if (v := getattr(self, k)) is not None}


# The vLLM engine settings a ThinProfile can override (run.sh renders them only for kind "vllm").
THIN_PROFILE_ENGINE_FIELDS = ("max_model_len", "max_num_seqs", "block_size", "trace_region_bytes",
                              "tool_parser", "reasoning_parser", "tt_additional_config")
# --additional-config {"tt": ...} keys owned by a first-class field (mesh fabric, trace_region_bytes).
TT_CONFIG_RESERVED = ("fabric_config", "trace_region_size")


# A profile name is a bare word: run.sh matches it in a `case` and `serve --profile` takes it.
_PROFILE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_GRID_RE = re.compile(r"(\d+)[xX](\d+)")


def check_thin_profiles(
    profiles: List[ThinProfile], default: Optional[str], *, kind: str, device_count: int,
    mesh: Optional["Mesh"],
) -> None:
    """Raise ValueError when a v6 bundle's serve profiles cannot all be launched as declared."""
    if default is not None and not profiles:
        raise ValueError("a default profile needs serve profiles to choose from")
    names = [p.name for p in profiles]
    for n in names:
        if not _PROFILE_NAME_RE.fullmatch(n):
            raise ValueError(f"profile name {n!r} must be letters, digits, '.', '_' or '-'")
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate profile name(s): {', '.join(dupes)}")
    if default is not None and default not in names:
        raise ValueError(f"default profile {default!r} is not one of: {', '.join(names)}")
    for p in profiles:
        count = p.device_count if p.device_count is not None else device_count
        if count < 1:
            raise ValueError(f"profile {p.name!r}: device_count must be at least 1")
        topology = p.mesh if p.mesh is not None else (mesh.topology if mesh else None)
        grid = _GRID_RE.fullmatch(topology or "")
        if grid and int(grid[1]) * int(grid[2]) != count:
            where = "" if p.mesh is not None else " (inherited from the bundle; set the profile's mesh)"
            raise ValueError(f"profile {p.name!r}: mesh {topology}{where} is "
                             f"{int(grid[1]) * int(grid[2])} chip(s) but device_count is {count}")
        if kind == "tt-dit-server" and p.extra_args:
            raise ValueError(f"profile {p.name!r}: kind tt-dit-server serves its app with uvicorn "
                             "and takes no extra_args")
        _check_profile_engine_settings(p, kind)


def _check_profile_engine_settings(p: ThinProfile, kind: str) -> None:
    """Raise ValueError when a profile's engine settings could not be rendered as declared."""
    settings = p.engine_settings()
    if settings and kind == "tt-dit-server":
        raise ValueError(f"profile {p.name!r}: kind {kind} serves its app with uvicorn and takes "
                         f"no engine settings ({', '.join(settings)})")
    for k in ("max_model_len", "max_num_seqs", "block_size", "trace_region_bytes"):
        if k in settings and settings[k] < 1:
            raise ValueError(f"profile {p.name!r}: {k} must be at least 1")
    for k in ("tool_parser", "reasoning_parser"):
        if k in settings and not settings[k].strip():
            raise ValueError(f"profile {p.name!r}: {k} is empty")
    reserved = sorted(set(TT_CONFIG_RESERVED).intersection(p.tt_additional_config or {}))
    if reserved:
        raise ValueError(f"profile {p.name!r}: tt_additional_config cannot set reserved field(s) "
                         f"{', '.join(reserved)}; use the profile's fabric or trace_region_bytes")


class Mesh(BaseModel):
    """Device topology the model was authored for.

    Structured (rather than buried in an opaque launch command's env) so the launch renderer
    can compose ``MESH_DEVICE``/fabric env and so search can reason about topology.
    """

    devices: int = 1
    topology: Optional[str] = None  # e.g. "1x4"
    fabric: Optional[str] = None  # e.g. "FABRIC_1D_RING"


class Entrypoint(BaseModel):
    """How the vLLM plugin loads the model.

    Maps directly onto the plugin-owned ``vllm_metadata.json``: ``cls`` -> ``main_class``
    (``"module:Class"``) and ``arch_name`` -> ``arch`` (the HF ``architectures`` name the
    plugin registers under its ``TT`` prefix). Aliased as ``class`` in JSON (a Python keyword).
    """

    cls: str = Field(alias="class")
    arch_name: str

    model_config = {"populate_by_name": True}


class Resources(BaseModel):
    """Structured launch knobs the renderer turns into vLLM args.

    Declarative-with-escape-hatch: the common knobs are structured so tt-model can validate
    and search on them, while ``command_override`` / ``extra_args`` let an author bypass or
    extend composition without waiting for a new field per vLLM flag.
    """

    max_model_len: Optional[int] = None
    max_num_seqs: Optional[int] = None
    block_size: Optional[int] = None
    trace_region_bytes: Optional[int] = None
    # Additional values for vLLM's ``--additional-config {"tt": ...}`` payload. Fabric and
    # trace-region size remain first-class fields above; the renderer overlays those canonical
    # values onto this mapping so an escape hatch cannot silently contradict the manifest.
    tt_additional_config: Dict[str, object] = Field(default_factory=dict)
    # Escape hatches (see docstring): raw args appended after the composed ones, or a full
    # argv that replaces composition entirely (per machine key, or "default").
    extra_args: List[str] = Field(default_factory=list)
    command_override: Dict[str, List[str]] = Field(default_factory=dict)


class Capabilities(BaseModel):
    """Serving capabilities the model exposes (rendered into vLLM args + repo tags)."""

    tool_parser: Optional[str] = None
    reasoning_parser: Optional[str] = None


class ContainerCapabilities(Capabilities):
    """``Capabilities`` with typos made fatal, for the container path only.

    The base model stays permissive because v3/v4/v5 bundles are already published and an
    unknown key must not retroactively make one unreadable. A v5.1 manifest is authored by
    hand in YAML, where a silently-ignored ``tool_praser:`` means the model ships without
    tool calling and nobody finds out until a client's tool call comes back as prose — so
    here the typo is refused at load.
    """

    model_config = ConfigDict(extra="forbid")


class ImageRef(BaseModel):
    """Where the container image lives — the registry is pluggable.

    ``registry="hf"`` (the default) means the image travels *inside the model repo* as an
    exploded OCI layout under ``image/``: one identity, one auth, one visibility gate for
    code + image + weights, and xet dedupes layers across models built on the same tt-metal
    commit. tt-model-manager can fetch the artifact and run it with docker.

    Any other value is an OCI registry namespace (e.g. ``ghcr.io/tenstorrent``), in which case
    the repo carries only a pointer and the image is fetched with ``docker pull``. That variant
    is what makes the image consumable by k8s/CI and by those not using tt-model-manager.
    """

    registry: str = "hf"  # "hf" => blobs under image/ in this repo; else an OCI namespace
    repository: Optional[str] = None  # for a real registry: the name under it, e.g. "laguna"
    tag: str  # the image tag, e.g. "tt-model/laguna:a1b2c3d4e"
    digest: Optional[str] = None  # sha256:… of the image manifest, when known

    @property
    def is_hub_hosted(self) -> bool:
        return self.registry == "hf"

    @property
    def pull_ref(self) -> Optional[str]:
        """The ``docker pull`` reference, or None when the image rides in the repo."""
        if self.is_hub_hosted:
            return None
        name = self.repository or self.tag.split("/")[-1].split(":")[0]
        ref = f"{self.registry.rstrip('/')}/{name}"
        return f"{ref}@{self.digest}" if self.digest else f"{ref}:{self.tag.split(':')[-1]}"


# Default host port when neither the user (--port) nor the manifest names one. High and
# out of the way: 8000 collides with half the dev tools on a shared box. When it too is
# busy, serve walks upward (20001, 20002, ...) instead of failing — see
# container.pick_free_port.
DEFAULT_PORT = 20000

# Env var carrying the manifest's pinned weights revision to a server that is NOT vLLM.
# vLLM takes the pin as `--revision`/`--tokenizer-revision`; every other serving front end
# downloads its own weights and has nowhere to learn the pin from but the environment. One
# name for every bundle shape, so a model's server reads the same variable whether it
# arrives as a v6 thin bundle (packaging.render_run_sh) or a v5.1 container
# (launchers, the non-vLLM kinds).
WEIGHTS_REVISION_ENV = "TT_MODEL_WEIGHTS_REVISION"
# Env var carrying `auxiliary_weights` to every server kind: comma-separated `repo@rev`
# (bare `repo` when unpinned), in declaration order. Same name the v6 run.sh reads.
AUXILIARY_WEIGHTS_ENV = "TT_AUXILIARY_WEIGHTS"


class ServeSettings(BaseModel):
    """Launch settings for a container package.

    ``serve`` holds the defaults every profile inherits; each entry of ``serve_profiles``
    deep-merges over them (dicts merge, everything else overrides wholesale).
    """

    # Reject unknown keys so a serve-field typo (e.g. ``server_timout``) fails at load
    # instead of being silently dropped — the whole point of front-loaded validation. The
    # opaque escape hatches (``additional_config``/``args``/``env``) are declared fields, so
    # this only forbids misspelled top-level keys. (Matches ``ContainerCapabilities``.)
    model_config = ConfigDict(extra="forbid")

    hardware: Optional[str] = None  # device target label: p150, p150x2, p150x4 ...
    mesh_device: Optional[str] = None  # verbatim plugin string: "P150x4", "(1, 4)" ...
    port: Optional[int] = None
    max_model_len: Optional[int] = None
    max_num_seqs: Optional[int] = None  # REQUIRED after merge: the TT backend's default fails
    block_size: Optional[int] = None  # REQUIRED after merge: the TT backend's default fails
    server_timeout: Optional[int] = None

    # Tool-calling / reasoning parsers. Same block, same field names, same rendering rules
    # as the v5/v6 ``run.sh`` (see ``packaging.render_run_sh``): ``tool_parser`` emits
    # ``--enable-auto-tool-choice --tool-call-parser X`` because vLLM hard-errors on the
    # latter without the former, and ``reasoning_parser`` keeps its underscore on purpose.
    # Mergeable like everything else: declare it once under ``serve:``, override per profile.
    capabilities: Optional[ContainerCapabilities] = None

    # Escape hatch for launcher settings that have no first-class field. Prefer a named
    # field when one exists — this dict is passed through opaquely and cannot be validated.
    additional_config: Dict[str, object] = Field(default_factory=dict)
    args: List[object] = Field(default_factory=list)  # str | [str, str] pairs
    env: Dict[str, str] = Field(default_factory=dict)

    def flat_args(self) -> List[str]:
        """Flatten ``[--flag, [--opt, value]]`` into a single argv fragment."""
        out: List[str] = []
        for a in self.args:
            if isinstance(a, list):
                out.extend(str(x) for x in a)
            else:
                out.append(str(a))
        return out


class ServeProfile(ServeSettings):
    """A named, launchable configuration.

    ONE image serves ALL of a model's profiles — kernels are JIT-compiled against whatever
    mesh is opened at launch, so a device target (p150x2 vs p150x4) and a deployment shape
    (latency vs capacity) are both just launch arguments, not separate builds.
    """

    name: str
    description: Optional[str] = None


class LicenseSpec(BaseModel):
    """What the weights may be used for — the standard HF model-card license fields.

    Not tt-model's own licence: the terms come with the weights (and sometimes with
    vendored upstream code), and a reader has to know them before they pull 100 GB.
    Rendered into the card's frontmatter under the names the Hub itself indexes, so
    ``huggingface_hub``'s ``ModelInfo`` surfaces them without anyone parsing markdown.
    """

    id: str  # an SPDX id, or "other"
    name: Optional[str] = None  # required when `id` is "other" — what to call it
    link: Optional[str] = None  # where the terms actually are


class CardSpec(BaseModel):
    """Author-written model-card prose, carried onto the wire.

    Permissive (no ``extra="forbid"``) for the same reason :class:`Capabilities` is: a
    wire manifest written by a NEWER tt-model must stay readable by an older one, and a
    card section it does not know how to render is not a reason to refuse a bundle. The
    authoring side (``container_manifest.CardSettings``) forbids extras, so a typo in a
    hand-written YAML is still caught where it can be fixed.

    Present on the wire so `publish` can check a pushed bundle's card without the
    author's ``tt-model.yaml``, which never leaves their machine.
    """

    description: Optional[str] = None
    attribution: Optional[str] = None
    prerequisites: Optional[str] = None
    quickstart: Optional[str] = None
    architecture: Optional[str] = None
    status: Optional[str] = None
    intended_use: Optional[str] = None
    out_of_scope_use: Optional[str] = None
    usage: Optional[str] = None
    performance: Optional[str] = None
    limitations: Optional[str] = None
    risks: Optional[str] = None
    licensing: Optional[str] = None
    related: Optional[str] = None
    license: Optional[LicenseSpec] = None
    pipeline_tag: Optional[str] = None
    base_model: Optional[List[str]] = None
    summary: Optional[str] = None


class ContainerSpec(BaseModel):
    """The v5.1 block: the model's platform as an OCI image plus how to launch it.

    Present <=> this is a container package. Absent for every v3/v4/v5 bundle, which is
    what keeps those paths byte-for-byte unaffected.
    """

    image: ImageRef
    # Matches the authoring default. NOT plain "vllm": that is neither of the supported
    # kinds, so a wire manifest omitting the field would fail with "unsupported kind".
    kind: str = "vllm-plugin"
    runtime: Dict[str, object] = Field(default_factory=dict)  # shape is kind-specific
    serve: ServeSettings = Field(default_factory=ServeSettings)
    serve_profiles: List[ServeProfile] = Field(default_factory=list)
    default_profile: Optional[str] = None
    code_dir: Optional[str] = None  # browsable copy of what is inside the image, e.g. "code"
    verify: List[str] = Field(default_factory=list)  # build-time assertions run in the image
    built: Dict[str, object] = Field(default_factory=dict)  # pinned provenance from `package`
    # None for a bundle published before cards were carried on the wire — callers must
    # treat that as "cannot tell", never as "the author wrote nothing".
    card: Optional[CardSpec] = None

    def profile_names(self) -> List[str]:
        return [p.name for p in self.serve_profiles]

    def resolved_default(self) -> str:
        if self.default_profile:
            return self.default_profile
        if not self.serve_profiles:
            raise ValueError(
                "this container package declares no serve profiles — it was published by "
                "a tt-model that could not render them, or the manifest was hand-edited"
            )
        return self.serve_profiles[0].name

    def resolve_profile(self, name: Optional[str] = None) -> ServeProfile:
        """The fully merged profile: ``serve`` defaults with the named profile on top."""
        wanted = name or self.resolved_default()
        for p in self.serve_profiles:
            if p.name == wanted:
                merged = _deep_merge(
                    self.serve.model_dump(exclude_none=True),
                    p.model_dump(exclude_none=True),
                )
                return ServeProfile.model_validate(merged)
        raise ValueError(
            f"no serve profile named {wanted!r}; available: {', '.join(self.profile_names())}"
        )


def _deep_merge(base: Dict[str, object], over: Dict[str, object]) -> Dict[str, object]:
    """Merge ``over`` onto ``base``: dicts recurse, everything else overrides wholesale.

    Empty values in ``over`` do not erase a set default — a profile that omits ``args``
    inherits the ``serve:`` args rather than blanking them.
    """
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None and v != [] and v != {}:
            out[k] = v
    return out


class Manifest(BaseModel):
    """Root document of a bundle (``tt_kernel_manifest.json``).

    Always self-contained: exactly one of ``bundled`` (v5 fat) or ``deps`` (v6 thin) is set, and
    the bundle carries/builds its own venv. The ``entrypoint`` / ``mesh`` / ``resources`` /
    ``capabilities`` / ``weights`` blocks feed the plugin-owned ``vllm_metadata.json`` at serve.
    """

    schema_version: str = SCHEMA_VERSION
    name: str
    # The producer's tt-metal/ttnn version at package time, stamped for provenance. Informational
    # only — a self-contained bundle runs the engine from its own venv, so this is never gated.
    tt_metal_version: str
    arch: str  # blackhole | wormhole_b0 | ...
    device_count: int = 1
    producer: Producer
    weights: Optional[WeightsRef] = None
    # Additional checkpoints required by the runtime (for example speculative-decoding
    # drafter weights). They share the host HF cache with the primary weights and remain
    # pointers: no model weights are embedded in the bundle or OCI image.
    auxiliary_weights: List[WeightsRef] = Field(default_factory=list)

    @property
    def weight_refs(self) -> List[WeightsRef]:
        """Every checkpoint the runtime needs, primary first and then auxiliaries."""
        return ([self.weights] if self.weights is not None else []) + list(self.auxiliary_weights)

    @property
    def thin_profiles(self) -> List[ThinProfile]:
        """A v6 bundle's serve profiles (empty for every other bundle, and for one with none)."""
        return list(self.deps.serve_profiles) if self.deps is not None else []

    def default_thin_profile(self) -> Optional[str]:
        """The profile run.sh launches when none is asked for, or None without profiles."""
        if not self.thin_profiles:
            return None
        return self.deps.default_profile or self.thin_profiles[0].name

    def with_thin_profile(self, name: str) -> "Manifest":
        """This manifest with profile ``name`` applied, as a profile-less bundle that launches it."""
        profile = next((p for p in self.thin_profiles if p.name == name), None)
        if profile is None:
            names = ", ".join(p.name for p in self.thin_profiles) or "none"
            raise ValueError(f"no serve profile named {name!r}; this bundle has: {names}")
        count = profile.device_count if profile.device_count is not None else self.device_count
        base = self.mesh
        topology = profile.mesh if profile.mesh is not None else (base.topology if base else None)
        fabric = profile.fabric if profile.fabric is not None else (
            base.fabric if base and count > 1 else None)
        mesh = Mesh(devices=count, topology=topology, fabric=fabric) \
            if (base is not None or topology or fabric) else None
        resources = self.resources
        res_update: Dict[str, object] = {
            k: getattr(profile, k) for k in ("max_model_len", "max_num_seqs", "block_size",
                                             "trace_region_bytes")
            if getattr(profile, k) is not None}
        if profile.extra_args is not None:
            res_update["extra_args"] = list(profile.extra_args)
        if profile.tt_additional_config is not None:
            res_update["tt_additional_config"] = {
                **(resources.tt_additional_config if resources else {}),
                **profile.tt_additional_config}
        if res_update:
            resources = (resources or Resources()).model_copy(update=res_update)
        capabilities = self.capabilities
        cap_update = {k: getattr(profile, k) for k in ("tool_parser", "reasoning_parser")
                      if getattr(profile, k) is not None}
        if cap_update:
            capabilities = (capabilities or Capabilities()).model_copy(update=cap_update)
        return self.model_copy(update={
            "device_count": count, "mesh": mesh, "resources": resources,
            "capabilities": capabilities,
            "env": {**self.env, **(profile.env or {})},
            "deps": self.deps.model_copy(update={"serve_profiles": [], "default_profile": None}),
        })

    @model_serializer(mode="wrap")
    def _omit_absent_profiles(self, handler):
        """Keep a bundle without serve profiles byte-identical; drop a profile's unset fields."""
        data = handler(self)
        deps = data.get("deps")
        if isinstance(deps, dict):
            if not deps.get("serve_profiles"):
                deps.pop("serve_profiles", None)
            else:
                deps["serve_profiles"] = [{k: v for k, v in p.items() if v is not None}
                                          for p in deps["serve_profiles"]]
            if deps.get("default_profile") is None:
                deps.pop("default_profile", None)
        return data

    # Shared serving blocks — rendered into the plugin-owned vllm_metadata.json at pull/serve.
    mesh: Optional[Mesh] = None
    entrypoint: Optional[Entrypoint] = None
    resources: Optional[Resources] = None
    capabilities: Optional[Capabilities] = None
    # Extra process env for serving, overlaid on the rendered launch env.
    env: Dict[str, str] = Field(default_factory=dict)

    # --- v5 self-contained ("fat") block --------------------------------------------------------
    # The platform artifacts shipped inside the bundle; pull installs these wheels into a fresh venv.
    bundled: Optional[BundledPlatform] = None

    # --- v6 "thin" block (issue #29) ------------------------------------------------------------
    # The per-model venv is built from pip dependency pins + bundled wheels (no embedded platform
    # wheels, no metal tree). SFPI is an external box dep.
    deps: Optional[Deps] = None

    @property
    def is_self_contained(self) -> bool:
        """True for a v5 bundle that ships its own platform wheels (needs no host tt-metal/vLLM)."""
        return self.bundled is not None and bool(self.bundled.wheels)

    # --- v5.1 container block (optional; absent => v5 fat or v6 thin) ---------------------------
    # The platform as an OCI image rather than a venv. When present, pull loads the image into
    # docker and serve runs it: the host needs Docker + a TT card and nothing else.
    container: Optional[ContainerSpec] = None

    @property
    def is_container(self) -> bool:
        """True for a v5.1 container package (the platform ships as an OCI image)."""
        return self.container is not None

    @property
    def is_thin(self) -> bool:
        """True for a v6 "thin" bundle: its venv is built from pip dep pins (no embedded wheels)."""
        return self.deps is not None

    @property
    def has_own_venv(self) -> bool:
        """True when the bundle carries/builds its own venv (v5 fat OR v6 thin) — the install &
        serve paths and the compat rules are the same for both: gate only on arch + device_count.

        A v5.1 container package is NOT one of these: it builds no venv on the host at all, so the
        v5/v6 install path must not claim it. ``compare()`` already treats every schema the same
        way (arch + device_count), which is exactly what a container needs too."""
        return self.is_self_contained or self.is_thin

    @property
    def card(self) -> Optional[CardSpec]:
        """The card metadata: ``container.card`` (v5.1) or ``deps.card`` (v6)."""
        if self.container is not None:
            return self.container.card
        if self.deps is not None:
            return self.deps.card
        return None

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Manifest":
        """Parse and validate a manifest, rejecting any unsupported schema version.

        This tt-model reads schema v5 (self-contained/fat) and v6 (thin). Legacy v3/v4 bundles are
        refused outright rather than silently half-read — re-publish them with a current tt-model.
        """
        m = cls.model_validate_json(text)
        if m.schema_version not in SUPPORTED_SCHEMAS:
            supported = ", ".join(sorted(SUPPORTED_SCHEMAS))
            raise ValueError(
                f"Unsupported bundle schema_version {m.schema_version!r}; this tt-model "
                f"reads schema(s) {supported}. Re-publish the bundle with a current tt-model."
            )
        return m


class Incompatibility(BaseModel):
    """A single reason a bundle may not be usable on the local environment."""

    field: str
    expected: str  # from the manifest
    detected: str  # from the local environment
    fatal: bool  # True => never installable; False => guarded behind --force


class CompatibilityReport(BaseModel):
    """Verdict of comparing a manifest against the detected local environment."""

    compatible: bool  # no issues at all
    issues: List[Incompatibility] = Field(default_factory=list)

    @property
    def has_fatal(self) -> bool:
        return any(i.fatal for i in self.issues)

    @property
    def forceable(self) -> bool:
        """True when the only blockers are non-fatal (installable with --force)."""
        return bool(self.issues) and not self.has_fatal


def compare(manifest: Manifest, local: "LocalEnv") -> CompatibilityReport:  # noqa: F821
    """Compare a manifest against the detected local environment.

    ``local`` is a ``metal.LocalEnv`` (imported lazily to avoid a cycle). Every bundle is
    self-contained (v5 fat or v6 thin): the engine that runs is the venv's, not the host's, so
    none of the host's tt-metal facts are relevant. Only two things must match:

    - ``arch`` mismatch is **fatal** — the binaries/kernels target a specific ISA.
    - ``device_count`` is forceable only when the bundle needs **more** devices than the host
      has: the mesh the model was authored for cannot be formed. A bundle that needs **fewer**
      (a 1-device model on a 4-card box) is a normal, supported case — it runs on a subset of
      the chips — so it warrants no warning and no ``--force``.

    v5 wheels' interpreter/platform tags are checked separately at install
    (``host_incompatible_wheels``); v6 resolves its deps via pip at install.
    """
    issues: List[Incompatibility] = []

    if local.arch and manifest.arch != local.arch:
        issues.append(
            Incompatibility(field="arch", expected=manifest.arch, detected=local.arch, fatal=True)
        )

    # Only a bundle that needs MORE devices than the host has is a problem — its mesh cannot
    # be formed. Needing fewer (bundle < local) is normal: the model uses a subset of the
    # chips, so it must install and serve with no warning and no --force.
    # A v6 bundle with serve profiles runs on as few chips as its smallest profile needs.
    need = min([manifest.with_thin_profile(p.name).device_count for p in manifest.thin_profiles]
               or [manifest.device_count])
    if local.device_count and need > local.device_count:
        issues.append(
            Incompatibility(
                field="device_count",
                expected=str(need),
                detected=str(local.device_count),
                fatal=False,
            )
        )

    return CompatibilityReport(compatible=not issues, issues=issues)
