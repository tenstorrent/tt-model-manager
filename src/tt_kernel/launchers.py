# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""How a container package is launched — one class per ``kind``.

A *kind* is the serving stack inside the image and the command that starts it. It is the
only stack-specific knowledge in the container path: the Dockerfile is kind-agnostic and
everything that varies arrives through the hooks below, so adding a kind is a new class
here plus a registration in :data:`KINDS` — no change to the manifest schema, the image
build, or any command.

Five kinds, named for what they ARE rather than for their age:

``vllm-plugin``
    Stock ``vllm==X.Y.Z`` from PyPI (built from sdist with ``VLLM_TARGET_DEVICE=empty``)
    plus the standalone ``tenstorrent/vllm-tt-plugin``. Upstream vLLM grew a *platform
    plugin* API so an out-of-tree hardware backend no longer needs a fork; this is that
    arrangement, and it is where Tenstorrent is heading. Launched with ``vllm serve``.

``vllm-fork``
    The ``tenstorrent/vllm`` fork with the plugin in-tree at ``plugins/vllm-tt-plugin``,
    both installed *editable* — so the ~200 MB checkout has to survive into the runtime
    image. Launched through tt-metal's readiness runner. This is the older arrangement.

``tt-dit-server``
    A diffusion transformer served by the ASGI app tt-metal ships beside it under
    ``models/tt_dit/server/<model>``, launched with uvicorn. There are no tokens, no KV
    cache and no continuous batching, so vLLM has nothing to do: this kind installs a
    small HTTP stack instead of an engine, and the serving code is the model's own.

``http-server``
    The model's own HTTP server, launched by the argv recorded in ``runtime.command``
    (``{host}``/``{port}`` substituted at serve). For stacks that are neither a vLLM
    arrangement nor a diffusion ASGI app. Installs no engine and no default HTTP stack.

``cohost``
    Several models served from ONE process that owns the chips (only one process can open a
    chip): the image's device host boots every member in phases and serializes their device
    work, and each vLLM member keeps its own stock OpenAI server on its own port. The
    runtime is the separate ``tt-cohost`` package; the image is an existing package image
    plus tt-cohost pinned to a commit.

Neither vLLM kind is called plain ``vllm``: a v4 manifest's ``runtime.kind = "vllm"``
already means the fork, so reusing the bare word here would give one field two meanings
depending on which schema you were reading.

Two different inputs on purpose:

* ``validate`` runs at AUTHORING time against the YAML the author wrote, because that is
  where a bad ``runtime:`` block should be caught — before a multi-hour build, not after.
* ``serve_argv`` / ``serve_env`` / ``ready_probe`` run at CONSUME time against the
  published manifest, which is all a consumer has.

Argv composition is pure and total: no environment, no filesystem, no clock. That is what
lets ``serve --print`` be the test surface for every flag we claim to pass.

``install_lines`` and ``verify_lines`` are the BUILD side: they render the two generated
scripts (``install_engine.sh``, ``verify.sh``) that the Dockerfile runs, which is why the
Dockerfile itself never mentions vLLM and never changes per kind.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .boot_progress import COHOST_PHASES, HTTP_SERVER_PHASES, TT_DIT_PHASES, VLLM_PHASES, Phase
from .manifest import (
    AUXILIARY_WEIGHTS_ENV, DEFAULT_PORT, WEIGHTS_REVISION_ENV, Manifest, ServeProfile,
)

if TYPE_CHECKING:
    from .container_manifest import ContainerManifest


# Where `package` stages a local plugin checkout inside the build context, and where
# the Dockerfile puts it in the builder stage.
PLUGIN_CTX_DIR = "/ctx/plugin-src"
# A local vLLM source tree, staged the same way.
VLLM_CTX_DIR = "/ctx/vllm-src"
# The author's own vLLM wheel (v5 shipped one via --vllm-wheel).
VLLM_CTX_WHEEL = "/ctx/wheels/vllm-*.whl"
# Extra local wheels to install alongside the engine (v5: --extra-wheel).
WHEELS_CTX_DIR = "/ctx/wheels"


class LauncherError(ValueError):
    """A launch configuration that must not proceed. The message is user-facing."""


def _weights_id(m: Manifest) -> str:
    if m.weights is None:
        raise LauncherError("a container package must reference weights by HF repo id")
    return m.weights.repo_id


def _revision_argv(m: Manifest) -> List[str]:
    """``--revision <sha>`` for vLLM when the manifest pins one, else nothing.

    ``pull`` downloads the pinned revision, which leaves ``snapshots/<sha>/`` in the HF
    cache and no ``refs/main`` (only a branch or tag download writes a ref). The container
    runs with ``HF_HUB_OFFLINE=1`` and names the weights by repo id, so a vLLM that resolves
    that id through ``snapshot_download`` at the default revision (0.26 does, before it
    parses its own arguments) looks for ``refs/main``, finds nothing, and dies with
    ``LocalEntryNotFoundError`` over a complete cache. Handing vLLM the sha makes the offline
    lookup land on the snapshot that was validated, whatever ``refs/main`` says or does not
    say. vLLM derives ``--tokenizer-revision`` from ``--revision`` when it is unset.
    """
    rev = m.weights.revision if m.weights is not None else None
    return ["--revision", rev] if rev else []


def _revision_env(m: Manifest) -> Dict[str, str]:
    """``{TT_MODEL_WEIGHTS_REVISION: <sha>}`` when the manifest pins one, else nothing.

    The vLLM kinds get the pin as a flag; a kind that serves the model's own HTTP app does
    its own ``snapshot_download`` and has nowhere to read the pin from but the environment.
    Without this an author has to restate the same sha in ``serve.env`` under a name only
    their server knows, and the two copies can then drift apart silently — a package that
    says it is pinned while serving whatever the repo's tip is today. The v6 thin ``run.sh``
    has exported this variable since the pin landed there; this is the container path
    catching up, under the same name.
    """
    rev = m.weights.revision if m.weights is not None else None
    return {WEIGHTS_REVISION_ENV: rev} if rev else {}


def _auxiliary_env(m: Manifest) -> Dict[str, str]:
    """``{TT_AUXILIARY_WEIGHTS: "repo@rev,..."}`` when the manifest declares any, else nothing."""
    refs = [f"{r.repo_id}@{r.revision}" if r.revision else r.repo_id
            for r in m.auxiliary_weights]
    return {AUXILIARY_WEIGHTS_ENV: ",".join(refs)} if refs else {}


class VllmPluginLauncher:
    """``kind: vllm-plugin`` — stock vLLM plus the standalone Tenstorrent platform plugin.

    The published vLLM wheel is the CUDA build, so vLLM is always built from sdist with
    ``VLLM_TARGET_DEVICE=empty``; the TT platform then arrives at runtime through the
    plugin, which activates only when ``ttnn`` is importable. The plugin installs
    NON-editable, so its clone does not have to survive into the runtime image.

    This deliberately reimplements the plugin's ``docs/install-vllm-tt.sh`` rather than
    sourcing it: that script is written to be *sourced* (it exits with ``return``), uses
    relative paths, and ``curl``s vLLM's requirements list live at install time — so two
    builds a week apart get different environments. With a ``runtime.lock`` present,
    nothing here resolves at build time at all.
    """

    name = "vllm-plugin"

    # serve fields a profile must carry for this kind. max_num_seqs/block_size are
    # engine settings the TT backend has no working default for.
    REQUIRED_SERVE_FIELDS = ("hardware", "mesh_device", "max_num_seqs", "block_size")

    # keys the manifest's ``runtime:`` block may contain for this kind
    RUNTIME_KEYS = ("vllm", "plugin", "extension", "extra_models_dir", "lock",
                    "overrides", "wheels")

    # Left out of the frozen requirements.lock: what this kind installs from local sources
    # or rebuilds on every build regardless of the lock. ttnn is the editable install of
    # /opt/tt-metal (its scm version moves with the tree); vLLM is the empty-target sdist
    # build (``+empty`` is on no index) and the lock path reinstalls it --no-deps anyway;
    # the plugin comes from its checkout. Pinning any of them makes the lock unsatisfiable.
    LOCK_EXCLUDES = ("ttnn", "vllm", "vllm-tt-plugin")

    # the log line whose appearance means the OpenAI server is accepting requests
    READY_LINE = "Application startup complete"

    # how the card describes what ``serve`` starts. Beside READY_LINE because it is
    # the same category of fact -- what this stack exposes -- and the card must not
    # hardcode it: a diffusion server is NOT an OpenAI API.
    SERVER_DESC = "an OpenAI-compatible server"
    # The FACT behind that prose, for code to branch on. SERVER_DESC is a sentence
    # fragment and gets reworded; a caller that compared it to a literal would flip its
    # behaviour on a copy edit with every test still green.
    OPENAI_COMPATIBLE = True
    # The Hub task this kind serves by construction, for the card's `pipeline_tag`
    # frontmatter when the author states none. Text generation is what a vLLM server
    # does; a dit server's task is not knowable here (None — the author's to state).
    DEFAULT_PIPELINE_TAG: Optional[str] = "text-generation"

    # vLLM's PyPI metadata is generated on a CUDA machine; without the CPU index a plain
    # install resolves the CUDA dependency set (~4 GB of nvidia-* wheels, no device here)
    PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

    # ttnn pins numpy<2, while recent vLLM's opencv-python-headless wants numpy>=2. A hard
    # conflict, not a preference: pip cannot express the resolution, uv's --override can.
    # numpy<2 wins (fixed by ttnn); opencv 4.11 is the last release without a numpy-2
    # floor, and vLLM only reaches opencv through a lazy video-IO path no TT model uses.
    DEFAULT_OVERRIDES = ("numpy>=1.24.4,<2", "opencv-python-headless==4.11.0.86")

    def validate(self, m: "ContainerManifest") -> None:
        from .container_manifest import ContainerManifestError

        rt = m.runtime
        vllm = rt.get("vllm") or {}
        if vllm.get("repo"):
            raise ContainerManifestError(
                "runtime.vllm.repo describes the tenstorrent/vllm fork — that is kind "
                "vllm-fork, not vllm-plugin. Either set kind: vllm-fork, or give "
                "runtime.vllm.version / .wheel / .path."
            )
        vllm_sources = [k for k in ("version", "wheel", "path") if vllm.get(k)]
        if not vllm_sources:
            raise ContainerManifestError(
                "kind vllm-plugin requires runtime.vllm as one of:\n"
                '  {version: "0.24.0"}   a released vLLM, built from sdist in the image\n'
                "  {wheel: /path/*.whl}  the empty-target wheel YOU built — fastest, and\n"
                "                        exactly the binary you validated against\n"
                "  {path: /path/to/vllm} a local vLLM source tree, built in the image\n"
                "The plugin monkeypatches vLLM internals, so whichever you choose is "
                "load-bearing, not cosmetic."
            )
        if len(vllm_sources) > 1:
            raise ContainerManifestError(
                "runtime.vllm: give exactly one of version / wheel / path, got "
                + " and ".join(vllm_sources)
            )
        plugin = rt.get("plugin") or {}
        sources = {
            "path": bool(plugin.get("path")),
            "{repo, ref}": bool(plugin.get("repo") and plugin.get("ref")),
            "version": bool(plugin.get("version")),
        }
        chosen = [k for k, v in sources.items() if v]
        if not chosen:
            raise ContainerManifestError(
                "kind vllm-plugin requires runtime.plugin. The normal choice is your own\n"
                "checkout, packaged as-is — uncommitted work included, nothing fetched:\n"
                "  plugin: {path: /path/to/vllm-tt-plugin}\n"
                "Alternatives:\n"
                "  {repo, ref}                      — cloned during the build; the ref must "
                "be PUSHED, or the build cannot fetch it\n"
                '  {version: "X.Y.Z"}               — a PyPI release that already registers '
                "this model"
            )
        if len(chosen) > 1:
            raise ContainerManifestError(
                f"runtime.plugin: give exactly one of path / {{repo, ref}} / version, "
                f"got {' and '.join(chosen)}"
            )
        emd = rt.get("extra_models_dir")
        if emd and not any(
            emd == c or emd.startswith(c.rstrip("/") + "/") for c in m.source.all_code_paths
        ):
            raise ContainerManifestError(
                f"runtime.extra_models_dir {emd!r} is not covered by source.code or "
                f"source.extra_code — the "
                "plugin would scan a directory that never entered the image"
            )
        for key in rt:
            if key not in self.RUNTIME_KEYS:
                raise ContainerManifestError(
                    f"kind vllm-plugin does not understand runtime.{key}; expected one of "
                    + ", ".join(self.RUNTIME_KEYS)
                )

    # ---- image build ---------------------------------------------------------------

    def install_lines(self, m: "ContainerManifest") -> List[str]:
        rt = m.runtime
        vllm = rt["vllm"]
        plugin = rt.get("plugin") or {}
        lines: List[str] = []

        # A wheel or a local tree the author staged: install it directly. A wheel is what
        # v5 shipped (`--vllm-wheel`) and is both the fastest route and the most faithful
        # — it is the binary the author actually ran, not a rebuild that may resolve
        # differently. Neither needs the sdist build or the override file below.
        if vllm.get("wheel"):
            return (
                [f'uv pip install --python "$VENV/bin/python" {VLLM_CTX_WHEEL} '
                 f"--extra-index-url {self.PYTORCH_CPU_INDEX} "
                 f"--index-strategy unsafe-best-match"]
                + self._post_engine_lines(m, plugin)
            )
        if vllm.get("path"):
            return (
                [f'VLLM_TARGET_DEVICE=empty uv pip install --python "$VENV/bin/python" '
                 f"{VLLM_CTX_DIR} --extra-index-url {self.PYTORCH_CPU_INDEX} "
                 f"--index-strategy unsafe-best-match"]
                + self._post_engine_lines(m, plugin)
            )

        # Quote the version before it lands in a shell `pip install vllm==<v>` line — the
        # same manifest→shell defence already applied to plugin.repo/ref and the overrides.
        version = shlex.quote(vllm["version"])
        if rt.get("lock"):
            # The lock IS the dependency set: vLLM's own requirements are already in it,
            # so vLLM installs --no-deps and nothing resolves at build time.
            lines += [
                'uv pip install --python "$VENV/bin/python" -r /ctx/requirements.lock '
                f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match",
                'VLLM_TARGET_DEVICE=empty uv pip install --python "$VENV/bin/python" '
                f"--no-deps --no-binary vllm vllm=={version}",
            ]
        else:
            # First build of a model: resolve live under the numpy/opencv override, then
            # `package` freezes the result out as requirements.lock for every later build.
            overrides = list(self.DEFAULT_OVERRIDES) + list(rt.get("overrides") or [])
            quoted = " ".join(shlex.quote(o) for o in overrides)
            lines += [
                f"printf '%s\n' {quoted} > /tmp/tt-overrides.txt",
                'VLLM_TARGET_DEVICE=empty uv pip install --python "$VENV/bin/python" '
                f"--no-binary vllm vllm=={version} --override /tmp/tt-overrides.txt "
                f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match",
            ]
        return lines + self._post_engine_lines(m, plugin)

    def _post_engine_lines(self, m: "ContainerManifest", plugin: Dict) -> List[str]:
        """Everything after vLLM itself is installed, whichever route it came by."""
        rt = m.runtime
        lines: List[str] = []
        # transformers imports torchaudio if it is merely INSTALLED, and the wheel that
        # rides along with CPU torch is unloadable — the validated recipe removes it.
        lines.append('uv pip uninstall --python "$VENV/bin/python" torchaudio || true')

        if plugin.get("version"):
            lines.append(
                f'uv pip install --python "$VENV/bin/python" '
                f"vllm-tt-plugin=={shlex.quote(plugin['version'])}"
            )
        elif plugin.get("path"):
            # The author's own checkout, staged into the build context by `package` —
            # the same hermetic treatment source.tt_metal gets, so plugin changes that
            # are not committed (or not pushed) still ship. Non-editable, so nothing
            # from /ctx has to survive into the runtime image.
            lines.append(
                f'uv pip install --python "$VENV/bin/python" {PLUGIN_CTX_DIR}'
            )
        else:
            ref = plugin.get("sha") or plugin["ref"]
            lines.append(
                f"git clone {shlex.quote(plugin['repo'])} /tmp/vllm-tt-plugin"
                f" && git -C /tmp/vllm-tt-plugin checkout {shlex.quote(ref)}"
                f' && uv pip install --python "$VENV/bin/python" /tmp/vllm-tt-plugin'
                f" && rm -rf /tmp/vllm-tt-plugin"
            )
        if rt.get("extension"):
            lines.append(
                f'uv pip install --python "$VENV/bin/python" /opt/tt-metal/{shlex.quote(rt["extension"])}'
            )
        if rt.get("wheels"):
            # Extra local wheels the author needs alongside the engine — v5's
            # `--extra-wheel`. Staged into the context by `package`; installed last so
            # they can override anything resolved above.
            lines.append(
                f'uv pip install --python "$VENV/bin/python" {WHEELS_CTX_DIR}/*.whl'
            )
        return lines

    def verify_lines(self, m: "ContainerManifest") -> List[str]:
        checks = [
            "import ttnn, vllm, vllm_tt_plugin",
            "import torch; assert torch.__version__.endswith('+cpu'), torch.__version__",
            # the plugin is installed non-editable, so vLLM must NOT resolve into the tree
            "import vllm; assert '/tt-metal/' not in vllm.__file__, vllm.__file__",
        ]
        pin = metal_torch_pin(_local_metal_tree(m))
        if pin:
            checks.append(
                f"import torch; v = torch.__version__.split('+')[0]; "
                f"assert v == {pin!r}, "
                f"f'torch {{v}} was resolved by vLLM but tt-metal pins {pin}; "
                f"ttnn extension modules were built against {pin} — pin it via "
                f"runtime.lock'"
            )
        if m.runtime.get("extra_models_dir") or m.runtime.get("extension"):
            # Do what the plugin does, and what vLLM does after it: find each bundle,
            # append its folder to sys.path, and RESOLVE the main_class string.
            #
            # Emitted as its OWN line: `checks` are joined with "; " into one `python -c`,
            # which a multi-statement snippet with a for-loop cannot survive.
            extra_check = RESOLVE_EXTRA_MODELS
        else:
            extra_check = None

        lines = [f'"$VENV/bin/python" -c {shlex.quote("; ".join(checks))}']
        if extra_check:
            lines.append(f'"$VENV/bin/python" -c {shlex.quote(extra_check)}')
        lines += [f'"$VENV/bin/python" -c {shlex.quote(v)}' for v in m.verify]
        return lines

    # ---- serve -----------------------------------------------------------------------

    def serve_argv(self, m: Manifest, profile: ServeProfile) -> List[str]:
        argv = ["vllm", "serve", _weights_id(m)] + _revision_argv(m)
        if profile.max_model_len is not None:
            argv += ["--max-model-len", str(profile.max_model_len)]
        argv += ["--max-num-seqs", str(profile.max_num_seqs)]
        argv += ["--block-size", str(profile.block_size)]
        if profile.additional_config:
            argv += ["--additional-config", json.dumps(profile.additional_config)]
        argv += _capability_argv(profile)
        argv += profile.flat_args()
        argv += ["--port", str(profile.port or DEFAULT_PORT)]
        return argv

    def serve_env(self, m: Manifest, profile: ServeProfile) -> Dict[str, str]:
        env = {
            # the standalone plugin reads the mesh from the environment
            "MESH_DEVICE": profile.mesh_device or "",
            # tt_transformers-style adapters read the model id from HF_MODEL, not from
            # vLLM's --model. Both are set; they must agree.
            "HF_MODEL": _weights_id(m),
            **_auxiliary_env(m),
        }
        env.update(profile.env)
        return env

    def ready_probe(self, m: Manifest) -> str:
        return self.READY_LINE

    def boot_phases(self, m: Manifest) -> Tuple[Phase, ...]:
        """The boot's landmarks, for `serve`'s progress view (see boot_progress)."""
        return VLLM_PHASES


class VllmForkLauncher:
    """``kind: vllm-fork`` — the ``tenstorrent/vllm`` fork with its in-tree plugin.

    Launched through tt-metal's readiness runner rather than ``vllm serve``: models on
    this stack expect that runner's flag names (``--tt-config``,
    ``--additional-server-args``, ``--server-timeout``), and it resolves the plugin's
    config flag against the installed vLLM, forwards an explicit mesh grid, and hands off
    to a stock ``vllm.entrypoints.openai.api_server``.

    Both the fork and its in-tree plugin install *editable* (the fork's own documented
    install), so the fork checkout must survive into the runtime image — about 200 MB.
    """

    name = "vllm-fork"

    # see VllmPluginLauncher.REQUIRED_SERVE_FIELDS
    REQUIRED_SERVE_FIELDS = ("hardware", "mesh_device", "max_num_seqs", "block_size")

    # keys the manifest's ``runtime:`` block may contain for this kind
    RUNTIME_KEYS = ("vllm", "extension", "lock", "model_dir")

    # see VllmPluginLauncher.LOCK_EXCLUDES; here vLLM and the plugin are editable installs
    # of the fork checkout.
    LOCK_EXCLUDES = ("ttnn", "vllm", "vllm-tt-plugin")

    # The line whose appearance means the OpenAI server is accepting requests. The
    # readiness runner redirects vLLM's own output into a file inside the container, so
    # the only ready signal that reaches `docker logs` is the runner's print after its
    # /health poll succeeds: "  Server ready after ~240s".
    READY_LINE = "Server ready after"

    # how the card describes what ``serve`` starts. Beside READY_LINE because it is
    # the same category of fact -- what this stack exposes -- and the card must not
    # hardcode it: a diffusion server is NOT an OpenAI API.
    SERVER_DESC = "an OpenAI-compatible server"
    OPENAI_COMPATIBLE = True  # see VllmPluginLauncher
    DEFAULT_PIPELINE_TAG: Optional[str] = "text-generation"

    # where the fork checkout lives in both build stages
    FORK_DIR = "/opt/vllm"

    # vLLM's PyPI metadata is generated on a CUDA machine; without the CPU index a plain
    # install resolves the CUDA dependency set (~4 GB of nvidia-* wheels, no device here)
    PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

    def validate(self, m: "ContainerManifest") -> None:
        from .container_manifest import ContainerManifestError

        rt = m.runtime
        vllm = rt.get("vllm") or {}

        if vllm.get("version") and not vllm.get("repo"):
            # The stock-vLLM shape. Say so precisely instead of "missing repo/ref": an
            # author who wrote this was describing a real stack, just not one we serve.
            raise ContainerManifestError(
                "runtime.vllm.version describes stock vLLM from PyPI — that is kind "
                "vllm-plugin, not vllm-fork. Either set kind: vllm-plugin, or give "
                "runtime.vllm.{repo, ref} for the fork."
            )
        if not (vllm.get("repo") and vllm.get("ref")):
            raise ContainerManifestError(
                "kind vllm-fork requires runtime.vllm.{repo, ref} — the tenstorrent/vllm fork, "
                "pinned to the sha the model was VALIDATED with (the plugin is in-tree)"
            )
        if rt.get("plugin"):
            raise ContainerManifestError(
                "kind vllm-fork takes no runtime.plugin: the plugin comes from the fork's own "
                "plugins/vllm-tt-plugin"
            )

        model_dir = rt.get("model_dir")
        if not model_dir:
            raise ContainerManifestError(
                "kind vllm-fork requires runtime.model_dir (the model's directory in the "
                "tt-metal tree, e.g. models/autoports/<name>) — the readiness runner "
                "launches by --model-dir"
            )
        # The launcher resolves model_dir INSIDE the image, so it must be covered by the
        # allowlist that decides what gets into the image at all.
        covered = any(
            model_dir == c or model_dir.startswith(c.rstrip("/") + "/") for c in m.source.all_code_paths
        )
        if not covered:
            raise ContainerManifestError(
                f"runtime.model_dir {model_dir!r} is not covered by source.code or "
                f"source.extra_code — the "
                "launcher would not find the model inside the image"
            )

        for key in rt:
            if key not in self.RUNTIME_KEYS:
                raise ContainerManifestError(
                    f"kind vllm-fork does not understand runtime.{key}; expected one of "
                    + ", ".join(self.RUNTIME_KEYS)
                )

    # ---- image build ---------------------------------------------------------------

    def install_lines(self, m: "ContainerManifest") -> List[str]:
        """Shell lines that install the serving stack into the image's venv, after
        tt-metal itself is built and installed."""
        rt = m.runtime
        vllm = rt["vllm"]
        ref = vllm.get("sha") or vllm["ref"]
        lines: List[str] = [
            f"git clone {shlex.quote(vllm['repo'])} {self.FORK_DIR}"
            f" && git -C {self.FORK_DIR} checkout {shlex.quote(ref)}",
        ]
        if rt.get("lock"):
            # The lock IS the dependency set, so nothing resolves at build time and two
            # builds a week apart produce the same environment.
            lines.append(
                'uv pip install --python "$VENV/bin/python" -r /ctx/requirements.lock '
                f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match"
            )
            deps = "--no-deps "
        else:
            deps = ""
        lines += [
            # Editable, matching the fork's own documented install; the checkout is COPY'd
            # into the runtime stage so the .pth files stay valid.
            f'VLLM_TARGET_DEVICE=empty uv pip install --python "$VENV/bin/python" {deps}'
            f"-e {self.FORK_DIR} --extra-index-url {self.PYTORCH_CPU_INDEX} "
            f"--index-strategy unsafe-best-match",
            f'uv pip install --python "$VENV/bin/python" -e {self.FORK_DIR}/plugins/vllm-tt-plugin',
            # The editable installs bake build-stage paths; drop VCS metadata only.
            f"rm -rf {self.FORK_DIR}/.git",
        ]
        if rt.get("extension"):
            # The model's own vLLM extension ships inside code/, so install it from the
            # staged tree already present in the image.
            lines.append(
                f'uv pip install --python "$VENV/bin/python" /opt/tt-metal/{shlex.quote(rt["extension"])}'
            )
        return lines

    def verify_lines(self, m: "ContainerManifest") -> List[str]:
        """Assertions run INSIDE the finished image. These are what make the prune and
        the code/ allowlist safe: an under-shipped image fails here, on the author's
        machine, not on a consumer's first boot."""
        checks = [
            "import ttnn, vllm, vllm_tt_plugin",
            "import torch; assert torch.__version__.endswith('+cpu'), torch.__version__",
            f"import vllm; assert vllm.__file__.startswith('{self.FORK_DIR}'), vllm.__file__",
            "import models.common.readiness_check.run_vllm_server",
        ]
        # torch is a TRANSITIVE dependency of vLLM here (tt-metal installs none), so
        # nothing makes it agree with what ttnn was built against unless we check.
        pin = metal_torch_pin(_local_metal_tree(m))
        if pin:
            checks.append(
                f"import torch; v = torch.__version__.split('+')[0]; "
                f"assert v == {pin!r}, "
                f"f'torch {{v}} was resolved by vLLM but tt-metal pins {pin}; "
                f"ttnn extension modules were built against {pin} — pin it via "
                f"runtime.lock, or align runtime.vllm.ref'"
            )
        if m.runtime.get("extension"):
            checks.append(
                "import os; md = os.environ['EXTRA_MODELS_DIR']; "
                "entries = [e for e in os.listdir(md) "
                "if os.path.exists(os.path.join(md, e, 'vllm_metadata.json'))]; "
                "assert entries, f'EXTRA_MODELS_DIR {md} registers no models'"
            )
        lines = [f'"$VENV/bin/python" -c {shlex.quote("; ".join(checks))}']
        # the model author's own assertions, from the manifest's verify: list
        lines += [f'"$VENV/bin/python" -c {shlex.quote(v)}' for v in m.verify]
        return lines

    # ---- serve -----------------------------------------------------------------------

    def serve_argv(self, m: Manifest, profile: ServeProfile) -> List[str]:
        from .container_manifest import parse_mesh_device

        rows, cols = parse_mesh_device(profile.mesh_device or "")
        model_dir = (m.container.runtime if m.container else {}).get("model_dir")
        if not model_dir:
            raise LauncherError("kind vllm-fork requires runtime.model_dir")
        argv = [
            "python", "-m", "models.common.readiness_check.run_vllm_server",
            "--stages", "serve",
            "--model-dir", str(model_dir),
            "--hf-model", _weights_id(m),
            "--mesh-device", f"({rows}, {cols})",
            "--max-num-seqs", str(profile.max_num_seqs),
        ]
        if profile.max_model_len is not None:
            argv += ["--max-model-len", str(profile.max_model_len)]
        argv += ["--block-size", str(profile.block_size)]
        if profile.server_timeout is not None:
            argv += ["--server-timeout", str(profile.server_timeout)]
        argv += ["--port", str(profile.port or DEFAULT_PORT)]
        tt_cfg = profile.additional_config.get("tt")
        if tt_cfg:
            argv += ["--tt-config", json.dumps(tt_cfg)]
        # This runner takes extra server flags as ONE joined string, not as loose argv,
        # and shlex.splits it back apart on the far side. Quote each token on the way in
        # or the split does not round-trip: a value carrying spaces or quotes -- most
        # often JSON, e.g. --override-generation-config '{"temperature": 0}'
        # shlex.quote is a no-op for tokens that need no quoting
        extra = _revision_argv(m) + profile.flat_args() + _capability_argv(profile)
        if extra:
            argv += ["--additional-server-args",
                     " ".join(shlex.quote(t) for t in extra)]
        return argv

    def serve_env(self, m: Manifest, profile: ServeProfile) -> Dict[str, str]:
        # The mesh goes through --mesh-device here, NOT through a MESH_DEVICE env var.
        # tt_transformers-style adapters read the model id from HF_MODEL, not from
        # vLLM's --model.
        env = {
            "HF_MODEL": _weights_id(m),
            # The runner is PID 1 with stdout on a pipe and announces readiness with a
            # bare print. Block-buffered, that line sits in Python's buffer for as long
            # as the runner lives, and `serve --follow` times out on a server that is up.
            "PYTHONUNBUFFERED": "1",
            **_auxiliary_env(m),
        }
        env.update(profile.env)
        return env

    def ready_probe(self, m: Manifest) -> str:
        return self.READY_LINE

    def boot_phases(self, m: Manifest) -> Tuple[Phase, ...]:
        """The boot's landmarks, for `serve`'s progress view (see boot_progress)."""
        return VLLM_PHASES


# tt-metal declares the torch it expects in its dev requirements, e.g.
#   --extra-index-url https://download.pytorch.org/whl/cpu
#   torch==2.11.0 ; platform_machine == 'x86_64'
_TORCH_PIN_RE = re.compile(
    r"^torch==(?P<version>[^\s;#]+)\s*(;.*platform_machine\s*==\s*'x86_64')?\s*$"
)

METAL_TORCH_REQUIREMENTS = "tt_metal/python_env/requirements-dev.txt"


def _local_metal_tree(m: "ContainerManifest") -> Optional[Path]:
    """The author's tt-metal checkout, or None when the manifest names a git source."""
    src = m.source.tt_metal
    return Path(src) if isinstance(src, str) else None


def metal_torch_pin(metal_tree: Optional[Path]) -> Optional[str]:
    """The torch version tt-metal declares it wants, or None if it cannot be read.

    tt-metal's ``setup.py`` has no ``install_requires``, so installing it brings NO
    torch: torch arrives only as a transitive dependency of vLLM. Nothing therefore
    forces the two to agree, and a vLLM release that resolves a different torch than
    ttnn's extension modules were built against breaks at import or, worse, at device
    open. Reading the pin lets the image assert the agreement at BUILD time.

    Returns None for a git-mode source (no local tree yet) or an unreadable/changed
    requirements file — the check is then skipped rather than guessed at.
    """
    if metal_tree is None:
        return None
    req = Path(metal_tree) / METAL_TORCH_REQUIREMENTS
    try:
        text = req.read_text()
    except OSError:
        return None
    for line in text.splitlines():
        m = _TORCH_PIN_RE.match(line.strip())
        if m:
            return m.group("version")
    return None


# Resolve every model registered through EXTRA_MODELS_DIR, mirroring
# ``vllm_tt_plugin.platform._register_models_from_extra_dir`` and vLLM's later lazy
# import of the ``"module:Class"`` string it stores.
RESOLVE_EXTRA_MODELS = (
    "import os, sys, json, importlib; "
    "md = os.environ['EXTRA_MODELS_DIR']; "
    "found = 0\n"
    "for e in sorted(os.listdir(md)):\n"
    "    d = os.path.join(md, e)\n"
    "    mp = os.path.join(d, 'vllm_metadata.json')\n"
    "    if not os.path.exists(mp):\n"
    "        continue\n"
    "    found += 1\n"
    "    meta = json.load(open(mp))\n"
    "    spec = meta['main_class']\n"
    # the plugin appends (never inserts) so an installed package of the same name wins
    "    if d not in sys.path:\n"
    "        sys.path.append(d)\n"
    "    mod, sep, cls = spec.rpartition(':')\n"
    "    if not sep:\n"
    "        mod, _, cls = spec.rpartition('.')\n"
    "    obj = getattr(importlib.import_module(mod), cls)\n"
    "    assert obj is not None, spec\n"
    "    print('resolved', meta.get('arch'), '->', spec)\n"
    "assert found, f'EXTRA_MODELS_DIR {md} registers no models'\n"
)


def _capability_argv(profile: ServeProfile) -> List[str]:
    """Render the tool/reasoning parsers, matching ``packaging.render_run_sh``'s rules exactly.

    ``--tool-call-parser`` is emitted WITH ``--enable-auto-tool-choice`` because vLLM
    hard-errors on the former without the latter, and ``--reasoning_parser`` keeps its
    underscore: vLLM's argparse normalises '_'->'-' so '--tool_parser' would become the nonexistent
    '--tool-parser', while '--reasoning_parser' normalises to the valid spelling.
    """
    cap = profile.capabilities
    if cap is None:
        return []
    argv: List[str] = []
    if cap.tool_parser:
        argv += ["--enable-auto-tool-choice", "--tool-call-parser", cap.tool_parser]
    if cap.reasoning_parser:
        argv += ["--reasoning_parser", cap.reasoning_parser]
    return argv


class TtDitServerLauncher:
    """``kind: tt-dit-server`` — a diffusion model served by its own HTTP app.

    Diffusion transformers do not serve through vLLM: there are no tokens, no KV cache
    and no continuous batching, so the whole engine layer means nothing to them. What
    they need instead is a warm pipeline behind a small HTTP surface, which tt-metal
    ships per model under ``models/tt_dit/server/<model>``. This kind installs the HTTP
    stack and launches that app with uvicorn.

    The serving stack is therefore the model's own code, already inside the image via
    ``source.code``. That is why ``verify_lines`` imports the app module: an
    under-shipped allowlist would otherwise only surface on a consumer's first boot.
    """

    name = "tt-dit-server"

    # A diffusion server has no continuous-batching engine, so it needs neither
    # max_num_seqs nor block_size. It still needs to know its hardware and mesh.
    REQUIRED_SERVE_FIELDS = ("hardware", "mesh_device")

    # keys the manifest's ``runtime:`` block may contain for this kind
    RUNTIME_KEYS = ("app", "packages", "lock", "mesh_shape_env")

    # see VllmPluginLauncher.LOCK_EXCLUDES; only ttnn is built in-image for this kind.
    LOCK_EXCLUDES = ("ttnn",)

    # Env var carrying the resolved mesh SHAPE, when the manifest does not name one.
    # These servers read the shape from the environment under a name they each choose;
    # FLUX.2 reads ``FLUX2_MESH_SHAPE``, and it is the default only because it is the
    # model this kind was built for. A second diffusion model sets ``mesh_shape_env``
    # rather than inheriting a name that means nothing to it.
    DEFAULT_MESH_SHAPE_ENV = "FLUX2_MESH_SHAPE"

    # uvicorn logs this once the ASGI lifespan has finished, which for these servers
    # means the pipeline is warm and the device is claimed.
    READY_LINE = "Application startup complete"

    # how the card describes what ``serve`` starts. Beside READY_LINE because it is
    # the same category of fact -- what this stack exposes -- and the card must not
    # hardcode it: a diffusion server is NOT an OpenAI API.
    # A diffusion transformer has no tokens and no KV cache, so there is no chat/
    # completions API to be compatible WITH -- the server is the model's own ASGI app.
    SERVER_DESC = "the model's own HTTP server"
    OPENAI_COMPATIBLE = False
    DEFAULT_PIPELINE_TAG: Optional[str] = None  # image? audio? only the author knows

    PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
    DEFAULT_PACKAGES = ("fastapi", "uvicorn", "pydantic>=2", "pillow")

    def validate(self, m: "ContainerManifest") -> None:
        from .container_manifest import ContainerManifestError

        rt = m.runtime
        for key in rt:
            if key not in self.RUNTIME_KEYS:
                raise ContainerManifestError(
                    f"runtime key {key!r} is not valid for kind {self.name}; allowed: "
                    + ", ".join(self.RUNTIME_KEYS)
                )

        app = rt.get("app")
        if not app or not isinstance(app, str) or ":" not in app:
            raise ContainerManifestError(
                f"kind {self.name} requires runtime.app, the ASGI target to serve, as "
                '"module.path:attribute" — e.g. "models.tt_dit.server.flux2.app:app".'
            )

        # The app lives in the model's own tree, so it only exists in the image if the
        # allowlist ships it. Catch a missing prefix here rather than in the image.
        top = app.split(":", 1)[0].split(".")[0]
        if not any(c.split("/")[0] == top for c in m.source.all_code_paths):
            raise ContainerManifestError(
                f"runtime.app {app!r} lives under {top!r}, which no allowlist entry "
                "ships. Add the package holding the server to source.code (if it lives "
                "in the tt-metal tree) or to source.extra_code (if it does not)."
            )

        # The name is interpolated into `docker run --env K=V` and into an `export K=...`
        # line in the image's default CMD, so a junk one is a broken shell line inside a
        # built image rather than a load-time error.
        shape_env = rt.get("mesh_shape_env")
        if shape_env is not None and (
            not isinstance(shape_env, str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", shape_env)
        ):
            raise ContainerManifestError(
                f"runtime.mesh_shape_env {shape_env!r} is not a valid environment variable "
                f"name — expected letters, digits and '_', not starting with a digit "
                f"(default: {self.DEFAULT_MESH_SHAPE_ENV})."
            )

    # ---- build -----------------------------------------------------------------------

    def install_lines(self, m: "ContainerManifest") -> List[str]:
        rt = m.runtime
        if rt.get("lock"):
            # The lock IS the dependency set: nothing resolves at build time, so two
            # builds a week apart produce the same environment.
            return [
                'uv pip install --python "$VENV/bin/python" -r /ctx/requirements.lock '
                f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match"
            ]
        # DEFAULT_PACKAGES is the base HTTP stack every tt-dit-server needs (fastapi/uvicorn/
        # pydantic/pillow); runtime.packages is what a model needs BEYOND that (diffusers,
        # transformers, ...), never a replacement for it. An author naming their own version
        # of a default (e.g. a stricter pydantic pin) still wins — matching the "an author-
        # supplied torch wins" rule below — so defaults are filtered by name, not just unioned.
        extra = [str(p) for p in (rt.get("packages") or ())]
        extra_names = {re.split(r"[<>=!~\[; ]", p, maxsplit=1)[0].strip().lower() for p in extra}
        packages = [p for p in self.DEFAULT_PACKAGES
                    if re.split(r"[<>=!~\[; ]", p, maxsplit=1)[0].strip().lower() not in extra_names]
        packages += extra

        # Nothing in an HTTP stack depends on torch, and diffusers/transformers declare it
        # optional — so unlike the vLLM kinds, where torch arrives as an engine dependency,
        # nothing here pulls it in. ttnn's extension modules are built against tt-metal's
        # pinned torch, so install exactly that rather than whatever resolves.
        if not any(re.match(r"^torch\b", p) for p in packages):
            pin = metal_torch_pin(_local_metal_tree(m))
            packages.insert(0, f"torch=={pin}" if pin else "torch")

        quoted = " ".join(shlex.quote(p) for p in packages)
        return [
            f'uv pip install --python "$VENV/bin/python" {quoted} '
            f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match"
        ]

    def verify_lines(self, m: "ContainerManifest") -> List[str]:
        app = str(m.runtime["app"])
        module, attr = app.split(":", 1)
        checks = [
            "import ttnn",
            "import fastapi, uvicorn, pydantic",
            "import torch; assert torch.__version__.endswith('+cpu'), torch.__version__",
        ]
        pin = metal_torch_pin(_local_metal_tree(m))
        if pin:
            checks.append(
                f"import torch; v = torch.__version__.split('+')[0]; "
                f"assert v == {pin!r}, "
                f"f'torch {{v}} is installed but tt-metal pins {pin}; ttnn extension "
                f"modules were built against {pin} — pin it via runtime.lock'"
            )
        # Import the app itself. This is what makes source.code trustworthy: it resolves
        # the ASGI attribute the way uvicorn will, so an allowlist missing the server
        # package fails here, on the author's machine, not on a consumer's first boot.
        checks.append(
            f"import importlib; mod = importlib.import_module({module!r}); "
            f"assert hasattr(mod, {attr!r}), 'imported {module} but it has no {attr}'"
        )
        lines = [f'"$VENV/bin/python" -c {shlex.quote("; ".join(checks))}']
        lines += [f'"$VENV/bin/python" -c {shlex.quote(v)}' for v in m.verify]
        return lines

    # ---- serve -----------------------------------------------------------------------

    def serve_argv(self, m: Manifest, profile: ServeProfile) -> List[str]:
        argv = [
            "python",
            "-m",
            "uvicorn",
            "--host",
            "0.0.0.0",
            "--port",
            str(profile.port or DEFAULT_PORT),
            "--lifespan",
            "on",
        ]
        argv += profile.flat_args()
        argv.append(_container_app(m))
        return argv

    def serve_env(self, m: Manifest, profile: ServeProfile) -> Dict[str, str]:
        from .container_manifest import parse_mesh_device

        env: Dict[str, str] = {"HF_MODEL": _weights_id(m)}
        if profile.mesh_device:
            # The manifest names a SKU ("QB2"); the servers take a shape ("2x2"). Resolve
            # it here so the two can never drift apart. Which variable carries the shape is
            # the model's choice, not this kind's — see DEFAULT_MESH_SHAPE_ENV.
            rows, cols = parse_mesh_device(profile.mesh_device)
            env["MESH_DEVICE"] = profile.mesh_device
            env[_mesh_shape_env(m)] = f"{rows}x{cols}"
        env.update(_revision_env(m))
        env.update(_auxiliary_env(m))
        # Last, so an author who sets the variable themselves still wins.
        env.update(profile.env)
        return env

    def ready_probe(self, m: Manifest) -> str:
        return self.READY_LINE

    def boot_phases(self, m: Manifest) -> Tuple[Phase, ...]:
        """The boot's landmarks, for `serve`'s progress view (see boot_progress)."""
        return TT_DIT_PHASES


class HttpServerLauncher:
    """``kind: http-server`` — the model's own HTTP server, launched by its own argv.

    For stacks that are neither a vLLM arrangement nor a diffusion ASGI app: a model
    whose serving code is its own HTTP server with its own threading model and its own
    launch recipe (a ``serve*.sh`` the author validated). The command is recorded
    verbatim in ``runtime.command`` with ``{host}``/``{port}`` placeholders for the two
    values every serve moves; ``serve.args`` carries the validated serving knobs and
    merges per profile. Readiness is the endpoint, not a log line — but the server's
    own ready log line is taken as the boot's last landmark so the progress view ends
    when the server says so, not when some vLLM line happens to appear.

    This kind installs no engine and has no opinion about the HTTP stack (stdlib
    servers welcome); its ``runtime:`` block is only what the image build needs (the
    command, an optional lock, optional extra packages) plus the two card facts the
    author states (OpenAI-compatible or not, Hub task).
    """

    name = "http-server"

    # The model's own server has no continuous-batching engine to configure: it needs
    # its hardware and mesh, and that is all a profile must promise.
    REQUIRED_SERVE_FIELDS = ("hardware", "mesh_device")

    # keys the manifest's ``runtime:`` block may contain for this kind
    RUNTIME_KEYS = ("command", "ready_line", "packages", "lock", "wheels", "overrides")

    # see VllmPluginLauncher.LOCK_EXCLUDES; only ttnn is built in-image for this kind.
    LOCK_EXCLUDES = ("ttnn",)

    # Readiness is decided by the server's own ready log line — the author's server
    # says when it is serving, and ``runtime.ready_line`` pins what that looks like.
    # The default matches the structured-JSON event form ("{"event": "ready", ...}")
    # the tt-metal model servers log; override it for a server that logs otherwise.
    # the log substring that marks this server's boot as done, as a CLASS attribute:
    # build.py's generated README consumes `launcher.READY_LINE` for every kind. The
    # manifest's runtime.ready_line overrides it per package (see ready_probe).
    DEFAULT_READY_LINE = '"event": "ready"'
    READY_LINE = DEFAULT_READY_LINE

    # how the card describes what ``serve`` starts. Conservative by default: the kind
    # knows nothing about the API surface, so it claims nothing. A server that IS
    # OpenAI-compatible says so in its card description.
    SERVER_DESC = "the model's own HTTP server"
    OPENAI_COMPATIBLE = False
    DEFAULT_PIPELINE_TAG: Optional[str] = None  # the author's API shape is their own

    PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

    # the two placeholders serve_argv substitutes; anything else in the command is
    # recorded verbatim. {port} is REQUIRED — a command with no {port} would ignore
    # the profile's port and serve somewhere the readiness probe never looks.
    PLACEHOLDERS = ("{host}", "{port}")

    def validate(self, m: "ContainerManifest") -> None:
        from .container_manifest import ContainerManifestError

        rt = m.runtime
        for key in rt:
            if key not in self.RUNTIME_KEYS:
                raise ContainerManifestError(
                    f"runtime key {key!r} is not valid for kind {self.name}; allowed: "
                    + ", ".join(self.RUNTIME_KEYS)
                )

        command = rt.get("command")
        if (
            not command
            or not isinstance(command, list)
            or not all(isinstance(a, str) and a for a in command)
        ):
            raise ContainerManifestError(
                f"kind {self.name} requires runtime.command, the launch argv to exec, as "
                "a list of strings — e.g. [python, \"models/demos/my_model/tools/server.py\", "
                '--host, "{host}", --port, "{port}"].'
            )

        placeholders = {
            token for arg in command for token in re.findall(r"\{[a-z_]+\}", arg)
        }
        unknown = placeholders - set(self.PLACEHOLDERS)
        if unknown:
            raise ContainerManifestError(
                f"runtime.command has unknown placeholder(s) {sorted(unknown)}; "
                f"supported: {', '.join(self.PLACEHOLDERS)}"
            )
        if "{port}" not in placeholders:
            raise ContainerManifestError(
                "runtime.command never names {port} — the command would ignore the "
                "profile's port and the readiness probe would watch the wrong one."
            )

        # Every arg that looks like a shipped script must be covered by the allowlist, or
        # the image boots into a FileNotFoundError on the author's machine instead of here.
        # "Looks like a shipped path": ends .py or .sh and is a bare path (no spaces — a
        # spaced arg is a shell snippet, not a file), at ANY depth (the common top-level
        # server.py has no slash, and bash serve.sh is a real launch shape). Runs after
        # the placeholder checks: those are the author's primary errors, and the two
        # minimal-command golden tests expect them first.
        for arg in command:
            if not (arg.endswith(".py") or arg.endswith(".sh")) or " " in arg:
                continue
            top = arg.split("/")[0]
            if not any(c.split("/")[0] == top for c in m.source.all_code_paths):
                raise ContainerManifestError(
                    f"runtime.command runs {arg!r}, which no allowlist entry "
                    "ships. Add the directory holding it to source.code (if it lives "
                    "in the tt-metal tree) or to source.extra_code (if it does not)."
                )

        ready_line = rt.get("ready_line")
        if ready_line is not None and (
            not isinstance(ready_line, str) or not ready_line.strip()
        ):
            raise ContainerManifestError(
                f"runtime.ready_line {ready_line!r} must be a non-empty string — the "
                "log substring that marks this server's boot as done (default: "
                f"{self.DEFAULT_READY_LINE!r})."
            )

    # ---- build -----------------------------------------------------------------------

    def install_lines(self, m: "ContainerManifest") -> List[str]:
        rt = m.runtime
        if rt.get("lock"):
            # The lock IS the dependency set: nothing resolves at build time, so two
            # builds a week apart produce the same environment.
            return [
                'uv pip install --python "$VENV/bin/python" -r /ctx/requirements.lock '
                f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match"
            ]
        # No lock: the author names what the server needs BEYOND tt-metal's editable
        # install (transformers, safetensors, ...). Nothing pulls torch by default here —
        # ttnn's extension modules are built against tt-metal's pinned torch, so install
        # exactly that rather than whatever resolves.
        extra = [str(p) for p in (rt.get("packages") or ())]
        if not any(re.match(r"^torch\b", p) for p in extra):
            pin = metal_torch_pin(_local_metal_tree(m))
            extra.insert(0, f"torch=={pin}" if pin else "torch")
        quoted = " ".join(shlex.quote(p) for p in extra)
        return [
            f'uv pip install --python "$VENV/bin/python" {quoted} '
            f"--extra-index-url {self.PYTORCH_CPU_INDEX} --index-strategy unsafe-best-match"
        ]

    def verify_lines(self, m: "ContainerManifest") -> List[str]:
        checks = [
            "import ttnn",
            "import torch; assert torch.__version__.endswith('+cpu'), torch.__version__",
        ]
        pin = metal_torch_pin(_local_metal_tree(m))
        if pin:
            checks.append(
                "import torch; v = torch.__version__.split('+')[0]; "
                f"assert v == {pin!r}, "
                "f'torch {v} is installed but tt-metal pins {pin}; ttnn extension "
                "modules were built against {pin} — pin it via runtime.lock'"
            )
        lines = [f'"$VENV/bin/python" -c {shlex.quote("; ".join(checks))}']
        lines += [f'"$VENV/bin/python" -c {shlex.quote(v)}' for v in m.verify]
        return lines

    # ---- serve -----------------------------------------------------------------------

    def serve_argv(self, m: Manifest, profile: ServeProfile) -> List[str]:
        command = self._runtime_command(m)
        values = {
            "{host}": "0.0.0.0",  # containers bind every interface; the publish scopes reach
            "{port}": str(profile.port or DEFAULT_PORT),
        }
        # Substitute WITHIN each arg, not only whole-arg matches: validate() accepts the
        # embedded form ("--port={port}"), so serving it literally would be exactly the
        # discover-it-ten-minutes-into-a-boot failure this kind exists to prevent. A
        # whole-arg placeholder is the same replacement under token replace.
        argv = []
        for arg in command:
            for token, value in values.items():
                arg = arg.replace(token, value)
            argv.append(arg)
        argv += profile.flat_args()
        return argv

    def serve_env(self, m: Manifest, profile: ServeProfile) -> Dict[str, str]:
        env = {**_revision_env(m), **_auxiliary_env(m)}
        # Last, so an author who sets the variable themselves still wins.
        env.update(profile.env)
        return env

    def ready_probe(self, m: Manifest) -> str:
        container = getattr(m, "container", None)
        runtime = getattr(container, "runtime", {}) if container is not None else {}
        return str(runtime.get("ready_line") or self.DEFAULT_READY_LINE)

    def boot_phases(self, m: Manifest) -> Tuple[Phase, ...]:
        """The boot's landmarks, for `serve`'s progress view (see boot_progress)."""
        return HTTP_SERVER_PHASES

    def _runtime_command(self, m: Manifest) -> List[str]:
        container = getattr(m, "container", None)
        runtime = getattr(container, "runtime", {}) if container is not None else {}
        command = runtime.get("command")
        if not command:
            raise LauncherError(
                f"manifest has no container.runtime.command, so kind "
                f"{self.name} cannot know what to serve"
            )
        return [str(a) for a in command]


def _mesh_shape_env(m: Manifest) -> str:
    """Name of the env var carrying the mesh shape, per the published manifest.

    Absent on every manifest published before the key existed, which is why it falls back
    to the FLUX.2 name rather than emitting nothing: a bundle in the wild carries whatever
    it was published with, and dropping the variable would leave its server converting
    against a default mesh with no error anywhere.
    """
    container = getattr(m, "container", None)
    runtime = getattr(container, "runtime", {}) if container is not None else {}
    return str(runtime.get("mesh_shape_env") or TtDitServerLauncher.DEFAULT_MESH_SHAPE_ENV)


def _container_app(m: Manifest) -> str:
    """The ASGI target recorded on a published manifest."""
    container = getattr(m, "container", None)
    runtime = getattr(container, "runtime", {}) if container is not None else {}
    app = runtime.get("app")
    if not app:
        raise LauncherError(
            f"manifest has no container.runtime.app, so kind "
            f"{TtDitServerLauncher.name} cannot know what to serve"
        )
    return str(app)


def _whole_number(member: Dict[str, object], key: str) -> int:
    value = member.get(key, 0)
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise LauncherError(f"member {member.get('name')}: {key} must be a whole number, "
                            f"got {value!r}") from None


class CohostLauncher:
    """``kind: cohost`` — several models served from ONE process that owns the chips.

    Only one process can open a chip, so models that share chips share a process. The
    runtime that does this is the separate ``tt-cohost`` package: its device host opens one
    mesh, boots every member in phases and serializes their device work, and each vLLM
    member keeps its own stock OpenAI server on its own port (``profile.port +
    port_offset``); the host's status endpoint is the port after the last.

    The image is built FROM an existing package image (``runtime.base_image``, whose
    tt-metal, vLLM and plugin every member shares) plus tt-cohost pinned to a commit
    (``runtime.tt_cohost``), optional extra ``packages`` and ``code`` — see
    ``build.render_cohost_dockerfile``. No tt-metal build, so ``source:`` is not used.
    """

    name = "cohost"
    REQUIRED_SERVE_FIELDS = ("hardware", "mesh_device")
    RUNTIME_KEYS = ("members", "profiles", "tt_config", "base_image", "tt_cohost", "packages",
                    "code", "lock")
    MEMBER_KEYS = ("name", "kind", "model", "port_offset", "args", "env", "kv_tokens", "app", "preload")
    BUILDS_FROM_IMAGE = True
    LOCK_EXCLUDES: Tuple[str, ...] = ()
    READY_LINE = "cohost: all members ready"
    LAUNCH_MODULE = "tt_cohost.launch"
    SERVER_DESC = "one server per member"
    # Per group, not per kind: an app-only group (speech) serves no OpenAI API. These are the
    # kind's fallbacks; openai_compatible() and default_pipeline_tag() read the members.
    OPENAI_COMPATIBLE = False
    DEFAULT_PIPELINE_TAG: Optional[str] = "text-generation"

    def serves_openai(self, runtime: Dict[str, object]) -> bool:
        """Whether the group has a vLLM member, i.e. an OpenAI server on one of its ports."""
        return any(mem.get("kind") == "vllm" for mem in runtime.get("members") or []
                   if isinstance(mem, dict))

    def validate(self, m) -> None:
        from .container_manifest import ContainerManifestError, ExtraCode, GitSource

        try:
            self.members(m.runtime, None)
            unknown = set(m.runtime.get("profiles") or {}) - set(m.profile_names())
            if unknown:   # a typo would quietly serve every member under the intended profile
                raise LauncherError(f"runtime.profiles {sorted(unknown)} name no serve profile")
            for name in m.runtime.get("profiles") or {}:
                self.members(m.runtime, name)
        except LauncherError as e:
            raise ContainerManifestError(str(e)) from None
        if not hasattr(m, "source"):   # a published manifest: the build inputs are history
            return
        rt = m.runtime
        if m.source is not None:
            raise ContainerManifestError(
                "kind cohost builds FROM runtime.base_image and takes no source: block; "
                "ship extra code with runtime.code")
        if not isinstance(rt.get("base_image"), str) or not rt["base_image"].strip():
            raise ContainerManifestError(
                "kind cohost requires runtime.base_image: the package image every member runs in "
                "(e.g. tt-model/gpt-oss-20b-fast:<tag>)")
        try:
            GitSource.model_validate(rt.get("tt_cohost"))
        except Exception:
            raise ContainerManifestError(
                "kind cohost requires runtime.tt_cohost: {repo, ref}, the tt-cohost commit the "
                "image installs (ref is pinned to a sha at package time)") from None
        packages = rt.get("packages") or []
        if not isinstance(packages, list) or not all(isinstance(p, str) and p for p in packages):
            raise ContainerManifestError("runtime.packages must be a list of pip requirement strings")
        try:
            for entry in rt.get("code") or []:
                ExtraCode.model_validate(entry)
        except Exception as e:
            raise ContainerManifestError(f"runtime.code entries need root and paths: {e}") from None

    def members(self, runtime: Dict[str, object], profile: Optional[str] = None) -> List[Dict[str, object]]:
        """The members a profile serves (every member when it has no runtime.profiles entry),
        validated: unique names and port offsets."""
        unknown = set(runtime) - set(self.RUNTIME_KEYS)
        if unknown:
            raise LauncherError(f"runtime key(s) {sorted(unknown)} are not valid for kind cohost")
        members = runtime.get("members")
        if not isinstance(members, list) or not members:
            raise LauncherError("kind cohost requires runtime.members, a non-empty list")
        for mem in members:
            bad = set(mem) - set(self.MEMBER_KEYS) if isinstance(mem, dict) else {"<not a mapping>"}
            if bad or not mem.get("name") or mem.get("kind") not in ("vllm", "app"):
                raise LauncherError(f"runtime.members entry {mem!r}: needs name, kind vllm|app; "
                                    f"unknown keys {sorted(bad)}")
            if mem["kind"] == "vllm" and not mem.get("model"):
                raise LauncherError(f"member {mem['name']}: a vllm member needs model")
            if mem["kind"] == "app" and ":" not in str(mem.get("app", "")):
                raise LauncherError(f"member {mem['name']}: an app member needs app = 'module:factory'")
        kinds = [mem["kind"] for mem in members]
        if "app" in kinds and "vllm" in kinds and kinds.index("app") < len(kinds) - 1 - kinds[::-1].index("vllm"):
            raise LauncherError("a mixed group lists its vllm members before its app members (apps capture last)")
        names = [mem["name"] for mem in members]
        offsets = [_whole_number(mem, "port_offset") for mem in members]
        for mem in members:
            _whole_number(mem, "kv_tokens")
        if len(set(names)) != len(names) or len(set(offsets)) != len(offsets) or min(offsets) < 0:
            raise LauncherError("runtime.members need distinct names and distinct port_offset values >= 0")
        chosen = (runtime.get("profiles") or {}).get(profile) if profile else None
        if chosen is None:
            return members
        if not chosen:
            raise LauncherError(f"runtime.profiles.{profile} lists no members")
        missing = sorted(set(chosen) - set(names))
        if missing:
            raise LauncherError(f"runtime.profiles.{profile} names unknown member(s) {missing}")
        return [mem for mem in members if mem["name"] in chosen]

    # ---- build: FROM runtime.base_image (build.render_cohost_dockerfile) -----------------

    def install_lines(self, m) -> List[str]:
        raise LauncherError("kind cohost images are built FROM runtime.base_image; "
                            "see build.render_cohost_dockerfile")

    def verify_lines(self, m: "ContainerManifest") -> List[str]:
        # One interpreter, after the launcher, resolved the way tt-cohost resolves them: a
        # preload hook or app factory that cannot load fails the build, not the serve.
        members = m.runtime.get("members") or []
        checks = [f"import {self.LAUNCH_MODULE}"]
        checks += [f"import {str(mem['preload']).split(':')[0]}" for mem in members if mem.get("preload")]
        apps = [str(mem["app"]).split(":", 1) for mem in members if mem.get("kind") == "app"]
        if apps:
            checks.append("import importlib")
            checks += [f"getattr(importlib.import_module({module!r}), {attr!r})" for module, attr in apps]
        lines = [f'"$VENV/bin/python" -c {shlex.quote("; ".join(checks))}']
        lines += [f'"$VENV/bin/python" -c {shlex.quote(v)}' for v in m.verify]
        return lines

    # ---- serve -------------------------------------------------------------------------

    def _ports(self, m: Manifest, profile: ServeProfile) -> Dict[str, int]:
        base = profile.port or DEFAULT_PORT
        assert m.container is not None
        return {mem["name"]: base + int(mem.get("port_offset", 0))
                for mem in self.members(m.container.runtime, profile.name)}

    def published_ports(self, m: Manifest, profile: ServeProfile) -> List[int]:
        """Every port the container listens on: one per member, then the status port."""
        ports = sorted(self._ports(m, profile).values())
        return ports + [ports[-1] + 1]

    def card_members(self, runtime: Dict[str, object]) -> List[Tuple[str, str, int, Optional[str]]]:
        """Each member's name, kind and port offset, and the ``model`` a client sends to a
        vLLM member (its ``--served-model-name`` if its args set one)."""
        rows = []
        for mem in self.members(runtime):
            args = [str(a) for a in mem.get("args") or []]
            served = next((a.split("=", 1)[1] for a in args if a.startswith("--served-model-name=")),
                          None)
            if "--served-model-name" in args[:-1]:
                served = args[args.index("--served-model-name") + 1]
            model = (served or str(mem["model"])) if mem["kind"] == "vllm" else None
            rows.append((str(mem["name"]), str(mem["kind"]), int(mem.get("port_offset", 0)), model))
        return rows

    def card_rows(self, m: Manifest, profile: ServeProfile) -> List[Tuple[str, ...]]:
        """The ready card: every member's endpoint and kind, then the host's status endpoint."""
        assert m.container is not None
        ports = self._ports(m, profile)
        rows = [(str(mem["name"]), f"http://127.0.0.1:{ports[mem['name']]}", str(mem["kind"]))
                for mem in self.members(m.container.runtime, profile.name)]
        return rows + [("status", f"http://127.0.0.1:{self.published_ports(m, profile)[-1]}")]

    def group_config(self, m: Manifest, profile: ServeProfile) -> Dict[str, object]:
        """The tt-cohost group config (``cohost_config_version: 1``) one profile serves."""
        assert m.container is not None
        ports = self._ports(m, profile)
        members = [{"name": mem["name"], "kind": mem["kind"], "port": ports[mem["name"]],
                    "model": mem.get("model", ""), "args": list(mem.get("args") or []),
                    "env": dict(mem.get("env") or {}), "kv_tokens": int(mem.get("kv_tokens", 0)),
                    "app": mem.get("app", ""), "preload": mem.get("preload", "")}
                   for mem in self.members(m.container.runtime, profile.name)]
        return {"cohost_config_version": 1, "mesh_device": profile.mesh_device, "members": members,
                "tt_config": dict(m.container.runtime.get("tt_config") or {}),
                "status_port": self.published_ports(m, profile)[-1]}

    def serve_argv(self, m: Manifest, profile: ServeProfile) -> List[str]:
        return ["python", "-m", self.LAUNCH_MODULE]

    def serve_env(self, m: Manifest, profile: ServeProfile) -> Dict[str, str]:
        # Inline, so serve needs no extra mount; tt-cohost reads TT_COHOST_CONFIG when no --config is given.
        env = {"TT_COHOST_CONFIG": json.dumps(self.group_config(m, profile)),
               "MESH_DEVICE": profile.mesh_device or ""}
        env.update(profile.env)
        return env

    def ready_probe(self, m: Manifest) -> str:
        return self.READY_LINE

    def boot_phases(self, m: Manifest) -> Tuple[Phase, ...]:
        return COHOST_PHASES


KINDS: Dict[str, object] = {
    VllmPluginLauncher.name: VllmPluginLauncher(),
    VllmForkLauncher.name: VllmForkLauncher(),
    TtDitServerLauncher.name: TtDitServerLauncher(),
    HttpServerLauncher.name: HttpServerLauncher(),
    CohostLauncher.name: CohostLauncher(),
}

# Used when a kind is unknown or predates ``REQUIRED_SERVE_FIELDS``.
_DEFAULT_REQUIRED_SERVE_FIELDS = ("hardware", "mesh_device", "max_num_seqs", "block_size")


def required_serve_fields(kind: str) -> tuple:
    """Which ``serve:`` fields a profile must carry for ``kind``.

    An unknown kind falls back to the historical set rather than raising: manifest
    validation reports a bad kind on its own, and that report should not be masked by a
    confusing complaint about missing engine settings.
    """
    launcher = KINDS.get(kind)
    return tuple(getattr(launcher, "REQUIRED_SERVE_FIELDS", _DEFAULT_REQUIRED_SERVE_FIELDS))


def launcher_for(kind: str):
    try:
        return KINDS[kind]
    except KeyError:
        raise LauncherError(
            f"unsupported kind {kind!r}; supported: " + ", ".join(sorted(KINDS))
        ) from None


def openai_compatible(kind: str, runtime: Dict[str, object]) -> bool:
    """Whether a package serves the OpenAI API: the kind's fact, or for a co-host group
    whether it has a vLLM member."""
    launcher = launcher_for(kind)
    per_group = getattr(launcher, "serves_openai", None)
    return per_group(runtime) if per_group else launcher.OPENAI_COMPATIBLE


def default_pipeline_tag(kind: str, runtime: Dict[str, object]) -> Optional[str]:
    """The Hub task a package serves when its author states none; none for an app-only group."""
    launcher = launcher_for(kind)
    per_group = getattr(launcher, "serves_openai", None)
    return None if per_group and not per_group(runtime) else launcher.DEFAULT_PIPELINE_TAG
