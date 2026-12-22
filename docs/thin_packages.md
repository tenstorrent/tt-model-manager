<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. -->
# Thin (v6) model packages

> **Status: runnable today.** This page is the design and `deps`-schema reference. **How to build
> one** — the canonical layering, the steps, and the checks — is
> [E2E_RECIPE_V6.md](E2E_RECIPE_V6.md); agents follow the `tt-model-thin-package` skill. In short:
> **stock `ttnn`** from PyPI, tt-transformers as **tooling only**, the **model's own code shipped in
> the bundle** (`extra_code/`), and custom kernels only as **`generic_op` wheels**.
>
> Do not pin a wheel of the *whole* `models/` tree to make a thin bundle work. It ships every
> other model's code with yours (thousands of files to run a few dozen).

A **thin (v6) bundle** keeps the self-contained boundary between models (its own uv-managed venv)
but builds that venv from **pip dependency pins plus bundled wheels**, with the model's code
shipped in the bundle, instead of embedding the full platform. There is **no embedded or forked
`ttnn` wheel and no `metal/` tree**.

## What a thin bundle contains
```
<org>/<model>/
  tt_kernel_manifest.json     # schema_version "6"; carries a `deps` block (below)
  model.py                    # the entry point; `--main-class model:Class` resolves it (PYTHONPATH=$HERE)
  requirements.txt            # pip pins: stock ttnn (+ torchvision). No index options in this file
  constraints.txt             # fully resolved pins applied to every install step (--constraints)
  vllm-overrides.txt          # numpy<2 / opencv pins for the empty-target vLLM build (see below)
  wheels/                     # bundled wheels installed BY PATH: vllm-tt-plugin (the vLLM integration),
                              # any generic_op custom-op wheel, a tooling-only tt-transformers wheel
                              # [+ optional prebuilt vLLM wheel]
  extra_code/                 # the model's own code (and any pure-Python ops), first on PYTHONPATH (issue #127)
  vllm_models/<name>/vllm_metadata.json   # EXTRA_MODELS_DIR contract (arch -> main_class)
  install.sh  run.sh
  # weights: NOT embedded. Hugging Face (HF) pointer in the manifest
```

## Manifest `deps` block (schema 6)
- `python`: pinned interpreter (uv provisions it into the bundle)
- `requirements`: the pins file (default `requirements.txt`): stock `ttnn` and what the venv needs from
  an index. **No index options** (`--extra-index-url` and the like) — pip and uv honour them inside the
  file, and they re-rank indexes for the whole resolve (see Install / serve)
- `constraints`: optional fully resolved pins applied to every dependency-resolving install step
  (`--constraints`). Treat it as required: it is what turns an index-ranking problem into a loud
  failure instead of a silent downgrade
- `wheels`: bundle-relative wheels installed **by path** (`vllm-tt-plugin`, then any `generic_op` wheels)
- `wheels_dir`: the dir holding them (`wheels`), also put on `--find-links`
- `custom_ops`: bundle-relative paths of the shipped `generic_op` wheels `model.py` actually
  **imports**, auto-recorded at package time, so you never hand-maintain the list. Metadata only
  (discovery/provenance): a subset of `wheels`, it does **not** drive installation, and how you
  ship/import ops is unchanged (`--ops-wheel` still installs by path). Omitted from the manifest
  when empty. What counts as a custom op, and what detection does not see:
  - **Only `--ops-wheel` wheels are scanned.** A `--models-wheel` (or the plugin wheel) is never
    a candidate, so a bundle that ships its model code only via `--models-wheel` records none.
  - **Only wheel-shipped ops count.** Pure-Python op code shipped in the bundle as source rather
    than as a wheel (for example an `--extra-code` tree) is not recorded, even when `model.py`
    imports it.
  - A wheel matches by the top-level packages it provides. The tt-metal platform and models names
    (`models`, `ttnn`, `tt_lib`, `tt_metal`, `tracy`) never count, so a models wheel passed as
    `--ops-wheel` is not recorded just because `model.py` does `from models...`. `tt_transformers`
    is **not** on that list: if you ship the tooling-only tt-transformers wheel via `--ops-wheel`,
    do not import `tt_transformers` in `model.py`, or it is recorded as a custom op.
  - **Only `model.py` is scanned**, statically. An import in a helper module, a dynamic import
    (`importlib.import_module(...)`, `__import__`), or an op reached only by
    `ttnn.generic_op("name", ...)` with no Python `import` is not detected (still shipped and
    served, just not listed).
- `vllm`: the empty-target vLLM install step (below): `version`, `target_device` (`empty`),
  `overrides` (the pins file), `common_requirements` (optional bundled copy, else fetched),
  `wheel` (optional prebuilt empty-target wheel). `None` for a non-vLLM model.
- `model_dir`: where `model.py` lives (default the bundle root), used as PYTHONPATH at serve
- `extra_code_dir`: a shipped tree of **pure-Python** code — the model's own package, and any
  hand-written ops that compose stock `ttnn` — staged under `extra_code/` and put on PYTHONPATH
  **ahead of** `model_dir` so `import <pkg>` resolves (`--extra-code <dir>`). This is where a
  model's code lives in the canonical shape, rather than inside tt-transformers. Custom kernels go
  in a `generic_op` wheel (`--ops-wheel`). For a new registered C++ `ttnn` op or a forked build,
  stay on v5/v5.1.
- `verify`: `python -c` statements run at the end of `install.sh`, after the venv is built
  (`--verify <stmt>`, repeatable) — sanity-import the shipped tree, or assert the `ttnn` version it
  was validated against (the installed `ttnn` is only concrete post-install). A failing check fails
  the install.
- `serve_profiles` / `default_profile`: optional named launch variants of the same install (see
  [Serve profiles](#serve-profiles)). Omitted from the manifest when the bundle declares none.

## Install / serve
`install.sh` builds the venv with uv (`uv venv --relocatable --python <pin>`), then installs in
this order. The order matters:

1. **Engine**: `uv pip install -r requirements.txt` (stock `ttnn`). This lands `torch` and `numpy<2`
   FIRST so vLLM's deps resolve against them. `torch` must be the CPU build, so this step adds the
   PyTorch CPU index.

   The CPU index is scoped to the torch family with uv's `--torch-backend cpu` (uv 0.6.9 or newer;
   `install.sh` stops with a clear message on an older uv). Every other package, `certifi`, `requests`,
   `urllib3` and `idna` included, resolves from PyPI, so `--constraints` and wider dependency closures
   work in this step. (Earlier versions used `--extra-index-url`, which made uv take those packages
   only from the CPU index at 2022 versions. Bundles staged by those versions keep the old
   `install.sh`; restage them.)
2. **vLLM core (empty target)**: this is **not** a pip pin. It is **stock upstream vLLM built with
   `VLLM_TARGET_DEVICE=empty`** (NOT the CUDA `vllm` on PyPI), exactly mirroring the plugin's
   [`docs/install-vllm-tt.sh`](https://github.com/tenstorrent/vllm-tt-plugin/blob/main/docs/install-vllm-tt.sh):
   - `uv pip install --override vllm-overrides.txt -r <vLLM v0.25.1 common.txt>`. The overrides pin
     `opencv-python-headless==4.11.0.86` and `numpy>=1.24.4,<2` so ttnn's `numpy<2` is not bumped
     (opencv is vLLM's only numpy-2 puller and no Tenstorrent-registered model uses its video
     path). The upstream `common.txt` is fetched from the pinned tag unless a copy is bundled.
   - `VLLM_TARGET_DEVICE=empty uv pip install --no-deps --no-binary vllm vllm==0.25.1` builds vLLM
     from source. (Or, if a prebuilt empty-target wheel is bundled, `uv pip install --no-deps <wheel>`.)
   The `tt` platform is supplied by the plugin at runtime. `VLLM_TARGET_DEVICE` is a **build-time**
   var only and is not set at serve.
3. **Plugin and custom ops**: `uv pip install [--find-links wheels] <vllm-tt-plugin + generic_op wheels>`,
   installed by path AFTER vLLM. The plugin's `pyproject` omits `vllm`, so this step
   does not re-resolve or clobber the empty-target build.

`run.sh` wires the engine env (`LD_PRELOAD` of `_ttnncpp.so`, `TT_METAL_HOME` at the installed
`ttnn`, `EXTRA_MODELS_DIR`, caches under the folder, HF weights in the shared HF cache) and
launches vLLM with `PYTHONPATH=$HERE` so `model.py` imports. `tt-model pull` and `serve` route a thin bundle through
the generated `install.sh` and `run.sh`.

> **Why vLLM is built at install rather than pinned:** the plugin runs against a vLLM compiled for an *empty* device
> target so it can inject the `tt` platform out-of-tree. The PyPI `vllm` wheel is CUDA-built and
> would break that. A resolvable `vllm` pin anywhere (requirements, or the plugin's own deps) would
> silently uninstall the empty build and pull the CUDA wheel. That is why the plugin's `pyproject`
> omits `vllm` and why vLLM is installed in its own `--no-deps` step.

> **On `run.sh`:** the serving launcher is a generated `run.sh`, and `tt-model serve` runs
> `bash <bundle>/run.sh`. It is a shell wrapper rather than Python inside `serve` because
> `LD_PRELOAD` of `_ttnncpp.so` must be set **before** the interpreter starts, so it cannot be done
> from inside `tt-model`'s own process. `run.sh` also makes the bundle runnable without `tt-model`
> (`bash run.sh`); `tt-model serve` is the managed wrapper. The author does not write it.
> `package-thin` generates it; the author writes `model.py`.

## Serving in the background

`tt-model serve <id>` serves a v6 bundle the way it serves a container package. It starts
`run.sh` in its own session with its output in `.serve.log` in the install folder (beside the
`.serve.pid` file `stop` and `ps` read), and shows the boot as a checklist of its landmarks:
engine started, device opened, weights loaded, KV cache configured, warmed up. When the log
reaches the ready line (`Application startup complete`) the list is replaced by one `✓ ready`
line and a card with the endpoint, and `serve` returns with the server still running. A
`tt-dit-server` bundle gets the same landmarks as the container kind of that name. If the server
exits during boot, or is not ready within `TT_MODEL_READY_TIMEOUT` seconds (default 4 hours),
`serve` prints a diagnosis card instead. Ctrl-C during the boot stops the watching, not the server.

```bash
tt-model serve you/mymodel              # watch the boot, return once ready
tt-model serve you/mymodel --detach     # return as soon as the server is running
tt-model logs you/mymodel -f            # the raw server output; returns when the server exits
tt-model stop you/mymodel
```

`--detach` skips the wait. If `run.sh` exits within the first couple of seconds, it fails with the
tail of the log instead. `--foreground` keeps `run.sh` attached to the terminal with its raw
output, until it exits or Ctrl-C stops it, for a process supervisor that expects `serve` to keep
running. Each serve starts a new log, and `stop` keeps it, so `tt-model logs` still shows why the
last run ended. A second `serve` of the same install is refused while one is running.

## Chip placement

`tt-model serve` places a v6 bundle server on chips no other model server holds, as it does a
container package. It counts the chips the bundle (or the chosen serve profile) needs, picks free
ones (whole boards for a multi-chip mesh), and starts `run.sh` with `TT_VISIBLE_DEVICES` set to
them. `run.sh` already honours that variable as a grant: the device driver opens only those chips,
and `run.sh` points `TT_METAL_VISIBLE_DEVICES` at the first N of them. `--device-id 2,3` pins the
chips instead; the count must match, and a chip in use is refused.

A chip counts as taken when a container holds it, when a process has it open, or when `serve`
placed a bundle server on it (from the moment it starts, before the server opens the device; the
server carries `TT_MODEL_DEVICE_IDS`). So a container and a bundle on the same host never get the
same chips. `serve` also refuses when fewer free 1 GiB hugepages remain than chips it needs. A
bundle needs no docker: when docker cannot be asked, only host processes are checked.

If `TT_VISIBLE_DEVICES` or `TT_METAL_VISIBLE_DEVICES` is already set in the environment (by an
operator or a scheduler), `serve` leaves the choice to it and does not pick.

## Several instances

`tt-model serve <id> --name <name>` runs another instance of the same install, as it does for a
container package. Each instance has its own pid and log file (`.serve.<name>.pid`,
`.serve.<name>.log`), its own chips (picked so they do not collide, see
[Chip placement](#chip-placement)) and its own port (the walk from 20000 also skips the ports of
bundle servers still booting). A name is lowercase letters, digits and `-`, up to 32 characters.

```bash
tt-model serve you/mymodel --name a --detach
tt-model serve you/mymodel --name b --detach
tt-model ps                          # both, with their chips and endpoints
tt-model logs you/mymodel --name b -f
tt-model check "hello" --name b
tt-model stop you/mymodel --name a   # without --name: every instance
```

Serving a name that is already running is refused. `logs` without `--name` shows the unnamed
instance, or the first named one when there is no unnamed one.

`tt-model deploy up <file>` places several instances at once, of bundles and container packages
alike, and waits for all of them (see [multi_model.md](multi_model.md)).

## Serve profiles
One install can serve more than one hardware shape, for example a 2-chip Blackhole setup and a
single P150. Declare each shape as a **serve profile** with `package-thin --profiles <file>`, and
name the default with `--default-profile <name>` (otherwise the first profile is the default). A
bundle with no profiles has one launch config, exactly as before.

The profiles file is a YAML list. Every field except `name` is optional, and a field a profile
leaves out inherits the bundle-level value from `--device-count`, `--mesh`, `--mesh-fabric`,
`--env` and `--extra-arg`:

```yaml
- name: bh2
  description: Two Blackhole chips
- name: p150
  description: A single P150
  device_count: 1
  mesh: 1x1
  env:
    FLUX3_MESH: 1x1
    FLUX3_DIT_WDT: bfp8
  extra_args:
    - --stage-overrides
    - {"0": {"devices": "0"}}
```

```bash
tt-model package-thin ... --device-count 2 --mesh 1x2 --env FLUX3_MESH=1x2 \
  --extra-arg --stage-overrides --extra-arg '{"0": {"devices": "0,1"}}' \
  --profiles profiles.yaml --default-profile bh2
```

| field | effect |
|---|---|
| `name` | letters, digits, `.`, `_` or `-`; unique |
| `description` | shown by `tt-model profiles` |
| `device_count` | chips this profile uses (sizes the chip grant `run.sh` takes) |
| `mesh` | topology for `MESH_DEVICE`, e.g. `1x1`; an `NxM` mesh must match `device_count` |
| `fabric` | fabric config; defaults to the bundle's, but a 1-chip profile runs fabric-off |
| `env` | merged over the bundle's `--env` (the profile wins on a shared key) |
| `extra_args` | **replaces** the bundle's `--extra-arg` list; `[]` drops them. A YAML mapping or list item is written as one JSON token |

`package-thin` refuses duplicate names, a default that is not a profile, and a mesh that does not
match the profile's chip count (including a mesh the profile inherits). A `tt-dit-server` profile
cannot set `extra_args`, because that kind passes none to its app.

At serve time `run.sh` reads `TT_MODEL_PROFILE` (default: the default profile), applies that
profile's chips, mesh, env and args, and exports `TT_MODEL_PROFILE` so `tt-model ps` can show it.
An unknown name stops `run.sh` with exit code 2 and the list of profiles. The profile's args come
before anything passed to `run.sh`, so a caller's own argument still wins. This works the same for
every `deps.kind`. `tt-model serve <id> --profile <name>` sets the variable for you,
`tt-model profiles <id>` lists the profiles, and `pull`'s device-count check only needs the
smallest profile's chips.

## Serving front end: `deps.kind` picks vLLM or a direct ASGI app

The engine, bundle, and install are **modality-agnostic** and shared. The one modality-specific
layer is the **serving front end**, picked by `deps.kind` (default `"vllm"`, the only behavior v6
had before this field existed). It sits inside the `Deps` block rather than as a new top-level
`serve.kind` to match how the v5.1
CONTAINER schema already scopes its own `kind` inside its own schema-specific block
(`ContainerSpec.kind`, see `launchers.py`) rather than as a separate manifest field.

- `"vllm"`: `run.sh` launches vLLM's OpenAI server; `vllm_metadata.json` / `EXTRA_MODELS_DIR`
  registers `Manifest.entrypoint` (arch and `module:Class`) with the plugin. Needs `deps.vllm` (the
  empty-target vLLM build step) and `Manifest.entrypoint`.
- `"tt-dit-server"`: for a model with no tokens, key-value (KV) cache, or continuous batching
  (diffusion, vision-language-action, and similar), where vLLM has nothing to do. `run.sh` serves
  `deps.app` (a `"module:attribute"` Asynchronous Server Gateway Interface (ASGI) target) directly
  with uvicorn instead. There is no vLLM step regardless of `--vllm`/`--no-vllm`, no
  `vllm_metadata.json`, and no `Manifest.entrypoint`. This mirrors what the same-named v5.1
  CONTAINER kind already does (`launchers.TtDitServerLauncher`), so an author who has published a
  `tt-dit-server` container recognizes the same term and shape here.

```mermaid
flowchart TB
  subgraph shared1["SHARED: same v6 bundle for every model type"]
    w["Pointer to weights"] --- man["Manifest (deps.kind + config)"] --- mp["model.py / app.py + extra_code/ (your model)"] --- venv["uv venv: stock ttnn + tooling + generic_op"]
  end
  shared1 --> fork{{"manifest: deps.kind ?"}}
  fork -->|"vllm  (default)"| llm
  fork -->|"tt-dit-server"| other
  subgraph llm["LLM"]
    l1["run.sh → vLLM OpenAI server"] --> l2["vllm_metadata.json (EXTRA_MODELS_DIR)"] --> l3["model.py = generator adapter"] --> l4["POST /v1/chat/completions"]
  end
  subgraph other["Diffusion / vision-language-action / ..."]
    o1["run.sh → uvicorn deps.app"] --> o2["app.py brings its own ASGI API"] --> o3["app.py = pipeline (for example UNet/VAE, or a vision+LLM stack)"] --> o4["whatever routes app.py declares"]
  end
  llm --> eng["SHARED ENGINE: ttnn + generic_op on the Tenstorrent card (+ SFPI, firmware)"]
  other --> eng
```

The **model code** itself (an LLM adapter, a diffusion pipeline, or anything else) ships in the
bundle — `extra_code/` plus `model.py` or `app.py` — rather than in `tt-model` or in a shared models
wheel. The engine already runs it; `tt-model` only renders the install and serve scripts.

## The model's task: `deps.card.pipeline_tag`

A thin bundle records the Hugging Face task it serves (`text-generation`, `text-to-image`,
`text-to-speech`, ...) in its manifest, under `deps.card` — the same `CardSpec` a v5.1 container
package carries as `container.card`. The manifest is the one source: `package-thin` writes the
task into the README frontmatter (`pipeline_tag:`) on push, and a pulled bundle answers it offline
from its installed manifest (`tt-model check` picks its request from it; tools such as `tt-cli`
read it from the same file).

```bash
tt-model package-thin me/moss-image --kind tt-dit-server --app moss_image_app:app \
    --pipeline-tag text-to-image ...
```

- `--pipeline-tag` sets it. An authored `--readme` that already has a `pipeline_tag:` is taken as
  the answer; a flag that contradicts it is refused, so the manifest and the card cannot disagree.
- Omitted, it is the kind's default: `text-generation` for `vllm`. A `tt-dit-server` app has no
  default (its API is the author's own), so `package-thin` warns that no task was recorded.
- The value must look like a Hub task id (lowercase words joined by hyphens); it is not checked
  against a fixed list, since the Hub adds tasks.
- A bundle published before this field existed has no `deps.card`; readers treat that as
  "unknown", never as "no task".

## Host prerequisites
A Tenstorrent PCIe **card**, its **firmware and driver**, and **SFPI** (the SFPU programming
interface compiler). SFPI is a separate, externally managed host dependency, provisioned by
`tt-cli` or installed by the user on a bare host. It is **not** in `ttnn` and **not** in the venv.
No separate TT-Metalium™ install is needed; the TT-Metalium runtime rides inside `ttnn`.

## Author a thin bundle from a model that works on your host

A thin package is not the engine. It is your model's code plus the recipe to rebuild its venv
anywhere. The step-by-step procedure, with the checks that prove the result, is
[E2E_RECIPE_V6.md](E2E_RECIPE_V6.md) (agents: the `tt-model-thin-package` skill). This section maps
what you have to where it lands.

### What "working on your host" must already include, and where it lands
| You have (working host) | Becomes (in the package) |
|---|---|
| your model's **code**, as its own package, built on tt-transformers' **tooling** | `extra_code/<model_pkg>/`, first on PYTHONPATH |
| a thin **`model.py`** that imports your ops wheel and re-exports the vLLM adapter class | shipped at the bundle root; `--main-class model:<Class>` |
| *(if you wrote custom kernels)* a **`generic_op` wheel**, running on **stock** `ttnn` | `wheels/`, installed by path (`--ops-wheel`); recorded in `deps.custom_ops` |
| the tt-transformers you built against | a **tooling-only** wheel (no `models/`) in `wheels/`, installed by path |
| the **exact `ttnn` version** you ran (stock, from PyPI) | `requirements.txt` pin |
| every resolved package version (`uv pip freeze`) | `constraints.txt` (`--constraints`) |
| the **`vllm-tt-plugin`** wheel (the vLLM integration) | `wheels/`, installed by path |
| the **vLLM** you served with: stock upstream, built `VLLM_TARGET_DEVICE=empty` | `install.sh` step (`deps.vllm`); ideally a prebuilt wheel via `--vllm-wheel` |
| the **serving entrypoint**: the HF architecture name and the adapter class | `vllm_metadata.json` (`arch` to `main_class`) |
| the **weights** (an HF repo id, pinned) and the **serving configuration** you validated (mesh, context, sequences, block size, the `tt` config, env, tool and reasoning parsers) | manifest pointer + `resources`/`mesh`/`env`/`capabilities` |

**Do NOT put `vllm` in `requirements.txt`.** vLLM is installed by `install.sh` as stock upstream
vLLM built `VLLM_TARGET_DEVICE=empty` (the [`vllm-tt-plugin`](https://github.com/tenstorrent/vllm-tt-plugin)
recipe). A resolvable `vllm` pin would pull the CUDA wheel and clobber that build. SFPI and firmware
are external host deps and are also **not** in `requirements.txt`.

**Do NOT** ship a forked or custom-built `ttnn`, contribute your model into tt-transformers, or pin a
whole-`models/`-tree wheel to run one model. Each produces a bundle that installs and serves, which
is why the mistake persists; see [the canonical shape](E2E_RECIPE_V6.md#the-canonical-shape) for why
each is wrong.

**Flags whose behaviour is easy to misread:** `package-thin <org>/<name> --out <dir>` stages **and**
pushes — stage-only means omitting the positional repo id. `--provenance` takes a **path** to a JSON
file. `--tt-config-json` needs a `tt-model` that understands `resources.tt_additional_config`; an
older one ignores the field without an error and serves without those settings.

## Testing it in the lab
1. Stage it: `tt-model package-thin --out /tmp/thin ...` (no positional repo id).
2. Copy and install: `cp -r /tmp/thin /tmp/thin-test && bash /tmp/thin-test/install.sh`. It builds the
   venv (ttnn, then empty-target vLLM, then the bundled wheels) and runs the `--verify` guards. Needs
   SFPI on the host. Without `--vllm-wheel` the vLLM step builds from source (needs a C/C++ toolchain
   and network for `common.txt`).
3. Serve it: `bash /tmp/thin-test/run.sh --port 20000`, wait for `Application startup complete`, then
   verify (identity, coherent text, tool calling and reasoning where declared). `tt-model serve` takes
   a pulled `<org>/<name>`, not this local folder.
4. Once pushed, repeat 2–3 through `tt-model pull` / `tt-model serve` to prove the published copy.
