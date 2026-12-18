# Container (v5.1) model packages

> **Status.** The v5.1 container path is **merged and on `main`**
> ([PR #37](https://github.com/tenstorrent/tt-model-manager/pull/37), with
> [#50](https://github.com/tenstorrent/tt-model-manager/pull/50) adding the `tt-dit-server`
> kind, [#51](https://github.com/tenstorrent/tt-model-manager/pull/51) making the image
> digest its identity, and [#167](https://github.com/tenstorrent/tt-model-manager/pull/167)
> adding the `http-server` kind). The design is additive: `container` is a new optional block on the
> existing manifest, so v5/v6 are untouched. A few items are called out below as
> **planned**; everything else is implemented.

A **container package** ships the whole platform *inside an OCI image*: Ubuntu, the built
tt-metal tree, vLLM, the Tenstorrent vLLM plugin, and the model's own code — all pinned,
all inside. A consumer needs only **Docker and a Tenstorrent card**: no tt-metal, no vLLM,
no venv, no matching Python or OS. The image is the wall.

## Where it sits among the three packaging paths

| | ships | consumer must have | who assembles the platform |
|---|---|---|---|
| **v5** self-contained | the author's `ttnn`/vLLM/plugin **wheels** + a `tt-metal-community` tree | a TT card + firmware | the consumer, at `pull` (wheels installed into the bundle's own venv) |
| **v6** thin | a pinned pip spec (no wheels) | a TT card + a matching platform | the consumer, at `pull` (a pinned venv resolved from an index) |
| **v5.1** container | an **OCI image** with OS + tt-metal + vLLM + plugin + code baked in | **Docker** + a TT card | the **author**, once, at `package` (build time) |

v5 rebuilds the world on the consumer's host, which is why the host's glibc, Python,
tt-metal and vLLM all have to cooperate — much of `packaging.py` (wheel tags, glibc floors,
auditwheel repair) exists to negotiate that. v6 trims the payload to a pinned spec but still
resolves a venv on the consumer's box. **v5.1 moves the assembly to the author**: the image
is built once, and nothing about the consumer's host can matter because there is no host
interpreter or host platform in the picture. `compare()` needed no container branch at
all: it already checked only the two facts an image cannot carry — the **arch** its binaries
were built for (fatal) and whether the box has **enough chips** for the chosen profile
(forceable). Wheel interpreter/platform tags are checked separately at install, on the v5
path only.

## Weights stay a pointer

The image never bakes in weights. `weights:` is an HF repo id (optionally pinned to a
revision and filtered by patterns); at `pull` time it is downloaded into the **consumer's
own HF cache** under the consumer's own token. A small image serves a large model — a ~2 GB
image can front a 57 GB checkout — and the same image works for anyone regardless of which
weights revision they are entitled to.

## Provenance: authored `main`, published `<sha>`

The other half of the idea is trust. The manifest an author writes may say `ref: main`; the
manifest that gets **published** pins `ref: 9350f5ae…`. `package` resolves every floating
ref (the tt-metal tree, the plugin, the weights revision) to a commit before staging and
records it in the wire manifest's `built:` block. A plugin that moved under a
validated model is the exact failure this guards against.

## Authoring: one YAML file, one command

The entire authoring interface is a single YAML file — `tt-model.yaml`, committed next to
the model in the tt-metal fork so the serving recipe is reviewed in the same PR as the model
code (recommended, but it can live anywhere). There are no per-field flags:

```bash
tt-model package --container tt-model.yaml          # builds the image, stages the repo dir
tt-model serve   build/my-model/tt_kernel_manifest.json   # prove it locally
tt-model push    build/my-model --private           # publish to the Hub
```

To also list it in the community catalog, push it public and opt in — the same
`tt-model-catalog` tag the v5/v6 path writes, added after the upload so it lands on the
model card `package` generated:

```bash
tt-model push build/my-model --public --publish     # upload + list
tt-model publish   you/my-model                     # list one pushed earlier
tt-model unpublish you/my-model                     # delist (repo untouched)
```

### Writing the YAML with Claude Code

You do not have to write `tt-model.yaml` from scratch. This repo ships a skill that reads a
model directory in a tt-metal checkout, works out its import closure and serve recipe, and
interviews you for what the directory cannot tell you (hardware label, mesh, context length,
tool-call parsers):

```bash
/tt-model-yaml models/demos/blackhole/my_model
```

It is scoped to v5.1 **only** — v5 "fat" and v6 "thin" bundles are authored with CLI flags
and have no manifest file, so the skill declines those rather than emitting a YAML they
cannot read. Source: [`.claude/skills/tt-model-yaml/`](../.claude/skills/tt-model-yaml/).

Validation is front-loaded: everything knowable without hardware — arch, kind, the mesh vs
hardware chip-count cross-check, required launch fields, that `runtime.extra_models_dir` is
covered by the `source.code` allowlist, that every `source.code` path actually exists — is
checked at *load* time (`ContainerManifest.validate_semantics` /
`validate_sources_exist`), because the alternative is finding out ten minutes into a build.

### The YAML schema

Fields, from `src/tt_kernel/container_manifest.py`:

| field | meaning |
|---|---|
| `schema` | `"5.1"` — a string so YAML cannot turn it into a float. Same number the published manifest carries as `schema_version`. |
| `repo` | the namespaced HF id `push` publishes to, e.g. `you/my-model`. |
| `name` | the model name; also the default image repository. |
| `weights` | an HF id **or** a `{repo, revision, allow_patterns, ignore_patterns}` mapping. A pointer — never baked in. Pin a revision so a consumer gets the weights you validated, not whatever the default branch points at today. |
| `auxiliary_weights` | optional list of extra weight pointers (same HF id / `{repo, revision, ...}` shape), for a model that needs more than one checkpoint — a drafter or an adapter alongside the base. Each is pinned and fetched the same way and exported to the container as `TT_AUXILIARY_WEIGHTS=repo@rev,…`. **Note:** an auxiliary entry's `allow_patterns`/`ignore_patterns` pin the *published* bundle but do **not** reach the serve-time prefetch — an online first start fetches the whole aux repo. Narrow it by pre-fetching with the patterns, or keep aux repos lean. |
| `kind` | the serving stack + launch command: `vllm-plugin` (default), `vllm-fork`, `tt-dit-server`, or `http-server`. See below. |
| `arch` | `blackhole` or `wormhole_b0` — fixed by the build; every profile shares it. |
| `source.tt_metal` | a local checkout path (default, hermetic — packages exactly the tree you validated, uncommitted work included) or `{repo, ref}` to clone in CI. |
| `source.code` | an **allowlist** (min one entry) of paths, relative to the tt-metal tree, that are **exactly** what ships. Staged to `code/`, uploaded to HF as browsable files, and `COPY`'d into the image as the *only* `models` package. Under-listing fails the image's own build-time import check, on the author's machine. |
| `source.ubuntu` | base image version, e.g. `"22.04"`. |
| `source.python` | interpreter, e.g. `"3.12"` — independent of ubuntu; `uv` provides it. |
| `runtime` | kind-specific (see below): the vLLM form, the plugin form, `extra_models_dir`, an optional `lock`, extra `wheels`, resolution `overrides`. |
| `serve` | the launch defaults every profile inherits (`ServeSettings`): `port`, `mesh_device`, `hardware`, `max_num_seqs`, `block_size`, `max_model_len`, `capabilities` (tool/reasoning parsers), `additional_config`, `env`, `args`. |
| `serve_profiles` | optional list of named `ServeProfile`s; each deep-merges over `serve:`. Omit entirely for a single-configuration model. |
| `default_profile` | required when more than one profile is declared — the author decides the default, not the consumer's luck. |
| `verify` | build-time Python assertions run **inside the finished image**, on top of the launcher's own import checks. |
| `image` | where the built image is published: `registry: hf` (default) or a real registry namespace. |
| `card` | the model-card text the tool cannot derive, each field rendered in a fixed place the renderer owns. In card order: `attribution` (a block quote under the title, crediting the model the package serves), `description` (the lede: size, architecture, what it does — the hardware sentence is generated after it), `intended_use` (*Intended use*), `prerequisites` (extra bullets under the generated *Prerequisites*, which already list the tt CLI, Docker and the board), `quickstart` (appended under the generated `tt serve` command), `usage` (appended under *Capabilities*, after the derived endpoint text — where a non-OpenAI server documents its request shapes), `performance` and `limitations` (both always rendered — an italic "not provided" placeholder when empty, and both required for a catalog listing: see [publishing.md](publishing.md)), `licensing`, `related`. `performance` opens with an eval table (each accuracy or eval result beside the reference model's figure); for an LLM it then carries a speed table with one row per serving profile and the columns profile, ISL, OSL, concurrency, N, TTFT, prefill and decode tok/s/u, and E2EL; `package` warns when one is missing. The retired keys `architecture`, `status`, `out_of_scope_use` and `risks` still load for one release, folded into `description` or `limitations` with a warning. Frontmatter, under the Hub's own keys: `license` (`{id, name, link}` — `id` must be a lowercase Hub licence identifier or `other`; `name` and `link` are emitted **only** beside `id: other`, which is the case the Hub documents them for, and ignored otherwise), `pipeline_tag` (defaults to `text-generation` for the vLLM kinds), `base_model` (defaults to the weights repo), `summary` (optional <= 80-char one-line blurb written to `tt_model_summary` and shown next to the repo name in `tt-model search`). Bundles already published pick up the template on their next `tt-model package --container`; nothing rewrites a live card. The annotated block is in [`examples/container-example.yaml`](../examples/container-example.yaml). |

`max_num_seqs` and `block_size` are **required after profile merge** — the TT backend
rejects vLLM's own defaults. `mesh_device` must be a value from the plugin's closed
`MESH_DEVICE` table (or a literal `"(rows, cols)"` tuple); anything else is refused at load
rather than raising ~10 minutes into a boot. The `hardware`↔`mesh_device` cross-check is the
only relationship tt-model asserts between the two: a label like `p300x2` means 2 dual-chip
boards → 4 chips, and the mesh must open exactly that many chips. Both are stated because one
cannot be derived from the other in general (`P150x4` and `P300x2` are both a `(1, 4)` mesh).

`hardware` names **boards**, never the box they sit in — `<board>[xN]`, board one of `p100`,
`p150`, `n150`, `e150`, `p300`, `n300` (a board-revision letter like `p300c` is fine). A label
outside that grammar is refused at load, because a label tt-model cannot read is one whose
`device_count` it would have to invent and whose cross-check it would skip — a 4-chip model
publishing `device_count: 1` with nothing said. Box names (`QB2`, `T3K`, `TG`) belong in
`mesh_device`: a QB2 is `hardware: p300x2`, a T3000 is `hardware: n300x4`.

### `kind`: the serving stack

- **`vllm-plugin`** (default) — stock `vllm==X.Y.Z` from PyPI (built from sdist in the image
  with `VLLM_TARGET_DEVICE=empty`) plus the standalone `tenstorrent/vllm-tt-plugin`.
  Upstream vLLM's platform-plugin API means a hardware backend no longer needs a fork; this
  is where Tenstorrent is heading. Launched with `vllm serve`. Its `runtime:` block wants a
  `vllm` source (`{version}`, `{wheel}`, or `{path}`), a `plugin` source (`{path}` — the
  default — or `{repo, ref}` or `{version}`), and `extra_models_dir` (the directory the
  plugin scans for per-model `vllm_metadata.json` files, which must be covered by
  `source.code`). Run on hardware.
- **`vllm-fork`** — the `tenstorrent/vllm` fork with the plugin in-tree, both installed
  editable, launched through tt-metal's readiness runner. The older arrangement. Its
  `runtime:` wants `vllm: {repo, ref}` (the fork) and `model_dir` instead of a plugin
  block. Argv-tested but not yet run on hardware.
- **`tt-dit-server`** — a diffusion model behind its own HTTP app, launched with
  `python -m uvicorn`. A diffusion transformer has no tokens, no KV cache and no continuous
  batching, so vLLM has nothing to do: this kind installs a small HTTP stack (fastapi /
  uvicorn / pydantic / pillow) instead of an engine, and the serving code is the model's
  own — the ASGI app tt-metal ships under `models/tt_dit/server/<model>`. Its `runtime:`
  wants `app` (`"module.path:attribute"`, which `source.code` must ship) and optionally
  `packages`, `lock`, and `mesh_shape_env`. Because there is no engine, `max_num_seqs` and
  `block_size` are **not** required for this kind — only `hardware` and `mesh_device` are.
  Run on hardware: FLUX.2-dev on a QB2 (2× p300c, 4 chips).

  These servers read the resolved mesh **shape** (`"2x2"`) from an environment variable that
  each one names for itself. `mesh_shape_env` says which; it defaults to `FLUX2_MESH_SHAPE`,
  the model this kind was built for, so a *second* diffusion model should set its own. The
  value is always derived from `mesh_device`, so the SKU and the shape cannot drift — never
  hand-write the shape into `serve.env`.

- **`http-server`** — the model's own HTTP server, launched by its own argv. For a stack
  that is neither a vLLM arrangement nor a diffusion ASGI app (a stdlib
  `ThreadingHTTPServer` behind a validated `serve*.sh`, say). Its `runtime:` wants
  `command`, the launch argv recorded verbatim with `{host}`/`{port}` placeholders that
  `serve` substitutes (`{port}` is required); every `.py`/`.sh` it runs must be covered by
  the allowlist. Optional: `ready_line` (the log substring that marks the boot done; default
  `"event": "ready"`), `packages` (what the server needs beyond tt-metal's editable
  install — no engine and no default HTTP stack are installed), and `lock`. Like
  `tt-dit-server`, it needs only `hardware` and `mesh_device`; the validated serving
  knobs go in `serve.args`, which merge per profile.

- **`cohost`** — several models served from ONE process that owns the chips, each member
  on its own port (`serve.port` + the member's `port_offset`). Only one process can open a
  chip, so models that must share chips have to share a process; the runtime that does
  this is the separate [tt-cohost](https://github.com/jashansinghTT/tt-cohost) package. Its
  `runtime:` wants `members` (each: `name`, `kind: vllm|app`, `model`, `port_offset`,
  optional `args`, `env`, `kv_tokens`, `app`, and `preload`, a `module:function` the host
  calls before that member's model is built), `base_image` (the package image every member
  runs in) and `tt_cohost` (`{repo, ref}`, pinned to a sha at package time). Optional:
  `tt_config` (the device settings the one mesh opens with), `packages` and `code`
  (`[{root, paths}]`). Every serve profile serves all the members. `tt-model package` builds
  it FROM `base_image` with no tt-metal build, so this kind takes no `source:` block. See
  [cohost.md](cohost.md).

### Example

```yaml
schema: "5.1"
repo: you/my-model
name: my-model
weights: org/Weights-7B          # a pointer; pin a revision to freeze it
kind: vllm-plugin
arch: blackhole

source:
  tt_metal: /path/to/your/tt-metal    # or {repo, ref} to clone in CI
  code:                               # EXACTLY what ships
    - models/common
    - models/autoports/my_model       # must cover runtime.extra_models_dir
  extra_code:                         # optional; code from OUTSIDE the tt-metal tree
    - root: {repo: https://github.com/org/my-model, ref: v1.2.0}
      paths: [my_model_pkg]
  ubuntu: "22.04"
  python: "3.12"

### Code that does not live in tt-metal

`source.code` is relative to `source.tt_metal`. That is right for a model whose code *is*
a tt-metal file and wrong for one that is not — and `kind: tt-dit-server` made the second
case real, because a diffusion server's ASGI app need not be a tt-metal module at all.

`source.extra_code` ships from other trees. Each entry takes the same two forms as
`tt_metal` itself — a local checkout (hermetic: exactly the tree you validated) or a
`{repo, ref}` to clone (reproducible from a sha, CI-friendly) — and the same allowlist
rule, relative to *its own* root:

```yaml
source:
  tt_metal: {repo: https://github.com/tenstorrent/tt-metal, ref: v0.78.0}
  code: [models/common]
  extra_code:
    - root: {repo: https://github.com/tenstorrent/tt-animatediff, ref: v0.10.0}
      paths: [animatediff_ttnn]

runtime:
  kind: tt-dit-server
  app: animatediff_ttnn.server.app:app   # covered by extra_code above
```

Everything staged lands in the **same** `code/` tree and is COPY'd to the same place in
the image, so a path here and a path in `code` are indistinguishable downstream — only the
root differs. That is why `runtime.app` resolves either way, and why the allowlist checks
(`extra_models_dir`, `model_dir`, `app`) consult both.

Prefer the `{repo, ref}` form for anything you publish. A package whose code can only be
staged from one person's working copy is not reproducible by the consumer reading it,
which is the same reason `tt_metal` accepts a GitSource.

runtime:
  vllm: {version: "0.24.0"}                 # or {wheel: ...} / {path: ...}
  plugin: {path: /path/to/vllm-tt-plugin}   # or {repo, ref} / {version}
  extra_models_dir: models/autoports/my_model/vllm_bundle
  lock: requirements.lock                   # optional but strongly recommended

serve:
  port: 8000                                # bare-docker default; `tt-model serve` uses 20000+
  block_size: 64                            # required — TT backend rejects vLLM's default
  capabilities:
    tool_parser: hermes
    reasoning_parser: deepseek_r1
  additional_config:
    tt:
      sample_on_device_mode: all
      trace_region_size: 50331648
      fabric_config: FABRIC_1D_RING
  env:
    ARCH_NAME: blackhole
  args: [--trust-remote-code]

serve_profiles:                             # OPTIONAL — omit for a single config
  - name: p150x2
    description: One interactive user at full speed.
    hardware: p150x2
    mesh_device: P150x2
    max_num_seqs: 8
    max_model_len: 65536
  - name: p150x4
    hardware: p150x4
    mesh_device: P150x4
    max_num_seqs: 32
    max_model_len: 131072
default_profile: p150x4

verify:
  - "import models.autoports.my_model.tt as m; assert m"
```

A flat manifest (no `serve_profiles:`) is not a special case: `serve:` alone becomes a
single synthesized profile named `default`, so a one-config model never has to learn what a
profile is. One image serves *all* of a model's profiles — kernels JIT-compile against
whatever mesh is opened at launch, so a device target (`p150x2` vs `p150x4`) and a deployment
shape (latency vs capacity) are both just launch arguments, not separate builds.

The full annotated template is at
[`examples/container-example.yaml`](../examples/container-example.yaml).

## From authored YAML to the wire manifest

The authored YAML is deliberately *not* the published document. `ContainerManifest.to_wire()`
renders a `schema_version: "5.1"` `Manifest` — the same `tt_kernel_manifest.json` filename
every command already resolves — and *that* JSON lands on the Hub. Two reasons for the split:

- `Manifest.from_json` gates on `SUPPORTED_SCHEMAS` (`{"5", "5.1", "6"}`), which is what
  makes an older tt-model refuse a newer package loudly instead of half-reading it. Adding
  the v5.1 path required adding `"5.1"` to that set.
- YAML is a better *authoring* surface (comments, block scalars, no commas); JSON is a better
  *wire* format. Authors get the former, the Hub gets the latter.

The wire `Manifest` carries a `container: ContainerSpec` block — present iff this is a
container package, absent for every v3/v4/v5/v6 bundle, which is what keeps those paths
byte-for-byte unaffected. Inside it: an `ImageRef` (registry, repository, tag, digest), the
`kind`, the opaque `runtime` dict, the merged-once `serve` defaults and `serve_profiles`, a
`code_dir` pointing at the browsable copy, the `verify` list, and the pinned `built:`
provenance block. `to_wire()` also fills the top-level `device_count` from the default
profile's hardware label. No kernels ship: they JIT inside the container into a mounted
cache dir.

## The image on the wire: an exploded OCI layout

A container package carries its image as an **exploded OCI layout** under `image/` in the HF
repo (`image/blobs/sha256/…`) rather than one giant tarball. Layers are content-addressed
files, so HF/xet dedupes the blobs shared between models built on the same tt-metal commit, a
re-push uploads only what changed, and an interrupted multi-GB transfer resumes per blob. The
PR reports a 10.2 GB image publishing as 2.1 GB in 27 blobs. `oci.py` does the conversion
with `skopeo` when present, falling back to `docker save`/`docker load` (Docker ≥ 25 emits and
accepts the OCI layout) — and is deliberately free of any tt-model concepts so it is testable
against a fake `docker` on PATH with no daemon.

Setting `image.registry` to a real registry (e.g. `ghcr.io/tenstorrent`) instead makes the
repo carry only a pointer, so plain `docker pull` works for consumers who never install
tt-model (k8s, CI).

## Consuming and serving

On any box with Docker and a card:

```bash
tt-model serve you/my-model                   # auto-pulls the image + weights, then serves
```

`serve` stamps `tt.model.*` labels on the container (alongside the operational
`org.tenstorrent.tt-model.*` ones) so a UI can read what the package is instead of guessing from
its name or routes (`docker inspect --format '{{json .Config.Labels}}' <container>`):
`tt.model.kind`, `tt.model.openai_compatible`, `tt.model.tool_calling`, `tt.model.reasoning`,
`tt.model.port`, `tt.model.manifest_schema` — all derived from the manifest.
`openai_compatible` means the server speaks the OpenAI chat API; it comes from the kind's launcher,
so it is `true` for `vllm-plugin`/`vllm-fork` and `false` for `tt-dit-server` and `http-server`
(even a server that answers `/v1/models`). `tool_calling` and `reasoning` read only the profile's
`capabilities`, so a server that turns tools on through its own argv still shows `false`. A
semantic task label (`chat` / `image_generation` / …) needs a new authored field and is a
deliberate follow-up, so it is not guessed; `kind` + `openai_compatible` already distinguish a chat stack from a diffusion one.

`serve` starts the container and then watches it boot, as a short checklist of the boot's
landmarks parsed out of the container log — never the log itself:

```
  ✓ host ready  docker 28.1 · /dev/tenstorrent · hugepages
  ✓ image tt-model/my-model:7c2773460298
  ✓ container started  1.4s
  ✓ engine initialised  vLLM 0.24.0
  ✓ Tenstorrent device opened  2 chips · mesh (1, 2)  4.6s
  ✓ weights loaded  32/32  1m 21s
  ✓ KV cache configured  133,120 tokens
  ⠹ warming up the model  0:42
```

A percentage appears only where the log states a real total (weight shards, per-layer KV
allocation); everything else shows its running time. When the server reports ready the list
is erased and replaced by one `✓ you/my-model ready  4m 12s` line and a card with the
endpoint, a `tt-model check` example, and the `logs`/`stop` hints. A boot that fails leaves
the list in place, marks the step it died in, and renders a diagnosis card (the cause,
one log line of evidence, what to try) instead of dumping the log. `-v` keeps every row;
a piped run prints each row once with no escape codes. Pass `--detach` to return as soon
as the container is started, as the old default did (`--follow` is now a hidden no-op).
Ctrl-C stops the watching only — the container keeps booting.

The watch gives up after **4 hours** by default: everything after `docker run` is on that
clock — a cold JIT, a large multi-chip load, and (with `--no-weights` / `--local-only`) a
weight download inside the container on whatever link the box has. When it expires only the
watch stops; the container keeps booting and the card points at `tt-model logs -f` and
`tt-model stop`. `TT_MODEL_READY_TIMEOUT=<seconds>` changes the bound for one run
(`TT_MODEL_READY_TIMEOUT=28800 tt-model serve you/my-model` waits 8 h).

One stall ends the watch early: a boot that prints nothing for **2 minutes** right after a
device-open line (tt-metal's `UMD` logger, `Opening user mode device driver`, `Starting
devices in cluster`). A healthy open prints its next line within a second; chips an earlier
run left without a reset can hold a boot there for good. The step is marked `✗ opening
Tenstorrent device  no output for 2 min` and the card names `tt-model stop` (the stuck server
is killed, and its chips are reset with every idle one) and then `serve` again. `deploy up`
applies the same rule to each instance; it stops a stuck member itself, so its card says only
how to start it again (see [multi_model.md](multi_model.md#commands)).

Or split it — `tt-model pull you/my-model` moves bytes only and needs **no card**, so it can
run on a build host; a later `serve` starts the container. Around them:

- `tt-model profiles you/my-model` — list the serve profiles.
- `tt-model serve --profile <name> --port <n> --print you/my-model` — `--profile` picks a
  non-default profile; `--port` must come *before* the target because it moves in two places
  (docker's `--publish` and the server's own `--port`); `--print` composes the full `docker
  run` argv without running it (the test surface for every flag).
- `tt-model logs you/my-model -f` — follow the boot (a cold first boot JIT-compiles kernels,
  ~10 min).
- `tt-model stop you/my-model` — a clean `SIGTERM` closes the mesh. The server gets 2
  minutes to exit, or 15 seconds if its log never showed the ready line (a boot stuck at
  device open does not act on `SIGTERM`); the step says which while it waits, and the reset
  that follows a kill is its own step naming the chips. A `SIGKILL` leaves it
  dirty: `stop` then runs a `tt-smi -r` scoped to that container's own chips (read back from
  the label `serve` set) and tells you what actually happened — the reset **ran**, **did not
  complete** (nonzero/timeout → the mesh is still dirty), or was **skipped** because another
  container has since taken one of those chips (resetting would wedge *that* one). Even a
  reset that ran is best-effort, not a guarantee — a force-killed teardown can leave a device
  that only a host reboot restores, and the boot then wedges at the first large host→device
  DMA (`could only pin N of M pages` in dmesg). If a stop reports anything but a clean
  shutdown and the next boot hangs early, reboot the host rather than retrying (issue #107).
  A reset of only some chips can leave the fabric to the others stale: on a QuietBox 2, a
  4-chip mesh after a reset of chips 2,3 hung once and failed with `Fabric Router Sync:
  Timeout` once. So the reset also covers the host's other chips when nothing holds them: no
  running container claims them, a scan of every process (as root, or through passwordless
  `sudo -n`) finds none that holds UMD's chip lock for them or is `tt-smi`/`tt-flash`, and
  their lock in `/dev/shm` has no live holder. A process that only keeps a chip open without
  the lock (a telemetry daemon) does not count. Without root, tt-kmd's list of the processes
  that have each chip open (`/proc/driver/tenstorrent/<chip>/pids`) stands in for the scan: a
  host process there whose `/dev/shm` is the host's (its `/proc/<pid>/mountinfo` says so) keeps
  its lock in the file already checked, while one in a container, or with a `/dev/shm` of its
  own (a `hostPID` pod without the host's, `unshare -m`), counts as holding the chip. A chip
  any check cannot clear is left alone and named with the reason, because under rootless
  Docker another user's chip can look free; before a mesh that spans it, reset every chip once
  nothing else uses them, with the command `stop` prints.
  Removing a container (`stop`, `rm`, or a `serve` that replaces an exited one) also deletes
  the Open MPI segments it left in the host's `/dev/shm` (`sm_segment.<container id>.*`,
  16 MB of RAM each). Only `MPI_Finalize` deletes them itself, so a server that is killed or
  exits mid-boot leaves its segment there until its container is removed.
- `tt-model rm you/my-model` — removes a *pulled* container package, including its HF
  snapshot. `--keep-cache` keeps the JIT/weight caches for a fast re-pull;
  `--include-weights` also deletes the weights from the HF cache (off by default — they
  are shared and can be tens of GB to re-download).

`pull` loads the image into the local docker daemon (or `docker pull`s it from a real
registry) and records the package in the local db. **It does not fetch weights unless you
pass `--with-weights`** — the flag defaults to off, so a bare `pull` moves the image only and
the model downloads its weights at first load instead. `serve` is the opposite: it always
makes sure the weights are on the host first, whether or not the package was already
installed. So `pull` is the opt-in case and `serve` the automatic one:

| | image | weights |
|---|---|---|
| `tt-model pull org/name` | yes | **no** |
| `tt-model pull org/name --with-weights` | yes | yes |
| `tt-model serve org/name` | yes | yes |
| `tt-model serve org/name --no-weights` | yes | **no** |

**`serve` always puts the weights on the host before it starts the container.** They get
downloaded either way — the HF cache is bind-mounted, so a model fetching its own weights
writes to the same place — but doing it inside the container hides a multi-hundred-GB
transfer behind the readiness probe, with no progress and no error the user ever sees. So
`serve` checks the host cache and fetches what is missing, as a step you can watch:

```
✓ weights org/Weights-7B@a1b2c3d4 on host   /home/you/.cache/huggingface/hub/...
```

It **resumes unconditionally** rather than deciding for itself whether the cache is complete.
That is deliberate: `snapshot_download` holds the revision's real file list, so it knows
exactly which files are missing and fetches only those. Anything derived locally — index
files, shard-name arithmetic — is a guess at that list and is wrong for some layout. An
earlier version of this check guessed, and a half-downloaded repo it did not recognise read
as complete, which is precisely the failure it existed to prevent.

The costs of always asking are small and measured: with a complete cache it is a metadata
no-op (about a second), and with the Hub unreachable `huggingface_hub` falls straight back to
the cache, so a fully cached model still serves air-gapped. A partial cache is resumed, and
says so: `weights org/Weights-7B@a1b2c3d4 — resuming a partial download`.

The one thing it *does* refuse to do quietly:

- **It won't start a download that cannot fit.** `serve` compares the pinned revision's size
  against free space on the cache filesystem and stops before anything else runs:
  `not enough disk space for the weights org/Weights-7B: needs 297.0 GB more, 24.0 GB free`.
  This matters because a fetch that fills the disk does *not* fail loudly — it leaves a
  half-populated cache, and the next run resumes into the same wall. Byte accounting is scoped
  to the pinned revision, so an unrelated cached checkpoint of the same repo cannot be
  counted as already-present. Skipped for a spec pinned with `allow_patterns`/`ignore_patterns`,
  where a whole-repo total would over-count.

- **It won't boot a package that pins the weights path over an incomplete cache.** Some
  manifests put the snapshot path itself into the serve env
  (`MISTRAL4_WEIGHTS_DIR=/hf/hub/models--org--w/snapshots/…`) and the loader opens it
  directly, so for them "the model will download the rest inside the container" is false: an
  incomplete cache dies in the engine on the first missing shard, after device init. When
  `serve` cannot make that cache whole — `--local-only`, or the fetch itself failed (gated,
  offline) — it stops with a card that says whether the download is absent or interrupted, how
  much is already on disk, and the exact `hf download … --revision …` that resumes it.
  `--no-weights` is the escape hatch if you know the model fetches its own weights. Packages
  without a pinned path keep the advisory below, and `pull` never refuses.

Not detected, in any version: a file that is present but truncated. `huggingface_hub` verifies
what it downloads and never re-hashes what is already on disk, so neither does this. Catching
it would mean re-reading every byte of the weights on every serve.

`--no-weights` (and `--local-only`, which forbids the network by definition) keeps the old
behaviour — the model fetches its own weights at first load — with the advisory note instead
of a silent boot:

```
⚠ weights org/Weights-7B@a1b2c3d4 are not in your local HF cache; the model will download
  them inside the container at first load (slower, and no progress is shown here)
→ to fetch them first instead:  tt-model pull org/name --with-weights
→ or directly:  hf download org/Weights-7B --revision a1b2c3d4
```

An interrupted download reads differently — `weights org/Weights-7B@a1b2c3d4: a download was
interrupted — 104.0 GB is on disk and resumable` — because its fix is to resume, not to start
over, and nothing on disk needs deleting.

That in-container download counts against `serve`'s readiness watch (4 h by default; see
above), so on a slow link either prefetch with `tt-model pull --with-weights` or raise
`TT_MODEL_READY_TIMEOUT`.

A *failed* fetch is still non-fatal: the image is loaded and the model can try for itself, so
a gate you can click through does not cost you the serve. The exception is a full disk, which
stops the run rather than leaving a partial cache behind. `serve` and `pull --with-weights`
share one code path here, so both behave identically.
Weights handling is suppressed entirely under `--print`.

`serve` also reloads the image from the staged `image/` layout if docker no longer has it —
but note this only helps a package you **built** locally. A *pulled* package keeps just
`tt_kernel_manifest.json` (`pull_container` loads the image from a temporary snapshot and
lets the multi-GB layout go).
Finally, `serve` refuses to point at the *authoring* YAML (it needs the built package), and
waits on the launcher's readiness probe before reporting the endpoint (see the boot
checklist above; `--detach` skips the wait).

### How the container runs

`container.compose_run()` builds the `docker run` argv (pure — its only environment inputs
are `HF_HOME`/`HF_TOKEN`, both overridable, so `--print` and tests are deterministic):

- `--device /dev/tenstorrent/<n>` — one flag per chip the profile needs, and **only** those
  chips. See [Which chips a serve gets](#which-chips-a-serve-gets) below.
- `--mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G` — **verbatim** src and dst,
  because umd regex-matches that exact line in `/proc/mounts`; a subdirectory or 2M
  hugepages fails the match and surfaces as a device-open error.
- `--user` — everything the container writes lands in bind mounts owned by the person who
  ran it, not root. The value depends on the daemon: `<host uid>:<host gid>` for a rootful
  one, `0:0` under rootless, where the invoking user is already mapped to container root
  (`container_user()`; the mode comes from `docker_is_rootless()`, asked of the daemon).
  Rootless also makes the preflight's device and hugepage checks stricter, because a
  container's identity there does not carry the host user's supplementary groups.
- `--ipc host`, `--volume <hf>:/hf`, `--volume <cache>:/cache` (the JIT kernel/trace cache,
  so the ~10 min first compile is paid once), `--volume <weights>:/weight-cache` with
  `TT_DIT_CACHE_DIR` pointing at it, `--publish <port>:<port>`, and the profile's env.
  `HF_TOKEN` is passed by name only so its value never enters an argv `--print`/`ps`
  would leak.

Both host caches live under one per-model parent, `~/.cache/tt-model/<name>/` — `cache/` for
JIT kernels, `weights/` for weights already converted to device layout. The second is what
keeps a diffusion model from reconverting on every start: FLUX.2 measured 291 s to ready
while writing it against 80 s reading it. It is a tradeoff, not a free win — it costs disk
roughly equal to the weights (105 GB for FLUX.2, on top of what the HF cache already holds),
and nothing reports it, because `tt_dit` silently reconverts when `TT_DIT_CACHE_DIR` is unset
rather than failing. `tt-model rm` removes the whole parent; `--keep-cache` keeps it.

### Where the files live

- **tt-model's own state** always lives under `~/.cache/tt-model`: pulled manifests
  (`pulled/`), the per-model caches above, and build logs. It does not follow
  `XDG_CACHE_HOME`, except the index of installed packages (`installed.json`), which does.
- **Weights and package files** live in the Hugging Face cache: `HF_HOME` (or
  `HF_HUB_CACHE`), which defaults to `$XDG_CACHE_HOME/huggingface` and otherwise
  `~/.cache/huggingface`.

So setting `XDG_CACHE_HOME` moves the weights but not tt-model's state: a "fresh" cache made
that way still serves the manifest and compiled caches tt-model already has. For a first-start
check from a truly clean state, give tt-model a fresh `HOME`, and point `HF_HOME` at the
existing HF cache to keep the weights (set `HF_HOME` first, before `HOME` changes):

```
HF_HOME=$HOME/.cache/huggingface HOME=$(mktemp -d) tt-model serve org/model
```

Leave out `HF_HOME` to download the weights again as well. Remove the image (`docker rmi`)
too if the check should load it from the Hub.

### Which chips a serve gets

A container is scoped to exactly as many chips as its profile needs — the count comes from
the resolved profile's `hardware` (cross-checked against `mesh_device` at package time), and
the specific chips are picked from whatever is free on the box at launch:

```
tt-model serve org/model                 # auto-picks free chip(s)
tt-model serve org/model --device-id 0,1 # pins specific ones instead
```

This matters because it is not just bookkeeping. tt-metal/UMD takes a host-wide lock on every
chip it can *see* during cluster bring-up — not only the one it computes on — and holds it for
the container's whole life. A container handed the whole `/dev/tenstorrent` directory therefore
locks the entire board, and the next serve (even one wanting a different chip) blocks forever
on that lock with no error and no timeout. Scoping the mount is what makes several models
coexist on one board at all.

What the picker does:

- **Counts what's in use host-wide**, not just tt-model's own containers: the lock is shared
  through `--ipc host` regardless of who launched the other container, so a tt-studio or
  tt-inference-server container counts too. A claim is read from a container's actual grant
  (`--device`, a bind mount, or `--privileged`, which reaches every node without listing
  any), unioned with the `org.tenstorrent.tt-model.devices` label our own containers carry —
  a label can only ever over-claim, never hide a held chip. A container that does not share
  the host ipc namespace claims nothing.
- **Refuses instead of hanging.** Not enough free chips is an immediate error naming what is
  busy, raised ahead of the expensive steps — the first-time auto-pull, the image
  self-heal, the weights prefetch — and re-checked immediately before `docker run`.
  (`--refresh` is the exception: the candidate manifest does not exist yet, and checking
  the installed one would reject a profile the new revision adds.)
- **Validates `--device-id` against the real inventory** — `--device-id 99` on a four-chip
  box is refused up front, not minutes later inside docker.

The pick is advisory, not a reservation: nothing is held between the scan and the container
starting (~100ms), so two `serve` commands launched within that window could choose the same
chip — the second then hangs on the UMD lock, recoverable with `tt-model stop`. A host-wide
lock would close that sliver, at the cost of every docker call inside it being able to pin a
lock that blocks *every* serve on the box; that is the worse failure, so it is not taken.
Two serves of the same model and profile are excluded regardless, by docker's own container
name uniqueness.

One wrinkle worth knowing: a single chip that is physically one ASIC of a fused multi-chip
board (half a P300) reports the *board's* type to tt-metal, which cannot match "P300 board,
one chip visible" to any built-in preset and refuses to open a mesh at all. For a single-chip
scope, `compose_run` therefore also sets `TT_MESH_GRAPH_DESC_PATH` to tt-metal's own generic
1×1 descriptor (never overriding one the author set). Multi-chip profiles keep their real
fabric topology.

### Inside the image

`docker/Dockerfile` is a builder + runtime multi-stage build, kind-agnostic: everything
stack-specific arrives through two generated scripts (`install_engine.sh`, `verify.sh`) so
the Dockerfile never changes per kind. The builder clones or copies the tt-metal tree
(excluding `models/`, so the staged `code/` allowlist becomes the *only* `models` package),
runs `build_metal.sh` under `ccache`/CPM cache mounts (the ~1.5–2.5 h cold C++ build), does
an editable `ttnn` install, then runs the generated engine install. The runtime stage starts
from a bare `ubuntu:<version>`, installs only the built artifacts' actual link closure, sets
up a writable `$HOME`/cache story that survives an arbitrary `--user` uid, and gives the
image a default `CMD` (`serve-default.sh`) so `docker run <image>` with the right host flags
serves correctly. `entrypoint.sh` prepares the runtime dirs and `exec`s the composed serve
command as PID 1 so `docker stop`'s SIGTERM reaches the server for a clean mesh close.

## Two things that make it trustworthy

**The image verifies itself at build time.** `verify.sh` runs inside the finished image,
after the user switch: imports resolve, torch is `+cpu` and matches tt-metal's own pin, and
every model registered through `EXTRA_MODELS_DIR` is *actually resolved* — not just checked
for a metadata file. Registration is lazy, so a shim that computes its root by directory
depth can resolve on the author's machine and fail in the image; this catches it on the
author's machine instead.

**Under-shipping is an error, never a skip.** `source.code` promises exactly what ships, so a
missing path fails and anything the ignore list drops is reported. Runtime *data* is the easy
thing to forget — one model reads a precision config whose absence silently falls back to
in-code defaults — which is what the manifest's own `verify:` assertions are for.

## Proven on hardware

The PR brought up `qwen3-coder-30B-A3B` on a QB2 (p300x2, 4 chips) end to end: `package` →
`serve` → coherent completions at ~50 tok/s single-stream → clean SIGTERM `stop` → `docker
image rm` → reload from the OCI layout → `serve` → **byte-identical output** → `push` (272
files on the Hub). That run turned eight defects into checks that now fail early: a uid-1000
collision on Ubuntu 24.04, uninitialised submodules, an ignore pattern eating a real package,
an unresolvable lazy registration, bind-mount ownership, a uid with no passwd entry, `$HOME`
cache perms, and a tqdm stand-in that would have silently downloaded nothing.

## Testing

The suite is fully offline — no hardware, no daemon, no network — and a large share of it
covers this path. `oci.py` runs against a fake `docker` on PATH; argv composition is pure
so `serve --print` exercises every flag; the manifest's front-loaded validation is checkable
on a machine that does not have the author's tt-metal tree. Run the whole suite with
`pytest -q`.

## Not covered yet (planned)

- Image size is unoptimised: `tools/triage` (~75 MB) and `tt_metal/pre-compiled` (~187 MB) are
  flagged in the Dockerfile as candidates to prune once a build is green.
- `package` leaves a ~10 GB image per build and never cleans up older tags of the same model;
  `tt-model rm` only undoes a *pull*, so an author's images accumulate. No `--prune-previous`
  yet.
- The `vllm-plugin` and `tt-dit-server` kinds have run on hardware; `vllm-fork` is
  argv-tested; `http-server` was brought up for one model in #167.
