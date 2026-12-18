# CLI reference

Every command below is `tt-model <command> --help` away from its full flag list. Global options:
`-v/--verbose` shows full per-step output instead of the collapsed summary, `--no-color`
disables styling, `--version` prints the version. This page groups the commands the same way
`tt-model --help` does.

```bash
tt-model login                                    # reuses huggingface_hub's token store
```

## Run a model

```bash
tt-model serve you/mymodel                         # install if needed, then launch the OpenAI server
tt-model serve you/mymodel --print                 # print the exact launch command + env instead of running it
tt-model serve you/mymodel --local-only            # require an installed bundle; do not hit the Hub
tt-model serve you/mymodel --port 8001             # serve's own option; see the pass-through rule below
tt-model serve you/mymodel --extra vllm-arg        # anything serve does not own is passed through to vLLM
tt-model serve you/mymodel --name b --detach       # container packages: a second, named instance (own chips + port)
tt-model serve you/mymodel --bind 0.0.0.0          # container packages: open it to other machines (no auth; default 127.0.0.1)

tt-model check "hello"                              # send the running model a request that suits it
tt-model check "write a haiku" --temperature 0.7 --max-tokens 200
tt-model check "hello" --print                      # emit the equivalent curl instead of sending
tt-model check "a red fox" --task text-to-image -o fox.jpg   # name the task when no manifest says it

tt-model check "hello" --name b                     # send it to the instance named b
tt-model stop you/mymodel                          # stop the running server (SIGTERM first; container or v5/v6 bundle)
tt-model stop you/mymodel --name b                 # stop only instance b (without --name: every instance)
tt-model logs you/mymodel                          # container packages: show the server logs
tt-model ps                                        # every model server on this host: chips, endpoint, status (--json too)
tt-model deploy up my-deployment.yaml               # several models side by side, each on its own chips + port
```

`tt-model serve <id>` is the one-command path. For an already-installed bundle it runs the
bundle's `run.sh` directly from that bundle's own venv. The host toolchain does not matter,
because the bundle ships or builds its own. For a bundle that is not installed yet, `serve`
downloads it, runs its `install.sh` to build the per-model venv, then serves. `run.sh` wires the
engine env and launches the OpenAI-compatible vLLM server. Repeat invocations skip the install
and go straight to launch. For a v5.1 container package, `serve` runs the image instead (see
[container_packages.md](container_packages.md#consuming-and-serving)).

**Pass-through rule.** `--port`, `--print`, `--local-only`, `--force`, `--arch`, `--profile`,
`--detach`, `--no-weights`, `--refresh`, `--no-update-check`, `--device-id`, `--name`, and `--bind` are `serve`'s
own options and can appear before or after the bundle id. Anything else after the id passes through to vLLM unchanged. This rule is the
same for every package format. `--profile`, `--device-id`, `--name` and `--bind` act only on a v5.1 container
package; a v5/v6 bundle has one launch config, so `serve` ignores them there and prints a note
saying so.

**Who can reach a served model.** The servers have no authentication, so a container package
is published on this machine only: `127.0.0.1`, plus docker's bridge gateway so other
containers on the box (a chat UI, TT Studio) still reach it as `host.docker.internal`. Other
machines cannot connect; from a laptop, tunnel with `ssh -L 20000:127.0.0.1:20000 <box>`.
`--bind 0.0.0.0` publishes on every interface instead, and `--bind <address>` adds one of this
machine's addresses; the ready card says so. `TT_MODEL_BIND` sets the same for every serve,
including one started by `tt serve` or `tt robotics serve`. Not covered: a v5/v6 bundle runs
its server on the host, which listens on every interface unless you pass `--host 127.0.0.1`
through to it, and a catalog model that `tt serve` starts with tt-inference-server is
published by tt-inference-server, not tt-model.

To serve several packages at once, see [multi_model.md](multi_model.md).

`serve` also compares the installed revision to the Hub's tip and prints a non-blocking
advisory if a newer one exists. Skip it with `--no-update-check`, `--local-only`, or a pinned
`@revision`.

### Checking it answers

`tt-model check` builds the request for whatever is being served, so verifying a bring-up
does not mean hand-writing JSON and matching the model id exactly. The model id comes from the
running server (`GET /v1/models`). With nothing serving yet, `--print` falls back to the
installed bundle's weights id so it still emits something pasteable. Any option the command
does not reserve (`--print`, `--model`, `--base-url`, `--name`, `--task`, `--tools`,
`--api-key`, `--output`) goes straight into the request body, so the whole sampling surface is available.

The request follows the task, named as a Hugging Face `pipeline_tag`. `--task` sets it;
otherwise it comes from the pulled package's manifest (the card's `pipeline_tag`, else what
the serving kind implies), and is `text-generation` for anything else.

| Task | Request |
|---|---|
| `text-generation` | a chat completion; with a tool to call when the manifest declares a `tool_parser` (or `--tools`) |
| `image-text-to-text` | a chat completion carrying a small generated image |
| `text-to-image` | `POST /v1/images/generations`; the image is saved to `--output`, or to `<model>-<time>.jpg` in the current directory |
| `feature-extraction` | `POST /v1/embeddings` |
| `automatic-speech-recognition`, `text-to-speech`, `text-to-video`, `image-classification` | none yet: a health check (`GET /v1/models`) that says so |

A package with no task to go on, such as a `tt-dit-server` package whose card names none, also
gets only the health check; `--task` says which standard API it speaks. `--api-key` (or
`TT_MODEL_API_KEY`) is optional: it is sent as `Authorization: Bearer <key>`, for a server
started with authentication on.

## Get models

```bash
tt-model pull   you/mymodel                         # download + install the bundle into its own venv
tt-model pull   you/mymodel --with-weights          # ...and pre-download the weights (default: skip)
tt-model pull   you/mymodel --force                 # reinstall regardless / push past a compat warning
tt-model info   you/mymodel                         # manifest + compatibility verdict
tt-model search gemma                               # discover published bundles
tt-model search gemma --catalog                     # only bundles listed in the community catalog
tt-model search --arch blackhole                    # only bundles tagged for an arch
tt-model list                                       # locally installed bundles, and whether each can serve now
tt-model profiles you/mymodel                       # container packages: serve profiles + the default
```

A plain `tt-model pull <id>` reinstalls a stale bundle in place and reuses an up-to-date one.
`--force` is not the update path. The compatibility verdict printed by `pull`/`info` is
described in [publishing.md](publishing.md#how-compatibility-is-checked).

## Publish models

```bash
tt-model package      --container tt-model.yaml     # build a v5.1 container package (stages a dir)
tt-model package-thin you/mymodel ...               # author + push a v6 thin bundle (BETA, unsupported)
tt-model push         build/mymodel                 # push a staged v5.1 container package (repo id from its manifest)
tt-model publish      you/mymodel                   # list a public bundle in the community catalog
tt-model unpublish    you/mymodel                   # delist (repo untouched)
tt-model describe     you/mymodel                   # print the bundle's current search blurb
tt-model describe     you/mymodel "380 t/s/u @ 8k"  # set a one-line blurb shown next to it in `search`
tt-model describe     you/mymodel --clear           # remove that blurb
tt-model verify      you/mymodel                   # TT reviewers: copy a listed bundle into Tenstorrent/ as verified
tt-model unverify    Tenstorrent/MyModel           # withdraw that copy from the catalog (repo kept)
```

`push` uploads a staged v5.1 container directory (using the repo recorded in its manifest, or
`--repo`) or a staged v6 thin directory (with `--repo`). For v6 exact-directory push, `push`
uploads the staged files and reviewed `README.md` verbatim — including replacing any remote
search blurb unless that `README.md` already carries `tt_model_summary`. `package-thin` can also
push a v6 bundle directly when given a positional `<org>/<name>`.

Flags per format: [container_packages.md](container_packages.md) (v5.1) and
[thin_packages.md](thin_packages.md) (v6). Visibility and catalog rules: [publishing.md](publishing.md).

## Maintenance

```bash
tt-model rm      you/mymodel [--include-weights]    # remove an installed bundle and its index entry
tt-model rm      --all [--include-weights]          # remove every installed bundle (asks first; -y to skip)
tt-model version                                    # print the installed tt-model version
```
