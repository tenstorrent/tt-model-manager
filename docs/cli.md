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

tt-model check "hello"                              # send the running model a request that suits it
tt-model check "write a haiku" --temperature 0.7 --max-tokens 200
tt-model check "hello" --print                      # emit the equivalent curl instead of sending
tt-model check "a red fox" --task text-to-image -o fox.jpg   # name the task when no manifest says it

tt-model check "hello" --name b                     # send it to the instance named b
tt-model bench                                     # benchmark the running model: TTFT and TPOT over lengths x users
tt-model bench you/mymodel --inventory engine.json # plus efficiency against its DRAM roofline, and the gates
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
`--detach`, `--no-weights`, `--refresh`, `--no-update-check`, `--device-id`, and `--name` are `serve`'s
own options and can appear before or after the bundle id. Anything else after the id passes through to vLLM unchanged. This rule is the
same for every package format. `--profile`, `--device-id` and `--name` act only on a v5.1 container
package; a v5/v6 bundle has one launch config, so `serve` ignores them there and prints a note
saying so.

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

### Benchmarking it

`tt-model bench` measures the model you are serving with the cx-tools v1 consistency sweep and
gates. tt-model carries that tool as `tt_kernel.bench`, copied from its `cx-tools-v1` tag with
the measurement, statistics and gate code unchanged. It picks the server from the list
`tt-model ps` shows: `--url` (or `TT_MODEL_BASE_URL`) first, else the package you name, else
the only one running, else `check`'s default URL. `--api-key` (or `TT_MODEL_API_KEY`) is sent
with every request.

- **Grid.** Prompt lengths 128, 1K, 2K, 4K, 8K, 32K and `max`, times 1, 2, 4 and 8 users.
  `--isl` and `--users` narrow it. Without an inventory, lengths that do not fit the server's
  context (`max_model_len`) are left out.
- **Each cell.** Time to first token (TTFT) and time per output token (TPOT) per user, timed
  while all users decode; greedy 128-token replies (256 from 32K); 3 repeats (`--repeats`),
  more when they disagree; a canary run at the start and the end.
- **Prompts.** Real text, a different excerpt for each user, sized with the server's own token
  counter. By default the text is the served bundle's own docs and code, then the cx-tools
  sources tt-model ships (frozen with the tool, so the default prompts do not change between
  tt-model releases); `--prompts` points at yours (files, or directories of `.md`, `.txt`,
  `.rst` and `.py` files).
- **Efficiency.** `--inventory FILE` (schema `cx-inventory/1`: what the engine reads per decode
  step, and its capacity) adds efficiency: decode floor / TPOT. The floor uses the inventory's
  default DRAM rate, so absolute efficiencies are uncalibrated (the output says so); the gates
  compare efficiencies, so the rate cancels out of them.
- **Gates.** With an inventory, bench judges P1 (context), P2 (users) and J (jitter) with
  cx-tools' own gate code. bench runs only the sweep, so P3 (arrivals), P4 (co-host) and A1 to
  A5 (invariance) are not judged; they show N/A. Without an inventory, or with `--no-gates`, no
  gate is judged and the output says so. A verdict is PASS, FAIL, INVALID (the measurement
  cannot decide) or N/A, and only PASS passes. The gates need the whole grid and 3 repeats, so
  a narrowed run is INVALID; its numbers are still shown.
- **Perf runs.** The gates also require a perf run: a 1 Hz thermal log (`--thermal FILE`, as
  `<job>.thermal.jsonl`) with samples in every cell. Without `--thermal` that requirement is
  waived and the report is labelled "not a contract result". With a log that misses some cells
  the gates are INVALID.

Results go to `--out` (default `bench-<model>-<time>`): every cell with its raw event times and
`summary.md`, plus `gates.md` when the gates were judged. Run again with the same `--out` to
resume. On a finished run, `--json` prints the result as one strict JSON document.

Exit status: 0 the run finished with no gate FAIL or INVALID, or with no gates judged; 1 a gate
failed, or an error, which the message names; 2 a gate was INVALID and none failed (Click also
exits 2 for a malformed command line); 5 the canary drifted more than 2% during the run; 6
request errors (a cell kept one, or three in a row stopped the sweep); 7 `--out` could not be
resumed: it holds a run against another server, grid, prompt set or inventory, or the new start
canary is more than 2% off the first run's.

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
