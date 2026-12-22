# `tt-model`

`tt-model` packages a model that runs on Tenstorrent hardware, publishes it to the Hugging Face
(HF) Hub, and serves it on another host with one command.

A published package is called a **bundle**. A bundle is an HF model repo that carries or pins its
own serving stack. The host does not need TT-Metalium™ or vLLM installed. A bundle does not
contain model weights. It records the HF repo of the weights, and `tt-model` downloads them on
`pull --with-weights` or on the first `serve`.

`tt-model` serves any AI workload that runs behind an HTTP server: large language models
(LLMs), image and video generation, speech, and other modalities. An LLM bundle serves an
OpenAI-compatible API through vLLM and the
[Tenstorrent vLLM plugin](https://github.com/tenstorrent/vllm-tt-plugin). Other bundles run
the model's own server.

## Requirements

Every host that serves a bundle needs a Tenstorrent PCIe card with its firmware and driver.
Each bundle format also needs one more thing on the host:

- A **v5.1 container** bundle needs **Docker**.
- A **v6 thin** bundle needs **SFPI**, a compiler toolchain installed on the host.

See [Package formats](#package-formats) for the two formats and the full prerequisites.

## Install

**Use the Tenstorrent CLI (`tt`).** This is the preferred way to install `tt-model`:

```bash
uv tool install tenstorrent
tt update
```

`tt update` installs `tt-model` from a pinned commit of this repo. It also installs the system
software for the card (driver, firmware tools, HugePages, SFPI) and asks for `sudo`. See the
[Tenstorrent CLI README](https://github.com/tenstorrent/tt-cli#readme).

`tt` keeps `tt-model` in its own tool folder and calls it for you. Run the `tt` command in
place of the `tt-model` command:

| With the Tenstorrent CLI | Direct |
|---|---|
| `tt model <command>` | `tt-model <command>` |
| `tt serve <org>/<model>` | `tt-model serve <org>/<model>` |

The full mapping is in the Tenstorrent CLI's
[DEVELOPERS.md](https://github.com/tenstorrent/tt-cli/blob/main/docs/DEVELOPERS.md).

**Install from a clone to develop `tt-model` itself or to author a v5.1 container package.**
`tt-model` is not on the Python Package Index (PyPI). It needs Python 3.10 or newer:

```bash
git clone https://github.com/tenstorrent/tt-model-manager && cd tt-model-manager
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

See [Development setup](CONTRIBUTING.md#development-setup). A clone install does not need `tt`.

## Quickstart

```bash
tt model login                       # log in to Hugging Face
tt model search gemma                # find published bundles
tt serve <org>/<model>               # pull and install if needed, then start the server
tt model check "hello"               # send the running model a test request
```

The first `serve` of a model can take several minutes.

The rest of the docs write commands as `tt-model <command>`.

## Package formats

There are two formats. `tt-model pull` and `tt-model serve` work the same way for both.

| | v5.1 container | v6 thin |
|---|---|---|
| What the bundle ships | The whole platform as an Open Container Initiative (OCI) image | The model code, pip pins, and a few wheels |
| Where the platform is built | On the author's host, at `package` time | On the consumer's host, at `pull` or the first `serve`, in a virtual environment (venv) inside the install folder |
| What the consumer needs | Docker and a Tenstorrent card | A Tenstorrent card, its firmware and driver, and SFPI, a compiler toolchain installed on the host (see [host prerequisites](docs/thin_packages.md#host-prerequisites)) |
| Author it with | `tt-model package --container tt-model.yaml`, then `tt-model push` | `tt-model package-thin` (flags, or `--config thin.yaml`) |
| Step-by-step recipe | [docs/E2E_RECIPE_V5.1.md](docs/E2E_RECIPE_V5.1.md) | [docs/E2E_RECIPE_V6.md](docs/E2E_RECIPE_V6.md) |
| Reference | [docs/container_packages.md](docs/container_packages.md) | [docs/thin_packages.md](docs/thin_packages.md) |

Each recipe lists the full prerequisites and goes from a working model to a served bundle:
package, push, pull, serve, verify.

`tt-model` reads bundle schema versions `5`, `5.1`, and `6`. Schema `5` is an older format that
embeds the platform wheels. `tt-model` refuses any other version. Publish the bundle again with
a current `tt-model`.

## Documentation

| Page | What it covers |
|---|---|
| [docs/cli.md](docs/cli.md) | Every `tt-model` command and its common flags |
| [docs/E2E_RECIPE_V5.1.md](docs/E2E_RECIPE_V5.1.md) | Recipe for a v5.1 container package, with troubleshooting |
| [docs/E2E_RECIPE_V6.md](docs/E2E_RECIPE_V6.md) | Recipe for a v6 thin bundle, with troubleshooting |
| [docs/container_packages.md](docs/container_packages.md) | v5.1 container packages: `tt-model.yaml`, serving, and design |
| [docs/thin_packages.md](docs/thin_packages.md) | v6 thin bundles: design and the `deps` schema |
| [docs/publishing.md](docs/publishing.md) | Push, visibility, the community catalog, and the compatibility check |
| [docs/multi_model.md](docs/multi_model.md) | Several models on one host, each on its own chips |
| [docs/cohost.md](docs/cohost.md) | Several models on the same chips |
| [docs/multi_host_mesh.md](docs/multi_host_mesh.md) | Design note: a mesh that spans hosts |
| [docs/multi_variant_repos.md](docs/multi_variant_repos.md) | Proposed design: one repo that carries several bundle formats |
| [docs/release-branches.md](docs/release-branches.md), [docs/beta-releases.md](docs/beta-releases.md) | How `tt-model` releases are cut |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup, testing, and the pull request process |
| [AGENTS.md](AGENTS.md) | Design invariants and workflow rules for maintainers and coding agents |

## Development

The offline test suite needs no Tenstorrent card, `ttnn`, vLLM, or HF token. With
[`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --locked --extra test
uv run --locked --extra test pytest
```

For the `venv` and pip setup, see [Development setup](CONTRIBUTING.md#development-setup).

## Related tooling

`tt-model` packages and serves models that already work. To bring a model up on TT-Metalium
first, see [`tenstorrent/skills`](https://github.com/tenstorrent/skills), a separate plugin
marketplace for Claude Code and Codex.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and
[LICENSE_understanding.txt](LICENSE_understanding.txt). This project follows the
[Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md).
