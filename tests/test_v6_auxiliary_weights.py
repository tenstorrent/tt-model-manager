# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A v6 thin bundle declares auxiliary weights the way a v5.1 container does.

A container's ``auxiliary_weights:`` (a drafter, text encoder, VAE) is fetched with the main
weights, removed with them, and exported to the server as ``TT_AUXILIARY_WEIGHTS``. A thin
bundle needs the same: a ``package-thin`` flag that records them, ``pull --with-weights``
fetching them, run.sh exporting the same variable, and ``rm`` cleaning them up.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, container_cli, launchers, localdb, metal, packaging
from tt_kernel.manifest import Manifest, WeightsRef

runner = CliRunner()

SHA = "0123456789abcdef0123456789abcdef01234567"


def _package(tmp_path, *extra, kind="vllm"):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    out = tmp_path / "staged"
    kind_args = (["--arch-name", "A", "--main-class", "model:C"] if kind == "vllm"
                 else ["--kind", kind, "--app", "server:app"])
    res = runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole", *kind_args,
        "--out", str(out), *extra,
    ])
    return res, out


def _aux_args():
    return [
        "--weights", "org/model",
        "--auxiliary-weights", f"org/encoder@{SHA}",
        "--auxiliary-weights", json.dumps({"repo": "org/vae", "allow_patterns": ["vae/*"],
                                           "ignore_patterns": ["*.bin"]}),
    ]


def test_package_thin_records_auxiliary_weights_in_the_manifest(tmp_path):
    res, out = _package(tmp_path, *_aux_args())
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((out / "tt_kernel_manifest.json").read_text())
    assert [(r.repo_id, r.revision, r.allow_patterns, r.ignore_patterns)
            for r in m.auxiliary_weights] == [
        ("org/encoder", SHA, None, None),
        ("org/vae", None, ["vae/*"], ["*.bin"]),
    ]
    assert [r.repo_id for r in m.weight_refs] == ["org/model", "org/encoder", "org/vae"]
    assert "auxiliary weights (pointer): org/encoder" in res.output


@pytest.mark.parametrize("kind", ["vllm", "tt-dit-server"])
def test_run_sh_exports_the_container_env_name_and_value(tmp_path, kind):
    res, out = _package(tmp_path, *_aux_args(), kind=kind)
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((out / "tt_kernel_manifest.json").read_text())
    # The exact variable and value a v5.1 container's launcher hands the same model.
    (name, value), = launchers._auxiliary_env(m).items()
    assert (name, value) == ("TT_AUXILIARY_WEIGHTS", f"org/encoder@{SHA},org/vae")
    line = next(ln for ln in (out / "run.sh").read_text().splitlines()
                if ln.startswith(f"export {name}="))
    env = {"PATH": "/usr/bin:/bin"}
    got = subprocess.run(["bash", "-c", f'{line}\necho "${name}"'], env=env,
                         capture_output=True, text=True, check=True).stdout.strip()
    assert got == value
    # A caller's own value still wins, as for HF_MODEL.
    got = subprocess.run(["bash", "-c", f'{line}\necho "${name}"'], env={**env, name: "x/y"},
                         capture_output=True, text=True, check=True).stdout.strip()
    assert got == "x/y"


def test_run_sh_without_auxiliary_weights_exports_nothing(tmp_path):
    res, out = _package(tmp_path, "--weights", "org/model")
    assert res.exit_code == 0, res.output
    assert "export TT_AUXILIARY_WEIGHTS" not in (out / "run.sh").read_text()


def test_run_sh_prefetch_applies_each_auxiliary_patterns(tmp_path):
    res, out = _package(tmp_path, *_aux_args())
    assert res.exit_code == 0, res.output
    run = (out / "run.sh").read_text()
    prefetch = re.search(r'resolved_hf_model="\$\("\$PYBIN" - (.*?) <<\'PY\'\n(.*?)\nPY\n', run, re.DOTALL)
    hub = tmp_path / "fakehub" / "huggingface_hub"
    hub.mkdir(parents=True)
    (hub / "__init__.py").write_text(
        "import json, os\n"
        "def snapshot_download(repo_id, **kw):\n"
        "    with open(os.environ['CALLS'], 'a') as f:\n"
        "        f.write(json.dumps([repo_id, kw.get('revision'), kw.get('allow_patterns'),\n"
        "                            kw.get('ignore_patterns')]) + '\\n')\n"
        "    return '/snap/' + repo_id + '/' + (kw.get('revision') or 'main')\n"
    )
    aux_line = next(ln for ln in run.splitlines() if ln.startswith("export TT_AUXILIARY_WEIGHTS="))
    script = tmp_path / "prefetch.sh"
    script.write_text(
        f'PYBIN={sys.executable}\nHF_MODEL=org/model\n{aux_line}\n'
        f'"$PYBIN" - {prefetch.group(1)} <<\'PY\'\n{prefetch.group(2)}\nPY\n'
    )
    calls = tmp_path / "calls"
    done = subprocess.run(["bash", str(script)], check=False, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(hub.parent), "CALLS": str(calls)})
    assert done.returncode == 0, done.stderr
    got = [json.loads(line) for line in calls.read_text().splitlines()]
    assert got == [["org/model", None, None, None],
                   ["org/encoder", SHA, None, None],
                   ["org/vae", None, ["vae/*"], ["*.bin"]]]


@pytest.mark.parametrize("args, message", [
    (["--auxiliary-weights", "org/encoder"], "--auxiliary-weights needs --weights"),
    (["--weights", "org/model", "--auxiliary-weights", "encoder"], "namespaced HF ids"),
    (["--weights", "org/model", "--auxiliary-weights", "org/model"], "duplicate weight"),
    (["--weights", "org/model", "--auxiliary-weights", "org/a", "--auxiliary-weights", "org/a@x"],
     "duplicate weight"),
    (["--weights", "org/model", "--auxiliary-weights", '{"repo": "org/a", "allow": ["*"]}'],
     "not a valid weights object"),
    (["--weights", "org/model", "--auxiliary-weights", "org/a",
      "--env", "TT_AUXILIARY_WEIGHTS=org/b"], "both set it"),
])
def test_package_thin_rejects_bad_auxiliary_weights(tmp_path, args, message):
    res, _ = _package(tmp_path, *args)
    assert res.exit_code != 0
    assert message in res.output


def _thin_bundle(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    staged = tmp_path / "snap_src"
    packaging.stage_thin_package(
        staged, name="m", arch="blackhole", model_py=model_py, tt_kernel_version="0",
        vllm_metadata={"arch": "A", "main_class": "model:C"},
        weights=WeightsRef(repo="org/weights", revision="abc123"),
        auxiliary_weights=[WeightsRef(repo="org/encoder", revision=SHA),
                           WeightsRef(repo="org/vae", allow_patterns=["vae/*"])],
    )
    return staged


def test_pull_with_weights_fetches_auxiliary_weights_into_the_same_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("TT_MODEL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setattr(metal, "local_env",
                        lambda **k: metal.LocalEnv(arch="blackhole", device_count=1))
    staged = _thin_bundle(tmp_path)
    monkeypatch.setattr(cli.hub, "latest_revision", lambda *a, **k: "bundlesha")

    def _download(repo_id, revision, dest):
        shutil.copytree(staged, Path(dest) / "snap")
        return Path(dest) / "snap"

    monkeypatch.setattr(cli.hub, "download_bundle", _download)
    monkeypatch.setattr(cli.runtime, "install_self_contained",
                        lambda bundle, venv: venv / "bin" / "python")
    fetched = []

    def _fetch(ref, cache_dir):
        fetched.append((ref.repo_id, ref.revision, ref.allow_patterns, Path(cache_dir)))
        return Path(cache_dir) / ref.repo_id

    monkeypatch.setattr(cli.runtime, "download_weights", _fetch)
    res = runner.invoke(cli.app, ["pull", "org/bundle", "--with-weights"])
    assert res.exit_code == 0, res.output
    cache = tmp_path / "cache" / "huggingface" / "hub"
    assert fetched == [("org/weights", "abc123", None, cache),
                       ("org/encoder", SHA, None, cache),
                       ("org/vae", None, ["vae/*"], cache)]


def test_rm_include_weights_removes_auxiliary_weights_too(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    install = _thin_bundle(tmp_path)
    localdb.record("org/bundle", {"install_dir": str(install), "self_contained": True})
    purged = []
    monkeypatch.setattr(container_cli, "_purge_hf", lambda r, w: purged.append(r))
    res = runner.invoke(cli.app, ["rm", "org/bundle", "--include-weights"])
    assert res.exit_code == 0, res.output
    assert purged == ["org/weights", "org/encoder", "org/vae"]
