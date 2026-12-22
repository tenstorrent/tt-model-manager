# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`serve` of a v5/v6 bundle puts the pinned weights on the host before it runs run.sh.

Without this the first serve left the download to the engine (no progress, no gated/disk/offline
handling), as a v5.1 container serve stopped doing long ago. The prefetch must land in the cache
run.sh reads, or the engine downloads everything a second time.
"""

import errno
import os
import shutil
import subprocess
from pathlib import Path

import huggingface_hub
import pytest
from typer.testing import CliRunner

from tt_kernel import cli, container_cli, hub, localdb, metal, packaging
from tt_kernel.manifest import WeightsRef

from test_pull_weights_cache import _make_pre_shared_cache, _serve_time_hub_cache

_runner = CliRunner()
_REAL_RUN = subprocess.run
_REAL_REACHABLE = hub.reachable


def _install(tmp_path, *, auxiliary=()):
    """A staged v6 bundle recorded as installed, the way pull leaves it."""
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    inst = tmp_path / "models" / "org" / "bundle"
    packaging.stage_thin_package(
        inst, name="m", arch="blackhole", model_py=model_py, tt_kernel_version="0",
        vllm_metadata={"arch": "A", "main_class": "model:C"},
        weights=WeightsRef(repo="org/weights", revision="abc123"),
    )
    if auxiliary:
        from tt_kernel.manifest import Manifest
        mp = inst / "tt_kernel_manifest.json"
        m = Manifest.from_json(mp.read_text())
        m = m.model_copy(update={"auxiliary_weights": [WeightsRef(repo=r) for r in auxiliary]})
        mp.write_text(m.to_json())
    localdb.record("org/bundle", {
        "repo_id": "org/bundle", "self_contained": True, "install_dir": str(inst),
        "bundle_path": str(inst), "python": str(inst / "venv/bin/python"),
        "run_script": str(inst / "run.sh"), "revision": "bundlesha", "pinned": False,
    })
    return inst


@pytest.fixture
def env(monkeypatch, tmp_path, real_bundle_prefetch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("TT_MODEL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(container_cli, "_revision_size", lambda ref: None)
    monkeypatch.setattr(cli.container, "pick_free_port", lambda p: p)
    order = []

    def _run(argv, **kw):  # never launch run.sh
        if "run.sh" in " ".join(map(str, argv)):
            order.append("run.sh")
            return subprocess.CompletedProcess(argv, 0)
        return _REAL_RUN(argv, **kw)

    monkeypatch.setattr(cli.subprocess, "run", _run)
    return order


def _fake_hub(monkeypatch, order, *, cached=False, fail=None):
    """snapshot_download that records each call; offline calls succeed only when ``cached``."""
    def _snapshot(**kw):
        if kw.get("local_files_only"):
            order.append(("offline", kw["repo_id"]))
            if not cached:
                raise FileNotFoundError("not cached")
        else:
            order.append(("download", kw["repo_id"], kw.get("cache_dir")))
            if fail is not None:
                raise fail
        return str(Path(kw.get("cache_dir") or "/hf") / "snapshots" / "abc123")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snapshot)


@pytest.mark.parametrize("pre_shared", [False, True])
@pytest.mark.parametrize("user_hf_home", [False, True])
def test_serve_prefetches_into_the_cache_run_sh_reads(monkeypatch, tmp_path, env, pre_shared,
                                                      user_hf_home):
    if user_hf_home:
        monkeypatch.setenv("HF_HOME", str(tmp_path / "shared-hf"))
    inst = _install(tmp_path)
    if pre_shared:
        _make_pre_shared_cache(inst)
    _fake_hub(monkeypatch, env)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--no-update-check"])
    assert res.exit_code == 0, res.output
    downloads = [o for o in env if o != "run.sh"]
    assert env[-1] == "run.sh" and downloads, env
    _, repo, cache_dir = downloads[0]
    assert repo == "org/weights"
    assert Path(cache_dir) == _serve_time_hub_cache(inst / "run.sh", dict(os.environ))


def test_serve_prefetches_auxiliary_weights_too(monkeypatch, tmp_path, env):
    _install(tmp_path, auxiliary=["org/drafter"])
    _fake_hub(monkeypatch, env)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--no-update-check"])
    assert res.exit_code == 0, res.output
    assert [o[1] for o in env if o != "run.sh"] == ["org/weights", "org/drafter"]
    assert env[-1] == "run.sh"


def test_first_serve_prefetches_after_installing(monkeypatch, tmp_path, env):
    """The not-yet-installed path installs with with_weights=False, then must still prefetch."""
    staged = _install(tmp_path)
    shutil.move(str(staged), str(tmp_path / "snap_src"))
    localdb.remove("org/bundle")
    monkeypatch.setattr(metal, "local_env",
                        lambda **k: metal.LocalEnv(arch="blackhole", device_count=1))
    monkeypatch.setattr(cli.hub, "latest_revision", lambda *a, **k: "bundlesha")

    def _download(repo_id, revision, dest):
        shutil.copytree(tmp_path / "snap_src", Path(dest) / "snap")
        return Path(dest) / "snap"

    monkeypatch.setattr(cli.hub, "download_bundle", _download)
    monkeypatch.setattr(cli.runtime, "install_self_contained",
                        lambda bundle, venv: venv / "bin" / "python")
    _fake_hub(monkeypatch, env)
    res = _runner.invoke(cli.app, ["serve", "org/bundle"])
    assert res.exit_code == 0, res.output
    assert [o if o == "run.sh" else o[0] for o in env] == ["download", "run.sh"]


def test_print_never_fetches_weights(monkeypatch, tmp_path, env):
    _install(tmp_path)
    _fake_hub(monkeypatch, env)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--print", "--no-update-check"])
    assert res.exit_code == 0, res.output
    assert env == ["run.sh"]


def test_no_weights_leaves_the_fetch_to_the_model(monkeypatch, tmp_path, env):
    _install(tmp_path)
    _fake_hub(monkeypatch, env)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--no-weights", "--no-update-check"])
    assert res.exit_code == 0, res.output
    assert not any(o[0] == "download" for o in env if o != "run.sh")
    assert env[-1] == "run.sh"
    assert "not in your local HF cache" in res.output
    assert "inside the container" not in res.output
    assert "tt-model serve org/bundle" in res.output


def test_local_only_with_a_complete_cache_serves_without_the_network(monkeypatch, tmp_path, env):
    _install(tmp_path)
    _fake_hub(monkeypatch, env, cached=True)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--local-only"])
    assert res.exit_code == 0, res.output
    assert env == [("offline", "org/weights"), "run.sh"]
    assert "already on host" in res.output


def test_local_only_with_no_cache_notes_and_still_serves(monkeypatch, tmp_path, env):
    _install(tmp_path)
    _fake_hub(monkeypatch, env)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--local-only"])
    assert res.exit_code == 0, res.output
    assert env == [("offline", "org/weights"), "run.sh"]
    assert "not in your local HF cache" in res.output


def test_a_full_disk_stops_the_serve_before_run_sh(monkeypatch, tmp_path, env):
    _install(tmp_path)
    _fake_hub(monkeypatch, env, fail=OSError(errno.ENOSPC, "No space left on device"))
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--no-update-check"])
    assert res.exit_code != 0
    assert "run.sh" not in env
    assert "ran out of disk space" in res.output
    assert "tt-model serve org/bundle" in res.output


def test_a_failed_fetch_still_serves_and_says_why(monkeypatch, tmp_path, env):
    _install(tmp_path)
    _fake_hub(monkeypatch, env, fail=RuntimeError("hub exploded"))
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--no-update-check"])
    assert res.exit_code == 0, res.output
    assert env[-1] == "run.sh"
    assert "org/weights not downloaded" in res.output
    assert "the bundle is installed" in res.output


def test_an_unreachable_hub_checks_the_cache_instead_of_waiting(monkeypatch, tmp_path, env):
    """A black-holed Hub makes snapshot_download wait out the OS connect timeout (minutes),
    and run.sh makes its own Hub call right after; the prefetch must not add a second wait."""
    _install(tmp_path)
    monkeypatch.setattr(cli.hub, "reachable", lambda timeout=5.0: False)
    _fake_hub(monkeypatch, env, cached=True)
    res = _runner.invoke(cli.app, ["serve", "org/bundle", "--no-update-check"])
    assert res.exit_code == 0, res.output
    assert env == [("offline", "org/weights"), "run.sh"]
    assert "Hub is not answering" in res.output
    assert "already on host" in res.output


def test_reachable_is_false_when_nothing_answers(monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "ENDPOINT", "http://127.0.0.1:9")
    assert _REAL_REACHABLE(timeout=1.0) is False


def test_reachable_counts_an_http_error_as_an_answer(monkeypatch):
    import urllib.error
    import urllib.request

    def _401(url, timeout):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _401)
    assert _REAL_REACHABLE() is True
