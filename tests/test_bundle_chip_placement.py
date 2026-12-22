# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Chip placement for a v5/v6 bundle server: free chips or --device-id, fenced with
TT_VISIBLE_DEVICES, and visible to the next serve (container or bundle) as taken.

The host scan is faked throughout: no docker, no /dev/tenstorrent, no real /proc claims.
"""

import os

import pytest
from typer.testing import CliRunner

from tt_kernel import MANIFEST_NAME, cli, container, localdb
from tt_kernel.manifest import Deps, Manifest, Mesh, Producer, ThinProfile

_runner = CliRunner()
_ID = "org/thin"


def _manifest(**deps):
    return Manifest(schema_version="6", name="m", tt_metal_version="1", arch="blackhole",
                    device_count=2, producer=Producer(tt_kernel_version="0", created_at="t"),
                    mesh=Mesh(devices=2, topology="1x2"), deps=Deps(**deps))


@pytest.fixture
def install(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES", "TT_MODEL_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    inst = tmp_path / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    (inst / "run.sh").write_text(
        f'echo "TVD=${{TT_VISIBLE_DEVICES:-}} CLAIM=${{{container.CLAIM_ENV}:-}}" > "{inst}/seen"\n')
    (inst / MANIFEST_NAME).write_text(_manifest().to_json())
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(inst / "run.sh")})
    return inst


@pytest.fixture
def picks(monkeypatch):
    calls = []

    def _pick(count, **kw):
        calls.append((count, kw))
        return [2, 3][:count] if count <= 2 else list(range(count))

    monkeypatch.setattr(container, "pick_free_devices", _pick)
    return calls


def _serve(*extra):
    return _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--port", "20012",
                                    "--foreground", *extra])


def _seen(inst):
    return (inst / "seen").read_text().strip()


def test_free_chips_are_picked_and_fenced(install, picks):
    res = _serve()
    assert res.exit_code == 0, res.output
    assert picks == [(2, {"docker_optional": True})]
    assert _seen(install) == "TVD=2,3 CLAIM=2,3"


def test_the_profile_sets_how_many_chips(install, picks):
    (install / MANIFEST_NAME).write_text(_manifest(serve_profiles=[
        ThinProfile(name="bh2"), ThinProfile(name="p150", device_count=1, mesh="1x1"),
    ]).to_json())
    assert _serve("--profile", "p150").exit_code == 0
    assert picks[-1][0] == 1 and _seen(install) == "TVD=2 CLAIM=2"
    assert _serve().exit_code == 0  # the default profile
    assert picks[-1][0] == 2


def test_device_id_pins_the_chips(install, picks, monkeypatch):
    checked = []
    monkeypatch.setattr(container, "ensure_devices_free",
                        lambda ids, **kw: checked.append((list(ids), kw)))
    res = _serve("--device-id", "1,3")
    assert res.exit_code == 0, res.output
    assert "--device-id" not in res.output  # honoured now, not noted as ignored
    assert checked == [([1, 3], {"docker_optional": True})] and not picks
    assert _seen(install) == "TVD=1,3 CLAIM=1,3"


def test_device_id_must_match_the_chip_count(install, picks):
    res = _serve("--device-id", "1")
    assert res.exit_code == 1
    assert "gave 1 chip(s)" in res.output and "needs 2" in res.output
    assert not (install / "seen").exists()


def test_a_busy_pin_is_refused(install, monkeypatch):
    def _busy(ids, **kw):
        raise container.ContainerError("chip(s) 1 already in use by another container or "
                                       "model server")
    monkeypatch.setattr(container, "ensure_devices_free", _busy)
    res = _serve("--device-id", "0,1")
    assert res.exit_code == 1
    assert "chip(s) 1 already in use" in res.output
    assert not (install / "seen").exists()


def test_a_full_board_is_refused_before_launch(install, monkeypatch):
    def _full(count, **kw):
        raise container.ContainerError("only 0 of 4 tt device(s) are free; this profile needs 2")
    monkeypatch.setattr(container, "pick_free_devices", _full)
    res = _serve()
    assert res.exit_code == 1
    assert "only 0 of 4 tt device(s) are free" in res.output
    assert not (install / "seen").exists()


def test_too_few_hugepages_is_refused(install, picks, monkeypatch):
    monkeypatch.setattr(container, "free_hugepages_1g", lambda *a, **kw: 1)
    res = _serve()
    assert res.exit_code == 1
    assert "needs 2 free 1G hugepage(s)" in " ".join(res.output.split())
    assert not (install / "seen").exists()


def test_chips_the_caller_chose_are_left_alone(install, picks, monkeypatch):
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1")
    assert _serve().exit_code == 0
    assert not picks and _seen(install) == "TVD=0,1 CLAIM="


def test_print_places_best_effort_and_never_refuses(install, monkeypatch):
    def _full(count, **kw):
        raise container.ContainerError("only 0 of 4 tt device(s) are free")
    monkeypatch.setattr(container, "pick_free_devices", _full)
    assert cli._bundle_chips(localdb.get(_ID), profile=None, device_id=None,
                             print_only=True) == {}


# --- what the next serve sees ------------------------------------------------------------------

def _proc(tmp_path, procs):
    root = tmp_path / "proc"
    for pid, env in procs.items():
        (root / str(pid) / "fd").mkdir(parents=True)
        (root / str(pid) / "environ").write_bytes(
            b"\0".join(f"{k}={v}".encode() for k, v in env.items()) + b"\0")
    return root


def test_a_placed_bundle_server_claims_its_chips_from_launch(tmp_path):
    root = _proc(tmp_path, {101: {"PATH": "/bin", container.CLAIM_ENV: "0,1"},
                            102: {"TT_VISIBLE_DEVICES": "3"},  # not placed by tt-model
                            103: {container.CLAIM_ENV: "garbage"}})
    assert container._host_claimed_devices(root) == {0, 1}


def test_a_container_serve_does_not_pick_a_bundles_chips(tmp_path, monkeypatch, real_picker):
    root = _proc(tmp_path, {101: {container.CLAIM_ENV: "0,1"}})
    dev = tmp_path / "dev"
    dev.mkdir()
    for i in range(4):
        (dev / str(i)).touch()
    scan = container._host_claimed_devices  # the conftest stub scans a root it is given
    monkeypatch.setattr(container, "_container_claimed_devices", lambda ids: set())
    monkeypatch.setattr(container, "_host_claimed_devices", lambda: scan(root))
    assert container.pick_free_devices(2, dev_root=dev) == [2, 3]


def test_without_docker_a_bundle_still_sees_host_claims(monkeypatch):
    monkeypatch.setattr(container, "_container_claimed_devices", lambda ids: None)
    monkeypatch.setattr(container, "_host_claimed_devices", lambda: {1})
    assert container._claimed_devices([0, 1, 2, 3]) is None  # a container still refuses to guess
    assert container._claimed_devices([0, 1, 2, 3], docker_optional=True) == {1}


def test_ps_shows_a_placed_bundles_chips(install, monkeypatch):
    import subprocess
    import time

    (install / "run.sh").write_text("while true; do sleep 0.1; done\n")
    env = {**os.environ, "TT_VISIBLE_DEVICES": "2,3", container.CLAIM_ENV: "2,3"}
    proc = subprocess.Popen(["bash", str(install / "run.sh")], env=env)
    try:
        (install / cli.SERVE_PID_FILE).write_text(str(proc.pid))
        time.sleep(0.2)
        row = cli._bundle_server(localdb.get(_ID))
        assert row is not None and row["chips"] == "2,3"
    finally:
        proc.kill()
        proc.wait()
