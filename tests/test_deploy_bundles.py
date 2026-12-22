# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`tt-model deploy` with v5/v6 bundles: placed by the same planner as container packages.

The host scan is faked and run.sh is a stand-in script: no docker, no device.
"""

import os
import signal

import pytest
from typer.testing import CliRunner

from tt_kernel import MANIFEST_NAME, cli, container, deploy, localdb
from tt_kernel.manifest import Deps, Manifest, Mesh, Producer, ThinProfile

from test_deploy import QB2, _dep, _manifest

_runner = CliRunner()
_ID = "org/thin"


def _thin(**deps):
    return Manifest(schema_version="6", name="thin", tt_metal_version="1", arch="blackhole",
                    device_count=2, producer=Producer(tt_kernel_version="0", created_at="t"),
                    mesh=Mesh(devices=2, topology="1x2"), deps=Deps(**deps))


PROFILED = _thin(serve_profiles=[ThinProfile(name="bh2"),
                                 ThinProfile(name="p150", device_count=1, mesh="1x1")])


def _plan(dep, manifests, **kw):
    return deploy.plan(dep, manifests, inventory=[0, 1, 2, 3], claimed=set(kw.get("claimed", ())),
                       boards=QB2, port_free=lambda p: True, free_hugepages=16)


# --- the planner -----------------------------------------------------------------------------

def test_bundles_and_containers_share_one_plan(tmp_path):
    pkg = _manifest(tmp_path, [("p300", "p300", "P300")])
    dep = _dep(tmp_path, """
instances:
  - {name: llm, model: org/pkg, profile: p300}
  - {name: big, model: org/thin}
""")
    plan = {p.instance.name: p for p in _plan(dep, {"org/pkg": pkg, "org/thin": PROFILED})}
    assert plan["big"].profile == "bh2" and plan["big"].bundle  # the bundle's default profile
    assert not plan["llm"].bundle
    assert sorted(plan["llm"].chips + plan["big"].chips) == [0, 1, 2, 3]  # never a shared chip
    assert plan["llm"].port != plan["big"].port


def test_a_bundle_profile_sets_its_chip_count_and_routes_around_pins(tmp_path):
    dep = _dep(tmp_path, """
instances:
  - {name: tiny, model: org/thin, profile: p150, chips: [3]}
  - {name: big, model: org/thin}
""")
    plan = {p.instance.name: p for p in _plan(dep, {"org/thin": PROFILED})}
    assert plan["tiny"].chips == [3] and plan["big"].chips == [0, 1]


def test_a_bundle_without_profiles_uses_its_own_chip_count(tmp_path):
    dep = _dep(tmp_path, "instances:\n  - {name: a, model: org/thin}\n  - {name: b, model: org/thin}\n")
    plan = _plan(dep, {"org/thin": _thin()})
    assert [p.chips for p in plan] == [[0, 1], [2, 3]] and [p.profile for p in plan] == ["", ""]


@pytest.mark.parametrize("profile, manifest, match", [
    ("p300", _thin(), "declares none"),
    ("p300", PROFILED, "no serve profile named 'p300'"),
])
def test_a_bad_bundle_profile_is_refused(tmp_path, profile, manifest, match):
    dep = _dep(tmp_path, f"instances:\n  - {{name: a, model: org/thin, profile: {profile}}}\n")
    with pytest.raises(deploy.DeployError, match=match):
        _plan(dep, {"org/thin": manifest})


# --- up / status / down ----------------------------------------------------------------------

@pytest.fixture
def bundle(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES", "TT_MODEL_PROFILE",
                "TT_MODEL_READY_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cli, "DETACH_GRACE_S", 0.2)
    monkeypatch.setattr(container, "all_device_ids", lambda *a, **kw: [0, 1, 2, 3])
    monkeypatch.setattr(container, "_claimed_devices", lambda ids, **kw: set())
    monkeypatch.setattr(container, "chip_boards", lambda *a, **kw: QB2)
    monkeypatch.setattr(container, "port_is_free", lambda p: True)
    inst = tmp_path / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    (inst / MANIFEST_NAME).write_text(PROFILED.to_json())
    (inst / "run.sh").write_text(
        'echo "booting $* on $TT_VISIBLE_DEVICES"\n'
        'case "$*" in *--fail*) sleep 0.5; echo "RuntimeError: boom"; exit 1;; esac\n'
        'case "$*" in *--die*) echo "no venv"; exit 3;; esac\n'
        'echo "INFO:     Application startup complete."\nwhile true; do sleep 0.1; done\n')
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(inst / "run.sh")})
    (tmp_path / "d.yaml").write_text("""
deployment: pair
instances:
  - {name: a, model: org/thin, profile: p150}
  - {name: b, model: org/thin, profile: p150}
""")
    monkeypatch.chdir(tmp_path)
    yield inst
    for pid_file in inst.glob(".serve*.pid"):
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def _rows():
    return {r["instance"]: r for r in cli._running_servers() if r["repo"] == _ID}


def test_deploy_up_status_down_with_a_bundle(bundle):
    res = _runner.invoke(cli.app, ["deploy", "up", "d.yaml"])
    assert res.exit_code == 0, res.output
    assert "pair: 2 of 2 instance(s) ready" in res.output
    rows = _rows()
    assert set(rows) == {"a", "b"}
    assert {rows["a"]["chips"], rows["b"]["chips"]} == {"0", "1"}  # one chip each, as planned
    assert {rows["a"]["port"], rows["b"]["port"]} == {"20000", "20001"}

    res = _runner.invoke(cli.app, ["deploy", "status", "d.yaml"])
    assert res.exit_code == 0, res.output
    assert "✓ a" in res.output and "✓ b" in res.output

    res = _runner.invoke(cli.app, ["deploy", "down", "d.yaml"])
    assert res.exit_code == 0, res.output
    assert _rows() == {}
    res = _runner.invoke(cli.app, ["deploy", "status", "d.yaml"])
    assert "○ a" in res.output and "○ b" in res.output


def test_a_bundle_that_does_not_come_up_rolls_the_deployment_back(bundle, tmp_path):
    (tmp_path / "d.yaml").write_text("""
instances:
  - {name: a, model: org/thin, profile: p150}
  - {name: b, model: org/thin, profile: p150, args: [--fail]}
""")
    res = _runner.invoke(cli.app, ["deploy", "up", "d.yaml"])
    assert res.exit_code == 1
    assert "b did not come up" in " ".join(res.output.split())
    assert _rows() == {}  # a was stopped too


def test_a_bundle_that_cannot_start_rolls_the_deployment_back(bundle, tmp_path):
    (tmp_path / "d.yaml").write_text("""
instances:
  - {name: a, model: org/thin, profile: p150}
  - {name: b, model: org/thin, profile: p150, args: [--die]}
""")
    res = _runner.invoke(cli.app, ["deploy", "up", "d.yaml"])
    assert res.exit_code == 1
    out = " ".join(res.output.split())
    assert "exited at once (exit code 3)" in out and "could not start b: see above" in out
    assert _rows() == {}


def test_a_model_that_is_neither_is_refused(bundle, tmp_path):
    (tmp_path / "d.yaml").write_text("instances:\n  - {name: a, model: org/nothing}\n")
    res = _runner.invoke(cli.app, ["deploy", "up", "d.yaml", "--print"])
    assert res.exit_code == 1
    assert "tt-model pull org/nothing" in res.output
