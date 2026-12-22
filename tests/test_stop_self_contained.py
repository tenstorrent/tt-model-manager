# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`tt-model stop` for a v5/v6 bundle, which serves as a host process rather than a container.

serve records the server's PID in the install folder; stop signals exactly that process.
"""

import os
import subprocess
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, localdb

_runner = CliRunner()
_ID = "org/thin"


@pytest.fixture
def install(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    inst = tmp_path / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    run_sh = inst / "run.sh"
    run_sh.write_text('echo "$$" > "$(dirname "$0")/seen.pid"\n')
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(run_sh)})
    return inst


def _spawn(argv0):
    """A stand-in server whose /proc cmdline starts with ``argv0``."""
    p = subprocess.Popen(["bash", "-c", f'exec -a "{argv0}" sleep 60'])
    time.sleep(0.2)
    return p


def test_serve_records_the_pid_that_runs_run_sh(install, monkeypatch):
    real_run = subprocess.run
    during = {}

    def _run(argv, **kw):
        r = real_run(argv, **kw)
        during["pid"] = (install / cli.SERVE_PID_FILE).read_text().strip()
        return r

    monkeypatch.setattr(cli.subprocess, "run", _run)
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--port", "20000"])
    assert res.exit_code == 0, res.output
    assert during["pid"] == (install / "seen.pid").read_text().strip()
    assert not (install / cli.SERVE_PID_FILE).exists()  # cleaned up once the server exits


def test_stop_terminates_the_recorded_server(install):
    proc = _spawn(f"{install}/venv/bin/python")
    (install / cli.SERVE_PID_FILE).write_text(str(proc.pid))
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    assert proc.wait(timeout=5) is not None
    assert not (install / cli.SERVE_PID_FILE).exists()


def test_stop_ignores_a_recycled_pid(install):
    stranger = _spawn("/usr/bin/some-other-program")
    try:
        (install / cli.SERVE_PID_FILE).write_text(str(stranger.pid))
        res = _runner.invoke(cli.app, ["stop", _ID])
        assert res.exit_code == 0, res.output
        assert "nothing running" in res.output
        assert stranger.poll() is None  # not ours: left alone
    finally:
        stranger.kill()
        stranger.wait()


def test_stop_with_nothing_running(install):
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    assert "nothing running" in res.output


def test_stop_finds_a_server_whose_run_script_is_nested(tmp_path, monkeypatch):
    """serve and stop must agree on where the PID file lives even when run.sh is not at the
    install root (``bundled.run_script`` may name e.g. ``bin/run.sh``)."""
    import threading

    import typer

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    inst = tmp_path / "models" / "org" / "nested"
    (inst / "bin").mkdir(parents=True)
    run_sh = inst / "bin" / "run.sh"
    # run.sh execs the server, as a generated one does; argv0 marks it as this install's.
    run_sh.write_text(f'exec -a "{inst}/venv/bin/python" sleep 60\n')
    entry = {"repo_id": "org/nested", "self_contained": True, "install_dir": str(inst),
             "bundle_path": str(inst), "run_script": str(run_sh)}

    def _serve():
        try:
            cli._serve_self_contained(entry, print_only=False)
        except typer.Exit:
            pass

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    pid_file = inst / cli.SERVE_PID_FILE
    for _ in range(50):  # wait for serve to record the PID
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.1)
    assert pid_file.exists(), "serve wrote its PID somewhere stop does not look"

    cli._stop_self_contained(entry)
    t.join(timeout=10)
    assert not t.is_alive(), "stop did not terminate the server serve started"


# --- a killed server's chips are reset with the host's tt-smi (as a v5.1 container's are) ---

def _stubborn(argv0, env=None):
    """A stand-in server that ignores SIGTERM, so stop has to SIGKILL it."""
    p = subprocess.Popen(["bash", "-c", f'trap "" TERM; exec -a "{argv0}" sleep 60'],
                         env={**os.environ, **(env or {})})
    time.sleep(0.2)
    return p


@pytest.fixture
def fake_reset(monkeypatch, install):
    """Fakes every probe and the reset itself: nothing here may run tt-smi or touch a device."""
    from tt_kernel import container

    monkeypatch.setattr(container, "STOP_TIMEOUT_S", 1)
    calls = {"in_use_asked": [], "ran": []}
    state = {"busy": {}, "all": [0, 1, 2, 3], "rc": 0}

    def chips_in_use(chips):
        calls["in_use_asked"].append(list(chips))
        return {c: r for c, r in state["busy"].items() if c in chips}

    real_run = subprocess.run

    def run(argv, **kw):
        if argv and str(argv[0]).endswith("tt-smi"):
            calls["ran"].append(list(argv))
            return subprocess.CompletedProcess(argv, state["rc"], "", "")
        return real_run(argv, **kw)

    monkeypatch.setattr(container, "chips_in_use", chips_in_use)
    monkeypatch.setattr(container, "all_device_ids", lambda *a: list(state["all"]))
    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    tt_smi = install / "venv" / "bin" / "tt-smi"
    tt_smi.parent.mkdir(parents=True)
    tt_smi.write_text("#!/bin/sh\nexit 99\n")  # never executed: subprocess.run is faked
    tt_smi.chmod(0o755)
    return calls, state, tt_smi


def _flat(text):
    return " ".join(text.split())


def _stop_killed(install, env, capsys):
    proc = _stubborn(f"{install}/venv/bin/python", env)
    (install / cli.SERVE_PID_FILE).write_text(str(proc.pid))
    try:
        res = _runner.invoke(cli.app, ["stop", _ID])
    finally:
        proc.kill()
        proc.wait()
    assert res.exit_code == 0, res.output
    return _flat(res.output + capsys.readouterr().out)


def test_a_killed_server_has_its_granted_chips_reset(install, fake_reset, capsys):
    calls, _, tt_smi = fake_reset
    # run.sh renumbers TT_METAL_VISIBLE_DEVICES from 0 under a grant: the grant names the chips.
    out = _stop_killed(install, {"TT_VISIBLE_DEVICES": "2,3", "TT_METAL_VISIBLE_DEVICES": "0,1"}, capsys)
    assert calls["in_use_asked"] == [[2, 3]]
    assert calls["ran"] == [[str(tt_smi), "-r", "2,3"]]
    assert "tt-smi -r ran" in out


def test_without_a_grant_the_metal_chip_list_is_the_scope(install, fake_reset, capsys):
    calls, _, tt_smi = fake_reset
    _stop_killed(install, {"TT_VISIBLE_DEVICES": "", "TT_METAL_VISIBLE_DEVICES": "1"}, capsys)
    assert calls["ran"] == [[str(tt_smi), "-r", "1"]]


def test_chips_something_else_may_hold_are_never_reset(install, fake_reset, capsys):
    calls, state, _ = fake_reset
    state["busy"] = {3: "a process holds its UMD lock"}
    out = _stop_killed(install, {"TT_VISIBLE_DEVICES": "2,3"}, capsys)
    assert calls["ran"] == []
    assert "NOT reset" in out and "chip 3: a process holds its UMD lock" in out
    assert "tt-smi -r 2,3" in out


def test_unknown_chips_reset_every_chip_only_when_all_are_free(install, fake_reset, monkeypatch, capsys):
    calls, state, tt_smi = fake_reset
    monkeypatch.delenv("TT_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TT_METAL_VISIBLE_DEVICES", raising=False)
    out = _stop_killed(install, {}, capsys)
    assert calls["in_use_asked"] == [[0, 1, 2, 3]]
    assert calls["ran"] == [[str(tt_smi), "-r", "0,1,2,3"]]

    calls["ran"].clear()
    state["busy"] = {0: "a container claims it"}
    out = _stop_killed(install, {}, capsys)
    assert calls["ran"] == []
    assert "NOT reset" in out


def test_a_failed_reset_says_the_chips_are_still_dirty(install, fake_reset, capsys):
    calls, state, _ = fake_reset
    state["rc"] = 1
    out = _stop_killed(install, {"TT_VISIBLE_DEVICES": "0"}, capsys)
    assert len(calls["ran"]) == 1
    assert "did not complete" in out


def test_no_tt_smi_anywhere_warns_instead(install, fake_reset, capsys):
    calls, _, tt_smi = fake_reset
    tt_smi.unlink()
    out = _stop_killed(install, {"TT_VISIBLE_DEVICES": "0"}, capsys)
    assert calls["ran"] == []
    assert "no tt-smi was found" in out


def test_a_clean_stop_resets_nothing(install, fake_reset):
    calls, _, _ = fake_reset
    proc = _spawn(f"{install}/venv/bin/python")
    (install / cli.SERVE_PID_FILE).write_text(str(proc.pid))
    res = _runner.invoke(cli.app, ["stop", _ID])
    proc.wait(timeout=5)
    assert res.exit_code == 0, res.output
    assert calls["in_use_asked"] == [] and calls["ran"] == []
