# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`tt-model stop` for a v5/v6 bundle, which serves as a host process rather than a container.

serve records each server's PID in a file of its own in the install folder; stop signals exactly
those processes.
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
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


def _spawn(argv0, ignore_term=False):
    """A stand-in server whose /proc cmdline starts with ``argv0``."""
    trap = 'trap "" TERM; ' if ignore_term else ""
    p = subprocess.Popen(["bash", "-c", f'{trap}exec -a "{argv0}" sleep 60'])
    time.sleep(0.2)
    return p


def test_serve_records_the_pid_that_runs_run_sh(install, monkeypatch):
    real_run = subprocess.run
    during = {}

    def _run(argv, **kw):
        r = real_run(argv, **kw)
        during["pids"] = [f.read_text().strip() for f in cli._serve_pid_files(install)]
        return r

    monkeypatch.setattr(cli.subprocess, "run", _run)
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--port", "20000"])
    assert res.exit_code == 0, res.output
    assert during["pids"] == [(install / "seen.pid").read_text().strip()]
    assert not cli._serve_pid_files(install)  # cleaned up once the server exits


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


def test_stop_leaves_files_that_are_not_pid_files_alone(install):
    (install / ".server.pid").write_text("not a serve's")
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert "nothing running" in res.output
    assert (install / ".server.pid").exists()


def test_stop_counts_a_server_that_exits_meanwhile_as_stopped(install, monkeypatch):
    a, b = _spawn(f"{install}/venv/bin/python"), _spawn(f"{install}/venv/bin/python")
    (install / ".serve.1.pid").write_text(str(a.pid))
    (install / ".serve.2.pid").write_text(str(b.pid))
    real_kill = os.kill

    def _kill(pid, sig):
        if b.poll() is None:  # b exits on its own after stop has read its PID file
            real_kill(b.pid, signal.SIGKILL)
            b.wait()
        real_kill(pid, sig)

    monkeypatch.setattr(cli.os, "kill", _kill)
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    assert a.wait(timeout=5) == -signal.SIGTERM
    assert not cli._serve_pid_files(install)


def test_stop_kills_only_the_server_that_ignores_sigterm_and_warns_for_it(install, monkeypatch):
    monkeypatch.setattr(cli.container, "STOP_TIMEOUT_S", 1)
    polite = _spawn(f"{install}/venv/bin/python")
    stubborn = _spawn(f"{install}/venv/bin/python", ignore_term=True)
    (install / ".serve.1.pid").write_text(str(polite.pid))
    (install / ".serve.2.pid").write_text(str(stubborn.pid))
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert out.count("did not exit on SIGTERM") == 1 and f"pid {stubborn.pid})" in out
    assert polite.wait(timeout=5) == -signal.SIGTERM
    assert stubborn.wait(timeout=5) == -signal.SIGKILL


def test_stop_says_name_is_ignored_for_a_bundle(install):
    proc = _spawn(f"{install}/venv/bin/python")
    (install / ".serve.1.pid").write_text(str(proc.pid))
    res = _runner.invoke(cli.app, ["stop", _ID, "--name", "b"])
    assert res.exit_code == 0, res.output
    assert "--name applies only to container packages" in " ".join(res.output.split())
    assert proc.wait(timeout=5) is not None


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
    for _ in range(50):  # wait for serve to record the PID
        if any(f.read_text().strip() for f in cli._serve_pid_files(inst)):
            break
        time.sleep(0.1)
    assert cli._serve_pid_files(inst), "serve wrote its PID somewhere stop does not look"

    cli._stop_self_contained(entry)
    t.join(timeout=10)
    assert not t.is_alive(), "stop did not terminate the server serve started"


def _serve(install, chip):
    """A real ``tt-model serve`` of the bundle on one chip, as a co-host box runs two of them."""
    return subprocess.Popen([sys.executable, "-m", "tt_kernel.cli", "serve", _ID, "--local-only",
                             "--port", f"2000{chip}"], env={**os.environ, "TT_VISIBLE_DEVICES": chip},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def _bundle_rows(want):
    """``ps --json``'s rows once ``want`` servers are listed (or what it lists after 20 s)."""
    for _ in range(100):
        rows = json.loads(_runner.invoke(cli.app, ["ps", "--json"]).output)
        if len(rows) == want:
            break
        time.sleep(0.2)
    return rows


@pytest.fixture
def two_serves(install):
    (install / "run.sh").write_text(f'exec -a "{install}/venv/bin/python" sleep 60\n')
    serves = [_serve(install, "2"), _serve(install, "3")]
    yield serves
    for p in serves:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def test_two_serves_of_one_bundle_keep_their_own_pid_files(install, two_serves):
    rows = _bundle_rows(want=2)
    assert sorted(r["chips"] for r in rows) == ["2", "3"]
    on_2 = next(int(r["name"].split()[1]) for r in rows if r["chips"] == "2")
    os.kill(on_2, signal.SIGTERM)  # one server exits on its own; its serve cleans up after it
    two_serves[0].wait(timeout=10)
    assert [r["chips"] for r in _bundle_rows(want=1)] == ["3"]
    res = _runner.invoke(cli.app, ["stop", _ID])  # the survivor is still tt-model's to stop
    assert res.exit_code == 0, res.output
    assert two_serves[1].wait(timeout=10) is not None


def test_stop_stops_every_server_of_the_bundle(install, two_serves):
    assert len(_bundle_rows(want=2)) == 2
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    assert "2 servers" in res.output
    for p in two_serves:
        assert p.wait(timeout=10) is not None
    assert not cli._serve_pid_files(install)
