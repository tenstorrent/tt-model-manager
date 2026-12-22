# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`serve --detach` and `logs` for a v5/v6 bundle, whose server is a host process.

run.sh is a stand-in script here: nothing opens a device.
"""

import os
import signal
import time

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
    # Stays a bash process running this install's run.sh, so ps/stop recognise it as ours.
    run_sh.write_text('echo "booting with $*"\nwhile true; do sleep 0.1; done\n')
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(run_sh)})
    yield inst
    pid_file = inst / cli.SERVE_PID_FILE
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def _wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def _detach(*extra):
    return _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--port", "20007",
                                    "--detach", *extra])


def test_detach_returns_with_the_server_running_and_logging(install, monkeypatch):
    monkeypatch.setattr(cli, "DETACH_GRACE_S", 0.3)
    res = _detach()
    assert res.exit_code == 0, res.output
    assert "started org/thin in the background" in res.output
    assert "http://127.0.0.1:20007" in res.output
    assert "tt-model logs org/thin -f" in res.output

    server = cli._bundle_server(localdb.get(_ID))
    assert server is not None and server["port"] == "20007"
    # Its own session: a Ctrl-C in the terminal that started it does not reach it.
    pid = int((install / cli.SERVE_PID_FILE).read_text())
    assert os.getsid(pid) == pid
    log = install / cli.SERVE_LOG_FILE
    assert _wait_for(lambda: "booting with --port 20007" in log.read_text())

    rows = [r for r in cli._running_servers() if r["repo"] == _ID]
    assert rows and rows[0]["port"] == "20007"

    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    assert "stopped org/thin" in res.output
    assert cli._bundle_server(localdb.get(_ID)) is None
    assert log.is_file()  # kept, so `logs` can still say why it stopped


def test_detach_reports_a_server_that_dies_at_once(install, monkeypatch):
    (install / "run.sh").write_text('echo "venv is missing" >&2\nexit 3\n')
    res = _detach()
    assert res.exit_code == 1
    assert "exited at once (exit code 3)" in res.output
    assert "venv is missing" in res.output
    assert not (install / cli.SERVE_PID_FILE).exists()


def test_a_second_serve_is_refused_while_one_runs(install, monkeypatch):
    monkeypatch.setattr(cli, "DETACH_GRACE_S", 0.3)
    assert _detach().exit_code == 0
    first = (install / cli.SERVE_PID_FILE).read_text()
    res = _detach()
    assert res.exit_code == 1
    assert "already being served" in res.output
    assert (install / cli.SERVE_PID_FILE).read_text() == first  # not clobbered


def test_logs_prints_the_log_of_a_detached_bundle(install, monkeypatch):
    monkeypatch.setattr(cli, "DETACH_GRACE_S", 0.3)
    assert _detach().exit_code == 0
    log = install / cli.SERVE_LOG_FILE
    assert _wait_for(lambda: "booting" in log.read_text())
    res = _runner.invoke(cli.app, ["logs", _ID])
    assert res.exit_code == 0, res.output
    assert "booting with --port 20007" in res.output
    assert "not running" not in res.output


def test_logs_follow_streams_until_the_server_exits(install, monkeypatch):
    (install / "run.sh").write_text('for i in 1 2 3; do echo "line $i"; sleep 0.2; done\n')
    monkeypatch.setattr(cli, "DETACH_GRACE_S", 0.1)
    assert _detach().exit_code == 0
    res = _runner.invoke(cli.app, ["logs", _ID, "-f"])
    assert res.exit_code == 0, res.output
    assert "line 1\nline 2\nline 3\n" in res.output
    assert "is not running" in res.output


def test_logs_without_a_log_says_how_to_get_one(install):
    res = _runner.invoke(cli.app, ["logs", _ID])
    assert res.exit_code == 1
    assert "tt-model serve org/thin --detach" in res.output
    assert "not a pulled container package" not in res.output
