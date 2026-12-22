# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Named instances of a v5/v6 bundle (`serve --name`): each its own pid, log and port.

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
    monkeypatch.setattr(cli, "DETACH_GRACE_S", 0.3)
    inst = tmp_path / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    (inst / "run.sh").write_text('echo "booting $*"\nwhile true; do sleep 0.1; done\n')
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(inst / "run.sh")})
    yield inst
    for pid_file in inst.glob(".serve*.pid"):
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def _serve(*extra):
    return _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--detach", *extra])


def _rows():
    return {r["instance"]: r for r in cli._running_servers() if r["repo"] == _ID}


def test_named_instances_run_side_by_side(install):
    for name in ("a", "b"):
        res = _serve("--name", name)
        assert res.exit_code == 0, res.output
        assert f"tt-model logs org/thin --name {name} -f" in res.output
    assert _serve().exit_code == 0  # the unnamed one too
    rows = _rows()
    assert set(rows) == {"", "a", "b"}
    assert len({r["port"] for r in rows.values()}) == 3  # each walked past the others' ports
    for name in ("a", "b"):
        assert (install / f".serve.{name}.pid").is_file()
        assert (install / f".serve.{name}.log").is_file()


def test_the_same_name_twice_is_refused(install):
    assert _serve("--name", "a").exit_code == 0
    res = _serve("--name", "a")
    assert res.exit_code == 1
    assert "org/thin --name a is already being served" in res.output
    assert _serve("--name", "b").exit_code == 0  # another name is fine


def test_a_bad_name_is_refused(install):
    res = _serve("--name", "Bad_Name")
    assert res.exit_code == 1
    assert "instance name" in res.output
    assert not list(install.glob(".serve*"))


def test_stop_by_name_and_stop_all(install):
    for name in ("a", "b"):
        assert _serve("--name", name).exit_code == 0
    res = _runner.invoke(cli.app, ["stop", _ID, "--name", "a"])
    assert res.exit_code == 0, res.output
    assert "stopped org/thin --name a" in res.output
    assert set(_rows()) == {"b"}
    res = _runner.invoke(cli.app, ["stop", _ID])
    assert res.exit_code == 0, res.output
    assert "stopped org/thin --name b" in res.output
    assert _rows() == {}
    assert "nothing running" in _runner.invoke(cli.app, ["stop", _ID]).output


def test_logs_by_name(install):
    assert _serve("--name", "a", "--port", "20021").exit_code == 0
    assert _serve("--name", "b", "--port", "20022").exit_code == 0
    log = install / ".serve.b.log"
    end = time.monotonic() + 5
    while "booting" not in log.read_text() and time.monotonic() < end:
        time.sleep(0.05)
    res = _runner.invoke(cli.app, ["logs", _ID, "--name", "b"])
    assert res.exit_code == 0, res.output
    assert "--port 20022" in res.output and "--port 20021" not in res.output
    res = _runner.invoke(cli.app, ["logs", _ID, "--name", "c"])
    assert res.exit_code == 1
    assert "tt-model serve org/thin --name c --detach" in res.output


def test_check_by_name_finds_a_bundle_instance(install):
    assert _serve("--name", "a", "--port", "20023").exit_code == 0
    res = _runner.invoke(cli.app, ["check", "hi", "--name", "a", "--model", "m", "--print"])
    assert res.exit_code == 0, res.output
    assert "http://127.0.0.1:20023/v1/chat/completions" in res.output


def test_instances_are_read_from_the_install(tmp_path):
    for f in (".serve.pid", ".serve.log", ".serve.a.pid", ".serve.b-2.log", ".serve.X.pid",
              "serve.c.pid", "run.sh"):
        (tmp_path / f).touch()
    assert cli._bundle_instances({"install_dir": str(tmp_path)}) == ["", "a", "b-2"]
