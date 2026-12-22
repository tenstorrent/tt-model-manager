# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`serve` of a v5/v6 bundle watches the boot as a checklist, as a container package does.

run.sh is a stand-in script that prints real boot landmarks: nothing opens a device.
"""

import os
import signal

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, localdb
from tt_kernel.boot_progress import TT_DIT_PHASES, VLLM_PHASES
from tt_kernel.manifest import Deps, Manifest, Producer

_runner = CliRunner()
_ID = "org/thin"

_BOOT = """\
echo "INFO Platform plugin tt is activated"
echo "INFO Opening user mode device driver"
echo "INFO multidevice with 2 devices and grid (1, 2) is created"
echo "INFO Loading weights"
echo "INFO KV cache size: 131,072 tokens"
echo "INFO Starting vLLM API server on http://0.0.0.0:$2"
"""


@pytest.fixture
def install(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TT_MODEL_READY_TIMEOUT", raising=False)
    inst = tmp_path / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(inst / "run.sh")})
    yield inst
    pid_file = inst / cli.SERVE_PID_FILE
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def _serve(*extra):
    return _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--port", "20011", *extra])


def test_serve_shows_the_boot_and_returns_once_ready(install):
    (install / "run.sh").write_text(
        _BOOT + 'echo "INFO:     Application startup complete."\n'
        "while true; do sleep 0.1; done\n")
    res = _serve()
    assert res.exit_code == 0, res.output
    out = res.output
    for row in ("server started", "Tenstorrent device opened", "2 chips · mesh (1, 2)",
                "weights loaded", "KV cache configured", "131,072 tokens"):
        assert row in out, row
    assert "org/thin ready" in out
    assert "http://127.0.0.1:20011" in out and 'tt-model check "hello"' in out
    assert "Opening user mode device driver" not in out  # landmarks, never the raw log
    # Returned with the server still up, in the log `logs` reads.
    assert cli._bundle_server(localdb.get(_ID)) is not None
    assert "Application startup complete" in (install / cli.SERVE_LOG_FILE).read_text()
    assert _runner.invoke(cli.app, ["stop", _ID]).exit_code == 0


def test_a_boot_that_dies_gets_a_diagnosis_card(install):
    (install / "run.sh").write_text(
        _BOOT + 'echo "ERROR [Errno 98] error while attempting to bind on address: '
        'Address already in use (port 20011)"\nexit 1\n')
    res = _serve()
    assert res.exit_code == 1
    out = " ".join(res.output.split())
    assert "the server exited — port 20011 is already taken" in out
    assert "tt-model serve --port <other> org/thin" in out
    assert "container" not in out
    assert not (install / cli.SERVE_PID_FILE).exists()


def test_a_slow_boot_times_out_and_leaves_the_server_running(install, monkeypatch):
    monkeypatch.setenv("TT_MODEL_READY_TIMEOUT", "1")
    (install / "run.sh").write_text(_BOOT + "while true; do sleep 0.1; done\n")
    res = _serve()
    assert res.exit_code == 1
    out = " ".join(res.output.split())
    assert "did not report ready within" in out and "The server is still running" in out
    assert "tt-model logs org/thin -f" in out
    assert cli._bundle_server(localdb.get(_ID)) is not None


def test_detach_and_foreground_are_exclusive(install):
    (install / "run.sh").write_text("exit 0\n")
    res = _serve("--detach", "--foreground")
    assert res.exit_code == 1
    assert "contradict" in res.output


def test_foreground_keeps_the_raw_output(install):
    (install / "run.sh").write_text('echo "raw engine line"\n')
    res = _serve("--foreground")
    assert res.exit_code == 0, res.output
    assert not (install / cli.SERVE_LOG_FILE).exists()


def _thin(**deps):
    return Manifest(schema_version="6", name="m", tt_metal_version="1", arch="blackhole",
                    device_count=1, producer=Producer(tt_kernel_version="0", created_at="t"),
                    deps=Deps(**deps))


def test_the_kind_picks_the_landmarks_and_the_card():
    vllm = cli._bundle_launcher(_thin())
    assert vllm.boot_phases(None) is VLLM_PHASES and vllm.OPENAI_COMPATIBLE
    assert vllm.ready_probe(None) == "Application startup complete"
    dit = cli._bundle_launcher(_thin(kind="tt-dit-server", app="app:app", vllm=None))
    assert dit.boot_phases(None) is TT_DIT_PHASES and not dit.OPENAI_COMPATIBLE
    assert dit.ready_probe(None) == "Application startup complete"
    assert cli._bundle_launcher(None) is vllm  # a v5 bundle, or an unreadable manifest
