# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`serve --profile` on a v5/v6 bundle without serve profiles: ignored, but not silently."""

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, localdb

_runner = CliRunner()
_ID = "org/thin"


@pytest.fixture
def installed(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    inst = tmp_path / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    run_sh = inst / "run.sh"
    run_sh.write_text('echo "Application startup complete."\n')
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(run_sh)})


def test_profile_on_a_bundle_without_profiles_is_reported(installed):
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--profile", "batch32"])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "--profile applies only to container packages" in out
    assert "so it was ignored" in out


def test_no_note_without_those_flags(installed):
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only"])
    assert res.exit_code == 0, res.output
    assert "only to container packages" not in res.output
