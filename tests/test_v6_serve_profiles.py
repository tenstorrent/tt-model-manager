# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Serve profiles on a v6 thin bundle: manifest, run.sh selection, package-thin, serve, profiles, ps.

The run.sh tests run the real rendered script with a stand-in interpreter that reports the
chips, mesh, env and argv the server would have started with.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, localdb, packaging
from tt_kernel.manifest import (
    Deps, Manifest, Mesh, Producer, Resources, ThinProfile, check_thin_profiles, compare,
    fitting_thin_profile,
)
from tt_kernel.metal import LocalEnv

_runner = CliRunner()

TWO_CHIP_ARGS = ["--stage-overrides", '{"0": {"devices": "0,1"}}']
ONE_CHIP_ARGS = ["--stage-overrides", '{"0": {"devices": "0"}}']
PROFILES = [
    ThinProfile(name="bh2", description="two Blackhole chips"),
    ThinProfile(name="p150", description="one P150", device_count=1, mesh="1x1",
                env={"FLUX3_MESH": "1x1", "FLUX3_DIT_WDT": "bfp8"}, extra_args=ONE_CHIP_ARGS),
]


def _manifest(**deps):
    return Manifest(
        schema_version="6", name="m", tt_metal_version="1", arch="blackhole", device_count=2,
        producer=Producer(tt_kernel_version="0", created_at="t"),
        mesh=Mesh(devices=2, topology="1x2", fabric="FABRIC_1D"), env={"FLUX3_MESH": "1x2"},
        resources=Resources(extra_args=TWO_CHIP_ARGS), deps=Deps(**deps),
    )


# --- manifest ------------------------------------------------------------------------------------

def test_profiles_round_trip_and_omit_unset_fields():
    m = _manifest(serve_profiles=PROFILES, default_profile="bh2")
    data = json.loads(m.to_json())
    assert data["deps"]["default_profile"] == "bh2"
    assert data["deps"]["serve_profiles"][0] == {"name": "bh2", "description": "two Blackhole chips"}
    back = Manifest.from_json(m.to_json())
    assert back.thin_profiles == PROFILES and back.default_thin_profile() == "bh2"


def test_a_bundle_without_profiles_carries_no_profile_fields():
    data = json.loads(_manifest().to_json())
    assert "serve_profiles" not in data["deps"] and "default_profile" not in data["deps"]
    # A manifest written before the fields existed loads, with no profiles.
    old = Manifest.from_json(json.dumps(data))
    assert old.thin_profiles == [] and old.default_thin_profile() is None


def test_the_first_profile_is_the_default_when_none_is_named():
    assert _manifest(serve_profiles=PROFILES).default_thin_profile() == "bh2"


def test_a_profile_overrides_and_inherits_the_rest():
    m = _manifest(serve_profiles=PROFILES)
    bh2 = m.with_thin_profile("bh2")
    assert (bh2.device_count, bh2.mesh.topology, bh2.mesh.fabric) == (2, "1x2", "FABRIC_1D")
    assert bh2.env == {"FLUX3_MESH": "1x2"} and bh2.resources.extra_args == TWO_CHIP_ARGS
    p150 = m.with_thin_profile("p150")
    assert (p150.device_count, p150.mesh.topology) == (1, "1x1")
    assert p150.mesh.fabric is None  # one chip runs fabric-off
    assert p150.env == {"FLUX3_MESH": "1x1", "FLUX3_DIT_WDT": "bfp8"}
    assert p150.resources.extra_args == ONE_CHIP_ARGS
    assert p150.thin_profiles == []


def test_empty_extra_args_drop_the_bundle_args():
    m = _manifest(serve_profiles=[ThinProfile(name="bare", device_count=1, mesh="1x1",
                                              extra_args=[])])
    assert m.with_thin_profile("bare").resources.extra_args == []


def test_an_unknown_profile_names_the_ones_there_are():
    with pytest.raises(ValueError, match="no serve profile named 'x'.*bh2, p150"):
        _manifest(serve_profiles=PROFILES).with_thin_profile("x")


@pytest.mark.parametrize("profiles, default, kind, match", [
    ([ThinProfile(name="a"), ThinProfile(name="a")], None, "vllm", "duplicate profile name"),
    ([ThinProfile(name="a")], "b", "vllm", "default profile 'b' is not one of: a"),
    ([], "a", "vllm", "needs serve profiles"),
    ([ThinProfile(name="a b")], None, "vllm", "must be letters"),
    ([ThinProfile(name="a", device_count=1, mesh="1x2")], None, "vllm", "mesh 1x2 is 2 chip"),
    ([ThinProfile(name="a", device_count=1)], None, "vllm", "inherited from the bundle"),
    ([ThinProfile(name="a", device_count=0)], None, "vllm", "at least 1"),
    ([ThinProfile(name="a", extra_args=["--x"])], None, "tt-dit-server", "takes no extra_args"),
])
def test_profiles_are_checked(profiles, default, kind, match):
    with pytest.raises(ValueError, match=match):
        check_thin_profiles(profiles, default, kind=kind, device_count=2,
                            mesh=Mesh(devices=2, topology="1x2"))


def test_compat_needs_only_the_smallest_profile():
    local = LocalEnv(arch="blackhole", device_count=1)
    assert not compare(_manifest(), local).compatible
    assert compare(_manifest(serve_profiles=PROFILES), local).compatible


# --- run.sh --------------------------------------------------------------------------------------

def _bundle(tmp_path, *, kind="vllm", profiles=PROFILES, default=None, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    b = tmp_path / "b"
    args = dict(vllm_metadata={"arch": "A", "main_class": "model:C"}) if kind == "vllm" else \
        dict(app="app:app", with_vllm=False)
    packaging.stage_thin_package(
        b, name="m", arch="blackhole", model_py=model_py, tt_kernel_version="0", kind=kind,
        device_count=2, mesh=Mesh(devices=2, topology="1x2", fabric="FABRIC_1D"),
        env={"FLUX3_MESH": "1x2"},
        resources=Resources(extra_args=TWO_CHIP_ARGS) if kind == "vllm" else None,
        serve_profiles=profiles, default_profile=default, **args, **kw,
    )
    (b / "venv" / "bin").mkdir(parents=True)
    py = b / "venv" / "bin" / "python"
    py.write_text(f'#!/bin/bash\n'
                  f'{{ [ "$1" = -c ] || [ "$1" = -I ]; }} && exec {sys.executable} "$@"\n'
                  'echo "TMVD=${TT_METAL_VISIBLE_DEVICES:-} TVD=${TT_VISIBLE_DEVICES:-} '
                  'MESH=${MESH_DEVICE:-} PROFILE=${TT_MODEL_PROFILE:-} '
                  'F=${FLUX3_MESH:-} W=${FLUX3_DIT_WDT:-}"\n'
                  'echo "MGD=${TT_MESH_GRAPH_DESC_PATH:-}" >&2\n'
                  "printf 'ARG %s\\n' \"$@\"\n")
    py.chmod(0o700)
    ttnn = tmp_path / "site" / "ttnn"
    (ttnn / "build" / "lib").mkdir(parents=True)
    (ttnn / "__init__.py").write_text("")
    (ttnn / "build" / "lib" / "_ttnncpp.so").write_text("")
    sfpi = ttnn / "runtime" / "sfpi"
    (sfpi / "compiler" / "bin").mkdir(parents=True)
    (sfpi / "include").mkdir(parents=True)
    gxx = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    gxx.write_text("#!/bin/sh\necho 'riscv-tt-elf-g++ (tenstorrent/sfpi:7.78.0[935]) 15.1.0'\n")
    gxx.chmod(0o700)
    (sfpi / "include" / "sfpi_lib.h").write_text("")
    mgd = ttnn / "tt_metal" / "fabric" / "mesh_graph_descriptors"
    mgd.mkdir(parents=True)
    (mgd / "p150_mesh_graph_descriptor.textproto").write_text("")
    return b


def _run(b, *argv, **env):
    base = {k: v for k, v in os.environ.items()
            if k not in ("TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES", "TT_MODEL_PROFILE",
                         "MESH_DEVICE", "TT_MESH_GRAPH_DESC_PATH")}
    base["PYTHONPATH"] = str(b.parent / "site")
    r = subprocess.run(["bash", str(b / "run.sh"), *argv], env={**base, **env},
                       capture_output=True, text=True)
    lines = r.stdout.splitlines()
    head = lines[0] if lines else ""
    args = [line[4:] for line in lines if line.startswith("ARG ")]
    return r.returncode, head, args, r.stderr


def _after(args, flag):
    return args[args.index(flag) + 1]


def test_run_sh_serves_the_default_profile(tmp_path):
    code, head, args, err = _run(_bundle(tmp_path))
    assert code == 0, err
    assert head == "TMVD=0,1 TVD= MESH=1x2 PROFILE=bh2 F=1x2 W="
    assert _after(args, "--stage-overrides") == TWO_CHIP_ARGS[1]
    assert json.loads(_after(args, "--additional-config")) == {"tt": {"fabric_config": "FABRIC_1D"}}


def test_run_sh_serves_a_named_profile(tmp_path):
    code, head, args, err = _run(_bundle(tmp_path), "--port", "20001", TT_MODEL_PROFILE="p150")
    assert code == 0, err
    assert head == "TMVD=0 TVD= MESH=1x1 PROFILE=p150 F=1x1 W=bfp8"
    assert args.count("--stage-overrides") == 1
    assert _after(args, "--stage-overrides") == ONE_CHIP_ARGS[1]
    assert "--additional-config" not in args  # one chip: no fabric
    assert args[-2:] == ["--port", "20001"]  # the caller's args still come last


def test_run_sh_honours_default_profile(tmp_path):
    code, head, _, err = _run(_bundle(tmp_path, default="p150"))
    assert code == 0, err
    assert "PROFILE=p150" in head and "TMVD=0 " in head


def test_run_sh_refuses_an_unknown_profile(tmp_path):
    code, head, _, err = _run(_bundle(tmp_path), TT_MODEL_PROFILE="p300")
    assert code == 2 and head == ""
    assert "no serve profile named 'p300'" in err and "bh2, p150 (default: bh2)" in err


def test_a_one_chip_profile_narrows_a_board_grant(tmp_path):
    board = "0000:01:00.0,0000:02:00.0"
    b = _bundle(tmp_path)
    code, head, _, err = _run(b, TT_MODEL_PROFILE="p150", TT_VISIBLE_DEVICES=board)
    assert code == 0, err
    assert head.startswith("TMVD=0 TVD=0000:01:00.0 ")
    assert "p150_mesh_graph_descriptor" in err  # one chip of a board needs the P150 descriptor
    code, head, _, err = _run(b, TT_VISIBLE_DEVICES=board)
    assert head.startswith(f"TMVD=0,1 TVD={board} ") and "MGD=\n" in err + "\n"


def test_a_profile_without_args_drops_the_bundle_args(tmp_path):
    profiles = [ThinProfile(name="bh2"),
                ThinProfile(name="p150", device_count=1, mesh="1x1", extra_args=[])]
    code, _, args, err = _run(_bundle(tmp_path, profiles=profiles), TT_MODEL_PROFILE="p150")
    assert code == 0, err
    assert "--stage-overrides" not in args


def test_no_profiles_renders_no_switch(tmp_path):
    b = _bundle(tmp_path, profiles=None)
    assert "TT_MODEL_PROFILE" not in (b / "run.sh").read_text()
    code, head, args, err = _run(b, TT_MODEL_PROFILE="p150")  # ignored: nothing to pick
    assert code == 0, err
    assert head == "TMVD=0,1 TVD= MESH=1x2 PROFILE=p150 F=1x2 W="
    assert _after(args, "--stage-overrides") == TWO_CHIP_ARGS[1]


def test_profiles_work_for_the_dit_kind(tmp_path):
    profiles = [ThinProfile(name="bh2"),
                ThinProfile(name="p150", device_count=1, mesh="1x1", env={"FLUX3_MESH": "1x1"})]
    b = _bundle(tmp_path, kind="tt-dit-server", profiles=profiles)
    code, head, args, err = _run(b, TT_MODEL_PROFILE="p150")
    assert code == 0, err
    assert head == "TMVD=0 TVD= MESH=1x1 PROFILE=p150 F=1x1 W="
    assert "uvicorn" in args and "--additional-config" not in args


def test_staging_refuses_inconsistent_profiles(tmp_path):
    with pytest.raises(ValueError, match="mesh 1x2"):
        _bundle(tmp_path, profiles=[ThinProfile(name="x", device_count=1)])


# --- package-thin ---------------------------------------------------------------------------------

PROFILES_YAML = """\
- name: bh2
  description: Two Blackhole chips (default)
- name: p150
  description: A single P150
  device_count: 1
  mesh: 1x1
  env:
    FLUX3_MESH: 1x1
    FLUX3_DIT_WDT: bfp8
  extra_args:
    - --stage-overrides
    - {"0": {"devices": "0"}}
"""


def _package(tmp_path, *extra):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    return _runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch", "blackhole",
        "--arch-name", "A", "--main-class", "model:C", "--device-count", "2", "--mesh", "1x2",
        "--env", "FLUX3_MESH=1x2", "--extra-arg", "--stage-overrides",
        "--extra-arg", '{"0": {"devices": "0,1"}}', "--out", str(tmp_path / "staged"), *extra,
    ])


def test_package_thin_records_profiles(tmp_path):
    (tmp_path / "profiles.yaml").write_text(PROFILES_YAML)
    res = _package(tmp_path, "--profiles", str(tmp_path / "profiles.yaml"),
                   "--default-profile", "bh2")
    assert res.exit_code == 0, res.output
    assert "serve profiles: bh2 (default), p150" in " ".join(res.output.split())
    m = Manifest.from_json((tmp_path / "staged" / "tt_kernel_manifest.json").read_text())
    assert [p.name for p in m.thin_profiles] == ["bh2", "p150"] and m.deps.default_profile == "bh2"
    p150 = m.thin_profiles[1]
    assert p150.extra_args == ["--stage-overrides", '{"0": {"devices": "0"}}']
    assert p150.env == {"FLUX3_MESH": "1x1", "FLUX3_DIT_WDT": "bfp8"}
    assert "case \"$TT_MODEL_PROFILE\" in" in (tmp_path / "staged" / "run.sh").read_text()


@pytest.mark.parametrize("yaml_text, extra, match", [
    ("- name: a\n  devices: 1\n", [], "unknown key(s) devices"),
    ("name: a\n", [], "expected a list of profiles"),
    ("- name: a\n", ["--default-profile", "b"], "default profile 'b' is not one of: a"),
    ("- name: a\n  device_count: 1\n", [], "inherited from the bundle"),
])
def test_package_thin_rejects_bad_profiles(tmp_path, yaml_text, extra, match):
    (tmp_path / "profiles.yaml").write_text(yaml_text)
    res = _package(tmp_path, "--profiles", str(tmp_path / "profiles.yaml"), *extra)
    assert res.exit_code != 0
    assert match in " ".join(res.output.split())
    assert not (tmp_path / "staged").exists()


def test_default_profile_needs_profiles(tmp_path):
    res = _package(tmp_path, "--default-profile", "bh2")
    assert res.exit_code != 0 and "--default-profile needs --profiles" in res.output


# --- serve / profiles / ps ------------------------------------------------------------------------

_ID = "org/thin"


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TT_MODEL_PROFILE", raising=False)
    return tmp_path


def _install(home, *, profiles=PROFILES):
    inst = home / "models" / "org" / "thin"
    inst.mkdir(parents=True)
    run_sh = inst / "run.sh"
    run_sh.write_text(f'echo "PROFILE=${{TT_MODEL_PROFILE:-}}" > "{inst}/seen"\n')
    m = _manifest(serve_profiles=list(profiles or []))
    (inst / "tt_kernel_manifest.json").write_text(m.to_json())
    localdb.record(_ID, {"repo_id": _ID, "self_contained": True, "install_dir": str(inst),
                         "bundle_path": str(inst), "run_script": str(run_sh)})
    return inst


def test_serve_profile_selects_a_bundle_profile(home):
    inst = _install(home)
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--profile", "p150"])
    assert res.exit_code == 0, res.output
    assert "only to container packages" not in res.output
    assert (inst / "seen").read_text().strip() == "PROFILE=p150"


def test_serve_without_profile_leaves_the_choice_to_run_sh(home):
    inst = _install(home)
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only"])
    assert res.exit_code == 0, res.output
    assert (inst / "seen").read_text().strip() == "PROFILE="


def test_serve_refuses_an_unknown_bundle_profile(home):
    inst = _install(home)
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--profile", "p300"])
    assert res.exit_code != 0
    out = " ".join(res.output.split())
    assert "no serve profile named 'p300'" in out and "bh2, p150" in out
    assert not (inst / "seen").exists()


def test_serve_profile_on_a_bundle_without_profiles_is_noted(home):
    inst = _install(home, profiles=None)
    res = _runner.invoke(cli.app, ["serve", _ID, "--local-only", "--profile", "p150"])
    assert res.exit_code == 0, res.output
    assert "applies only to container packages" in " ".join(res.output.split())
    assert (inst / "seen").read_text().strip() == "PROFILE="


def test_profiles_lists_a_bundles_profiles(home):
    _install(home)
    res = _runner.invoke(cli.app, ["profiles", _ID])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "bh2 (default) 2 chip(s) · 1x2 two Blackhole chips" in out
    assert "p150 1 chip(s) · 1x1 one P150" in out


def test_profiles_on_a_bundle_without_profiles(home):
    _install(home, profiles=None)
    res = _runner.invoke(cli.app, ["profiles", _ID])
    assert res.exit_code == 0, res.output
    assert "declares no serve profiles" in " ".join(res.output.split())


def test_profiles_reads_a_staged_bundle(tmp_path):
    b = _bundle(tmp_path)
    res = _runner.invoke(cli.app, ["profiles", str(b)])
    assert res.exit_code == 0, res.output
    assert "p150" in res.output and "bh2 (default)" in res.output


def test_ps_shows_a_bundles_profile(home):
    inst = _install(home)
    proc = subprocess.Popen(
        ["bash", "-c", f'exec -a "{inst}/venv/bin/python" python3 -c "import time; time.sleep(60)"'],
        env={"TT_MODEL_PROFILE": "p150"})
    try:
        time.sleep(0.2)
        (inst / cli.SERVE_PID_FILE).write_text(str(proc.pid))
        rows = json.loads(_runner.invoke(cli.app, ["ps", "--json"]).output)
        assert [(r["repo"], r["profile"]) for r in rows] == [(_ID, "p150")]
    finally:
        proc.kill()


# --- review follow-ups ---------------------------------------------------------------------------

def test_a_profile_that_changes_chip_count_must_set_a_named_mesh():
    # A named mesh carries no chip count, so the NxM check cannot catch it: P150x2 on one chip.
    named = Mesh(devices=2, topology="P150x2")
    with pytest.raises(ValueError, match="inherits the bundle's mesh P150x2; set the profile's mesh"):
        check_thin_profiles([ThinProfile(name="p150", device_count=1)], None, kind="vllm",
                            device_count=2, mesh=named)
    # Keeping the chip count, or naming the profile's own mesh, is fine.
    check_thin_profiles([ThinProfile(name="bh2"), ThinProfile(name="p150", device_count=1,
                                                              mesh="P150")],
                        None, kind="vllm", device_count=2, mesh=named)


@pytest.mark.parametrize("host, want", [(1, "p150"), (2, None), (4, None), (0, None)])
def test_fitting_profile_is_suggested_only_when_the_default_does_not_fit(host, want):
    assert fitting_thin_profile(_manifest(serve_profiles=PROFILES), host) == want


def test_no_fitting_profile_is_suggested_when_none_fits():
    m = _manifest(serve_profiles=[ThinProfile(name="bh2")])
    assert fitting_thin_profile(m, 1) is None
    assert fitting_thin_profile(_manifest(), 1) is None  # no profiles at all


def _hub_bundle(monkeypatch, tmp_path, *, host_devices):
    staged = _bundle(tmp_path / "src")
    monkeypatch.setenv("TT_MODEL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(cli.metal, "local_env",
                        lambda **k: LocalEnv(arch="blackhole", device_count=host_devices))
    monkeypatch.setattr(cli.hub, "latest_revision", lambda *a, **k: "sha")

    def _download(repo_id, revision, dest):
        shutil.copytree(staged, Path(dest) / "snap")
        return Path(dest) / "snap"

    monkeypatch.setattr(cli.hub, "download_bundle", _download)
    monkeypatch.setattr(cli.runtime, "install_self_contained",
                        lambda bundle, venv: venv / "bin" / "python")


def test_pull_names_a_profile_that_fits_this_host(home, monkeypatch):
    _hub_bundle(monkeypatch, home, host_devices=1)
    res = _runner.invoke(cli.app, ["pull", _ID])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "default profile bh2 needs 2 chip(s) and this host has 1" in out
    assert f"Serve: tt-model serve {_ID} --profile p150" in out


def test_pull_on_a_host_that_fits_the_default_suggests_no_profile(home, monkeypatch):
    _hub_bundle(monkeypatch, home, host_devices=2)
    res = _runner.invoke(cli.app, ["pull", _ID])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert f"Serve: tt-model serve {_ID}" in out and "--profile" not in out


def test_first_serve_refuses_an_unknown_profile_before_installing(home, monkeypatch):
    _hub_bundle(monkeypatch, home, host_devices=2)

    def _no_install(*a, **k):
        raise AssertionError("installed before the profile name was checked")

    monkeypatch.setattr(cli, "_install_self_contained", _no_install)
    res = _runner.invoke(cli.app, ["serve", _ID, "--profile", "p15O", "--no-update-check"])
    assert res.exit_code != 0
    out = " ".join(res.output.split())
    assert "no serve profile named 'p15O'" in out and "bh2, p150" in out
