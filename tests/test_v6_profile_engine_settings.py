# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Engine settings on a v6 serve profile: context length, batch, block size, trace region,
parsers and the ``tt`` additional config, per profile, as a v5.1 container profile can set them.
"""

import json

import pytest

from tt_kernel import cli, packaging
from tt_kernel.manifest import Capabilities, Manifest, Mesh, ThinProfile, check_thin_profiles

from test_v6_serve_profiles import (  # noqa: F401 (home is a fixture)
    PROFILES, _after, _bundle, _install, _manifest, _package, _run, _runner, home,
)

BASE_RES = dict(max_num_seqs=32, block_size=64, max_model_len=131072, trace_region_bytes=50_000_000,
                tt_additional_config={"sample_on_device_mode": "all", "dispatch_core_axis": "col"})
P150 = ThinProfile(name="p150", device_count=1, mesh="1x1", max_model_len=32768, max_num_seqs=1,
                   block_size=32, trace_region_bytes=20_000_000, tool_parser="qwen3_xml",
                   tt_additional_config={"sample_on_device_mode": "decode_only"})
ENGINE_PROFILES = [ThinProfile(name="bh2"), P150]


def _engine_manifest(profiles=ENGINE_PROFILES):
    m = _manifest(serve_profiles=profiles)
    return m.model_copy(update={
        "resources": m.resources.model_copy(update=BASE_RES),
        "capabilities": Capabilities(tool_parser="hermes", reasoning_parser="qwen3"),
    })


def _engine_bundle(tmp_path, profiles=ENGINE_PROFILES):
    """A staged bundle whose run.sh is rendered with bundle-level engine settings too."""
    b = _bundle(tmp_path, profiles=profiles)
    m = Manifest.from_json((b / "tt_kernel_manifest.json").read_text())
    m = m.model_copy(update={
        "resources": m.resources.model_copy(update=BASE_RES),
        "capabilities": Capabilities(tool_parser="hermes", reasoning_parser="qwen3"),
    })
    (b / "run.sh").write_text(packaging.render_run_sh(m))
    return b


# --- manifest ------------------------------------------------------------------------------------

def test_unset_engine_settings_stay_off_the_wire():
    data = json.loads(_manifest(serve_profiles=PROFILES).to_json())
    assert data["deps"]["serve_profiles"][0] == {"name": "bh2", "description": "two Blackhole chips"}
    assert set(data["deps"]["serve_profiles"][1]) == {
        "name", "description", "device_count", "mesh", "env", "extra_args"}


def test_engine_settings_round_trip():
    m = _engine_manifest()
    back = Manifest.from_json(m.to_json())
    assert back.thin_profiles == ENGINE_PROFILES
    assert json.loads(m.to_json())["deps"]["serve_profiles"][1]["max_model_len"] == 32768


def test_a_profile_overrides_engine_settings_and_inherits_the_rest():
    m = _engine_manifest()
    bh2 = m.with_thin_profile("bh2")
    assert bh2.resources == m.resources and bh2.capabilities == m.capabilities
    p150 = m.with_thin_profile("p150")
    r = p150.resources
    assert (r.max_model_len, r.max_num_seqs, r.block_size, r.trace_region_bytes) == \
        (32768, 1, 32, 20_000_000)
    # tt_additional_config merges over the bundle's; the profile wins on a shared key.
    assert r.tt_additional_config == {"sample_on_device_mode": "decode_only",
                                      "dispatch_core_axis": "col"}
    assert r.extra_args == m.resources.extra_args
    assert p150.capabilities == Capabilities(tool_parser="qwen3_xml", reasoning_parser="qwen3")


def test_a_profile_sets_engine_settings_a_bundle_lacks():
    m = _manifest(serve_profiles=[ThinProfile(name="x", reasoning_parser="qwen3",
                                              tt_additional_config={"a": 1})])
    m = m.model_copy(update={"resources": None})
    x = m.with_thin_profile("x")
    assert x.capabilities == Capabilities(reasoning_parser="qwen3")
    assert x.resources.tt_additional_config == {"a": 1}


@pytest.mark.parametrize("profile, kind, match", [
    (ThinProfile(name="a", max_model_len=4096), "tt-dit-server", "no engine settings"),
    (ThinProfile(name="a", max_num_seqs=0), "vllm", "max_num_seqs must be at least 1"),
    (ThinProfile(name="a", block_size=-32), "vllm", "block_size must be at least 1"),
    (ThinProfile(name="a", trace_region_bytes=0), "vllm", "trace_region_bytes must be at least 1"),
    (ThinProfile(name="a", tool_parser=" "), "vllm", "tool_parser is empty"),
    (ThinProfile(name="a", tt_additional_config={"fabric_config": "FABRIC_1D"}), "vllm",
     "reserved field"),
    (ThinProfile(name="a", tt_additional_config={"trace_region_size": 1}), "vllm", "reserved field"),
])
def test_engine_settings_are_checked(profile, kind, match):
    with pytest.raises(ValueError, match=match):
        check_thin_profiles([profile], None, kind=kind, device_count=2,
                            mesh=Mesh(devices=2, topology="1x2"))


# --- run.sh --------------------------------------------------------------------------------------

def test_run_sh_serves_each_profiles_engine_settings(tmp_path):
    b = _engine_bundle(tmp_path)
    code, _, args, err = _run(b, "--port", "20001", TT_MODEL_PROFILE="p150")
    assert code == 0, err
    for flag, want in (("--max_num_seqs", "1"), ("--block_size", "32"),
                       ("--max_model_len", "32768"), ("--tool-call-parser", "qwen3_xml"),
                       ("--reasoning_parser", "qwen3")):
        assert args.count(flag) == 1 and _after(args, flag) == want, flag
    assert args.count("--enable-auto-tool-choice") == 1
    assert json.loads(_after(args, "--additional-config")) == {"tt": {
        "sample_on_device_mode": "decode_only", "dispatch_core_axis": "col",
        "trace_region_size": 20_000_000}}  # one chip: no fabric
    assert args[-2:] == ["--port", "20001"]

    code, _, args, err = _run(b)  # the default profile inherits the bundle's settings
    assert code == 0, err
    for flag, want in (("--max_num_seqs", "32"), ("--block_size", "64"),
                       ("--max_model_len", "131072"), ("--tool-call-parser", "hermes")):
        assert args.count(flag) == 1 and _after(args, flag) == want, flag
    assert json.loads(_after(args, "--additional-config")) == {"tt": {
        "sample_on_device_mode": "all", "dispatch_core_axis": "col",
        "fabric_config": "FABRIC_1D", "trace_region_size": 50_000_000}}


def test_a_caller_arg_still_wins_over_a_profile_setting(tmp_path):
    code, _, args, err = _run(_engine_bundle(tmp_path), "--max_model_len", "8192",
                              TT_MODEL_PROFILE="p150")
    assert code == 0, err
    assert args[-2:] == ["--max_model_len", "8192"]
    assert _after(args, "--max_model_len") == "32768"  # the profile's comes first


def test_only_overridden_flags_move_into_the_profile_arms(tmp_path):
    run_sh = (_engine_bundle(tmp_path, [ThinProfile(name="bh2"),
                                        ThinProfile(name="small", max_model_len=8192)])
              / "run.sh").read_text()
    switch, cmd = run_sh.split("esac", 1)
    assert switch.count("--max_model_len") == 2  # one per arm
    assert "--max_num_seqs" not in switch and "--tool-call-parser" not in switch
    cmd_line = next(line for line in cmd.splitlines() if line.startswith("CMD=("))
    assert "--max_num_seqs 32" in cmd_line and "--tool-call-parser hermes" in cmd_line
    assert "--max_model_len" not in cmd_line


def test_profiles_without_engine_settings_keep_them_in_the_command(tmp_path):
    run_sh = (_engine_bundle(tmp_path, [ThinProfile(name="bh2"),
                                        ThinProfile(name="p150", device_count=1, mesh="1x1")])
              / "run.sh").read_text()
    switch = run_sh.split("esac", 1)[0]
    for flag in ("--max_num_seqs", "--block_size", "--max_model_len", "--tool-call-parser",
                 "--reasoning_parser"):
        assert flag not in switch


# --- package-thin / profiles ---------------------------------------------------------------------

ENGINE_YAML = """\
- name: bh2
- name: p150
  device_count: 1
  mesh: 1x1
  max_model_len: 32768
  max_num_seqs: 1
  block_size: 32
  trace_region_bytes: 20000000
  tool_parser: qwen3_xml
  reasoning_parser: qwen3
  tt_additional_config:
    sample_on_device_mode: decode_only
"""


def test_package_thin_records_profile_engine_settings(tmp_path):
    (tmp_path / "profiles.yaml").write_text(ENGINE_YAML)
    res = _package(tmp_path, "--profiles", str(tmp_path / "profiles.yaml"),
                   "--max-model-len", "131072", "--tool-parser", "hermes")
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((tmp_path / "staged" / "tt_kernel_manifest.json").read_text())
    p150 = m.thin_profiles[1]
    assert p150.engine_settings() == {
        "max_model_len": 32768, "max_num_seqs": 1, "block_size": 32,
        "trace_region_bytes": 20000000, "tool_parser": "qwen3_xml", "reasoning_parser": "qwen3",
        "tt_additional_config": {"sample_on_device_mode": "decode_only"}}
    assert "--max_model_len 32768" in (tmp_path / "staged" / "run.sh").read_text()


@pytest.mark.parametrize("yaml_text, match", [
    ("- name: a\n  tt_additional_config:\n    fabric_config: FABRIC_1D\n", "reserved field"),
    ("- name: a\n  tt_additional_config: '{\"a\": 1}'\n", "valid dictionary"),
    ("- name: a\n  max_num_seqs: 0\n", "max_num_seqs must be at least 1"),
    ("- name: a\n  max_model_len: lots\n", "valid integer"),
])
def test_package_thin_rejects_bad_engine_settings(tmp_path, yaml_text, match):
    (tmp_path / "profiles.yaml").write_text(yaml_text)
    res = _package(tmp_path, "--profiles", str(tmp_path / "profiles.yaml"))
    assert res.exit_code != 0
    assert match in " ".join(res.output.split())
    assert not (tmp_path / "staged").exists()


def test_profiles_shows_engine_settings(home):  # noqa: F811 (pytest fixture)
    _install(home, profiles=[ThinProfile(name="bh2", description="two chips"),
                             ThinProfile(name="p150", device_count=1, mesh="1x1",
                                         max_model_len=32768, tool_parser="qwen3_xml")])
    res = _runner.invoke(cli.app, ["profiles", "org/thin"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "bh2 (default) 2 chip(s) · 1x2 two chips" in out
    assert "p150 1 chip(s) · 1x1 max_model_len=32768 tool_parser=qwen3_xml" in out
