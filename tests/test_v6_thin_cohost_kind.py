# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""``kind: cohost`` on v6 thin bundles: several models on the same chips through tt-cohost.

The v5.1 container kind (``launchers.CohostLauncher``) builds an image FROM a base package image plus
tt-cohost at a pinned commit and runs ``python -m tt_cohost.launch`` with the group config in
``TT_COHOST_CONFIG``. A thin bundle has no base image: its one venv holds every member's code, vLLM
and the plugin, tt-cohost comes from a pinned ``requirements.txt`` line, and ``run.sh`` renders the
group config at serve, where the base port is known. No hardware, no network: staging, rendering,
and run.sh executed against a fake interpreter.
"""

import json
import os
import subprocess
import sys

import pytest
import yaml
from typer.testing import CliRunner

from tt_kernel import cli, packaging
from tt_kernel.manifest import Cohost, Manifest, Mesh, ThinProfile, check_thin_profiles

SHA = "394f45d9694a0bf63c695827868fe883b0c4986c"
REV = "6cee5e81ee83917806bbde320786a8fb61efebee"
MEMBERS = [
    {"name": "gptoss", "kind": "vllm", "model": "openai/gpt-oss-20b", "port_offset": 0,
     "revision": REV, "arch_name": "GptOssForCausalLM", "main_class": "model:GptOss",
     "args": ["--max-num-seqs", "32"], "env": {"GPT_OSS_20B_FUSED_B1": "0"}},
    {"name": "llama8b", "kind": "vllm", "model": "meta-llama/Llama-3.1-8B-Instruct",
     "port_offset": 1, "arch_name": "LlamaForCausalLM", "main_class": "model:Llama",
     "kv_tokens": 65536, "preload": "cohost_fit.fit:tt_transformers"},
]
# The keys tt-cohost's config.Member accepts (it is a dataclass: an unknown key is a TypeError).
TT_COHOST_MEMBER_FIELDS = {"name", "kind", "port", "model", "args", "env", "app", "kv_tokens", "preload"}
_runner = CliRunner()


def _cohost(members=None):
    return Cohost(repo=packaging.COHOST_REPO, sha=SHA, members=members or MEMBERS)


def _stage(tmp_path, *, members=None, profiles=None, with_vllm=True, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_py = tmp_path / "model.py"
    model_py.write_text("class GptOss: pass\nclass Llama: pass\n")
    b = tmp_path / "b"
    m = packaging.stage_thin_package(
        b, name="cohost-llm", arch="blackhole", model_py=model_py, tt_kernel_version="0",
        kind="cohost", cohost=_cohost(members), with_vllm=with_vllm, device_count=4,
        mesh=Mesh(devices=4, topology="P150x4", fabric="FABRIC_1D_RING"),
        serve_profiles=profiles, **kw,
    )
    return b, m


def test_layout_and_manifest_round_trip(tmp_path):
    b, m = _stage(tmp_path)
    assert m.deps.kind == "cohost" and m.entrypoint is None and m.deps.app is None
    assert m.deps.cohost.sha == SHA and [x["name"] for x in m.deps.cohost.members] == ["gptoss", "llama8b"]
    # Every vLLM member registers its own model; the plugin scans each child of EXTRA_MODELS_DIR.
    for name, arch, cls in (("gptoss", "GptOssForCausalLM", "model:GptOss"),
                            ("llama8b", "LlamaForCausalLM", "model:Llama")):
        meta = json.loads((b / "vllm_models" / name / "vllm_metadata.json").read_text())
        assert meta == {"arch": arch, "main_class": cls}
    # The members' weights are the bundle's weight pointers, so `pull --with-weights` fetches them.
    assert (m.weights.repo_id, m.weights.revision) == ("openai/gpt-oss-20b", REV)
    assert [w.repo_id for w in m.auxiliary_weights] == ["meta-llama/Llama-3.1-8B-Instruct"]
    assert m.card.pipeline_tag == "text-generation"
    m2 = Manifest.from_json((b / "tt_kernel_manifest.json").read_text())
    assert m2.deps.cohost == m.deps.cohost and m2.auxiliary_weights == m.auxiliary_weights


def test_other_kinds_carry_no_cohost_field(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("")
    m = packaging.stage_thin_package(
        tmp_path / "b", name="m", arch="blackhole", model_py=model_py, tt_kernel_version="0",
        vllm_metadata={"arch": "A", "main_class": "model:C"})
    assert "cohost" not in json.loads(m.to_json())["deps"]


def test_install_pins_tt_cohost_and_builds_vllm(tmp_path):
    b, _ = _stage(tmp_path)
    req = (b / "requirements.txt").read_text()
    assert f"tt-cohost[vllm] @ git+{packaging.COHOST_REPO}@{SHA}" in req.splitlines()
    assert "ttnn" in req
    inst = (b / "install.sh").read_text()
    assert "VLLM_TARGET_DEVICE=empty" in inst
    assert "import tt_cohost.launch" in inst  # install fails if the runtime did not land


def test_authored_requirements_keep_theirs_and_gain_the_pin(tmp_path):
    authored = tmp_path / "req.txt"
    authored.write_text("ttnn==0.77.0\ntransformers==4.52.4")
    b, _ = _stage(tmp_path, requirements=authored)
    lines = (b / "requirements.txt").read_text().splitlines()
    assert lines[:2] == ["ttnn==0.77.0", "transformers==4.52.4"]
    assert lines[-1] == f"tt-cohost[vllm] @ git+{packaging.COHOST_REPO}@{SHA}"


def test_requirements_naming_tt_cohost_are_refused(tmp_path):
    authored = tmp_path / "req.txt"
    authored.write_text("ttnn==0.77.0\ntt-cohost==0.1.0\n")
    with pytest.raises(ValueError, match="already name tt-cohost"):
        _stage(tmp_path, requirements=authored)


def test_an_app_only_group_installs_no_vllm_and_states_no_task(tmp_path):
    members = [{"name": "tts", "kind": "app", "port_offset": 0, "app": "tts_member:factory"}]
    b, m = _stage(tmp_path, members=members, with_vllm=False)
    assert m.deps.vllm is None and m.weights is None and m.card is None
    assert not (b / "vllm_models").exists()
    assert "VLLM_TARGET_DEVICE" not in (b / "install.sh").read_text()
    with pytest.raises(ValueError, match="with_vllm must be False"):
        _stage(tmp_path / "again", members=members, with_vllm=True)


@pytest.mark.parametrize("members, match", [
    ([{**MEMBERS[0], "main_class": None}], "needs arch_name and main_class"),
    ([{**MEMBERS[0], "main_class": "model.GptOss"}], "module:Class"),
    ([MEMBERS[0], {**MEMBERS[1], "port_offset": 0}], "distinct"),
    ([{"name": "a", "kind": "app", "app": "x:f", "revision": REV}], "for vllm members"),
    ([{**MEMBERS[0], "bogus": 1}], "unknown keys"),
    ([], "non-empty"),
])
def test_bad_members_are_refused(members, match):
    with pytest.raises(ValueError, match=match):
        packaging.check_cohost_members(members)


def test_staging_refuses_a_short_sha_and_direct_weights(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("")
    with pytest.raises(ValueError, match="40-character"):
        packaging.stage_thin_package(
            tmp_path / "b", name="m", arch="blackhole", model_py=model_py, tt_kernel_version="0",
            kind="cohost", cohost=Cohost(repo="r", sha="394f45d", members=MEMBERS))
    from tt_kernel.manifest import WeightsRef
    with pytest.raises(ValueError, match="from its members"):
        _stage(tmp_path / "w", weights=WeightsRef(repo="o/m"))


def test_a_cohost_profile_takes_no_extra_args():
    with pytest.raises(ValueError, match="kind cohost takes no extra_args"):
        check_thin_profiles([ThinProfile(name="p", extra_args=["--x"])], None, kind="cohost",
                            device_count=1, mesh=None)


# ---- run.sh, executed against a fake interpreter ----------------------------------------------

def _fake_venv(b, tmp_path):
    """A venv python that runs real Python for -c / -I (run.sh's own helpers) and otherwise
    reports what it was launched with: the env the launcher sees and its argv."""
    (b / "venv" / "bin").mkdir(parents=True)
    py = b / "venv" / "bin" / "python"
    py.write_text(f'#!/bin/bash\n'
                  f'{{ [ "$1" = -c ] || [ "$1" = -I ]; }} && exec {sys.executable} "$@"\n'
                  '[ "$1" = - ] && { cat >/dev/null; echo "PREFETCH $*" >&2; exit 0; }\n'
                  'echo "MESH=${MESH_DEVICE:-} HF_MODEL=${HF_MODEL:-} TMVD=${TT_METAL_VISIBLE_DEVICES:-}"\n'
                  'echo "CONFIG=${TT_COHOST_CONFIG:-}"\n'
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


def _run(b, tmp_path, *argv, **env):
    base = {k: v for k, v in os.environ.items()
            if k not in ("TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES", "TT_MODEL_PROFILE",
                         "MESH_DEVICE", "TT_COHOST_CONFIG", "HF_MODEL", "PORT")}
    base["PYTHONPATH"] = str(tmp_path / "site")
    r = subprocess.run(["bash", str(b / "run.sh"), *argv], env={**base, **env},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    config = next(line[len("CONFIG="):] for line in lines if line.startswith("CONFIG="))
    args = [line[4:] for line in lines if line.startswith("ARG ")]
    return lines[0], json.loads(config), args, r.stderr


def test_run_sh_launches_tt_cohost_with_the_group_config(tmp_path):
    b, _ = _stage(tmp_path)
    _fake_venv(b, tmp_path)
    head, cfg, args, err = _run(b, tmp_path, "--port", "21000", "--config-extra")
    # The launcher gets no --port: tt-model serve's port is the group's base port.
    assert args == ["-m", "tt_cohost.launch", "--config-extra"]
    assert head == "MESH=P150x4 HF_MODEL= TMVD=0,1,2,3"  # no process-wide HF_MODEL for a group
    assert cfg["cohost_config_version"] == 1 and cfg["mesh_device"] == "P150x4"
    assert cfg["tt_config"] == {"fabric_config": "FABRIC_1D_RING"}
    assert cfg["status_port"] == 21002
    gpt, llama = cfg["members"]
    assert (gpt["name"], gpt["port"], llama["port"]) == ("gptoss", 21000, 21001)
    assert gpt["args"] == ["--max-num-seqs", "32", "--revision", REV, "--tokenizer-revision", REV]
    assert gpt["env"] == {"GPT_OSS_20B_FUSED_B1": "0"}
    assert (llama["kv_tokens"], llama["preload"]) == (65536, "cohost_fit.fit:tt_transformers")
    for mem in cfg["members"]:
        assert set(mem) <= TT_COHOST_MEMBER_FIELDS
    # Every member's weights resolve before the device host opens the mesh.
    assert f"PREFETCH - openai/gpt-oss-20b@{REV}  meta-llama/Llama-3.1-8B-Instruct {{}}" in err


def test_run_sh_port_forms_and_an_operator_config(tmp_path):
    b, _ = _stage(tmp_path)
    _fake_venv(b, tmp_path)
    _, cfg, args, _ = _run(b, tmp_path, "--port=30000")
    assert [m["port"] for m in cfg["members"]] == [30000, 30001] and args == ["-m", "tt_cohost.launch"]
    _, cfg, _, _ = _run(b, tmp_path, PORT="9000")
    assert cfg["status_port"] == 9002
    own = json.dumps({"cohost_config_version": 1, "members": []})
    _, cfg, _, _ = _run(b, tmp_path, "--port", "21000", TT_COHOST_CONFIG=own)
    assert cfg == json.loads(own)


def test_run_sh_profiles_set_the_mesh_and_tt_config(tmp_path):
    profiles = [ThinProfile(name="p150x4"),
                ThinProfile(name="p300x2", device_count=2, mesh="P300x2", fabric="FABRIC_1D")]
    b, _ = _stage(tmp_path, profiles=profiles)
    _fake_venv(b, tmp_path)
    head, cfg, _, _ = _run(b, tmp_path, "--port", "21000")
    assert head.startswith("MESH=P150x4 ") and cfg["tt_config"] == {"fabric_config": "FABRIC_1D_RING"}
    head, cfg, _, _ = _run(b, tmp_path, "--port", "21000", TT_MODEL_PROFILE="p300x2")
    assert head == "MESH=P300x2 HF_MODEL= TMVD=0,1"
    assert cfg["mesh_device"] == "P300x2" and cfg["tt_config"] == {"fabric_config": "FABRIC_1D"}


def test_serve_print_shows_the_group_config(tmp_path):
    b, _ = _stage(tmp_path)
    _fake_venv(b, tmp_path)
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "site"), "TT_MODEL_PRINT": "1"}
    env.pop("TT_COHOST_CONFIG", None)
    r = subprocess.run(["bash", str(b / "run.sh"), "--port", "21000"], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert '"status_port": 21002' in r.stdout and "tt_cohost.launch" in r.stdout
    assert "PREFETCH" not in r.stderr  # --print downloads nothing


def test_render_run_sh_refuses_a_cohost_kind_without_members(tmp_path):
    b, _ = _stage(tmp_path)
    m = Manifest.from_json((b / "tt_kernel_manifest.json").read_text())
    m.deps.cohost = None
    with pytest.raises(ValueError, match="requires deps.cohost"):
        packaging.render_run_sh(m)


# ---- package-thin ------------------------------------------------------------------------------

def _cli(tmp_path, *extra, members=MEMBERS):
    model_py = tmp_path / "model.py"
    model_py.write_text("class GptOss: pass\n")
    mf = tmp_path / "members.yaml"
    mf.write_text(yaml.safe_dump(members))
    return _runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--kind", "cohost", "--members", str(mf),
        "--arch", "blackhole", "--device-count", "4", "--mesh", "P150x4",
        "--mesh-fabric", "FABRIC_1D_RING", "--out", str(tmp_path / "out"), *extra])


def test_package_thin_stages_a_cohost_bundle(tmp_path, monkeypatch):
    from tt_kernel import build
    monkeypatch.setattr(build, "resolve_git_ref", lambda repo, ref: SHA if ref == "main" else ref)
    r = _cli(tmp_path, "--cohost-ref", "main")
    assert r.exit_code == 0, r.output
    m = Manifest.from_json((tmp_path / "out" / "tt_kernel_manifest.json").read_text())
    assert m.deps.kind == "cohost" and m.deps.cohost.sha == SHA and m.deps.vllm is not None
    assert "gptoss (vllm, +0)" in r.output and "llama8b (vllm, +1)" in r.output


@pytest.mark.parametrize("extra, match", [
    (["--cohost-ref", SHA, "--weights", "o/m"], "--weights per member"),
    (["--cohost-ref", SHA, "--tool-parser", "openai"], "--tool-parser per member"),
    (["--cohost-ref", SHA, "--no-vllm"], "has vllm members"),
    ([], "needs --members"),
    (["--cohost-ref", "394f45d"], "full 40-character"),
])
def test_package_thin_refuses_bad_cohost_input(tmp_path, extra, match):
    r = _cli(tmp_path, *extra)
    assert r.exit_code != 0 and match in " ".join(r.output.split()), r.output


def test_package_thin_refuses_bad_members(tmp_path):
    r = _cli(tmp_path, "--cohost-ref", SHA, members=[{**MEMBERS[0], "main_class": None}])
    assert r.exit_code != 0 and "needs arch_name and main_class" in " ".join(r.output.split())


def test_members_need_the_cohost_kind(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("")
    r = _runner.invoke(cli.app, [
        "package-thin", "--model-py", str(model_py), "--arch-name", "A", "--main-class", "model:C",
        "--arch", "blackhole", "--cohost-ref", SHA, "--out", str(tmp_path / "out")])
    assert r.exit_code != 0 and "only used by --kind cohost" in " ".join(r.output.split())
