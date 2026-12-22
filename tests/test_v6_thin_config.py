# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`package-thin --config <file>`: one reviewed YAML file instead of ~45 flags.

Keys mirror the flags in snake_case, relative paths resolve against the file's folder, a flag on
the command line overrides the file, and staging from flags or from the file is byte-identical.
"""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from tt_kernel import cli
from tt_kernel.manifest import Manifest

_runner = CliRunner()
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "thin-example.yaml"


def _sources(d: Path) -> Path:
    """An author's model folder: runner, pins, ops tree, card, provenance."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.py").write_text("class C: pass\n")
    (d / "requirements.txt").write_text("ttnn==0.66.0\n")
    (d / "extra_code" / "myops").mkdir(parents=True)
    (d / "extra_code" / "myops" / "__init__.py").write_text("x = 1\n")
    (d / "README.md").write_text("---\npipeline_tag: text-generation\n---\n# Model\n")
    (d / "provenance.json").write_text('{"validated_on": "p150"}\n')
    return d


FLAGS = [
    "--model-py", "model.py", "--requirements", "requirements.txt",
    "--extra-code", "extra_code", "--verify", "import myops",
    "--arch", "blackhole", "--arch-name", "A", "--main-class", "model:C",
    "--weights", "org/w", "--weights-revision", "abc123", "--weights-allow", "*.safetensors",
    "--weights-allow", "*.json", "--device-count", "2", "--mesh", "1x2",
    "--mesh-fabric", "FABRIC_1D", "--python", "3.12", "--max-num-seqs", "8",
    "--block-size", "64", "--max-model-len", "4096", "--tool-parser", "hermes",
    "--extra-arg", "--stage-overrides", "--extra-arg", '{"0": {"devices": "0,1"}}',
    "--tt-config-json", '{"sample_on_device": true}',
    "--env", "FLUX3_MESH=1x2", "--env", "N=1", "--no-vllm",
    "--profiles", "profiles.yaml", "--default-profile", "p150",
    "--readme", "README.md", "--provenance", "provenance.json", "--name", "m",
]

PROFILES = [
    {"name": "bh2", "description": "two chips"},
    {"name": "p150", "device_count": 1, "mesh": "1x1", "env": {"FLUX3_MESH": "1x1"},
     "extra_args": ["--stage-overrides", {"0": {"devices": "0"}}]},
]

CONFIG = {
    "model_py": "model.py", "requirements": "requirements.txt",
    "extra_code": "extra_code", "verify": ["import myops"],
    "arch": "blackhole", "arch_name": "A", "main_class": "model:C",
    "weights": "org/w", "weights_revision": "abc123",
    "weights_allow": ["*.safetensors", "*.json"], "device_count": 2, "mesh": "1x2",
    "mesh_fabric": "FABRIC_1D", "python": "3.12", "max_num_seqs": 8, "block_size": 64,
    "max_model_len": 4096, "tool_parser": "hermes",
    "extra_arg": ["--stage-overrides", {"0": {"devices": "0,1"}}],
    "tt_config_json": {"sample_on_device": True},
    "env": {"FLUX3_MESH": "1x2", "N": 1}, "vllm": False,
    "profiles": PROFILES, "default_profile": "p150",
    "readme": "README.md", "provenance": "provenance.json", "name": "m",
}


def _package(*argv):
    return _runner.invoke(cli.app, ["package-thin", *argv])


def _write_config(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _bundle_files(staged: Path) -> dict:
    m = json.loads((staged / "tt_kernel_manifest.json").read_text())
    m["producer"].pop("created_at")
    files = {p.relative_to(staged).as_posix(): p.read_bytes()
             for p in sorted(staged.rglob("*")) if p.is_file()}
    files["tt_kernel_manifest.json"] = json.dumps(m, sort_keys=True).encode()
    return files


def test_flags_and_the_equivalent_file_stage_the_same_bundle(tmp_path, monkeypatch):
    src = _sources(tmp_path / "model")
    (src / "profiles.yaml").write_text(yaml.safe_dump(PROFILES))
    monkeypatch.chdir(src)
    res = _package(*FLAGS, "--out", str(tmp_path / "from_flags"))
    assert res.exit_code == 0, res.output

    # Relative paths in the file resolve against its folder, not the working directory.
    cfg = _write_config(src / "thin.yaml", {**CONFIG, "out": "../from_file"})
    monkeypatch.chdir(tmp_path)
    res = _package("--config", str(cfg))
    assert res.exit_code == 0, res.output

    by_flags, by_file = _bundle_files(tmp_path / "from_flags"), _bundle_files(tmp_path / "from_file")
    assert by_flags.keys() == by_file.keys()
    for name in ("tt_kernel_manifest.json", "run.sh", "install.sh", "requirements.txt"):
        assert by_flags[name] == by_file[name], name
    assert by_flags == by_file


def test_a_command_line_flag_overrides_the_file(tmp_path):
    src = _sources(tmp_path / "model")
    cfg = _write_config(src / "thin.yaml", {
        "model_py": "model.py", "arch": "blackhole", "arch_name": "A", "main_class": "model:C",
        "device_count": 2, "mesh": "1x2", "env": {"A": "file"}, "out": "staged",
    })
    res = _package("--config", str(cfg), "--device-count", "1", "--mesh", "P150",
                   "--env", "A=flag", "--out", str(tmp_path / "over"))
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((tmp_path / "over" / "tt_kernel_manifest.json").read_text())
    assert (m.device_count, m.mesh.topology, m.env) == (1, "P150", {"A": "flag"})
    assert not (src / "staged").exists()


def test_profiles_on_the_command_line_replace_inline_profiles(tmp_path):
    src = _sources(tmp_path / "model")
    (tmp_path / "other.yaml").write_text("- name: solo\n")
    cfg = _write_config(src / "thin.yaml", {
        "model_py": "model.py", "arch": "blackhole", "arch_name": "A", "main_class": "model:C",
        "profiles": [{"name": "inline"}], "out": "staged",
    })
    res = _package("--config", str(cfg), "--profiles", str(tmp_path / "other.yaml"))
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((src / "staged" / "tt_kernel_manifest.json").read_text())
    assert [p.name for p in m.thin_profiles] == ["solo"]


@pytest.mark.parametrize("text, match", [
    ("model_py: model.py\nmesh_topology: 1x2\n", "unknown key 'mesh_topology'"),
    ("model_py: model.py\nmodel-py: x\n", "unknown key 'model-py' (did you mean 'model_py'?)"),
    ("model_py: model.py\nconfig: other.yaml\n", "unknown key 'config'"),
    ("model_py: model.py\npython: 3.12\n", "key 'python': Input should be a valid string (quote it"),
    ("model_py: model.py\ndevice_count: two\n", "key 'device_count'"),
    ("- model_py: model.py\n", "expected a mapping of package-thin options"),
    ("model_py: [unclosed\n", "not valid YAML"),
    ("model_py: model.py\nprofiles:\n  - name: a\n    devices: 1\n",
     "profiles: profile 'a' has unknown key(s) devices"),
])
def test_a_bad_config_is_refused_naming_the_problem(tmp_path, text, match):
    src = _sources(tmp_path / "model")
    rest = "" if text.startswith("-") else "arch: blackhole\narch_name: A\nmain_class: model:C\nout: staged\n"
    (src / "thin.yaml").write_text(text + rest)
    res = _package("--config", str(src / "thin.yaml"))
    assert res.exit_code != 0
    assert match in " ".join(res.output.split())
    assert not (src / "staged").exists()


def test_a_missing_config_file_is_refused(tmp_path):
    res = _package("--config", str(tmp_path / "nope.yaml"))
    assert res.exit_code != 0 and "is not a file" in res.output


def test_every_package_thin_option_has_a_config_key():
    import typer.main

    cmd = typer.main.get_command(cli.app).commands["package-thin"]
    model = cli._thin_config_model(cmd)
    assert len(model.model_fields) == len(cmd.params) - 1  # all but --config itself
    assert {"model_py", "vllm", "private", "mesh", "app", "python", "profiles"} <= set(model.model_fields)


def test_the_example_config_is_valid():
    import typer.main

    cmd = typer.main.get_command(cli.app).commands["package-thin"]
    cli._thin_config_model(cmd).model_validate(yaml.safe_load(EXAMPLE.read_text()))
