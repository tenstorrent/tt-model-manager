# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Tests for the ``vllm-omni`` kind on v6 thin bundles: ``run.sh`` serves
``vllm serve <weights> --omni`` through the vllm-tt-plugin's vLLM-Omni stages, and ``install.sh``
adds vLLM-Omni on top of the empty-target vLLM + plugin install. Staging and rendering only — no
hardware, no network.
"""

import json
import subprocess

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, packaging
from tt_kernel.manifest import Manifest, WeightsRef

_runner = CliRunner()

PIPELINE = "ttnn_moss.omni_pipeline.TTMOSSImagePipeline"
# The vLLM release vllm-omni 0.34.0 (the --omni-version default) runs on.
OMNI_VLLM = "0.34.0"


def _extra_code(tmp_path):
    code = tmp_path / "code"
    (code / "ttnn_moss").mkdir(parents=True)
    (code / "ttnn_moss" / "__init__.py").write_text("")
    (code / "ttnn_moss" / "omni_pipeline.py").write_text("class TTMOSSImagePipeline: pass\n")
    return code


def _stage_diffusion(tmp_path, **kw):
    staged = tmp_path / "thin-omni"
    kw.setdefault("vllm_version", OMNI_VLLM)
    m = packaging.stage_thin_package(
        staged, name="moss-image-omni", arch="blackhole", model_py=None,
        tt_kernel_version="0.0.0", kind="vllm-omni", omni_pipeline_class=PIPELINE,
        extra_code=_extra_code(tmp_path), weights=WeightsRef(repo="OpenMOSS-Team/MOSS-Image-Base"),
        **kw,
    )
    return staged, m


def _deploy_config(tmp_path):
    cfg = tmp_path / "tt_llm.yaml"
    cfg.write_text("pipeline: tt_llm\nstages:\n  - stage_id: 0\n    async_scheduling: false\n")
    return cfg


def test_diffusion_layout_and_manifest_round_trip(tmp_path):
    staged, m = _stage_diffusion(tmp_path)
    assert m.deps.kind == "vllm-omni"
    assert m.deps.app is None
    assert m.deps.vllm is not None  # vLLM-Omni runs on the empty-target vLLM
    assert m.deps.omni.pipeline_class == PIPELINE
    assert m.deps.omni.deploy_config is None
    assert m.entrypoint is None  # no EXTRA_MODELS_DIR model to register
    assert not (staged / "vllm_models").exists()
    assert (staged / "extra_code" / "ttnn_moss" / "omni_pipeline.py").is_file()
    m2 = Manifest.from_json((staged / "tt_kernel_manifest.json").read_text())
    assert m2.deps.kind == "vllm-omni" and m2.deps.omni == m.deps.omni


def test_other_kinds_serialize_no_omni_field(tmp_path):
    model_py = tmp_path / "app.py"
    model_py.write_text("# runner\n")
    staged = tmp_path / "dit"
    packaging.stage_thin_package(
        staged, name="x", arch="blackhole", model_py=model_py, tt_kernel_version="0.0.0",
        kind="tt-dit-server", app="m:app", with_vllm=False,
    )
    assert "omni" not in json.loads((staged / "tt_kernel_manifest.json").read_text())["deps"]


def test_run_sh_serves_vllm_omni_with_the_pipeline_class(tmp_path):
    staged, _ = _stage_diffusion(tmp_path)
    run = (staged / "run.sh").read_text()
    assert ('CMD=("$PYBIN" -m vllm.entrypoints.cli.main serve "$HF_MODEL" '
            "--omni --served-model-name OpenMOSS-Team/MOSS-Image-Base --custom-pipeline-args "
            "'{\"pipeline_class\": \"ttnn_moss.omni_pipeline.TTMOSSImagePipeline\"}' \"$@\")"
            ) in run
    assert "vllm.entrypoints.openai.api_server" not in run
    assert "uvicorn" not in run
    # Stage settings live in the deploy config, not in plain-vLLM flags.
    assert "--max_num_seqs" not in run and "--additional-config" not in run
    # The shipped pipeline code is importable at serve.
    assert 'export PYTHONPATH="$HERE/extra_code:$HERE:' in run


def test_run_sh_parses_as_bash_and_keeps_the_json_one_word(tmp_path):
    staged, _ = _stage_diffusion(tmp_path)
    run = (staged / "run.sh").read_text()
    cmd = next(line for line in run.splitlines() if line.startswith("CMD=("))
    probe = f'PYBIN=py; HERE=/b; HF_MODEL=OpenMOSS-Team/MOSS-Image-Base; set --; {cmd}; printf "%s\\n" "${{CMD[@]}}"'
    words = subprocess.run(["bash", "-c", probe], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    assert words == ["py", "-m", "vllm.entrypoints.cli.main", "serve",
                     "OpenMOSS-Team/MOSS-Image-Base", "--omni",
                     "--served-model-name", "OpenMOSS-Team/MOSS-Image-Base", "--custom-pipeline-args",
                     json.dumps({"pipeline_class": PIPELINE})]


def test_run_sh_defaults_the_model_to_the_weights_repo(tmp_path):
    staged, _ = _stage_diffusion(tmp_path)
    run = (staged / "run.sh").read_text()
    assert 'export HF_MODEL="${HF_MODEL:-OpenMOSS-Team/MOSS-Image-Base}"' in run
    assert run.index("export HF_MODEL=") < run.index("CMD=(")


def test_a_local_checkpoint_still_serves_under_the_weights_repo_name(tmp_path):
    """An operator's local HF_MODEL changes where weights load from, not the model's id."""
    staged, _ = _stage_diffusion(tmp_path)
    run = (staged / "run.sh").read_text()
    cmd = next(line for line in run.splitlines() if line.startswith("CMD=("))
    probe = f'PYBIN=py; HERE=/b; HF_MODEL=/data/moss; set --; {cmd}; printf "%s\\n" "${{CMD[@]}}"'
    words = subprocess.run(["bash", "-c", probe], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    assert words[4] == "/data/moss"
    assert words[words.index("--served-model-name") + 1] == "OpenMOSS-Team/MOSS-Image-Base"


def test_deploy_config_is_staged_and_expanded_from_the_bundle(tmp_path):
    staged = tmp_path / "thin-llm"
    m = packaging.stage_thin_package(
        staged, name="qwen3-8b-omni", arch="blackhole", model_py=None, tt_kernel_version="0.0.0",
        kind="vllm-omni", omni_deploy_config=_deploy_config(tmp_path), vllm_version=OMNI_VLLM,
        weights=WeightsRef(repo="Qwen/Qwen3-8B"),
    )
    assert m.deps.omni.deploy_config == "omni/tt_llm.yaml"
    assert (staged / "omni" / "tt_llm.yaml").is_file()
    run = (staged / "run.sh").read_text()
    cmd = next(line for line in run.splitlines() if line.startswith("CMD=("))
    probe = f'PYBIN=py; HERE="/my bundle"; HF_MODEL=Qwen/Qwen3-8B; set -- --port 9; {cmd}; printf "%s\\n" "${{CMD[@]}}"'
    words = subprocess.run(["bash", "-c", probe], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    assert words == ["py", "-m", "vllm.entrypoints.cli.main", "serve", "Qwen/Qwen3-8B",
                     "--omni", "--served-model-name", "Qwen/Qwen3-8B",
                     "--deploy-config", "/my bundle/omni/tt_llm.yaml", "--port", "9"]


def test_llm_stage_registers_its_extra_models_dir_entrypoint(tmp_path):
    staged = tmp_path / "thin-llm"
    m = packaging.stage_thin_package(
        staged, name="my-llm", arch="blackhole", model_py=None, tt_kernel_version="0.0.0",
        kind="vllm-omni", omni_deploy_config=_deploy_config(tmp_path), vllm_version=OMNI_VLLM,
        vllm_metadata={"arch": "MyForCausalLM", "main_class": "my_model:MyModel"},
        weights=WeightsRef(repo="me/my-llm"),
    )
    assert m.entrypoint.arch_name == "MyForCausalLM"
    assert (staged / "vllm_models" / "my-llm" / "vllm_metadata.json").is_file()


def test_run_sh_carries_revision_and_extra_args(tmp_path):
    from tt_kernel.manifest import Resources
    staged, _ = _stage_diffusion(
        tmp_path, resources=Resources(extra_args=["--stage-init-timeout", "900"]))
    m = Manifest.from_json((staged / "tt_kernel_manifest.json").read_text())
    m.weights.revision = "a" * 40
    run = packaging.render_run_sh(m)
    assert f"--revision {'a' * 40} --tokenizer-revision {'a' * 40} " \
           "--stage-init-timeout 900 \"$@\")" in run


def test_install_sh_adds_vllm_omni_after_vllm_and_the_plugin(tmp_path):
    plugin = tmp_path / "vllm_tt_plugin-0.34.0-py3-none-any.whl"
    plugin.write_bytes(b"")
    staged, _ = _stage_diffusion(tmp_path, plugin_wheel=plugin, vllm_version="0.34.0")
    inst = (staged / "install.sh").read_text()
    vllm_at = inst.index("vllm==0.34.0")
    plugin_at = inst.index("wheels/vllm_tt_plugin-0.34.0-py3-none-any.whl")
    omni_at = inst.index('--no-deps "vllm-omni==0.34.0"')
    assert vllm_at < plugin_at < omni_at
    assert ("https://raw.githubusercontent.com/vllm-project/vllm-omni/v0.34.0/requirements/"
            "common.txt") in inst
    assert '--torch-backend cpu --override "$HERE/vllm-overrides.txt" -c "$OMNI_CONSTRAINTS" ' \
           '-r "$OMNI_COMMON" onnxruntime' in inst
    for cap in packaging._OMNI_NUMPY1_CAPS:
        assert cap in inst
    assert "--reinstall-package opencv-python-headless" in inst
    # vLLM-Omni's documented install leaves unused pins unmet; the check reports, not fails.
    assert 'uv pip check --python "$PYBIN" || echo' in inst


def test_install_sh_uses_a_bundled_omni_common_txt(tmp_path):
    common = tmp_path / "omni-common.txt"
    common.write_text("omegaconf>=2.3.0\n")
    staged, m = _stage_diffusion(tmp_path, omni_common_requirements=common)
    assert m.deps.omni.common_requirements == "vllm-omni-common.txt"
    inst = (staged / "install.sh").read_text()
    assert '-r "$HERE/vllm-omni-common.txt" onnxruntime' in inst
    assert "vllm-project/vllm-omni" not in inst


def test_install_sh_omni_block_is_valid_bash(tmp_path):
    staged, _ = _stage_diffusion(tmp_path)
    subprocess.run(["bash", "-n", str(staged / "install.sh")], check=True)
    subprocess.run(["bash", "-n", str(staged / "run.sh")], check=True)


def test_opencv_pin_matches_the_vllm_override_file():
    assert packaging._OPENCV_HEADLESS_PIN in packaging._VLLM_OVERRIDES_TEMPLATE


def test_other_kinds_keep_a_fatal_pip_check(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    staged = tmp_path / "v"
    packaging.stage_thin_package(
        staged, name="x", arch="blackhole", model_py=model_py, tt_kernel_version="0.0.0",
        vllm_metadata={"arch": "X", "main_class": "model:C"},
    )
    inst = (staged / "install.sh").read_text()
    assert 'uv pip check --python "$PYBIN"\n' in inst and "vllm-omni" not in inst


@pytest.mark.parametrize("kw, match", [
    ({}, "requires omni_pipeline_class and/or"),
    ({"omni_pipeline_class": "pkg:Class"}, "must be a"),
    ({"omni_pipeline_class": "Class"}, "must be a"),
    ({"omni_pipeline_class": PIPELINE, "app": "m:a"}, "do not pass app"),
    ({"omni_pipeline_class": PIPELINE, "with_vllm": False}, "with_vllm must stay True"),
])
def test_omni_kind_validation(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        packaging.stage_thin_package(
            tmp_path / "s", name="x", arch="blackhole", model_py=None, tt_kernel_version="0.0.0",
            kind="vllm-omni", weights=WeightsRef(repo="o/m"), **kw,
        )


def test_omni_kind_requires_weights(tmp_path):
    with pytest.raises(ValueError, match="requires weights"):
        packaging.stage_thin_package(
            tmp_path / "s", name="x", arch="blackhole", model_py=None, tt_kernel_version="0.0.0",
            kind="vllm-omni", omni_pipeline_class=PIPELINE,
        )


def test_omni_options_refused_on_other_kinds(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    with pytest.raises(ValueError, match="does not take vLLM-Omni options"):
        packaging.stage_thin_package(
            tmp_path / "s", name="x", arch="blackhole", model_py=model_py,
            tt_kernel_version="0.0.0", vllm_metadata={"arch": "X", "main_class": "model:C"},
            omni_pipeline_class=PIPELINE,
        )


def test_model_py_still_required_for_other_kinds(tmp_path):
    with pytest.raises(ValueError, match="requires model_py"):
        packaging.stage_thin_package(
            tmp_path / "s", name="x", arch="blackhole", model_py=None, tt_kernel_version="0.0.0",
            vllm_metadata={"arch": "X", "main_class": "model:C"},
        )


def test_render_run_sh_refuses_an_omni_manifest_without_stages(tmp_path):
    staged, _ = _stage_diffusion(tmp_path)
    m = Manifest.from_json((staged / "tt_kernel_manifest.json").read_text())
    m.deps.omni.pipeline_class = None
    with pytest.raises(ValueError, match="requires deps.omni"):
        packaging.render_run_sh(m)


def test_cli_package_thin_omni_stage_only(tmp_path):
    out = tmp_path / "staged"
    res = _runner.invoke(cli.app, [
        "package-thin", "--arch", "blackhole", "--kind", "vllm-omni",
        "--omni-pipeline-class", PIPELINE, "--extra-code", str(_extra_code(tmp_path)),
        "--weights", "OpenMOSS-Team/MOSS-Image-Base", "--env", "MOSS_MESH=1x1",
        "--vllm-version", OMNI_VLLM, "--out", str(out),
    ])
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((out / "tt_kernel_manifest.json").read_text())
    assert m.name == "MOSS-Image-Base"
    assert m.deps.kind == "vllm-omni" and m.deps.omni.pipeline_class == PIPELINE
    assert m.env == {"MOSS_MESH": "1x1"}
    assert "vllm serve --omni" in res.output


@pytest.mark.parametrize("args, message", [
    (["--kind", "vllm-omni", "--weights", "o/m"], "needs --omni-pipeline-class"),
    (["--kind", "vllm-omni", "--omni-pipeline-class", PIPELINE], "needs --weights"),
    (["--kind", "vllm-omni", "--omni-pipeline-class", "pkg:Cls", "--weights", "o/m"],
     "must be a dotted"),
    (["--kind", "vllm-omni", "--omni-pipeline-class", PIPELINE, "--weights", "o/m",
      "--no-vllm"], "drop --no-vllm"),
    (["--kind", "vllm-omni", "--omni-pipeline-class", PIPELINE, "--weights", "o/m",
      "--app", "m:a"], "--app is only used"),
    (["--kind", "vllm-omni", "--omni-deploy-config", "/no/such.yaml", "--weights", "o/m"],
     "is not a file"),
    (["--kind", "vllm", "--arch-name", "X", "--main-class", "m:X"], "needs --model-py"),
])
def test_cli_package_thin_omni_refusals(tmp_path, args, message):
    res = _runner.invoke(cli.app, [
        "package-thin", "--arch", "blackhole", *args, "--out", str(tmp_path / "s"),
    ])
    assert res.exit_code != 0
    assert message in res.output


def test_cli_omni_flags_refused_on_other_kinds(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    res = _runner.invoke(cli.app, [
        "package-thin", "--arch", "blackhole", "--model-py", str(model_py),
        "--arch-name", "X", "--main-class", "model:C", "--omni-pipeline-class", PIPELINE,
        "--out", str(tmp_path / "s"),
    ])
    assert res.exit_code != 0
    assert "--omni-* options are for --kind vllm-omni" in res.output


def test_install_sh_omni_constraints_snippet_runs(tmp_path):
    """Run the block that writes the held-package constraints with a real interpreter: it sits in
    a single-quoted bash word, so a stray single quote inside it breaks it in a way bash -n misses.
    """
    import sys

    staged, _ = _stage_diffusion(tmp_path)
    inst = (staged / "install.sh").read_text()
    start = inst.index('OMNI_CONSTRAINTS="$(mktemp)"')
    end = inst.index("EOF\n", inst.index("<<'EOF'", start)) + len("EOF\n")
    snippet = inst[start:end] + 'cat "$OMNI_CONSTRAINTS"\n'
    out = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                         env={"PYBIN": sys.executable, "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True).stdout.splitlines()
    assert "scipy<1.15" in out and "ml_dtypes<0.6" in out
    assert any(line.startswith("pytest") for line in out) is False
    held = [line.split("==")[0] for line in out if "==" in line]
    assert set(held) <= set(packaging._OMNI_HELD_PACKAGES)


def test_run_sh_serves_the_resolved_snapshot_not_the_repo_id(tmp_path):
    """CMD is rebuilt after the weights resolve, so vLLM-Omni gets the local folder.

    Some pipelines (Flux3) accept only a local package root; given the repo id they fail with
    "model path must point at a ... package root".
    """
    staged, _ = _stage_diffusion(tmp_path)
    run = (staged / "run.sh").read_text()
    cmds = [line for line in run.splitlines() if line.startswith("CMD=(")]
    assert len(cmds) == 2 and cmds[0] == cmds[1]
    resolved = run.index('export HF_MODEL="$resolved_hf_model"')
    rebuilt = run.rindex("CMD=(")
    assert resolved < rebuilt < run.index('exec "${CMD[@]}"')
    # --print (before the download) still shows the repo id.
    assert run.index("CMD=(") < run.index('if [ "${TT_MODEL_PRINT') < resolved
    probe = (f'PYBIN=py; HERE=/b; HF_MODEL=OpenMOSS-Team/MOSS-Image-Base; set -- --port 9; {cmds[0]}; '
             f'HF_MODEL=/hf/snapshots/abc; {cmds[1]}; printf "%s\\n" "${{CMD[@]}}"')
    words = subprocess.run(["bash", "-c", probe], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    assert words[4] == "/hf/snapshots/abc"
    assert words[words.index("--served-model-name") + 1] == "OpenMOSS-Team/MOSS-Image-Base"
    assert words[-2:] == ["--port", "9"]


# vLLM-Omni runs only on the vLLM release with its own major.minor. Under the vllm kind's default
# vLLM, install.sh succeeds and the server dies at startup, so staging refuses the mismatch.
def test_omni_kind_refuses_the_default_vllm_version(tmp_path):
    assert packaging.VLLM_VERSION.split(".")[:2] != OMNI_VLLM.split(".")[:2]
    with pytest.raises(ValueError, match="needs the matching vLLM: pass --vllm-version 0.34"):
        packaging.stage_thin_package(
            tmp_path / "s", name="x", arch="blackhole", model_py=None, tt_kernel_version="0.0.0",
            kind="vllm-omni", omni_pipeline_class=PIPELINE, weights=WeightsRef(repo="o/m"),
        )
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("vllm_version", ["0.34.0", "0.34.2", "v0.34.1"])
def test_omni_kind_accepts_a_matching_vllm_version(tmp_path, vllm_version):
    _, m = _stage_diffusion(tmp_path, vllm_version=vllm_version)
    assert m.deps.vllm.version == vllm_version


def test_omni_kind_refuses_a_vllm_wheel_of_another_version(tmp_path):
    wheel = tmp_path / "vllm-0.25.1+empty-cp312-cp312-linux_x86_64.whl"
    wheel.write_bytes(b"")
    with pytest.raises(ValueError, match=r"--vllm-wheel .* is vLLM 0\.25\.1\+empty"):
        _stage_diffusion(tmp_path, vllm_wheel=wheel)


def test_omni_kind_accepts_a_matching_vllm_wheel(tmp_path):
    wheel = tmp_path / "vllm-0.34.0+empty-cp312-cp312-linux_x86_64.whl"
    wheel.write_bytes(b"")
    staged, m = _stage_diffusion(tmp_path, vllm_wheel=wheel)
    assert m.deps.vllm.wheel == f"wheels/{wheel.name}"


def test_vllm_kind_keeps_its_default_vllm_version(tmp_path):
    model_py = tmp_path / "model.py"
    model_py.write_text("class C: pass\n")
    m = packaging.stage_thin_package(
        tmp_path / "v", name="x", arch="blackhole", model_py=model_py, tt_kernel_version="0.0.0",
        vllm_metadata={"arch": "X", "main_class": "model:C"},
    )
    assert m.deps.vllm.version == packaging.VLLM_VERSION


@pytest.mark.parametrize("field", ["max_num_seqs", "block_size", "max_model_len",
                                   "trace_region_bytes", "tt_additional_config"])
def test_omni_kind_refuses_plain_vllm_serving_knobs(tmp_path, field):
    from tt_kernel.manifest import Resources

    value = {"tt_additional_config": {"trace_region_size": 1}}.get(field, 2048)
    with pytest.raises(ValueError, match="does not pass resources"):
        _stage_diffusion(tmp_path, resources=Resources(**{field: value}))


def test_omni_kind_keeps_extra_args(tmp_path):
    from tt_kernel.manifest import Resources

    _, m = _stage_diffusion(tmp_path, resources=Resources(extra_args=["--seed", "1"]))
    assert m.resources.extra_args == ["--seed", "1"]


_OMNI_CLI = ["package-thin", "--arch", "blackhole", "--kind", "vllm-omni",
             "--omni-pipeline-class", PIPELINE, "--weights", "o/m"]


def test_cli_omni_without_vllm_version_is_refused(tmp_path):
    res = _runner.invoke(cli.app, [*_OMNI_CLI, "--out", str(tmp_path / "s")])
    assert res.exit_code != 0
    assert "pass --vllm-version 0.34" in res.output
    assert not (tmp_path / "s").exists()


def test_cli_omni_refuses_a_mismatched_vllm_wheel(tmp_path):
    wheel = tmp_path / "vllm-0.25.1+empty-cp312-cp312-linux_x86_64.whl"
    wheel.write_bytes(b"")
    res = _runner.invoke(cli.app, [*_OMNI_CLI, "--vllm-version", OMNI_VLLM,
                                   "--vllm-wheel", str(wheel), "--out", str(tmp_path / "s")])
    assert res.exit_code != 0
    assert "is vLLM 0.25.1+empty" in res.output


@pytest.mark.parametrize("flag, value", [
    ("--max-num-seqs", "4"), ("--block-size", "64"), ("--max-model-len", "2048"),
    ("--trace-region-bytes", "1000"), ("--tt-config-json", "{}"),
])
def test_cli_omni_refuses_plain_vllm_serving_knobs(tmp_path, flag, value):
    res = _runner.invoke(cli.app, [*_OMNI_CLI, "--vllm-version", OMNI_VLLM, flag, value,
                                   "--out", str(tmp_path / "s")])
    assert res.exit_code != 0
    assert "set stage settings in --omni-deploy-config" in " ".join(res.output.split())


def test_cli_help_documents_the_omni_vllm_version():
    res = _runner.invoke(cli.app, ["package-thin", "--help"], env={"COLUMNS": "200"})
    text = " ".join(res.output.split())
    assert "--kind vllm-omni requires the vLLM release matching --omni-version" in text
    assert "TT_VLLM_BUILTIN_MODELS=0" in text
