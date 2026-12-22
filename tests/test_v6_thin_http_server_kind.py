# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The "http-server" kind on v6 thin bundles: the model's own HTTP server, launched by its own
argv, as the same-named v5.1 container kind (``launchers.HttpServerLauncher``) does. No hardware,
no network: staging and rendering, plus the rendered run.sh run against a stand-in interpreter.
"""

import json
import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, packaging
from tt_kernel.manifest import (
    Manifest, Mesh, Resources, ThinProfile, WeightsRef, check_thin_command, check_thin_profiles,
    thin_default_pipeline_tag,
)

_runner = CliRunner()

COMMAND = ["python", "server.py", "--host", "{host}", "--port", "{port}"]


def _server_py(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "server.py"
    p.write_text("# the model's own HTTP server\n")
    return p


def _stage(tmp_path, command=COMMAND, **kw):
    kw.setdefault("with_vllm", False)
    staged = tmp_path / "thin-http"
    m = packaging.stage_thin_package(
        staged, name="my-server", arch="blackhole", model_py=_server_py(tmp_path),
        tt_kernel_version="0.0.0", kind="http-server", command=command,
        weights=WeightsRef(repo="org/weights"), **kw,
    )
    return staged, m


# --- manifest and staging -------------------------------------------------------------------------

def test_http_kind_layout_and_manifest(tmp_path):
    staged, m = _stage(tmp_path)
    assert m.deps.kind == "http-server" and m.deps.command == COMMAND
    assert m.deps.app is None and m.deps.vllm is None and m.entrypoint is None
    assert not (staged / "vllm-overrides.txt").exists()
    assert not (staged / "vllm_models").exists()
    assert (staged / "server.py").is_file()
    m2 = Manifest.from_json((staged / "tt_kernel_manifest.json").read_text())
    assert m2.deps.kind == "http-server" and m2.deps.command == COMMAND


def test_other_kinds_carry_no_command_field(tmp_path):
    model_py = _server_py(tmp_path)
    packaging.stage_thin_package(
        tmp_path / "v", name="m", arch="blackhole", model_py=model_py, tt_kernel_version="0",
        vllm_metadata={"arch": "A", "main_class": "server:C"})
    assert "command" not in json.loads((tmp_path / "v" / "tt_kernel_manifest.json").read_text())["deps"]


def test_http_kind_install_sh_has_no_vllm_step(tmp_path):
    staged, _ = _stage(tmp_path)
    inst = (staged / "install.sh").read_text()
    assert "VLLM_TARGET_DEVICE" not in inst and "requirements/common.txt" not in inst


def test_http_kind_requirements_have_no_default_http_stack(tmp_path):
    staged, _ = _stage(tmp_path)
    req = (staged / "requirements.txt").read_text()
    assert "ttnn" in req
    for pkg in ("\nfastapi", "\nuvicorn", "\npydantic", "\nvllm"):
        assert pkg not in req
    authored = tmp_path / "requirements.txt"
    authored.write_text("ttnn==0.77.0\ntransformers==4.52.4\n")
    staged, _ = _stage(tmp_path / "authored", requirements=authored)
    assert (staged / "requirements.txt").read_text() == authored.read_text()


def test_http_kind_has_no_default_task(tmp_path):
    assert thin_default_pipeline_tag("http-server") is None
    _, m = _stage(tmp_path)
    assert m.card is None
    _, m = _stage(tmp_path / "tagged", pipeline_tag="text-to-speech")
    assert m.card.pipeline_tag == "text-to-speech"


@pytest.mark.parametrize("command, match", [
    ([], "needs a launch command"),
    (["python", ""], "needs a launch command"),
    (["python", "server.py"], "never names {port}"),
    (["python", "server.py", "--port", "{port}", "--dir", "{bundle}"], "unknown placeholder"),
])
def test_bad_commands_are_refused(command, match):
    with pytest.raises(ValueError, match=match):
        check_thin_command(command)


def test_embedded_placeholders_are_accepted():
    check_thin_command(["python", "server.py", "--bind={host}:{port}"])


@pytest.mark.parametrize("script", ["missing.py", "/abs/server.py", "extra_code/../server.py",
                                    "extra_code/srv/missing.sh"])
def test_a_script_the_bundle_does_not_ship_is_refused(tmp_path, script):
    code = tmp_path / "code" / "srv"
    code.mkdir(parents=True)
    (code / "serve.sh").write_text("exec python -m srv\n")
    with pytest.raises(ValueError, match="does not ship"):
        _stage(tmp_path, command=["bash", script, "--port", "{port}"], extra_code=tmp_path / "code")


def test_a_script_shipped_in_extra_code_is_accepted(tmp_path):
    code = tmp_path / "code" / "srv"
    code.mkdir(parents=True)
    (code / "serve.sh").write_text("exec python -m srv\n")
    staged, _ = _stage(tmp_path, command=["bash", "extra_code/srv/serve.sh", "{port}"],
                       extra_code=tmp_path / "code")
    assert (staged / "extra_code" / "srv" / "serve.sh").is_file()


@pytest.mark.parametrize("kw, match", [
    ({"command": None}, "needs a launch command"),
    ({"app": "m:a"}, "not an ASGI app"),
    ({"vllm_metadata": {"arch": "X", "main_class": "m:X"}}, "serves no vLLM"),
    ({"with_vllm": True}, "serves no vLLM"),
])
def test_http_kind_staging_refusals(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        _stage(tmp_path, **kw)


def test_other_kinds_refuse_a_command(tmp_path):
    with pytest.raises(ValueError, match="only used by kind=\"http-server\""):
        packaging.stage_thin_package(
            tmp_path / "s", name="x", arch="blackhole", model_py=_server_py(tmp_path),
            tt_kernel_version="0", kind="tt-dit-server", app="m:a", with_vllm=False,
            command=COMMAND)


def test_render_run_sh_rejects_a_missing_command(tmp_path):
    staged, _ = _stage(tmp_path)
    m = Manifest.from_json((staged / "tt_kernel_manifest.json").read_text())
    m.deps.command = None
    with pytest.raises(ValueError, match="requires deps.command"):
        packaging.render_run_sh(m)


def test_http_kind_profiles_may_set_extra_args():
    # The container kind merges serve.args per profile; a thin profile's extra_args are the same.
    check_thin_profiles([ThinProfile(name="a", extra_args=["--x"])], None, kind="http-server",
                        device_count=1, mesh=None)


# --- run.sh ---------------------------------------------------------------------------------------

def _bundle(tmp_path, command=COMMAND, **kw):
    staged, _ = _stage(tmp_path, command=command, device_count=2,
                       mesh=Mesh(devices=2, topology="1x2"), **kw)
    bin_dir = staged / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    py = bin_dir / "python"
    py.write_text(f'#!/bin/bash\n'
                  f'{{ [ "$1" = -c ] || [ "$1" = -I ]; }} && exec {sys.executable} "$@"\n'
                  'echo "PWD=$PWD TMVD=${TT_METAL_VISIBLE_DEVICES:-} MESH=${MESH_DEVICE:-}"\n'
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
    return staged


def _run(b, *argv, **env):
    base = {k: v for k, v in os.environ.items()
            if k not in ("TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES", "TT_MODEL_PROFILE",
                         "MESH_DEVICE", "PORT")}
    base["PYTHONPATH"] = str(b.parent / "site")
    r = subprocess.run(["bash", str(b / "run.sh"), *argv], env={**base, **env},
                       capture_output=True, text=True, cwd=str(b.parent))
    lines = r.stdout.splitlines()
    head = lines[0] if lines else ""
    return r.returncode, head, [line[4:] for line in lines if line.startswith("ARG ")], r.stderr


def test_run_sh_runs_the_command_from_the_bundle_with_the_venv_python(tmp_path):
    b = _bundle(tmp_path)
    run = (b / "run.sh").read_text()
    assert "vllm.entrypoints" not in run and "uvicorn" not in run
    code, head, args, err = _run(b)
    assert code == 0, err
    assert head == f"PWD={b} TMVD=0,1 MESH=1x2"
    assert args == ["server.py", "--host", "0.0.0.0", "--port", "8000"]


def test_serve_port_fills_the_placeholder_and_other_args_follow(tmp_path):
    # `tt-model serve` passes --port N ahead of the caller's own args; the command may not take a
    # --port of its own, so run.sh moves it into {port} rather than appending it.
    b = _bundle(tmp_path, command=["python", "server.py", "--bind={host}:{port}"])
    code, _, args, err = _run(b, "--port", "20001", "--verbose")
    assert code == 0, err
    assert args == ["server.py", "--bind=0.0.0.0:20001", "--verbose"]
    code, _, args, err = _run(b, "--port=20002")
    assert code == 0, err
    assert args == ["server.py", "--bind=0.0.0.0:20002"]


def test_command_words_are_quoted_not_evaluated(tmp_path):
    marker = tmp_path / "pwned"
    b = _bundle(tmp_path, command=["python", "server.py", "--port", "{port}",
                                   f"$(touch {marker})", "a b"])
    code, _, args, err = _run(b)
    assert code == 0, err
    assert args[-2:] == [f"$(touch {marker})", "a b"] and not marker.exists()


def test_bundle_extra_args_follow_the_command(tmp_path):
    b = _bundle(tmp_path, resources=Resources(extra_args=["--threads", "4"]))
    code, _, args, err = _run(b, "--port", "20001", "--threads", "8")
    assert code == 0, err
    assert args == ["server.py", "--host", "0.0.0.0", "--port", "20001",
                    "--threads", "4", "--threads", "8"]


def test_profiles_set_chips_mesh_and_args(tmp_path):
    profiles = [ThinProfile(name="bh2"),
                ThinProfile(name="p150", device_count=1, mesh="1x1",
                            extra_args=["--dtype", "bfp8"])]
    b = _bundle(tmp_path, serve_profiles=profiles,
                resources=Resources(extra_args=["--dtype", "bf16"]))
    code, head, args, err = _run(b, "--port", "20001", TT_MODEL_PROFILE="p150")
    assert code == 0, err
    assert head.endswith("TMVD=0 MESH=1x1")
    assert args == ["server.py", "--host", "0.0.0.0", "--port", "20001", "--dtype", "bfp8"]
    code, head, args, err = _run(b)
    assert code == 0, err
    assert head.endswith("TMVD=0,1 MESH=1x2") and args[-2:] == ["--dtype", "bf16"]


def test_print_mode_shows_the_resolved_command(tmp_path):
    b = _bundle(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "PORT"}
    r = subprocess.run(["bash", str(b / "run.sh"), "--port", "20001"],
                       env={**env, "PYTHONPATH": str(b.parent / "site"), "TT_MODEL_PRINT": "1"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "python server.py --host 0.0.0.0 --port 20001" in r.stdout


# --- package-thin ---------------------------------------------------------------------------------

def _cli(tmp_path, *extra):
    server = _server_py(tmp_path)
    return _runner.invoke(cli.app, [
        "package-thin", "--model-py", str(server), "--arch", "blackhole",
        "--out", str(tmp_path / "staged"), *extra,
    ])


def test_cli_package_thin_http_kind_stage_only(tmp_path):
    res = _cli(tmp_path, "--kind", "http-server",
               "--command", "python server.py --host {host} --port {port} --name 'a b'",
               "--weights", "org/weights", "--pipeline-tag", "text-to-speech")
    assert res.exit_code == 0, res.output
    m = Manifest.from_json((tmp_path / "staged" / "tt_kernel_manifest.json").read_text())
    assert m.deps.kind == "http-server" and m.entrypoint is None and m.deps.vllm is None
    assert m.deps.command == ["python", "server.py", "--host", "{host}", "--port", "{port}",
                              "--name", "a b"]
    assert m.card.pipeline_tag == "text-to-speech"


@pytest.mark.parametrize("extra, match", [
    (["--kind", "http-server"], "needs --command"),
    (["--kind", "http-server", "--command", "python server.py"], "never names {port}"),
    (["--kind", "http-server", "--command", "python other.py --port {port}"], "does not ship"),
    (["--kind", "http-server", "--command", "python server.py --port {port}", "--app", "m:a"],
     "drop --app"),
    (["--kind", "http-server", "--command", "python server.py --port {port}",
      "--arch-name", "X"], "serves no vLLM"),
    (["--kind", "tt-dit-server", "--app", "m:a", "--command", "python server.py --port {port}"],
     "only used by --kind http-server"),
])
def test_cli_package_thin_http_kind_refusals(tmp_path, extra, match):
    res = _cli(tmp_path, *extra)
    assert res.exit_code != 0
    assert match in res.output
