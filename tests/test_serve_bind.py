# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""``serve --bind``: a served model is published on this machine only unless asked (#229).

The servers have no authentication, so a port on every interface hands the model to anyone
who can reach the box. Loopback alone would cut off the containers on the box that reach it
as ``host.docker.internal`` (chat UIs, TT Studio's backend), so the default adds docker's
bridge gateway, which is not reachable from the network.
"""

import shlex

import pytest
from typer.testing import CliRunner

from tt_kernel import cli, console, container, container_cli

from test_container_cli import _host_is_fine, _isolated_cache, _manifest  # noqa: F401 (fixtures)

runner = CliRunner()

#: Captured at import, before the suite's autouse stub replaces it for each test.
_REAL_BRIDGE_GATEWAY = container.bridge_gateway


def _published(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--publish"]


@pytest.fixture
def launch(monkeypatch):
    """A real-launch serve with docker stubbed out; returns the argvs it would have run."""
    ran = []
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "port_is_free", lambda p: True)
    return ran


# ------------------------------------------------------------------ the argv


def test_compose_run_publishes_on_loopback_by_default(tmp_path):
    """The reported hole: `0.0.0.0:20000->20000` and `[::]:20000` for a server with no auth."""
    m = _manifest(tmp_path)
    argv = container.compose_run(m, m.container.resolve_profile(None).model_copy(update={"port": 20000}),
                                 ["srv"], {}, hf_home_dir=tmp_path, cache_dir=tmp_path,
                                 weight_cache_dir=tmp_path, tensor_cache_dir=tmp_path)
    assert _published(argv) == ["127.0.0.1:20000:20000"]


@pytest.mark.parametrize("publish_on, want", [
    ([""], ["20000:20000"]),                                    # every interface, as before
    (["127.0.0.1", "172.17.0.1"], ["127.0.0.1:20000:20000", "172.17.0.1:20000:20000"]),
    (["::1"], ["[::1]:20000:20000"]),                           # docker wants IPv6 bracketed
])
def test_compose_run_publishes_on_each_address(tmp_path, publish_on, want):
    m = _manifest(tmp_path)
    argv = container.compose_run(m, m.container.resolve_profile(None).model_copy(update={"port": 20000}),
                                 ["srv"], {}, hf_home_dir=tmp_path, cache_dir=tmp_path,
                                 weight_cache_dir=tmp_path, tensor_cache_dir=tmp_path,
                                 publish_on=publish_on)
    assert _published(argv) == want


@pytest.mark.parametrize("bind, gateway, want", [
    ("127.0.0.1", "172.17.0.1", ["127.0.0.1", "172.17.0.1"]),
    ("127.0.0.1", None, ["127.0.0.1"]),                         # no docker bridge: loopback only
    ("0.0.0.0", "172.17.0.1", [""]),
    ("::", None, [""]),
    ("10.1.2.3", "172.17.0.1", ["127.0.0.1", "172.17.0.1", "10.1.2.3"]),
    ("172.17.0.1", "172.17.0.1", ["127.0.0.1", "172.17.0.1"]),  # no duplicate publish
])
def test_publish_addresses(bind, gateway, want):
    """Loopback first: consumers that show the first binding (TT Studio) show 127.0.0.1."""
    assert container.publish_addresses(bind, gateway=gateway) == want


def test_bridge_gateway_reads_dockers_bridge_and_keeps_only_a_local_ipv4(monkeypatch):
    seen = {}

    def fake(argv):
        seen["argv"] = argv
        return "fd00::1 172.17.0.1 \n"
    monkeypatch.setattr(container, "bridge_gateway", _REAL_BRIDGE_GATEWAY)
    monkeypatch.setattr(container.shutil, "which", lambda *_: "/usr/bin/docker")
    monkeypatch.setattr(container, "run_or_empty", fake)
    monkeypatch.setattr(container, "is_local_address", lambda ip: ip == "172.17.0.1")
    assert container.bridge_gateway() == "172.17.0.1"
    assert seen["argv"][:4] == ["docker", "network", "inspect", "bridge"]
    # rootless docker: the namespace's 172.17.0.1 is no address of the host
    monkeypatch.setattr(container, "is_local_address", lambda ip: False)
    assert container.bridge_gateway() is None
    monkeypatch.setattr(container, "run_or_empty", lambda argv: "")   # daemon unreachable
    assert container.bridge_gateway() is None


def _no_docker_binary(monkeypatch, which):
    """No docker binary: ``shutil.which`` finds none, or (``which`` set) it names one that
    is gone by the time it runs. Either way ``_run`` raises instead of returning non-zero."""
    def boom(argv, **kw):
        raise FileNotFoundError(2, "No such file or directory", argv[0])
    monkeypatch.setattr(container, "_run", boom)
    monkeypatch.setattr(container.shutil, "which", lambda *_: which)
    monkeypatch.setattr(container, "bridge_gateway", _REAL_BRIDGE_GATEWAY)


@pytest.mark.parametrize("which", [None, "/usr/bin/docker"])
def test_bridge_gateway_without_a_docker_binary_is_none(monkeypatch, which):
    _no_docker_binary(monkeypatch, which)
    assert container.bridge_gateway() is None


@pytest.mark.parametrize("which", [None, "/usr/bin/docker"])
def test_print_works_on_a_host_with_no_docker_binary(tmp_path, monkeypatch, capsys, which):
    """`--print` composes a command for any host, docker or not; with no docker there is no
    bridge gateway, so loopback only."""
    _no_docker_binary(monkeypatch, which)
    container_cli.serve_container(_manifest(tmp_path), print_only=True)
    argv = shlex.split(capsys.readouterr().out.strip())
    assert argv[:2] == ["docker", "run"]
    assert _published(argv) == ["127.0.0.1:20000:20000"]


def test_is_local_address():
    assert container.is_local_address("127.0.0.1")
    assert not container.is_local_address("192.0.2.1")   # TEST-NET-1: never assigned


# ------------------------------------------------------------------ serve


def test_serve_publishes_on_loopback_and_the_bridge_gateway(tmp_path, monkeypatch, launch):
    """So `tt launch open-webui` and TT Studio's backend, both containers that reach the model
    as host.docker.internal, keep working, while the LAN address does not answer."""
    monkeypatch.setattr(container, "bridge_gateway", lambda: "172.17.0.1")
    container_cli.serve_container(_manifest(tmp_path), target="org/x", detach=True)
    assert _published(launch[0]) == ["127.0.0.1:20000:20000", "172.17.0.1:20000:20000"]


def test_bind_all_interfaces_publishes_as_before(tmp_path, monkeypatch, launch):
    monkeypatch.setattr(container, "bridge_gateway", lambda: "172.17.0.1")
    container_cli.serve_container(_manifest(tmp_path), target="org/x", detach=True, bind="0.0.0.0")
    assert _published(launch[0]) == ["20000:20000"]


def test_print_shows_the_bind(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: pytest.fail("--print ran it"))
    container_cli.serve_container(_manifest(tmp_path), print_only=True, bind="0.0.0.0")
    assert _published(shlex.split(capsys.readouterr().out.strip())) == ["20000:20000"]


@pytest.mark.parametrize("bind, want", [
    ("localhost", "127.0.0.1"), ("::0", "::"), ("0.0.0.0", "0.0.0.0"), ("10.1.2.3", "10.1.2.3"),
])
def test_check_bind_normalizes(monkeypatch, bind, want):
    monkeypatch.setattr(container, "is_local_address", lambda ip: True)
    assert container_cli.check_bind(bind, print_only=False) == want


def test_a_bad_bind_is_refused_before_anything_runs(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("reached docker or the weights with a bad --bind")
    monkeypatch.setattr(container, "run_checked", boom)
    monkeypatch.setattr(container_cli, "ensure_weights", boom)
    with pytest.raises(container_cli.ContainerCliError, match="not an IP address"):
        container_cli.serve_container(_manifest(tmp_path), target="org/x", bind="lan")
    monkeypatch.setattr(container, "is_local_address", lambda ip: False)
    with pytest.raises(container_cli.ContainerCliError, match="no such address"):
        container_cli.serve_container(_manifest(tmp_path), target="org/x", bind="10.9.9.9")


def test_print_does_not_need_the_address_to_be_local(tmp_path, monkeypatch, capsys):
    """--print composes a command for any machine."""
    monkeypatch.setattr(container, "is_local_address", lambda ip: pytest.fail("probed under --print"))
    container_cli.serve_container(_manifest(tmp_path), print_only=True, bind="10.9.9.9")
    assert "10.9.9.9:20000:20000" in capsys.readouterr().out


# ------------------------------------------------------------------ what the user is told


def _card(**kw) -> str:
    with console.console.capture() as cap:
        console.console.print(container_cli._ready_card("org/x", "http://127.0.0.1:20000", "org/x", **kw))
    return " ".join(cap.get().split())


def test_the_ready_card_says_who_can_reach_it():
    assert "this machine only · --bind 0.0.0.0 opens it to the network" in _card()
    shared = _card(exposure=container_cli._exposure("0.0.0.0"))
    assert "every network interface, no authentication" in shared and "this machine only" not in shared


@pytest.mark.parametrize("bind, want", [
    ("127.0.0.1", None), ("::1", None),
    ("0.0.0.0", "every network interface, no authentication"),
    ("::", "every network interface, no authentication"),
    ("10.1.2.3", "this machine and 10.1.2.3, no authentication"),
])
def test_exposure(bind, want):
    assert container_cli._exposure(bind) == want


def test_the_cohost_card_gets_the_access_row_too():
    rows = [("a", "http://127.0.0.1:21000", "vllm"), ("status", "http://127.0.0.1:21001")]
    assert "every network interface" in _card(rows=rows, exposure=container_cli._exposure("0.0.0.0"))


def test_detach_warns_only_when_the_network_can_reach_it(tmp_path, monkeypatch, capsys, launch):
    container_cli.serve_container(_manifest(tmp_path), target="org/x", detach=True)
    assert "no authentication" not in capsys.readouterr().out
    container_cli.serve_container(_manifest(tmp_path), target="org/x", detach=True, bind="0.0.0.0")
    out = " ".join(capsys.readouterr().out.split())
    assert "! published on every network interface, no authentication" in out


# ------------------------------------------------------------------ the CLI


@pytest.fixture
def seen(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: _manifest(tmp_path))
    monkeypatch.setattr(container_cli, "serve_container", lambda m, **k: got.update(k))
    monkeypatch.delenv("TT_MODEL_BIND", raising=False)
    return got


@pytest.mark.parametrize("args, env, want", [
    (["serve", "org/x"], {}, "127.0.0.1"),
    (["serve", "--bind", "0.0.0.0", "org/x"], {}, "0.0.0.0"),
    (["serve", "org/x", "--bind", "0.0.0.0"], {}, "0.0.0.0"),   # serve's own, either side
    (["serve", "org/x"], {"TT_MODEL_BIND": "0.0.0.0"}, "0.0.0.0"),  # through tt / TT-Robotics
])
def test_the_cli_passes_bind(seen, args, env, want):
    res = runner.invoke(cli.app, args, env=env)
    assert res.exit_code == 0, res.output
    assert seen["bind"] == want


def test_bind_is_not_passed_through_to_vllm(seen):
    res = runner.invoke(cli.app, ["serve", "org/x", "--bind", "0.0.0.0", "--max-model-len", "8"])
    assert res.exit_code == 0, res.output
    assert "--bind" not in seen["extra_args"] and "0.0.0.0" not in seen["extra_args"]


def test_deploy_up_passes_bind_to_every_instance(tmp_path, monkeypatch):
    from test_deploy import _dep, _manifest as _deploy_manifest, _plan

    pkg = _deploy_manifest(tmp_path, [("p150", "p150", "P150")])
    dep = _dep(tmp_path, "instances:\n  - {name: a, model: org/m, profile: p150}\n"
                         "  - {name: b, model: org/m, profile: p150}\n")
    monkeypatch.setattr(cli, "_deploy_plan", lambda f: (dep, _plan(dep, pkg)))
    binds = []
    monkeypatch.setattr(container_cli, "serve_container", lambda m, **kw: binds.append(kw["bind"]))
    monkeypatch.setattr(container_cli, "pull_dir", lambda repo: tmp_path)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(True, False, [], 1.0))
    res = runner.invoke(cli.app, ["deploy", "up", "d.yaml", "--bind", "0.0.0.0"])
    assert res.exit_code == 0, res.output
    assert binds == ["0.0.0.0", "0.0.0.0"]
    res = runner.invoke(cli.app, ["deploy", "up", "d.yaml", "--bind", "lan"])
    assert res.exit_code != 0 and "not an IP address" in res.output
