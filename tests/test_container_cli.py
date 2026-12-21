# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""CLI wiring for the container (v5.1) path.

Two things are under test: that the container commands do the right thing, and — just as
important — that the v5 flow through the SAME commands is unchanged.
"""

import errno
import hashlib
import json
import pathlib
import shlex
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt_kernel import boot_progress, cli, console, container, container_cli, hub
from tt_kernel.container_manifest import ContainerManifest
from tt_kernel.manifest import Manifest

from test_container_manifest import BASE, FORK

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path_factory):
    """Keep every test out of the developer's real caches.

    Two roots matter and they are read from different places: localdb uses
    XDG_CACHE_HOME, while pull_dir() and model_cache_dir() use Path.home(). Setting only
    one let tests write real files — an `org/x` entry kept reappearing in the developer's
    own `tt-model list`.
    """
    root = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / ".cache"))
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: root))


@pytest.fixture(autouse=True)
def _host_is_fine(monkeypatch):
    """Default: a healthy host with the image loaded.

    serve() preflights the host and checks the image is present; neither is what most of
    these tests are about, and both would otherwise depend on the machine running them.
    Tests that care re-patch these themselves.
    """
    monkeypatch.setattr(container, "preflight", lambda **k: [])
    monkeypatch.setattr(container, "image_present", lambda ref: True)
    # The image is identified by its digest now, not by a tag being present. Default to
    # "the right image is loaded"; tests about a missing or mismatched image override it.
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    # Serve now watches the boot by default; nothing here has a container to follow.
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(True, False, [], 1.0))


def _wire(tmp_path: Path, **over) -> Path:
    raw = json.loads(json.dumps(BASE))
    raw.update(over)
    m = ContainerManifest.model_validate(raw)
    m.validate_semantics()
    wire = m.to_wire(image_tag="tt-model/my-model:abc123", tt_metal_version="0.72.1",
                     tt_kernel_version="0.1.0")
    p = tmp_path / "tt_kernel_manifest.json"
    p.write_text(wire.to_json())
    return p


# ------------------------------------------------------------------ v5 is unchanged


def test_package_without_from_metal_says_what_to_pass():
    """--from-metal became optional so --container could exist; omitting BOTH must still
    be a clear error, not a traceback."""
    res = runner.invoke(cli.app, ["package", "org/x", "--out", "/tmp/x"])
    assert res.exit_code != 0
    assert "--from-metal is required" in res.output
    assert "--container" in res.output  # and it points at the alternative


def test_the_v5_list_command_still_exists_and_is_not_shadowed():
    res = runner.invoke(cli.app, ["--help"])
    assert "List locally installed bundles" in res.output


# ------------------------------------------------------------------ package dispatch


def test_package_container_routes_to_the_container_path(tmp_path, monkeypatch):
    called = {}

    def fake(manifest_path, out_root=None):
        called["path"] = manifest_path
        called["out"] = out_root
        return tmp_path / "build" / "my-model"

    monkeypatch.setattr(container_cli, "package_container", fake)
    res = runner.invoke(cli.app, ["package", "--container", "m.yaml", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert called == {"path": "m.yaml", "out": str(tmp_path)}


def test_a_manifest_error_is_reported_not_raised(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise container_cli.ContainerCliError("serve profile 'p': block_size is required")

    monkeypatch.setattr(container_cli, "package_container", boom)
    res = runner.invoke(cli.app, ["package", "--container", "m.yaml"])
    assert res.exit_code != 0
    assert "block_size is required" in res.output


# ------------------------------------------------------------------ target resolution


def test_a_local_manifest_path_resolves(tmp_path):
    """How an author serves a build before pushing it."""
    assert container_cli.resolve_target(str(_wire(tmp_path))) is not None


def test_a_v5_manifest_path_does_not_resolve_as_a_container(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(Manifest(schema_version="5", name="n", tt_metal_version="v",
                          arch="blackhole",
                          producer={"tt_kernel_version": "0.1.0", "created_at": "now"}
                          ).to_json())
    assert container_cli.resolve_target(str(p)) is None


def test_garbage_resolves_to_none_rather_than_raising(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("not json")
    assert container_cli.resolve_target(str(p)) is None
    assert container_cli.resolve_target("org/never-pulled") is None


def test_stop_on_an_unpulled_target_says_to_pull_it():
    res = runner.invoke(cli.app, ["stop", "org/nope"])
    assert res.exit_code != 0
    assert "tt-model pull org/nope" in res.output


# ------------------------------------------------------------------ serve


def _manifest(tmp_path, **over) -> Manifest:
    return Manifest.from_json(_wire(tmp_path, **over).read_text())


def test_serve_print_emits_the_docker_run_without_running_it(tmp_path, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    container_cli.serve_container(_manifest(tmp_path), print_only=True)
    out = capsys.readouterr().out
    assert "docker run" in out
    # The SCOPED form, not just the "--device /dev/tenstorrent" prefix it contains: a
    # substring check here passes for the whole-directory flag too and would stop
    # distinguishing them.
    assert "--device /dev/tenstorrent/0:/dev/tenstorrent/0" in out
    assert "--device /dev/tenstorrent " not in out + " "
    assert not ran


# ------------------------------------------------- --print must be pasteable into a shell
#
# `--print` composes the command instead of running it, so its whole value is that you can
# paste it. Joined with a bare " ".join it was not pasteable: the JSON tokens -- the
# `--additional-config` this launcher emits, and anything JSON-shaped the author put in
# serve.args, e.g. --override-generation-config -- reached the shell as several words with
# their quotes eaten, and vLLM then died citing a value the operator never typed. Issue #76.

JSON_SERVE = {
    "port": 8000,
    "block_size": 64,
    "additional_config": {"tt": {"sample_on_device_mode": "decode_only"}},
    "args": [["--override-generation-config", '{"temperature": 0.6, "top_p": 0.95}']],
}


def _printed(tmp_path, monkeypatch, capsys, **over) -> str:
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: pytest.fail("--print ran it"))
    container_cli.serve_container(_manifest(tmp_path, **over), print_only=True)
    return capsys.readouterr().out.strip()


def test_the_printed_command_survives_a_shell_round_trip(tmp_path, monkeypatch, capsys):
    """The invariant: what a shell parses out of the printed line is the argv we would
    have handed docker, token for token."""
    out = _printed(tmp_path, monkeypatch, capsys, serve=dict(JSON_SERVE))
    tokens = shlex.split(out)
    assert tokens[tokens.index("--additional-config") + 1] == \
        '{"tt": {"sample_on_device_mode": "decode_only"}}'
    assert tokens[tokens.index("--override-generation-config") + 1] == \
        '{"temperature": 0.6, "top_p": 0.95}'


def test_a_json_argument_is_printed_single_quoted(tmp_path, monkeypatch, capsys):
    """The reported symptom, in the shape the reader of the line sees."""
    out = _printed(tmp_path, monkeypatch, capsys, serve=dict(JSON_SERVE))
    json_arg = '{"tt": {"sample_on_device_mode": "decode_only"}}'
    assert f"--additional-config '{json_arg}'" in out


def test_ordinary_flags_print_exactly_as_before(tmp_path, monkeypatch, capsys):
    """shlex.quote is a no-op on tokens needing no quoting, so quoting the JSON must not
    put quotes around the paths, labels, mounts and ports that were already fine -- the
    docs quote this line verbatim."""
    out = _printed(tmp_path, monkeypatch, capsys, serve=dict(JSON_SERVE))
    for fragment in ("docker run", "--device /dev/tenstorrent/0:/dev/tenstorrent/0",
                     "--publish 20000:20000",
                     "--env HF_HOME=/hf", "--block-size 64",
                     "--mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G"):
        assert fragment in out
    assert "'" not in out.split("--additional-config")[0], "quoted a token that was fine"


# ------------------------------ the two quoting layers must compose on the vllm-fork path
#
# There are two independent quotings on this path and they are easy to mistake for one:
#
#   value layer (launchers.py)  -- the fork's readiness runner takes extra server flags as
#                                  ONE joined string and shlex.splits it back apart, so each
#                                  token is quoted before joining.
#   printing layer (#81, above) -- `--print` shlex.joins the whole docker argv, which quotes
#                                  that already-quoted string a second time.
#
# The printed line therefore NESTS, and reads alarmingly:
#
#   --additional-server-args '--override-generation-config '"'"'{"temperature": 0}'"'"' ...'
#
# It is nonetheless correct, and nothing pinned that until this test: paste it into a shell
# and the runner's own shlex.split must still recover the JSON intact. Undo either layer and
# this fails -- drop the value layer and the JSON loses its quotes on the far side; drop the
# printing layer and the pasted line falls apart before the runner ever sees it.

FORK_JSON_SERVE = {
    "port": 8000,
    "block_size": 64,
    "args": [["--override-generation-config", '{"temperature": 0}'],
             ["--chat-template", "/tpl/a b.jinja"],
             "--trust-remote-code"],
}


def test_a_fork_json_flag_survives_both_quoting_layers(tmp_path, monkeypatch, capsys):
    """Shell first (what a paste parses), then the runner's shlex.split of the joined
    string — the JSON and the spaced path must arrive as one token each."""
    out = _printed(tmp_path, monkeypatch, capsys, **FORK,
                   serve=dict(FORK_JSON_SERVE))
    shell_tokens = shlex.split(out)
    joined = shell_tokens[shell_tokens.index("--additional-server-args") + 1]
    assert shlex.split(joined) == [
        "--override-generation-config", '{"temperature": 0}',
        "--chat-template", "/tpl/a b.jinja",
        "--trust-remote-code",
    ]


def test_serve_refuses_when_the_container_is_already_running(tmp_path, monkeypatch):
    """Superseded the old "already exists" check: a container merely EXISTING (Created,
    Exited) must not block a retry — only a running one should. See the leftover-container
    section below."""
    monkeypatch.setattr(container, "is_running", lambda n: True)
    with pytest.raises(container_cli.ContainerCliError, match="already running"):
        container_cli.serve_container(_manifest(tmp_path))


def test_serve_starts_the_container(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    container_cli.serve_container(_manifest(tmp_path))
    assert ran and ran[0][:2] == ["docker", "run"]
    assert "tt-model-my-model-p150x4" in ran[0]


def test_serve_picks_the_named_profile(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    two = json.loads(json.dumps(BASE))["serve_profiles"] + [
        {"name": "p150x2", "hardware": "p150x2", "mesh_device": "P150x2", "max_num_seqs": 8}]
    m = _manifest(tmp_path, serve_profiles=two, default_profile="p150x4")
    container_cli.serve_container(m, profile_name="p150x2")
    assert "tt-model-my-model-p150x2" in ran[0]

def test_an_invalid_device_id_is_rejected_before_any_weights_are_downloaded(tmp_path, monkeypatch):
    """A duplicate passes a bare length check while naming one physical chip twice, which
    would silently under-size the mesh -- and the complaint has to come before the weights."""
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "ensure_weights",
                        lambda *a, **k: pytest.fail("downloaded weights for a bad flag"))
    with pytest.raises(container_cli.ContainerCliError, match="distinct"):
        container_cli.serve_container(_manifest(tmp_path), target="org/m", device_id="0,0")

def test_a_first_time_serve_checks_capacity_before_pulling_anything(tmp_path, monkeypatch):
    """`cli.serve`'s auto-pull fetches the image AND the weights before serve_container
    ever scans, so a full board has to be reported ahead of that download."""
    order = []
    remote = _manifest(tmp_path)
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: None)
    monkeypatch.setattr(hub, "fetch_manifest", lambda r, rev: remote)
    monkeypatch.setattr(hub, "latest_revision", lambda *a, **k: "cafe1234")
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda *a, **k: order.append("pull"))

    def busy(count, dev_root=None):
        order.append("capacity")
        raise container.ContainerError("only 0 of 4 tt device(s) are free")

    monkeypatch.setattr(container, "pick_free_devices", busy)
    res = runner.invoke(cli.app, ["serve", "org/m"])
    assert res.exit_code != 0
    assert order == ["capacity"], f"pulled before checking the board: {order}"

def test_a_refresh_is_not_blocked_by_a_profile_only_the_new_revision_has(tmp_path, monkeypatch):
    """The installed manifest is the only one on hand before refresh_if_newer runs, so
    capacity-checking against it would reject a --profile the new revision adds."""
    order = []
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: _manifest(tmp_path))
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(container_cli, "refresh_if_newer",
                        lambda *a, **k: order.append("refresh"))
    monkeypatch.setattr(container, "pick_free_devices",
                        lambda *a, **k: pytest.fail("scanned against the stale manifest"))
    runner.invoke(cli.app, ["serve", "org/m", "--refresh", "--profile", "only-in-new"])
    assert order == ["refresh"], f"never reached the refresh: {order}"


def test_an_invalid_device_id_is_rejected_before_the_auto_pull(tmp_path, monkeypatch):
    """A bad flag reported only inside serve_container would cost the whole download
    first -- the precheck validates it at the first point it runs."""
    order = []
    remote = _manifest(tmp_path)
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: None)
    monkeypatch.setattr(hub, "fetch_manifest", lambda r, rev: remote)
    monkeypatch.setattr(hub, "latest_revision", lambda *a, **k: "cafe1234")
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda *a, **k: order.append("pull"))
    res = runner.invoke(cli.app, ["serve", "org/m", "--device-id", "0,0"])
    assert res.exit_code != 0
    assert "distinct" in res.output
    assert order == [], f"pulled before rejecting the flag: {order}"


def test_an_unknown_profile_is_reported_rather_than_swallowed_by_the_precheck(tmp_path):
    """Returning silently here let a typo reach the auto-pull, so the download happened
    before the profile error surfaced."""
    with pytest.raises(container_cli.ContainerCliError):
        container_cli.precheck_capacity(_manifest(tmp_path), profile_name="nope")


def test_the_capacity_precheck_never_refuses_on_a_host_it_cannot_read(tmp_path, monkeypatch):
    """Non-reserving and advisory: not knowing yet (no docker, no card) must not block a
    serve that the authoritative check under the lock would have allowed."""
    def unavailable(count, dev_root=None):
        raise container.DeviceScanUnavailable("no docker")

    monkeypatch.setattr(container, "pick_free_devices", unavailable)
    container_cli.precheck_capacity(_manifest(tmp_path))  # must not raise


def test_a_full_board_is_refused_before_any_weights_are_downloaded(tmp_path, monkeypatch):
    """The authoritative capacity check sits immediately before `docker run`, on the far
    side of the image repair and the weights prefetch -- so a full board would otherwise
    only be reported after minutes (or, cold, hours) of downloading unusable weights."""
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "ensure_weights",
                        lambda *a, **k: pytest.fail("downloaded weights for a full board"))

    def busy(count, dev_root=None):
        raise container.ContainerError("only 0 of 4 tt device(s) are free")

    monkeypatch.setattr(container, "pick_free_devices", busy)
    with pytest.raises(container.ContainerError, match="only 0 of 4"):
        container_cli.serve_container(_manifest(tmp_path), target="org/m")


def test_an_unavailable_scan_does_not_block_the_serve_early(tmp_path, monkeypatch):
    """Not knowing yet (no docker, no card) is not a refusal -- the authoritative check
    under the lock decides."""
    ran = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    calls = {"n": 0}

    def sometimes(count, dev_root=None):
        calls["n"] += 1
        if calls["n"] == 1:  # the early, non-reserving look
            raise container.DeviceScanUnavailable("no docker")
        return list(range(count))

    monkeypatch.setattr(container, "pick_free_devices", sometimes)
    container_cli.serve_container(_manifest(tmp_path), target="org/m")
    assert ran, "the serve should have proceeded to docker run"


def test_a_stale_leftover_is_removed_inside_the_start_critical_section(tmp_path, monkeypatch):
    """A container holding the name but not running is a failed previous start; the retry
    has to clear it rather than dead-end on the name."""
    ran, removed = [], []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: not removed)
    monkeypatch.setattr(container, "remove", lambda n, force=False: removed.append(n))
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    container_cli.serve_container(_manifest(tmp_path), target="org/m")
    assert removed == ["tt-model-my-model-p150x4"]
    assert ran


def test_the_picked_devices_reach_the_docker_run(tmp_path, monkeypatch):
    """End-to-end wiring: whatever the picker selects must become the container's actual
    device grant, not just be computed and dropped."""
    ran = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "pick_free_devices", lambda count, dev_root=None: [2, 3, 4, 5])
    container_cli.serve_container(_manifest(tmp_path), target="org/m")
    argv = ran[0]
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--device"] == [
        "/dev/tenstorrent/2:/dev/tenstorrent/2",
        "/dev/tenstorrent/3:/dev/tenstorrent/3",
        "/dev/tenstorrent/4:/dev/tenstorrent/4",
        "/dev/tenstorrent/5:/dev/tenstorrent/5",
    ]
    assert f"{container.DEVICES_LABEL}=2,3,4,5" in argv


def test_an_explicit_pin_reaches_the_docker_run(tmp_path, monkeypatch):
    ran = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "ensure_devices_free", lambda ids, **kw: None)
    container_cli.serve_container(_manifest(tmp_path), target="org/m", device_id="4,5,6,7")
    assert f"{container.DEVICES_LABEL}=4,5,6,7" in ran[0]


def test_a_concurrent_start_of_the_same_profile_is_refused_under_the_lock(tmp_path, monkeypatch):
    """Both invocations pass the is_running check far above; the loser must bail out rather
    than fail on docker's name conflict and then remove the winner's live container."""
    _serving_ok(monkeypatch)
    removed = []
    # Not running when serve_container first looks, running by the time the lock is held.
    seen = {"n": 0}

    def is_running(name):
        seen["n"] += 1
        return seen["n"] > 1

    monkeypatch.setattr(container, "is_running", is_running)
    monkeypatch.setattr(container, "container_exists", lambda n: True)
    monkeypatch.setattr(container, "remove", lambda n, force=False: removed.append(n))
    monkeypatch.setattr(container, "run_checked",
                        lambda argv, **kw: pytest.fail("started over a running container"))
    with pytest.raises(container_cli.ContainerCliError, match="already running"):
        container_cli.serve_container(_manifest(tmp_path), target="org/m")
    assert removed == []  # never force-removes the winner


def test_a_failed_start_leaves_a_running_container_alone(tmp_path, monkeypatch):
    """The cleanup path exists for a half-created container; a RUNNING one belongs to
    another invocation and must survive this one's failure."""
    _serving_ok(monkeypatch)
    removed = []
    running = {"v": False}
    at_failure = {}
    monkeypatch.setattr(container, "container_exists", lambda n: True)
    monkeypatch.setattr(container, "is_running", lambda n: running["v"])
    monkeypatch.setattr(container, "remove", lambda n, force=False: removed.append(n))

    def boom(argv, **kw):
        running["v"] = True  # another invocation's container appeared, and is live
        at_failure["n"] = len(removed)
        raise container.ContainerError("name already in use")

    monkeypatch.setattr(container, "run_checked", boom)
    with pytest.raises(container.ContainerError):
        container_cli.serve_container(_manifest(tmp_path), target="org/m")
    assert len(removed) == at_failure["n"]  # the handler removed nothing


def test_print_falls_back_to_the_whole_directory_when_the_host_cant_be_scanned(
        tmp_path, monkeypatch, capsys):
    """--print must keep working on a machine with no card and no docker."""
    def unavailable(count, dev_root=None):
        raise container.DeviceScanUnavailable("no docker")

    monkeypatch.setattr(container, "pick_free_devices", unavailable)
    container_cli.serve_container(_manifest(tmp_path), print_only=True)
    out = capsys.readouterr().out
    assert "--device /dev/tenstorrent " in out
    assert "/dev/tenstorrent/0" not in out


def test_print_surfaces_a_real_capacity_refusal_instead_of_a_misleading_preview(
        tmp_path, monkeypatch):
    """A known-but-busy board is real information about what a real serve would do now;
    papering over it with a whole-directory preview would be a lie."""
    def busy(count, dev_root=None):
        raise container.ContainerError("only 0 of 4 tt device(s) are free")

    monkeypatch.setattr(container, "pick_free_devices", busy)
    with pytest.raises(container.ContainerError, match="only 0 of 4"):
        container_cli.serve_container(_manifest(tmp_path), print_only=True)


def test_device_id_rejects_a_duplicate_index(tmp_path):
    """"0,0" passes a bare length check while actually naming one physical chip twice,
    silently under-sizing whatever mesh the profile asked for."""
    with pytest.raises(container_cli.ContainerCliError, match="distinct"):
        container_cli.serve_container(_manifest(tmp_path), print_only=True, device_id="0,0")


def test_device_id_rejects_a_negative_index(tmp_path):
    with pytest.raises(container_cli.ContainerCliError, match="distinct"):
        container_cli.serve_container(_manifest(tmp_path), print_only=True, device_id="-1,0")


def test_device_id_still_enforces_the_chip_count_once_ids_are_valid(tmp_path):
    with pytest.raises(container_cli.ContainerCliError, match="needs 4"):
        container_cli.serve_container(_manifest(tmp_path), print_only=True, device_id="0,1")


def test_an_unknown_profile_is_refused_with_the_available_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "running", lambda name=None: [])
    with pytest.raises(container_cli.ContainerCliError, match="p150x4"):
        container_cli.serve_container(_manifest(tmp_path), profile_name="nope")


def test_serve_reports_when_the_server_never_became_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(False, False, ["slow..."]))
    with pytest.raises(container_cli.ContainerCliError, match="did not report ready"):
        container_cli.serve_container(_manifest(tmp_path))


def test_serve_says_the_container_EXITED_when_it_did(tmp_path, monkeypatch):
    """"did not report ready" is useless when the container crashed — the reason is in
    what it printed on the way out."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(
                            False, True, ["boom: could not open device"]))
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path))
    msg = str(e.value)
    assert "container exited" in msg
    assert "boom: could not open device" in msg


def test_a_rejected_passthrough_flag_is_blamed_by_name(tmp_path, monkeypatch):
    """The exact failure from the field: `serve <target> --refresh` forwarded --refresh to
    vLLM (serve declares ignore_unknown_options), the container started, and vLLM died on
    argparse — while the message said only "did not report ready"."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(
                            False, True, ["vllm: error: unrecognized arguments: --refresh"]))
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path),
                                      extra_args=["--refresh"], target="org/x")
    msg = str(e.value)
    assert "--refresh was passed through to the engine" in msg
    assert "must come BEFORE the target" in msg


def test_a_still_running_container_is_not_reported_as_exited(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(False, False, ["still booting"]))
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path), target="org/x")
    msg = str(e.value)
    assert "still running" in msg and "tt-model stop org/x" in msg


def test_a_boot_stuck_at_device_open_ends_the_wait_with_the_commands_that_clear_it(
        tmp_path, monkeypatch, capfd):
    """`serve` sat at "opening the Tenstorrent device" for 10 min with no hint (QuietBox 2,
    chips an earlier run had left without a reset). The wait asks the stall rule while the log
    is silent, and the card names the stop, which resets the chips."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    asked = {}

    def fake_wait(name, probe, timeout_s=None, on_line=None, stalled=None):
        asked["stalled"] = stalled
        line = "2026-12-14 | info | UMD | Starting devices in cluster (cluster.cpp:1042)"
        on_line(line)
        return container.ReadyResult(False, False, [line], 130.0, stalled=True)

    monkeypatch.setattr(container, "wait_ready", fake_wait)
    m = _manifest(tmp_path)
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(m, target="org/x")
    assert asked["stalled"] is boot_progress.stalled_at_device
    diag = e.value.diagnosis
    assert "stuck at device open" in diag["cause"]
    assert any(a.endswith("tt-model stop org/x") for a in diag["actions"])
    assert "✗ opening Tenstorrent device  no output for 2 min" in capfd.readouterr().out


def test_a_boot_failure_carries_a_diagnosis_for_the_card(tmp_path, monkeypatch):
    """The CLI renders a diagnosis card, not a red dump; the classifier's dict rides on
    the exception so cli.py never re-derives it."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(False, True, ["x"]))
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path), target="org/x")
    assert e.value.diagnosis and "container exited" in e.value.diagnosis["cause"]


def _serve_with_timeout_probe(tmp_path, monkeypatch, *, ready):
    """Serve against a stub wait_ready that records the deadline it was handed."""
    seen = {}
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "port_is_free", lambda p: True)

    def fake_wait(name, probe, timeout_s=None, on_line=None, stalled=None):
        seen["timeout_s"] = timeout_s
        return container.ReadyResult(ready, False, ["still booting"], 1.0)

    monkeypatch.setattr(container, "wait_ready", fake_wait)
    container_cli.serve_container(_manifest(tmp_path), target="org/x")
    return seen


def test_serve_waits_for_hours_by_default_not_thirty_minutes(tmp_path, monkeypatch):
    monkeypatch.delenv("TT_MODEL_READY_TIMEOUT", raising=False)
    monkeypatch.delenv("TT_KERNEL_READY_TIMEOUT", raising=False)
    seen = _serve_with_timeout_probe(tmp_path, monkeypatch, ready=True)
    assert seen["timeout_s"] == container.READY_TIMEOUT_S == 4 * 3600


def test_serve_honours_TT_MODEL_READY_TIMEOUT_in_the_wait_and_the_card(tmp_path, monkeypatch):
    """One figure, two consumers. The deadline and the 'did not report ready within ...'
    card used to be two separate 1800 literals; with an override they MUST agree."""
    monkeypatch.setenv("TT_MODEL_READY_TIMEOUT", "5400")
    with pytest.raises(container_cli.ContainerCliError) as e:
        _serve_with_timeout_probe(tmp_path, monkeypatch, ready=False)
    assert e.value.diagnosis["cause"].endswith("within 1 h 30 min")
    assert "still running" in e.value.diagnosis["detail"]


def test_a_bad_TT_MODEL_READY_TIMEOUT_fails_before_anything_is_started(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_MODEL_READY_TIMEOUT", "soon")
    monkeypatch.setattr(container, "running", lambda name=None: [])

    def boom(*a, **k):
        raise AssertionError(f"reached docker/weights with a bad timeout: {a}")

    monkeypatch.setattr(container, "run_checked", boom)
    monkeypatch.setattr(container, "ensure_mount_sources", boom)
    monkeypatch.setattr(container_cli, "ensure_weights", boom)
    with pytest.raises(container_cli.ContainerCliError, match="TT_MODEL_READY_TIMEOUT"):
        container_cli.serve_container(_manifest(tmp_path), target="org/x")


def test_detach_returns_without_watching_the_boot(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)

    def boom(*a, **k):
        raise AssertionError("wait_ready must not run under --detach")

    monkeypatch.setattr(container, "wait_ready", boom)
    container_cli.serve_container(_manifest(tmp_path), target="org/x", detach=True)
    out = capsys.readouterr().out
    assert "container started" in out
    assert "tt-model logs org/x -f" in out and "endpoint (once ready)" in out


def test_serve_walks_the_boot_landmarks_and_ends_on_a_ready_card(tmp_path, monkeypatch, capsys):
    """The log lines a real boot prints (see tests/fixtures/boot_logs) become named rows,
    and the ready line ends in the endpoint card -- never the raw log."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    lines = [
        "INFO 09-01 13:11:14 [__init__.py:237] Platform plugin tt is activated",
        "2026-09-01 13:11:41.906 | info | Device | Opening user mode device driver (x.cpp:1)",
        "(EngineCore pid=97) vllm_tt_plugin.worker - INFO - multidevice with 4 devices and grid (2, 2) is created",
        "(EngineCore pid=97) INFO 09-02 17:36:10 kv_cache_utils.py:1308] GPU KV cache size: 133,120 tokens",
        "(APIServer pid=1) INFO 09-02 17:37:39 api_server.py:500] Starting vLLM API server 0 on http://0.0.0.0:8000",
        "INFO:     Application startup complete.",
    ]

    def fake_wait(name, probe, timeout_s=1800, on_line=None, stalled=None):
        for ln in lines:
            on_line(ln)
            if probe in ln:
                return container.ReadyResult(True, False, lines[-5:], 42.0)
        return container.ReadyResult(False, False, lines, 42.0)

    monkeypatch.setattr(container, "wait_ready", fake_wait)
    # Hermetic: the free-port walk must not depend on what is listening on this box.
    monkeypatch.setattr(container, "port_is_free", lambda p: True)
    container_cli.serve_container(_manifest(tmp_path), target="org/x")
    out = capsys.readouterr().out
    assert "Tenstorrent device opened" in out and "4 chips · mesh (2, 2)" in out
    assert "KV cache configured" in out and "133,120 tokens" in out
    assert "org/x ready" in out
    assert "http://127.0.0.1:20000" in out and "tt-model stop org/x" in out
    assert "kv_cache_utils.py" not in out, "a raw log line reached the terminal"


def test_ready_card_suggests_a_check_that_actually_parses(capsys):
    """`tt-model check` takes a prompt, not a package id. The card used to print
    `tt-model check org/x "hello"`, which fails with "unexpected argument: hello"
    the moment a user pastes it."""
    console.console.print(container_cli._ready_card("org/x", "http://127.0.0.1:8000", "org/x"))
    out = capsys.readouterr().out
    assert 'tt-model check "hello"' in out
    assert 'tt-model check org/x' not in out
    assert "tt-model stop org/x" in out  # the target still belongs on stop/logs


def _dit_wire(tmp_path: Path) -> Path:
    """A `kind: tt-dit-server` wire manifest — a model served by its own ASGI app."""
    from test_tt_dit_server_kind import DIT_BASE

    m = ContainerManifest.model_validate(json.loads(json.dumps(DIT_BASE)))
    m.validate_semantics()
    wire = m.to_wire(image_tag="tt-model/my-diffusion-model:abc123",
                     tt_metal_version="0.72.1", tt_kernel_version="0.1.0")
    path = tmp_path / "tt_kernel_manifest.json"
    path.write_text(wire.to_json())
    return path


def test_a_non_chat_package_is_not_offered_a_chat_prompt(tmp_path, monkeypatch, capsys):
    """A tt-dit-server has no /v1/chat/completions, so the card must not end on
    `tt-model check "hello"`. Point at the package's own routes instead."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "port_is_free", lambda p: True)
    container_cli.serve_container(
        Manifest.from_json(_dit_wire(tmp_path).read_text()), target="you/my-diffusion-model"
    )
    out = capsys.readouterr().out
    assert "you/my-diffusion-model ready" in out
    assert "tt-model check" not in out
    assert "https://huggingface.co/you/my-diffusion-model" in out
    # The rows that are true for every kind stay.
    assert "/v1/models" in out and "/v1/health" in out


def test_a_chat_package_still_gets_the_check_row(tmp_path, monkeypatch, capsys):
    """The guard for the test above: the vLLM kinds are unchanged."""
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "port_is_free", lambda p: True)
    container_cli.serve_container(_manifest(tmp_path), target="org/x")
    out = capsys.readouterr().out
    assert 'tt-model check "hello"' in out
    # No routes row: a chat server's routes are the OpenAI ones, not a card to go read.
    # Scoped to this package -- an unrelated Hub URL (the weights warning) is not the card.
    assert "huggingface.co/org/x" not in out


# ------------------------------------------------------------------ stop


def _stub_stop(monkeypatch, reset="not_needed", left_out=(), also_reset=(), why=None,
               chips=(0,)):
    """``container.stop`` as the CLI sees it: a dirty stop that resets calls ``on_reset``
    first, with the chips the reset covers."""
    seen = {}
    monkeypatch.setattr(container, "is_running", lambda name: True)

    def fake(name, image=None, *, grace_s=container.STOP_TIMEOUT_S, on_reset=None):
        seen["grace_s"] = grace_s
        if reset in ("ran", "failed") and image and on_reset:
            on_reset(sorted({*chips, *also_reset}))
        return container.StopOutcome(reset == "not_needed", reset, tuple(left_out),
                                     tuple(also_reset), dict(why or {}))

    monkeypatch.setattr(container, "stop", fake)
    return seen


def test_stop_reports_a_clean_shutdown(tmp_path, monkeypatch, capfd):
    seen = _stub_stop(monkeypatch)
    container_cli.stop_container(_manifest(tmp_path))
    out = capfd.readouterr().out
    assert "stopped 1" in out and "clean shutdown" in out
    assert "mesh" not in out.lower()
    assert seen["grace_s"] == container.STOP_TIMEOUT_S


def test_stop_says_what_it_waits_for(tmp_path, monkeypatch, capfd):
    """#228: 2 min 43 s behind a bare spinner. The row says how long it waits for the exit."""
    _stub_stop(monkeypatch)
    container_cli.stop_container(_manifest(tmp_path))
    assert "waiting up to 2 min for it to exit" in capfd.readouterr().out


def test_a_server_that_never_became_ready_gets_a_short_grace_and_is_told_so(
        tmp_path, monkeypatch, capfd):
    """#228: a server stuck in boot never acts on SIGTERM; the full grace only delays the kill
    and the reset that follow anyway."""
    seen = _stub_stop(monkeypatch, "ran")
    monkeypatch.setattr(container, "reached_ready", lambda name, probe: False)
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capfd.readouterr().out.split())
    assert seen["grace_s"] == container.STOP_TIMEOUT_UNREADY_S
    assert ("never became ready, so it gets 15 s to exit. If it is still running then, it is "
            "killed and its chips are reset") in out
    assert "did not exit within 15 s: killed" in out


def test_a_server_that_never_became_ready_and_exits_in_time_is_not_promised_a_reset(
        tmp_path, monkeypatch, capfd):
    """p06t08: such a server exited on SIGTERM within the 15 s and no reset ran, yet the note
    had said its chips are then reset."""
    _stub_stop(monkeypatch, "not_needed")
    monkeypatch.setattr(container, "reached_ready", lambda name, probe: False)
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capfd.readouterr().out.split())
    assert "clean shutdown" in out and "resetting" not in out
    assert "its chips are then reset" not in out


def test_the_ready_probe_decides_the_grace(tmp_path, monkeypatch):
    asked = []
    _stub_stop(monkeypatch)
    monkeypatch.setattr(container, "reached_ready",
                        lambda name, probe: asked.append((name, probe)) or True)
    m = _manifest(tmp_path)
    container_cli.stop_container(m)
    assert asked == [(container.container_name(m, m.container.resolve_profile(None)),
                      container_cli.launcher_for(m.container.kind).ready_probe(m))]


def test_the_reset_is_its_own_row_naming_the_chips(tmp_path, monkeypatch, capfd):
    _stub_stop(monkeypatch, "ran", also_reset=(1, 2, 3))
    container_cli.stop_container(_manifest(tmp_path))
    out = capfd.readouterr().out
    assert "resetting chips 0, 1, 2, 3" in out and "tt-smi -r, usually under a minute" in out
    assert "did not exit within 2 min: killed" in out


def test_a_scoped_reset_warns_that_a_mesh_spanning_the_chips_it_left_out_can_fail(
        tmp_path, monkeypatch, capsys):
    """On a QuietBox 2, after a dirty stop reset only chips 2,3, the next 4-chip mesh failed to
    bring up its fabric (once a hang, once a router-sync timeout) until every chip was reset."""
    _stub_stop(monkeypatch, "ran", left_out=(0, 1))
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capsys.readouterr().out.split())
    assert "chip(s) 0, 1 were not reset" in out
    assert "reset every chip" in out


def test_chips_left_out_name_why_and_the_exact_command(tmp_path, monkeypatch, capsys):
    """#228: "in use, or not provably free" left the user guessing which, and `tt-smi -r` is
    not on every host. Say why per chip, and print the reset tt-model itself runs."""
    _stub_stop(monkeypatch, "ran", left_out=(1, 2, 3), why={
        1: "a container claims it", 2: "needs root", 3: "needs root"})
    m = _manifest(tmp_path)
    container_cli.stop_container(m)
    out = capsys.readouterr().out
    flat = " ".join(out.split())
    assert "(chip 1: a container claims it; chips 2, 3: needs root)" in flat
    command = container.reset_command(container.image_ref(m))
    assert any(line.strip() == command for line in out.splitlines()), out


def test_a_widened_reset_names_the_chips_it_also_reset(tmp_path, monkeypatch, capsys):
    _stub_stop(monkeypatch, "ran", left_out=(1,), also_reset=(0,), chips=(2,))
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capsys.readouterr().out.split())
    assert "also reset chip(s) 0: nothing holds them" in out
    assert "chip(s) 1 were not reset" in out


def test_a_reset_that_ran_is_reported_without_promising_the_next_boot_is_safe(
        tmp_path, monkeypatch, capsys):
    """#107: even a tt-smi -r that returned success is NOT a guarantee — a force-kill can
    leave the device wedged until a host reboot. Say the reset ran, name the symptom + the
    real remedy, and never say 'the next boot is safe'."""
    _stub_stop(monkeypatch, "ran")
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capsys.readouterr().out.split())  # console wraps; compare unwrapped
    assert "the next boot is safe" not in out
    assert "tt-smi -r ran" in out
    assert "could only pin" in out and "reboot" in out and "issue #107" in out


def test_a_failed_reset_says_the_mesh_is_still_dirty_and_to_reboot(tmp_path, monkeypatch, capfd):
    """The old code reported a failed reset exactly like a successful one. If tt-smi -r did
    NOT complete, the mesh is definitely still dirty — say reboot, not 'a reset was attempted'."""
    _stub_stop(monkeypatch, "failed")
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capfd.readouterr().out.split())  # console wraps; compare unwrapped
    assert "✗ resetting chip 0 did not complete" in out
    assert "did not complete" in out and "still dirty" in out
    assert "Reboot the HOST" in out
    assert "the next boot is safe" not in out


def test_a_skipped_reset_does_not_claim_a_reset_was_attempted(tmp_path, monkeypatch, capfd):
    """When a sibling reclaimed the chips the reset is deliberately NOT run. The old message
    said 'a reset was attempted with tt-smi' — false. Say it was skipped and why."""
    _stub_stop(monkeypatch, "skipped")
    container_cli.stop_container(_manifest(tmp_path))
    out = " ".join(capfd.readouterr().out.split())  # console wraps; compare unwrapped
    assert "NOT reset" in out and "another container" in out
    assert "attempted" not in out.lower()
    assert "✓ resetting" not in out and "reset skipped" in out
    assert "the next boot is safe" not in out


def test_stopping_nothing_says_so_rather_than_failing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(container, "is_running", lambda name: False)
    container_cli.stop_container(_manifest(tmp_path))
    assert "nothing running" in capsys.readouterr().out


# ------------------------------------------------------------------ logs / profiles


def test_logs_without_a_running_container_says_how_to_start_one(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "is_running", lambda name: False)
    with pytest.raises(container_cli.ContainerCliError, match="tt-model serve"):
        container_cli.logs_container(_manifest(tmp_path))


TWO_PROFILES = json.loads(json.dumps(BASE))["serve_profiles"] + [
    {"name": "p150x2", "hardware": "p150x2", "mesh_device": "P150x2", "max_num_seqs": 8}]


def _two_containers(tmp_path, monkeypatch, *, running: set):
    """A package with two profiles; `docker ps --all` lists BOTH containers (one exited,
    one running), `docker inspect` knows which is actually up."""
    m = _manifest(tmp_path, serve_profiles=TWO_PROFILES, default_profile="p150x2")
    both = ["tt-model-my-model-p150x4", "tt-model-my-model-p150x2"]
    monkeypatch.setattr(container, "running",
                        lambda name=None: [{"name": n} for n in both if not name or name in n])
    monkeypatch.setattr(container, "is_running", lambda name: name in running)
    return m


def test_logs_without_profile_picks_the_running_default_over_an_exited_first_profile(
        tmp_path, monkeypatch):
    """p150x4 is declared first but EXITED; p150x2 is the default and RUNNING. `docker ps
    --all` lists both, so iterating declaration order used to tail the dead one."""
    m = _two_containers(tmp_path, monkeypatch, running={"tt-model-my-model-p150x2"})
    asked = []
    monkeypatch.setattr(container, "logs", lambda name, follow=False: asked.append(name) or 0)
    container_cli.logs_container(m)
    assert asked == ["tt-model-my-model-p150x2"]


def test_logs_without_profile_prefers_the_default_when_both_run(tmp_path, monkeypatch):
    m = _two_containers(tmp_path, monkeypatch,
                        running={"tt-model-my-model-p150x4", "tt-model-my-model-p150x2"})
    asked = []
    monkeypatch.setattr(container, "logs", lambda name, follow=False: asked.append(name) or 0)
    container_cli.logs_container(m)
    assert asked == ["tt-model-my-model-p150x2"]


def test_stop_without_profile_stops_only_what_is_running_and_says_so(
        tmp_path, monkeypatch, capsys):
    m = _two_containers(tmp_path, monkeypatch, running={"tt-model-my-model-p150x2"})
    stopped = []
    monkeypatch.setattr(container, "stop", lambda name, image=None, **kw:
                        stopped.append(name) or container.StopOutcome(True))
    container_cli.stop_container(m)
    assert stopped == ["tt-model-my-model-p150x2"]
    assert "stopped 1" in capsys.readouterr().out


def test_stop_with_only_exited_containers_reports_nothing_running(tmp_path, monkeypatch, capsys):
    m = _two_containers(tmp_path, monkeypatch, running=set())
    monkeypatch.setattr(container, "stop",
                        lambda name, image=None, **kw: pytest.fail(f"stopped exited {name}"))
    container_cli.stop_container(m)
    assert "nothing running" in capsys.readouterr().out


def test_profiles_marks_the_default(tmp_path, monkeypatch, capsys):
    m = _manifest(tmp_path, serve_profiles=TWO_PROFILES, default_profile="p150x4")
    container_cli.list_containers(m)
    out = capsys.readouterr().out
    assert "p150x4" in out and "default" in out and "p150x2" in out


# ------------------------------------------------------------------ push


def _staged(tmp_path, *, hub_hosted=True, with_layout=True, repo="raahem/qwen",
            card=None) -> Path:
    """A staged package directory as `package --container` would leave it."""
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    if not hub_hosted:
        raw["image"] = {"registry": "ghcr.io/tenstorrent"}
    if card is not None:
        raw["card"] = card
    m = ContainerManifest.model_validate(raw)
    wire = m.to_wire(image_tag="tt-model/my-model:abc123", tt_metal_version="0.72.1",
                     tt_kernel_version="0.1.0", built={"repo": repo})
    out = tmp_path / "build" / "my-model"
    (out / "code").mkdir(parents=True, exist_ok=True)
    (out / "tt_kernel_manifest.json").write_text(wire.to_json())
    (out / "README.md").write_text("# card\n")
    blobs = out / "image" / "blobs" / "sha256"
    blobs.mkdir(parents=True, exist_ok=True)
    if with_layout:
        (out / "image" / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    (blobs / ("aa" * 8)).write_text("layer" * 100)
    return out


def test_a_staged_directory_is_recognised_as_a_container_package(tmp_path):
    assert container_cli.is_package_dir(_staged(tmp_path)) is not None
    assert container_cli.is_package_dir(tmp_path) is None


def test_push_uploads_the_whole_directory_with_the_large_folder_uploader(tmp_path, monkeypatch):
    """upload_large_folder, not upload_folder: image/ is multi-GB and must resume."""
    from tt_kernel import hub

    seen = {}
    monkeypatch.setattr(hub, "push_large_folder",
                        lambda repo_id, folder, **k: seen.update(repo=repo_id, folder=folder))
    out = _staged(tmp_path)
    container_cli.push_container(str(out), container_cli.is_package_dir(out), "raahem/qwen")
    assert seen["repo"] == "raahem/qwen"
    assert Path(seen["folder"]) == out


def test_repoint_card_quickstart_swaps_the_command_lines_not_prose(tmp_path):
    """#109: the Quickstart command lines name the repo — all four, both the `tt` CLI pair and
    the `tt-model` pair — and get repointed; prose that merely mentions a repo does not."""
    card = ("# my-model\n\n## Quickstart\n\n```bash\n"
            "tt model pull authored/x\n"
            "tt serve authored/x\n```\n\n```bash\n"
            "tt-model pull  authored/x --with-weights\n"
            "tt-model serve authored/x\n```\n"
            "some prose mentioning authored/x that must NOT change.\n")
    readme = tmp_path / "README.md"
    readme.write_text(card)
    assert container_cli._repoint_card_quickstart(readme, "override/y") is True
    out = readme.read_text()
    assert "tt model pull override/y" in out
    assert "tt serve override/y" in out
    assert "tt-model pull  override/y --with-weights" in out
    assert "tt-model serve override/y" in out
    assert "prose mentioning authored/x" in out              # prose is left untouched
    # idempotent: repointing to the repo already on the lines writes nothing.
    assert container_cli._repoint_card_quickstart(readme, "override/y") is False


def test_repoint_swaps_the_inline_tt_model_line_but_not_author_prose(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "Without tt-cli: `tt-model serve authored/x`.\n"
        "See also `tt-model serve other/model` for the large variant.\n")
    assert container_cli._repoint_card_quickstart(readme, "pushed/x") is True
    out = readme.read_text()
    assert "Without tt-cli: `tt-model serve pushed/x`." in out
    assert "`tt-model serve other/model` for the large variant" in out
    assert container_cli._repoint_card_quickstart(readme, "pushed/x") is False


def test_repoint_is_anchored_on_the_command_so_repeated_pushes_stay_correct(tmp_path):
    """@anirudTT's catch: the fix must not anchor on the OLD repo, which never moves in the
    manifest. package for canonical, push --repo a/x, then a plain push back to canonical must
    restore canonical on the card — and a second redirect must leave no trace of the first."""
    readme = tmp_path / "README.md"
    readme.write_text("## Quickstart\n```bash\ntt-model serve canonical/m\n```\n")

    assert container_cli._repoint_card_quickstart(readme, "a/m") is True
    assert "tt-model serve a/m" in readme.read_text()
    # a plain push back to the canonical repo must repoint back — the bug was this no-op'd,
    # publishing someone else's repo name onto the canonical repo's card.
    assert container_cli._repoint_card_quickstart(readme, "canonical/m") is True
    assert "tt-model serve canonical/m" in readme.read_text()
    assert "a/m" not in readme.read_text()
    # a/m -> b/m: no trace of a/m survives.
    container_cli._repoint_card_quickstart(readme, "a/m")
    assert container_cli._repoint_card_quickstart(readme, "b/m") is True
    out = readme.read_text()
    assert "tt-model serve b/m" in out and "a/m" not in out


def test_repoint_does_not_touch_a_prose_command_naming_a_different_model(tmp_path):
    """A bare word after `tt serve` is not a repo; and an author's related-model command in
    prose keeps its own repo — the swap requires a `namespace/name` on a generated line."""
    readme = tmp_path / "README.md"
    readme.write_text(
        "## Quickstart\n```bash\ntt serve authored/x\n```\n"
        "tt serve is the fast path.\n")                       # not a repo -> untouched
    assert container_cli._repoint_card_quickstart(readme, "pushed/x") is True
    out = readme.read_text()
    assert "tt serve pushed/x" in out
    assert "tt serve is the fast path." in out                # the prose line is unchanged


def test_push_container_repoints_the_card_when_repo_is_overridden(tmp_path, monkeypatch):
    """A `push --repo <other>` must publish a card whose quickstart names <other>, not the
    repo the package was built for — otherwise the published card 404s (#109)."""
    monkeypatch.setattr(hub, "push_large_folder", lambda *a, **k: None)
    out = _staged(tmp_path, repo="tenstorrent/devstral")      # built.repo == what the card used
    (out / "README.md").write_text(
        "## Quickstart\n```bash\ntt model pull tenstorrent/devstral\n```\n```bash\n"
        "tt-model pull  tenstorrent/devstral --with-weights\n"
        "tt-model serve tenstorrent/devstral\n```\n")
    container_cli.push_container(str(out), container_cli.is_package_dir(out), "anirud/devstral")
    card = (out / "README.md").read_text()
    assert "tt-model serve anirud/devstral" in card
    assert "tt model pull anirud/devstral" in card
    assert "tenstorrent/devstral" not in card                # the stale repo is gone


def test_a_rendered_card_repoints_cleanly_end_to_end(tmp_path):
    """Guards format drift: the anchors _repoint_card_quickstart matches must track what
    render_model_card actually emits. Render a real card, repoint it, check every command."""
    from tt_kernel import build

    raw = json.loads(json.dumps(BASE))
    raw["repo"] = "authored/model"
    m = ContainerManifest.model_validate(raw)
    m.validate_semantics()
    readme = tmp_path / "README.md"
    readme.write_text(build.render_model_card(m, {"repo": m.repo, "tt_metal": {}}))
    assert "`tt-model serve authored/model`" in readme.read_text()  # sanity: rendered as authored
    assert container_cli._repoint_card_quickstart(readme, "pushed/model") is True
    out = readme.read_text()
    assert "tt serve pushed/model" in out
    assert "Without tt-cli: `tt-model serve pushed/model`." in out
    # No generated Quickstart COMMAND still names the authored repo (prose lede may).
    assert "pull  authored/model" not in out and "serve authored/model" not in out


def test_push_refuses_a_directory_whose_image_is_not_an_oci_layout(tmp_path, monkeypatch):
    out = _staged(tmp_path, with_layout=False)
    with pytest.raises(container_cli.ContainerCliError, match="not an OCI layout"):
        container_cli.push_container(str(out), container_cli.is_package_dir(out), "r/x")


def test_a_registry_hosted_package_pushes_only_the_pointer(tmp_path, monkeypatch, capsys):
    from tt_kernel import hub

    monkeypatch.setattr(hub, "push_large_folder", lambda *a, **k: None)
    out = _staged(tmp_path, hub_hosted=False, with_layout=False)
    container_cli.push_container(str(out), container_cli.is_package_dir(out), "r/x")
    assert "carries only a pointer" in capsys.readouterr().out


def test_push_takes_the_repo_from_the_manifest(tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setattr(container_cli, "push_container",
                        lambda d, m, r: calls.update(dir=d, repo=r))
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, repo="raahem/qwen"))])
    assert res.exit_code == 0, res.output
    assert calls["repo"] == "raahem/qwen"


def test_an_explicit_repo_overrides_the_manifest(tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setattr(container_cli, "push_container",
                        lambda d, m, r: calls.update(repo=r))
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path)), "--repo", "other/name"])
    assert res.exit_code == 0, res.output
    assert calls["repo"] == "other/name"


def test_visibility_is_still_tri_state_for_a_container_push(tmp_path, monkeypatch):
    """A push must never publish a private repo by omission — same rule as v4/v5."""
    seen = {}
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_repo",
                        lambda repo_id, private, **k: seen.update(private=private))
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    runner.invoke(cli.app, ["push", str(_staged(tmp_path))])
    assert seen["private"] is None            # said nothing -> change nothing
    runner.invoke(cli.app, ["push", str(_staged(tmp_path)), "--private"])
    assert seen["private"] is True



def test_publish_lists_a_container_package_after_the_upload(tmp_path, monkeypatch):
    """--publish tags the catalog AFTER the bytes land, not before."""
    order = []
    monkeypatch.setattr(container_cli, "push_container",
                        lambda *a, **k: order.append("upload"))
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: order.append(("list", repo_id, listed)))

    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, repo="raahem/qwen",
                                                       card=_COMPLETE)),
                                  "--public", "--publish"])
    assert res.exit_code == 0, res.output
    assert order == ["upload", ("list", "raahem/qwen", True)]


def test_a_container_push_without_publish_lists_nothing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)   # not previously listed
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: calls.append(repo_id))

    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path))])
    assert res.exit_code == 0, res.output
    assert calls == []


def test_a_plain_push_preserves_an_existing_catalog_listing(tmp_path, monkeypatch):
    """#96: `push` re-uploads a model card whose tag set is computed from the manifest alone
    (no catalog tag), overwriting the frontmatter. A repo that was already listed must NOT be
    silently delisted by a card-only re-push — only `tt-model unpublish` removes a listing."""
    calls = []
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: True)    # already in the catalog
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: calls.append((repo_id, listed)))

    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_COMPLETE))])   # no --publish
    assert res.exit_code == 0, res.output
    assert calls == [("raahem/qwen", True)], calls   # listing restored, not dropped
    assert "kept" in res.output and "catalog" in res.output


def test_push_private_on_a_listed_repo_delists_it_not_restores(tmp_path, monkeypatch):
    """A catalog listing implies a PUBLIC repo. `push --private` on an already-listed repo must
    make it private AND remove the listing — never restore the tag onto a now-private repo,
    which would leave a private repo advertised in the public catalog (found in review of #97)."""
    calls = []
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)     # flips to private
    monkeypatch.setattr(hub, "is_listed", lambda r: True)             # was listed (public)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: calls.append((repo_id, listed)))

    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path)), "--private"])
    assert res.exit_code == 0, res.output
    assert calls == [("raahem/qwen", False)], calls   # DELISTED, not restored to listed=True
    assert "made" in res.output and "private" in res.output and "catalog" in res.output


def test_is_listed_reads_the_live_catalog_tag(monkeypatch):
    from tt_kernel import TT_MODEL_CATALOG_TAG

    class _Info:
        def __init__(self, tags): self.tags = tags

    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {
        "model_info": staticmethod(lambda r: _Info(["blackhole", TT_MODEL_CATALOG_TAG]))})())
    assert hub.is_listed("you/x") is True
    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {
        "model_info": staticmethod(lambda r: _Info(["blackhole"]))})())
    assert hub.is_listed("you/x") is False
    # total: any failure (absent repo, offline, gated) reports "not listed"
    def boom(r): raise RuntimeError("404")
    monkeypatch.setattr(hub, "_api", lambda: type("A", (), {"model_info": staticmethod(boom)})())
    assert hub.is_listed("you/x") is False


def test_publish_with_private_is_a_conflict(tmp_path, monkeypatch):
    """--publish implies public; combining it with --private is a contradiction, refused before
    anything is uploaded."""
    calls = []
    monkeypatch.setattr(container_cli, "push_container",
                        lambda *a, **k: calls.append("upload"))
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)

    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path)), "--private", "--publish"])
    assert res.exit_code == 1
    assert "--public" in res.output  # the message explains publish is public
    assert calls == []  # nothing was uploaded


def test_publish_alone_implies_public_and_lists(tmp_path, monkeypatch):
    """--publish on its own needs no separate --public: it makes the repo public (private=False
    into _ensure_repo) and lists it. No two-flag dance."""
    seen = {"ensure_private": "unset", "order": []}
    monkeypatch.setattr(container_cli, "push_container",
                        lambda *a, **k: seen["order"].append("upload"))
    monkeypatch.setattr(cli, "_ensure_repo",
                        lambda repo_id, private: seen.update(ensure_private=private))
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: seen["order"].append(("list", repo_id, listed)))

    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, repo="raahem/qwen",
                                                       card=_COMPLETE)), "--publish"])
    assert res.exit_code == 0, res.output
    assert seen["ensure_private"] is False  # --publish forced public
    assert seen["order"] == ["upload", ("list", "raahem/qwen", True)]  # listed after the upload


def test_a_failed_listing_does_not_read_as_a_failed_push(tmp_path, monkeypatch):
    """The image is already on the Hub; report the leftover step, do not fail the push."""
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: None)
    monkeypatch.setattr(hub, "is_listed", lambda r: False)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)

    def boom(repo_id, listed):
        raise RuntimeError("hub said no")

    monkeypatch.setattr(hub, "set_catalog_listing", boom)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, repo="raahem/qwen",
                                                       card=_COMPLETE)),
                                  "--public", "--publish"])
    assert res.exit_code == 0, res.output
    assert "tt-model publish raahem/qwen" in res.output


def test_a_plain_repo_id_still_goes_down_the_v5_path():
    """The dispatch is on "is this a package directory", so a repo id must not match."""
    res = runner.invoke(cli.app, ["push", "org/name"])
    assert "container" not in res.output.lower() or res.exit_code != 0


def _req(name, ok, detail="", fix="fix it"):
    return container.Requirement(name, ok, detail, fix)





def test_pull_preflights_without_requiring_a_card(tmp_path, monkeypatch):
    """pull only moves bytes."""
    seen = {}
    monkeypatch.setattr(container, "preflight",
                        lambda **k: seen.update(k) or [_req("docker", True, "29.5.3")])
    monkeypatch.setattr(container, "image_present", lambda ref: True)
    monkeypatch.setattr(container_cli, "_download_weights", lambda r, **kw: Path("/w"))
    container_cli.pull_container("org/x", None, _manifest(tmp_path), no_weights=True)
    assert seen == {"need_devices": False}


# ------------------------------------------------------------------ missing image


def test_serve_reloads_the_image_from_the_staged_layout_when_docker_lost_it(
        tmp_path, monkeypatch):
    """`docker image prune` between package and serve is ordinary. Reloading from the
    sibling image/ beats failing on a Docker Hub pull for a local-only tag."""
    from tt_kernel import oci

    loaded, ran = [], []
    monkeypatch.setattr(container, "preflight", lambda **k: [])
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(oci, "load", lambda src, expect_tag=None: loaded.append(src))

    staged = tmp_path / "staged"
    (staged / "image").mkdir(parents=True)
    (staged / "image" / "oci-layout").write_text("{}")
    container_cli.serve_container(_manifest(tmp_path), source=staged)
    assert loaded == [staged / "image"]
    assert ran and ran[0][:2] == ["docker", "run"]


def test_a_missing_image_with_no_layout_names_all_three_remedies(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "preflight", lambda **k: [])
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    monkeypatch.setattr(container, "running", lambda name=None: [])
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path), source=tmp_path / "nope")
    msg = str(e.value)
    assert "is not loaded in docker" in msg
    assert "tt-model pull" in msg and "tt-model package" in msg


def test_print_does_not_require_the_image_to_be_loaded(tmp_path, monkeypatch):
    """--print must work on a machine that has never pulled anything."""
    monkeypatch.setattr(container, "loaded_digest",
                        lambda ref: pytest.fail("must not be checked for --print"))
    container_cli.serve_container(_manifest(tmp_path), print_only=True)


# ------------------------------------------------------------------ --port


def _argv_of(monkeypatch, **kw):
    ran = []
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    return ran, kw


def test_port_moves_the_publish_mapping_and_the_server_together(tmp_path, monkeypatch):
    """The whole reason this is a flag: the port lives in TWO places, and a passthrough
    argument can only move one of them."""
    ran, _ = _argv_of(monkeypatch)
    container_cli.serve_container(_manifest(tmp_path), port=8001)
    argv = ran[0]
    assert argv[argv.index("--publish") + 1] == "8001:8001"
    assert argv[argv.index("--port") + 1] == "8001"
    assert "8000" not in argv


def test_without_the_flag_the_default_is_20000_not_the_manifest_port(tmp_path, monkeypatch):
    """The fixture's manifest says `port: 8000` (what authors write, and what the image's
    own CMD binds under bare docker). Under tt-model that must NOT seed the choice: 8000
    is the port that collides on a shared box, so no --port means 20000."""
    ran, _ = _argv_of(monkeypatch)
    # Hermetic: the free-port walk must not make this depend on what happens to be
    # listening on the machine running the tests.
    monkeypatch.setattr(container, "port_is_free", lambda p: True)
    container_cli.serve_container(_manifest(tmp_path))
    argv = ran[0]
    assert argv[argv.index("--publish") + 1] == "20000:20000"
    assert argv[argv.index("--port") + 1] == "20000"
    assert "8000" not in argv


def test_the_two_ports_can_never_diverge(tmp_path, monkeypatch):
    """Both are derived from one overridden value, so they must always agree."""
    for p in (8000, 8001, 9999):
        ran, _ = _argv_of(monkeypatch)
        container_cli.serve_container(_manifest(tmp_path), port=p)
        argv = ran[0]
        published = argv[argv.index("--publish") + 1]
        assert published == f"{p}:{p}"
        assert argv[argv.index("--port") + 1] == str(p)


def test_a_passed_through_port_is_refused_with_the_flag_that_works(tmp_path):
    """Silently unreachable otherwise: the server moves, the mapping does not."""
    for bad in (["--port", "8001"], ["--port=8001"]):
        with pytest.raises(container_cli.ContainerCliError, match="must come before the target"):
            container_cli.serve_container(_manifest(tmp_path), extra_args=bad)


def test_other_passthrough_args_are_still_allowed(tmp_path, monkeypatch):
    ran, _ = _argv_of(monkeypatch)
    container_cli.serve_container(_manifest(tmp_path), extra_args=["--disable-log-stats"])
    assert "--disable-log-stats" in ran[0]


def test_the_endpoint_hint_reports_the_overridden_port(tmp_path, monkeypatch, capsys):
    _argv_of(monkeypatch)
    container_cli.serve_container(_manifest(tmp_path), port=8001)
    assert "127.0.0.1:8001" in capsys.readouterr().out


def test_a_busy_default_port_walks_upward_in_both_places(tmp_path, monkeypatch, capsys):
    """No --port and 20000 is taken: increment past it (the Next.js behavior), keeping
    --publish and the server's --port in lockstep — and say so. The walk starts at
    20000 even though the manifest says 8000."""
    ran, _ = _argv_of(monkeypatch)
    monkeypatch.setattr(container, "port_is_free", lambda p: p != 20000)
    container_cli.serve_container(_manifest(tmp_path))
    argv = ran[0]
    assert argv[argv.index("--publish") + 1] == "20001:20001"
    assert argv[argv.index("--port") + 1] == "20001"
    out = capsys.readouterr().out
    assert "20000 is in use" in out
    assert "127.0.0.1:20001" in out  # the endpoint hint follows the walked port


def test_an_explicit_port_is_never_walked(tmp_path, monkeypatch):
    """--port means exactly that port: a busy one fails loudly (docker's "already
    allocated") rather than silently serving somewhere the user did not ask for."""
    ran, _ = _argv_of(monkeypatch)
    monkeypatch.setattr(container, "port_is_free", lambda p: False)
    container_cli.serve_container(_manifest(tmp_path), port=8000)
    argv = ran[0]
    assert argv[argv.index("--publish") + 1] == "8000:8000"
    assert argv[argv.index("--port") + 1] == "8000"


def test_print_never_scans_ports(tmp_path, monkeypatch):
    """--print composes a deterministic command anywhere; the free-port walk would make
    its output depend on what happens to be listening."""
    monkeypatch.setattr(container, "port_is_free",
                        lambda p: pytest.fail("--print must not probe ports"))
    container_cli.serve_container(_manifest(tmp_path), print_only=True)


def test_print_shows_the_port_a_real_run_starts_from(tmp_path, monkeypatch, capsys):
    """The manifest says `port: 8000`. A real run ignores that and starts at 20000, so
    the printed command must too -- otherwise `--print` shows a command that a plain
    `tt-model serve` would never execute (and one that collides on a shared box)."""
    monkeypatch.setattr(container, "port_is_free",
                        lambda p: pytest.fail("--print must not probe ports"))
    out = _printed(tmp_path, monkeypatch, capsys)
    argv = shlex.split(out)
    assert argv[argv.index("--publish") + 1] == "20000:20000"
    assert argv[argv.index("--port") + 1] == "20000"
    assert "8000" not in argv


def test_the_cli_accepts_port_before_the_target(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: _manifest(tmp_path))
    monkeypatch.setattr(container_cli, "serve_container",
                        lambda m, **k: seen.update(k))
    res = runner.invoke(cli.app, ["serve", "--port", "8123", "org/x"])
    assert res.exit_code == 0, res.output
    assert seen["port"] == 8123


# ------------------------------------------------------------------ authored vs published


def _authored(tmp_path):
    import yaml
    raw = json.loads(json.dumps(BASE))
    p = tmp_path / "tt-model.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_serving_the_authored_yaml_explains_the_lifecycle(tmp_path):
    """Without this it falls through to the Hub path and reports "Repo id must be in the
    form 'namespace/repo_name'" about a filesystem path."""
    res = runner.invoke(cli.app, ["serve", str(_authored(tmp_path)), "--print"])
    assert res.exit_code != 0
    flat = " ".join(res.output.split())
    assert "AUTHORING manifest" in flat
    assert "tt-model package --container" in flat
    assert "tt_kernel_manifest.json" in flat


def test_stop_on_the_authored_yaml_explains_it_too(tmp_path):
    res = runner.invoke(cli.app, ["stop", str(_authored(tmp_path))])
    assert res.exit_code != 0
    assert "AUTHORING manifest" in " ".join(res.output.split())


def test_the_published_manifest_is_not_mistaken_for_an_authored_one(tmp_path):
    """The wire manifest is JSON, so it must never trip the hint."""
    assert container_cli.authored_manifest_hint(str(_wire(tmp_path))) is None


def test_an_unrelated_yaml_is_not_claimed(tmp_path):
    p = tmp_path / "docker-compose.yaml"
    p.write_text("services:\n  web:\n    image: nginx\n")
    assert container_cli.authored_manifest_hint(str(p)) is None


def test_a_repo_id_is_not_treated_as_a_path():
    assert container_cli.authored_manifest_hint("org/name") is None


# ------------------------------------------------------------------ leftover containers
#
# `docker run` creates the container BEFORE it binds ports, so a failed start — a busy
# port, most often — leaves one in "Created" holding the name. Refusing on that made the
# obvious retry impossible, and the refusal pointed at `tt-model stop <manifest.name>`,
# which is not a valid target.


def test_a_stopped_leftover_is_cleared_so_the_retry_works(tmp_path, monkeypatch):
    ran, removed = [], []
    monkeypatch.setattr(container, "is_running", lambda n: False)
    monkeypatch.setattr(container, "container_exists", lambda n: not removed)
    monkeypatch.setattr(container, "remove", lambda n, force=False: removed.append(n))
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    container_cli.serve_container(_manifest(tmp_path))
    assert removed and ran


def test_a_running_container_is_still_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "is_running", lambda n: True)
    with pytest.raises(container_cli.ContainerCliError, match="already running"):
        container_cli.serve_container(_manifest(tmp_path))


def test_the_refusal_names_a_TARGET_that_actually_works(tmp_path, monkeypatch):
    """It used to print `tt-model stop <manifest.name>`, which is neither a path nor a
    pulled repo id — following it produced "is not a pulled container package"."""
    monkeypatch.setattr(container, "is_running", lambda n: True)
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path), target="/path/to/manifest.json")
    assert "tt-model stop /path/to/manifest.json" in str(e.value)


def test_a_failed_start_removes_the_half_created_container(tmp_path, monkeypatch):
    """Otherwise the next attempt fails on the name instead of the real cause."""
    removed = []
    monkeypatch.setattr(container, "is_running", lambda n: False)
    monkeypatch.setattr(container, "container_exists", lambda n: True)
    monkeypatch.setattr(container, "remove", lambda n, force=False: removed.append(n))
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)

    def boom(argv, **kw):
        raise container.ContainerError("failed to bind host port 0.0.0.0:7000/tcp")

    monkeypatch.setattr(container, "run_checked", boom)
    with pytest.raises(container.ContainerError, match="bind host port"):
        container_cli.serve_container(_manifest(tmp_path))
    assert removed, "a failed start must not leave the name held"

def test_logs_points_at_a_usable_target(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "running", lambda name=None: [])
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.logs_container(_manifest(tmp_path), target="org/x")
    assert "tt-model serve org/x" in str(e.value)


def test_is_running_distinguishes_created_from_up(monkeypatch):
    """"Created" and "Exited (1)" both mean not running; only the state field says so."""
    seen = {}

    class R:
        def __init__(self, out, rc=0):
            self.stdout, self.returncode = out, rc

    def fake(argv, **kw):
        seen["argv"] = argv
        return R("false\n")

    monkeypatch.setattr(container, "_run", fake)
    assert container.is_running("c") is False
    assert "{{.State.Running}}" in seen["argv"]


# ------------------------------------------------------------------ rm
#
# `tt-model rm` predates the container path: a container entry has no build_key, so it
# fell into the vLLM branch, found no bundle_path, dropped the index entry and reported
# "bundle folder was already gone" — leaving ~10 GB of image and the caches on disk.


def _pulled(tmp_path, monkeypatch, repo="org/x"):
    """A pulled container package, with tt-model's cache rooted in tmp_path."""
    from tt_kernel import localdb

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))
    m = _manifest(tmp_path)
    d = container_cli.pull_dir(repo)
    d.mkdir(parents=True, exist_ok=True)
    (d / "tt_kernel_manifest.json").write_text(m.to_json())
    localdb.record(repo, {"repo_id": repo, "container": True,
                          "image": container.image_ref(m)})
    cache = container.model_cache_dir(m)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "kernels").write_text("x" * 100)
    # A real boot leaves BOTH caches under one parent. Creating only the kernel one here is
    # what hid the orphaned-weights bug: every rm test looked clean without it.
    weights = container.model_weight_cache_dir(m)
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "converted.bin").write_text("w" * 100)
    return m, d, cache


def test_rm_removes_image_pulled_dir_index_and_cache(tmp_path, monkeypatch):
    from tt_kernel import localdb

    removed_images = []
    m, d, cache = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container, "remove_image", lambda ref: removed_images.append(ref))

    container_cli.remove_container("org/x", m)

    assert removed_images == [container.image_ref(m)]
    assert not d.exists()
    assert not cache.exists()
    assert localdb.get("org/x") is None


def test_rm_stops_and_removes_any_container(tmp_path, monkeypatch):
    gone = []
    m, _, _ = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: True)
    monkeypatch.setattr(container, "remove", lambda n, force=False: gone.append(n))
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    container_cli.remove_container("org/x", m)
    assert gone == ["tt-model-my-model-p150x4"]


def test_rm_keeps_weights_by_default(tmp_path, monkeypatch, capsys):
    """Weights are shared with everything else on the host and are a pointer, not part of
    the package. Nobody means "re-download 57 GB" by "remove this model"."""
    m, _, _ = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    purged = []
    monkeypatch.setattr(container_cli, "_purge_hf", lambda r, w: purged.append(r))
    container_cli.remove_container("org/x", m)
    assert purged == ["org/x"]                       # the package snapshot, not the weights
    out = " ".join(capsys.readouterr().out.split())
    assert "weights kept" in out and "--include-weights" in out


def test_the_package_snapshot_is_purged_so_a_repull_really_downloads(tmp_path, monkeypatch):
    """Left behind, a re-pull reuses the cached blobs and never exercises the download —
    exactly what someone resetting to test the path is trying to avoid."""
    m, _, _ = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    purged = []
    monkeypatch.setattr(container_cli, "_purge_hf", lambda r, w: purged.append(r))
    container_cli.remove_container("org/x", m)
    assert "org/x" in purged


def test_include_weights_purges_them_too(tmp_path, monkeypatch):
    m, _, _ = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    purged = []
    monkeypatch.setattr(container_cli, "_purge_hf", lambda r, w: purged.append(r))
    container_cli.remove_container("org/x", m, include_weights=True)
    assert purged == ["org/x", "org/Weights-7B"]


XET_HASH = "ab" * 32


def test_include_weights_purges_auxiliary_weights_too(tmp_path, monkeypatch):
    m = _manifest(
        tmp_path,
        auxiliary_weights=[
            {"repo": "org/drafter", "revision": "draft-pin"},
            "org/adapter",
        ],
    )
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    purged = []
    monkeypatch.setattr(container_cli, "_purge_hf", lambda r, w: purged.append(r))

    container_cli.remove_container("org/x", m, include_weights=True)

    assert purged == ["org/x", "org/Weights-7B", "org/drafter", "org/adapter"]


def _cached_repo(cache, repo_id, *, shared=False):
    """A cached repo with one file; `shared` puts its blob in the hub's shared store, as a Xet download does."""
    from huggingface_hub.utils import _shared_blobs as sb

    repo = cache / ("models--" + repo_id.replace("/", "--"))
    commit = hashlib.sha1(repo_id.encode()).hexdigest()
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    (repo / "blobs").mkdir()
    blob = repo / "blobs" / ("etag-" + commit[:8])
    if shared and sb.has_shared_blob(xet_hash=XET_HASH, cache_dir=cache, expected_size=100):
        assert sb.try_link_from_shared_store(
            blob_path=str(blob), xet_hash=XET_HASH, cache_dir=cache, expected_size=100)
    else:
        blob.write_bytes(b"x" * 100)
        if shared:
            assert sb.publish_blob_to_shared_store(
                blob_path=str(blob), xet_hash=XET_HASH, cache_dir=cache, expected_size=100)
    (snap / "shared.bin" if shared else snap / "w.bin").symlink_to(Path("../../blobs") / blob.name)
    return repo


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    from huggingface_hub.utils import _cache_manager
    monkeypatch.setattr(_cache_manager, "HF_HUB_CACHE", str(tmp_path / "hub"))
    (tmp_path / "hub").mkdir()
    return tmp_path / "hub"


def test_purge_hf_deletes_every_blob_and_leaves_other_repos(hf_cache):
    gone = _cached_repo(hf_cache, "org/gone")
    other = _cached_repo(hf_cache, "org/other")
    container_cli._purge_hf("org/gone", "weights")
    assert not gone.exists() and other.exists()


def test_purge_hf_matches_the_repo_id_case_insensitively(hf_cache):
    gone = _cached_repo(hf_cache, "Org/Gone")
    container_cli._purge_hf("org/gone", "weights")
    assert not gone.exists()


def test_purge_hf_frees_a_shared_blob_nobody_else_uses(hf_cache):
    from huggingface_hub.utils import _shared_blobs as sb
    gone = _cached_repo(hf_cache, "org/gone", shared=True)
    container_cli._purge_hf("org/gone", "weights")
    assert not gone.exists()
    assert not sb.shared_blob_path(hf_cache, XET_HASH).exists()


def test_purge_hf_keeps_a_shared_blob_another_model_uses(hf_cache):
    from huggingface_hub.utils import _shared_blobs as sb
    gone = _cached_repo(hf_cache, "org/gone", shared=True)
    other = _cached_repo(hf_cache, "org/other", shared=True)
    container_cli._purge_hf("org/gone", "weights")
    assert not gone.exists()
    assert sb.shared_blob_path(hf_cache, XET_HASH).exists() and other.exists()


def test_purge_hf_warns_about_a_damaged_cache_entry_instead_of_skipping_it(hf_cache, capsys):
    (hf_cache / "models--org--broken" / "blobs").mkdir(parents=True)  # no snapshots/
    (hf_cache / "models--org--broken-instruct" / "blobs").mkdir(parents=True)
    container_cli._purge_hf("org/broken", "weights")
    out = " ".join(capsys.readouterr().out.split())
    assert "the cache entry is damaged" in out
    assert out.count("damaged") == 1  # not org/broken-instruct's entry too


def test_purge_hf_is_a_noop_when_not_cached(hf_cache):
    container_cli._purge_hf("org/absent", "weights")


def test_purge_hf_is_a_noop_without_a_cache_dir(tmp_path, monkeypatch):
    from huggingface_hub.utils import _cache_manager
    monkeypatch.setattr(_cache_manager, "HF_HUB_CACHE", str(tmp_path / "missing"))
    container_cli._purge_hf("org/x", "weights")


def test_purge_hf_warns_when_the_repo_could_not_be_removed(hf_cache, monkeypatch, capsys):
    from huggingface_hub import DeleteCacheStrategy
    monkeypatch.setattr(DeleteCacheStrategy, "execute", lambda self: None)
    _cached_repo(hf_cache, "org/stuck")
    container_cli._purge_hf("org/stuck", "weights")
    assert "could not fully remove" in " ".join(capsys.readouterr().out.split())


def test_tree_size_skips_symlinks_and_counts_hard_links_once(tmp_path):
    (tmp_path / "a").write_bytes(b"x" * 1024)
    (tmp_path / "link").symlink_to(tmp_path / "a")
    (tmp_path / "hard").hardlink_to(tmp_path / "a")
    assert container_cli._tree_size(tmp_path) == console.fmt_bytes(1024)


def test_the_include_weights_flag_reaches_the_implementation(tmp_path, monkeypatch):
    called = {}
    _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container_cli, "remove_container",
                        lambda repo, m, **k: called.update(k))
    res = runner.invoke(cli.app, ["rm", "org/x", "--include-weights"])
    assert res.exit_code == 0, res.output
    assert called == {"keep_cache": False, "include_weights": True}


def test_keep_cache_preserves_the_jit_cache(tmp_path, monkeypatch):
    m, _, cache = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    container_cli.remove_container("org/x", m, keep_cache=True)
    assert cache.exists()


def test_keep_cache_also_keeps_the_weight_cache_and_says_so(tmp_path, monkeypatch, capsys):
    """--keep-cache retains the whole per-model parent, so the converted-weight tree stays
    too. Reporting only the kernel cache understated what was kept by 105 GB on FLUX.2."""
    m, _, _ = _pulled(tmp_path, monkeypatch)
    weights = container.model_weight_cache_dir(m)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "image_present", lambda ref: False)

    container_cli.remove_container("org/x", m, keep_cache=True)

    assert weights.exists()
    out = " ".join(capsys.readouterr().out.split())
    assert "caches kept" in out
    assert str(weights.parent) in out


def test_rm_removes_a_weight_cache_orphaned_by_a_missing_kernel_cache(tmp_path, monkeypatch):
    """The leak this fixes: a boot that converted weights but never wrote a JIT cache. The
    old gate tested `cache/` — absent here — so it skipped the branch entirely and left the
    105 GB weight tree behind, silently, because the note lived inside the same branch."""
    m, _, cache = _pulled(tmp_path, monkeypatch)
    weights = container.model_weight_cache_dir(m)
    shutil.rmtree(cache)                      # never compiled a kernel
    assert weights.exists() and not cache.exists()
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "image_present", lambda ref: False)

    container_cli.remove_container("org/x", m)

    assert not weights.exists()
    assert not weights.parent.exists()


def test_rm_reports_that_weights_will_be_reconverted(tmp_path, monkeypatch, capsys):
    """Removing the weight cache costs a reconversion on the next boot (291s vs 80s on
    FLUX.2). That is worth one clause, so the slow next start is not a surprise."""
    m, _, _ = _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "image_present", lambda ref: False)
    container_cli.remove_container("org/x", m)
    assert "reconverts weights" in " ".join(capsys.readouterr().out.split())


def test_an_image_shared_with_another_pulled_package_is_kept(tmp_path, monkeypatch, capsys):
    """Two repos can publish the same image tag; removing one must not break the other."""
    m, _, _ = _pulled(tmp_path, monkeypatch, repo="org/x")
    other = container_cli.pull_dir("org/y")
    other.mkdir(parents=True, exist_ok=True)
    (other / "tt_kernel_manifest.json").write_text(m.to_json())   # same image tag

    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container, "remove_image",
                        lambda ref: pytest.fail("shared image must not be removed"))
    container_cli.remove_container("org/x", m)
    assert "another pulled package uses it" in " ".join(capsys.readouterr().out.split())


def test_rm_on_a_container_entry_does_not_fall_into_the_v5_branch(tmp_path, monkeypatch):
    """The regression this fixes: it used to report success having removed almost nothing."""
    from tt_kernel import localdb

    called = {}
    _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container_cli, "remove_container",
                        lambda repo, m, **k: called.update(repo=repo, kw=k))
    res = runner.invoke(cli.app, ["rm", "org/x"])
    assert res.exit_code == 0, res.output
    assert called["repo"] == "org/x"
    assert called["kw"] == {"keep_cache": False, "include_weights": False}


def test_the_keep_cache_flag_reaches_the_implementation(tmp_path, monkeypatch):
    called = {}
    _pulled(tmp_path, monkeypatch)
    monkeypatch.setattr(container_cli, "remove_container",
                        lambda repo, m, **k: called.update(k))
    res = runner.invoke(cli.app, ["rm", "org/x", "--keep-cache"])
    assert res.exit_code == 0, res.output
    assert called == {"keep_cache": True, "include_weights": False}


# ------------------------------------------------------------------ list
#
# `tt-model list` found container packages but described nothing: it reads `arch` and
# `install_dir`, and a container pull recorded neither, so every row was
# "arch=None install=None". The readiness column is the point — a package can be recorded
# as installed and still not be servable.


def test_pull_records_what_list_needs(tmp_path, monkeypatch):
    from tt_kernel import localdb

    monkeypatch.setattr(container, "preflight", lambda **k: [])
    monkeypatch.setattr(container, "image_present", lambda ref: True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))
    m = _manifest(tmp_path)
    container_cli.pull_container("org/x", None, m, no_weights=True)
    e = localdb.get("org/x")
    assert e["arch"] == m.arch
    assert e["profile"] == "p150x4"
    assert e["profiles"] == ["p150x4"]


def test_describe_pulled_reports_ready_when_the_image_is_loaded(monkeypatch):
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container, "run_or_empty", lambda argv: "10737418240")
    r = container_cli.describe_pulled(
        {"repo_id": "org/x", "image": "tt-model/x:abc", "arch": "blackhole",
         "profile": "default"})
    assert r["ready"] is True
    assert r["image"] == "abc"
    assert "GB" in r["size"]
    assert r["why"] == ""


def test_describe_pulled_flags_a_pruned_image(monkeypatch):
    """The case this exists for: still recorded as installed, but `serve` would fail with a
    docker error naming neither the cause nor the fix."""
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    r = container_cli.describe_pulled(
        {"repo_id": "org/x", "image": "tt-model/x:abc", "arch": "blackhole"})
    assert r["ready"] is False
    assert "not loaded" in r["why"] and "tt-model pull" in r["why"]


def test_list_shows_a_container_row_in_full(tmp_path, monkeypatch):
    """It used to print "arch=None install=None"; nothing was truncated because nothing
    was recorded."""
    from tt_kernel import localdb

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container, "run_or_empty", lambda argv: "10737418240")
    localdb.record("org/x", {"repo_id": "org/x", "container": True,
                             "image": "tt-model/x:abc123", "arch": "blackhole",
                             "profile": "default"})
    out = " ".join(runner.invoke(cli.app, ["list"]).output.split())
    assert "org/x" in out
    assert "container" in out
    assert "blackhole" in out          # not truncated to "black…"
    assert "abc123" in out
    assert "profile default" in out


def test_list_still_describes_a_non_container_bundle(tmp_path, monkeypatch):
    from tt_kernel import localdb

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))
    d = tmp_path / "installed"
    d.mkdir()
    localdb.record("org/v6", {"repo_id": "org/v6", "arch": "p150",
                              "install_dir": str(d), "thin": True})
    out = " ".join(runner.invoke(cli.app, ["list"]).output.split())
    assert "org/v6" in out and "thin" in out and "p150" in out
    assert "✓" in out


def test_list_warns_when_an_install_dir_has_gone(tmp_path, monkeypatch):
    from tt_kernel import localdb

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))
    localdb.record("org/v6", {"repo_id": "org/v6", "arch": "p150",
                              "install_dir": str(tmp_path / "gone")})
    out = " ".join(runner.invoke(cli.app, ["list"]).output.split())
    assert "install dir missing" in out


def test_pull_maps_the_with_weights_flag(tmp_path, monkeypatch):
    """A merge regression: main's pull takes --with-weights (opt-in) while the container
    hook was written against an older --no-weights, so `tt-model pull` raised NameError
    before it downloaded anything. Exercised through the CLI, not the helper, because the
    helper alone cannot catch a wiring mistake."""
    seen = {}
    m = _manifest(tmp_path)
    monkeypatch.setattr(cli.hub, "latest_revision", lambda *a, **k: None)
    monkeypatch.setattr(cli.hub, "download_bundle",
                        lambda repo, rev, dest=None: _staged_snapshot(tmp_path, m, dest))
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda repo, rev, mani, **k: seen.update(k))

    assert runner.invoke(cli.app, ["pull", "org/x"]).exit_code == 0
    assert seen == {"no_weights": True}          # default: skip

    seen.clear()
    assert runner.invoke(cli.app, ["pull", "org/x", "--with-weights"]).exit_code == 0
    assert seen == {"no_weights": False}


def _staged_snapshot(tmp_path, manifest, dest):
    """A minimal downloaded snapshot: just the manifest pull() reads."""
    d = pathlib.Path(dest) if dest else tmp_path / "snap"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tt_kernel_manifest.json").write_text(manifest.to_json())
    return d


def test_a_pre_digest_package_still_pulls_and_says_what_it_gives_up(tmp_path, monkeypatch,
                                                                   capsys):
    """Packages published before digest identity keep working: the comparison degrades to
    the old tag-presence test. But the protection is absent, so the limitation is stated
    rather than left invisible."""
    from tt_kernel.container_manifest import ContainerManifest

    raw = json.loads(json.dumps(BASE))
    m = ContainerManifest.model_validate(raw).to_wire(
        image_tag="tt-model/my-model:29569a8e2", tt_metal_version="v",
        tt_kernel_version="0.1.0")          # to_wire without digest= -> None
    assert m.container.image.digest is None

    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "b" * 64)
    monkeypatch.setattr(container_cli, "_download_weights", lambda ref, **kw: Path("/w"))
    container_cli.pull_container("org/x", None, m, no_weights=True)

    out = " ".join(capsys.readouterr().out.split())
    assert "no image digest" in out
    assert "republishing it enables staleness detection" in out
    assert "already loaded" in out          # and it still short-circuits, as before


def test_a_digest_bearing_package_says_nothing_about_it(tmp_path, monkeypatch, capsys):
    m = _manifest(tmp_path)
    m.container.image.digest = "sha256:" + "c" * 64
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "c" * 64)
    monkeypatch.setattr(container_cli, "_download_weights", lambda ref, **kw: Path("/w"))
    container_cli.pull_container("org/x", None, m, no_weights=True)
    assert "no image digest" not in capsys.readouterr().out


# ------------------------------------------------------------------ containerd image store
#
# docker's image id is the config digest on the classic store and the manifest digest on the
# containerd store (Docker >= 28 default). A package records the builder's id, so on a host
# with the other store `have == want` never holds and every pull/serve re-downloaded the
# multi-GB image with a "different image" note. The id the local daemon assigns at load is
# recorded and accepted while the package digest is unchanged.

CONFIG_DIGEST = "sha256:" + "c" * 64          # what the classic-store builder recorded
MANIFEST_ID = "sha256:" + "m" * 64            # what a containerd-store consumer reports


def _containerd_pull(tmp_path, monkeypatch, m):
    """Wire pull_container to a daemon that reports MANIFEST_ID once something is loaded."""
    from tt_kernel import oci

    state = {"id": None}
    loads = []

    def fake_load(src, expect_tag=None):
        loads.append(src)
        state["id"] = MANIFEST_ID

    monkeypatch.setattr(container, "loaded_digest", lambda ref: state["id"])
    monkeypatch.setattr(oci, "load", fake_load)
    monkeypatch.setattr(container_cli.hub, "download_bundle",
                        lambda repo, rev, dest=None: Path(dest))
    monkeypatch.setattr(container_cli, "_download_weights", lambda ref, **kw: Path("/w"))
    return state, loads


def test_pull_on_the_containerd_store_records_the_daemons_id_and_skips_the_next_reload(
        tmp_path, monkeypatch, capsys):
    from tt_kernel import localdb

    m = _manifest(tmp_path)
    m.container.image.digest = CONFIG_DIGEST
    state, loads = _containerd_pull(tmp_path, monkeypatch, m)

    container_cli.pull_container("org/x", None, m, no_weights=True)
    assert loads == [Path(loads[0])] and len(loads) == 1
    assert localdb.get("org/x")["image_loaded_id"] == MANIFEST_ID
    assert localdb.get("org/x")["image_digest"] == CONFIG_DIGEST

    container_cli.pull_container("org/x", None, m, no_weights=True)
    assert len(loads) == 1                               # not reloaded
    out = " ".join(capsys.readouterr().out.split())
    assert "already loaded" in out


def test_a_republished_package_still_reloads_on_the_containerd_store(tmp_path, monkeypatch):
    """The recorded daemon id only vouches for the package digest it was loaded from."""
    from tt_kernel import localdb

    m = _manifest(tmp_path)
    m.container.image.digest = "sha256:" + "d" * 64        # republished: new digest
    localdb.record("org/x", {"repo_id": "org/x", "container": True,
                             "image": container.image_ref(m),
                             "image_digest": CONFIG_DIGEST, "image_loaded_id": MANIFEST_ID})
    state, loads = _containerd_pull(tmp_path, monkeypatch, m)
    state["id"] = MANIFEST_ID                             # the old image is still loaded

    container_cli.pull_container("org/x", None, m, no_weights=True)
    assert len(loads) == 1


def test_serve_accepts_the_recorded_daemon_id_instead_of_repulling(tmp_path, monkeypatch):
    from tt_kernel import localdb

    m = _manifest(tmp_path)
    m.container.image.digest = CONFIG_DIGEST
    localdb.record("org/m", {"repo_id": "org/m", "container": True,
                             "image": container.image_ref(m),
                             "image_digest": CONFIG_DIGEST, "image_loaded_id": MANIFEST_ID})
    monkeypatch.setattr(container, "loaded_digest", lambda ref: MANIFEST_ID)
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda *a, **k: pytest.fail("must not re-pull a loaded image"))
    ran = []
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container, "ensure_mount_sources", lambda mm: None)

    container_cli.serve_container(m, target="org/m")
    assert ran and ran[0][:2] == ["docker", "run"]


def test_describe_pulled_is_ready_with_the_recorded_daemon_id(monkeypatch):
    monkeypatch.setattr(container, "loaded_digest", lambda ref: MANIFEST_ID)
    monkeypatch.setattr(container, "run_or_empty", lambda argv: "10737418240")
    r = container_cli.describe_pulled(
        {"repo_id": "org/x", "image": "tt-model/x:abc", "arch": "blackhole",
         "image_digest": CONFIG_DIGEST, "image_loaded_id": MANIFEST_ID})
    assert r["ready"] is True and r["why"] == ""


def test_describe_pulled_still_flags_a_swapped_image(monkeypatch):
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "z" * 64)
    r = container_cli.describe_pulled(
        {"repo_id": "org/x", "image": "tt-model/x:abc", "arch": "blackhole",
         "image_digest": CONFIG_DIGEST, "image_loaded_id": MANIFEST_ID})
    assert r["ready"] is False and "different build" in r["why"]


# ------------------------------------------------------------------ --refresh
#
# Opt-in re-pull before serving. The image half only works because a published package
# records its digest — the tag alone could be reused across builds, so a re-pull would have
# skipped the load and served the previous image.


def _pulled_entry(tmp_path, monkeypatch, *, revision="a" * 40, **extra):
    from tt_kernel import localdb

    m = _manifest(tmp_path)
    d = container_cli.pull_dir("org/x")
    d.mkdir(parents=True, exist_ok=True)
    (d / "tt_kernel_manifest.json").write_text(m.to_json())
    localdb.record("org/x", {"repo_id": "org/x", "container": True,
                             "image": container.image_ref(m), "revision": revision,
                             **extra})
    return m


def test_refresh_repulls_when_the_hub_is_newer(tmp_path, monkeypatch):
    m = _pulled_entry(tmp_path, monkeypatch)
    pulled = {}
    monkeypatch.setattr(cli.hub, "latest_revision", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(container_cli.hub, "latest_revision", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(container_cli.hub, "fetch_manifest", lambda r, rev: m)
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda r, rev, mani, **k: pulled.update(rev=rev))
    container_cli.refresh_if_newer("org/x")
    assert pulled["rev"] == "b" * 40


def test_refresh_is_a_noop_when_up_to_date(tmp_path, monkeypatch):
    _pulled_entry(tmp_path, monkeypatch, revision="a" * 40)
    monkeypatch.setattr(container_cli.hub, "latest_revision", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda *a, **k: pytest.fail("must not re-pull"))
    assert container_cli.refresh_if_newer("org/x") is None


def test_refresh_skips_a_pinned_install(tmp_path, monkeypatch):
    """The user chose that revision; do not second-guess it."""
    _pulled_entry(tmp_path, monkeypatch, pinned=True)
    monkeypatch.setattr(container_cli.hub, "latest_revision",
                        lambda *a, **k: pytest.fail("must not hit the Hub"))
    assert container_cli.refresh_if_newer("org/x") is None


def test_refresh_skips_an_install_with_no_recorded_revision(tmp_path, monkeypatch):
    _pulled_entry(tmp_path, monkeypatch, revision=None)
    monkeypatch.setattr(container_cli.hub, "latest_revision",
                        lambda *a, **k: pytest.fail("no baseline to compare against"))
    assert container_cli.refresh_if_newer("org/x") is None


def test_refresh_bounds_the_hub_call(tmp_path, monkeypatch):
    """A serve must not hang on a half-open network."""
    seen = {}
    _pulled_entry(tmp_path, monkeypatch)
    monkeypatch.setattr(container_cli.hub, "latest_revision",
                        lambda r, rev, timeout=None: seen.update(timeout=timeout))
    container_cli.refresh_if_newer("org/x")
    assert seen["timeout"] == 3.0


def test_refresh_is_non_fatal(tmp_path, monkeypatch, capsys):
    """A refresh must never leave the user unserved."""
    m = _pulled_entry(tmp_path, monkeypatch)
    monkeypatch.setattr(container_cli.hub, "latest_revision", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(container_cli.hub, "fetch_manifest", lambda r, rev: m)

    def boom(*a, **k):
        raise container.ContainerError("docker load failed")

    monkeypatch.setattr(container_cli, "pull_container", boom)
    assert container_cli.refresh_if_newer("org/x") is None
    assert "serving the installed package unchanged" in " ".join(capsys.readouterr().out.split())


def test_refresh_does_nothing_under_print(tmp_path, monkeypatch):
    _pulled_entry(tmp_path, monkeypatch)
    monkeypatch.setattr(container_cli.hub, "latest_revision",
                        lambda *a, **k: pytest.fail("must not hit the Hub under --print"))
    assert container_cli.refresh_if_newer("org/x", print_only=True) is None


def test_serve_only_refreshes_a_hub_target(tmp_path, monkeypatch):
    """A local manifest path has no revision to compare against."""
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: _manifest(tmp_path))
    monkeypatch.setattr(container_cli, "serve_container", lambda m, **k: None)
    monkeypatch.setattr(container_cli, "refresh_if_newer",
                        lambda *a, **k: pytest.fail("a path has no Hub revision"))
    path = _wire(tmp_path)
    assert runner.invoke(cli.app, ["serve", str(path), "--refresh"]).exit_code == 0


def test_serve_passes_refresh_through_for_a_repo_id(tmp_path, monkeypatch):
    called = {}
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: _manifest(tmp_path))
    monkeypatch.setattr(container_cli, "serve_container", lambda m, **k: None)
    monkeypatch.setattr(container_cli, "refresh_if_newer",
                        lambda repo, **k: called.update(repo=repo, kw=k))
    assert runner.invoke(cli.app, ["serve", "org/x", "--refresh"]).exit_code == 0
    assert called["repo"] == "org/x"


def test_serve_does_not_refresh_under_local_only(tmp_path, monkeypatch):
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: _manifest(tmp_path))
    monkeypatch.setattr(container_cli, "serve_container", lambda m, **k: None)
    monkeypatch.setattr(container_cli, "refresh_if_newer",
                        lambda *a, **k: pytest.fail("--local-only must not hit the Hub"))
    assert runner.invoke(
        cli.app, ["serve", "org/x", "--refresh", "--local-only"]).exit_code == 0


# ------------------------------------- missing image on an installed pulled package
#
# A pulled package keeps ONLY the manifest: pull_container loads the image from a
# TemporaryDirectory and lets the multi-GB layout go, so docker's store is the sole local
# copy. `docker image rm` / `docker system prune` then leaves an installed record pointing
# at nothing, and serve's layout self-heal cannot fire (no `image/` beside the manifest).


def _image_gone(monkeypatch):
    monkeypatch.setattr(container, "is_running", lambda n: False)
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: None)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(True, False, [], 1.0))


def test_a_deleted_image_is_re_pulled_at_the_recorded_revision(tmp_path, monkeypatch):
    """The repair must not smuggle in an update: --refresh is the only opt-in for moving to
    the Hub tip, so this re-pulls the revision the install recorded."""
    _image_gone(monkeypatch)
    monkeypatch.setattr(container_cli.localdb, "get",
                        lambda r: {"repo_id": r, "revision": "cafe1234"})
    calls = []

    def fake_pull(repo_id, revision, manifest, *, no_weights=False):
        calls.append((repo_id, revision, no_weights))
        monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)

    monkeypatch.setattr(container_cli, "pull_container", fake_pull)
    container_cli.serve_container(_manifest(tmp_path), target="org/m")
    assert calls == [("org/m", "cafe1234", True)], calls


def test_local_only_does_not_re_pull_a_deleted_image(tmp_path, monkeypatch):
    """--local-only means "do not touch the network", and a repair is still network."""
    _image_gone(monkeypatch)
    monkeypatch.setattr(container_cli.localdb, "get",
                        lambda r: {"repo_id": r, "revision": "cafe1234"})
    monkeypatch.setattr(container_cli, "pull_container",
                        lambda *a, **k: pytest.fail("re-pulled under --local-only"))
    with pytest.raises(container_cli.ContainerCliError, match="not loaded in docker"):
        container_cli.serve_container(_manifest(tmp_path), target="org/m",
                                      local_only=True)


def test_a_repair_that_does_not_produce_the_image_fails_loudly(tmp_path, monkeypatch):
    """A re-pull reporting success while the image is still absent must not fall through to
    a docker run that would fail with something unrelated."""
    _image_gone(monkeypatch)
    monkeypatch.setattr(container_cli.localdb, "get",
                        lambda r: {"repo_id": r, "revision": "cafe1234"})
    monkeypatch.setattr(container_cli, "pull_container", lambda *a, **k: None)
    with pytest.raises(container_cli.ContainerCliError, match="still not loaded"):
        container_cli.serve_container(_manifest(tmp_path), target="org/m")


def test_the_hint_names_the_actual_target_not_a_placeholder(tmp_path, monkeypatch):
    """With nothing installed there is no baseline to repair from, so the message stands —
    but it must name what the user typed rather than <namespace/name>."""
    _image_gone(monkeypatch)
    monkeypatch.setattr(container_cli.localdb, "get", lambda r: None)
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path), target="org/m")
    assert "tt-model pull org/m" in str(e.value)

# ------------------------------------------------- weights notice on the serve path
#
# serve ALWAYS puts the weights on the host before starting the container -- installed
# package, auto-pulled, or image repair alike. They get downloaded either way (the HF cache
# is bind-mounted), but inside the container the transfer has no progress and no error the
# user ever sees. `ensure_weights` is the single path for that, shared with
# `pull --with-weights`; `--no-weights` and `--local-only` opt out and get the note instead.


def _serving_ok(monkeypatch):
    monkeypatch.setattr(container, "is_running", lambda n: False)
    monkeypatch.setattr(container, "running", lambda name=None: [])
    monkeypatch.setattr(container, "container_exists", lambda n: False)
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: None)
    monkeypatch.setattr(container, "ensure_mount_sources", lambda m: None)
    monkeypatch.setattr(container, "wait_ready",
                        lambda *a, **k: container.ReadyResult(True, False, [], 1.0))


def test_serve_warns_when_the_weights_are_not_cached(tmp_path, monkeypatch, capsys):
    """The notice is now what `--no-weights` gets: serve otherwise fetches them itself
    (see test_serve_fetches_missing_weights_before_starting_the_container)."""
    _serving_ok(monkeypatch)
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m", no_weights=True)
    out = capsys.readouterr().out
    assert "not in your local HF cache" in out
    assert "tt-model pull org/m --with-weights" in out
    assert "hf download org/w" in out


def test_serve_is_quiet_when_the_weights_are_cached(tmp_path, monkeypatch, capsys):
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "_cached_locally", lambda ref: Path("/hf/x"))
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m")
    assert "not in your local HF cache" not in capsys.readouterr().out


def test_the_notice_names_the_pinned_revision(tmp_path, monkeypatch, capsys):
    """A revision is the difference between the validated weights and today's tip, so the
    hint must reproduce the pin rather than fetching whatever is current."""
    _serving_ok(monkeypatch)
    container_cli.serve_container(
        _manifest(tmp_path, weights={"repo": "org/w", "revision": "abcdef1234"}),
        target="org/m", no_weights=True)
    out = capsys.readouterr().out
    assert "org/w@abcdef12" in out
    assert "--revision abcdef1234" in out


def test_a_broken_weights_probe_never_fails_the_serve(tmp_path, monkeypatch):
    """This drives ONE advisory line, so no failure in it may stop a serve that would
    otherwise have worked."""
    def boom(ref, **kw):
        raise RuntimeError("hub exploded")
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "_cached_locally", boom)
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m")  # must not raise


def test_the_notice_is_suppressed_under_print(tmp_path, monkeypatch, capsys):
    """--print composes an argv for scripting; it must stay free of advisory chatter."""
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m", print_only=True)
    assert "not in your local HF cache" not in capsys.readouterr().out


def test_the_cache_probe_is_offline_and_swallows_failures(monkeypatch, tmp_path):
    """It must never reach the network on the serve path."""
    import huggingface_hub
    seen = {}

    def fake(**kw):
        seen.update(kw)
        raise OSError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    m = _manifest(tmp_path, weights={"repo": "org/w", "revision": "deadbeef"})
    assert container_cli._cached_locally(m.weights) is None
    assert seen["local_files_only"] is True
    assert seen["repo_id"] == "org/w" and seen["revision"] == "deadbeef"


# ------------------------------------------------------- a weights fetch that failed
# The pull stays green here by design: the image is loaded and the container can fetch its
# own weights. What is under test is whether the warning is USEFUL, because it used to be
# the exception's class name and nothing else.


class _Ref:
    repo_id = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
    revision = None
    allow_patterns = None
    ignore_patterns = None
    repo_type = "model"


def _gated_exc():
    cls = type("GatedRepoError", (Exception,), {})
    return cls("403 Client Error.\n\nCannot access gated repo for url "
               "https://huggingface.co/api/models/Qwen/Qwen3-Coder-30B-A3B-Instruct.")


def test_a_gated_weights_repo_is_named_and_linked(capsys):
    """A gate is fixed by one click, so the warning has to carry the repo and its URL. The
    consumer never typed the weights id — it is the author's pin inside the manifest — so
    "GatedRepoError" alone left them with nothing to act on."""
    container_cli._weights_download_failed(_Ref(), _gated_exc())
    out = capsys.readouterr().out
    assert "Qwen/Qwen3-Coder-30B-A3B-Instruct" in out
    assert "https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct" in out
    assert "accept the terms" in out


def test_a_failed_weights_fetch_still_says_the_pull_survived(capsys):
    """Non-fatal is the contract; the note must say so or the user re-runs for nothing."""
    container_cli._weights_download_failed(_Ref(), _gated_exc())
    assert "the image is loaded" in capsys.readouterr().out


def test_a_weights_404_says_the_pin_is_stale_not_that_you_mistyped(capsys):
    """The consumer never typed the weights id, so bundle wording sends them after a fix
    that is not theirs to make — and `tt-model search` filters on TT_MODEL_TAG, so it can
    never return a plain weights repo. Both would be advice that cannot work."""
    cls = type("RepositoryNotFoundError", (Exception,), {})
    exc = cls("404 Client Error.\n\nRepository Not Found for url: x.")
    exc.response = type("R", (), {"status_code": 404})()
    container_cli._weights_download_failed(_Ref(), exc)
    out = capsys.readouterr().out
    assert "tt-model search" not in out
    assert "https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct" in out
    assert "the image is loaded" in out  # still non-fatal


def test_reporting_the_failure_can_never_itself_fail_the_pull(capsys):
    """This runs inside the `except` that keeps a failed fetch non-fatal, so a raise here
    would turn a warning into a failed pull — the exact opposite of the contract, and
    something the one-line message it replaced could not do. An exception whose __str__
    raises stands in for anything the classifier might choke on."""
    class _Evil(Exception):
        def __str__(self):
            raise RuntimeError("boom")

    container_cli._weights_download_failed(_Ref(), _Evil())  # must not raise
    out = capsys.readouterr().out
    assert "Qwen/Qwen3-Coder-30B-A3B-Instruct" in out  # still named
    assert "the image is loaded" in out                # still says the pull survived


def test_a_weights_404_is_not_dressed_up_as_a_gate(capsys):
    """The same classifier bug reached here through the shared code path."""
    cls = type("RepositoryNotFoundError", (Exception,), {})
    exc = cls("404 Client Error.\n\nRepository Not Found for url: x.\n"
              "If you are trying to access a private or gated repo, make sure you are "
              "authenticated.")
    exc.response = type("R", (), {"status_code": 404})()
    container_cli._weights_download_failed(_Ref(), exc)
    out = capsys.readouterr().out
    assert "accept the terms" not in out



# ------------------------------------------------------- weights completeness + preflight
#
# A download killed halfway (a full disk, a dropped connection) used to read as fully
# CACHED: `snapshot_download(local_files_only=True)` returns the snapshot directory
# whenever the revision resolves, and offline it cannot compare against the repo's file
# list. Serve then pulled the image, opened the mesh, and died minutes later inside the
# engine on the first missing shard, under vLLM's generic "Engine core initialization
# failed" — with the real cause (a full disk) named nowhere.



def _wref(**over):
    from tt_kernel.manifest import WeightsRef
    return WeightsRef(repo="org/w", **over)







# ----------------------------------------------------------------- serve fetches weights


def test_serve_fetches_missing_weights_before_starting_the_container(tmp_path, monkeypatch):
    """The download happens either way — the HF cache is bind-mounted — so doing it here,
    before the container starts, is the difference between a progress row and an
    unexplained multi-minute boot behind the readiness probe."""
    order = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: order.append("docker run"))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: order.append("download") or Path("/hf/x"))
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m")
    assert order == ["download", "docker run"]


def test_serve_prefetches_primary_and_auxiliary_weights_in_declared_order(tmp_path, monkeypatch):
    """One serve must make every pinned checkpoint available in the shared HF cache."""
    order = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: order.append("docker run"))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(
        container_cli,
        "_download_weights",
        lambda ref, **kw: order.append((ref.repo_id, ref.revision)) or Path("/hf/x"),
    )
    container_cli.serve_container(
        _manifest(
            tmp_path,
            weights={"repo": "org/main", "revision": "main-pin"},
            auxiliary_weights=[{"repo": "org/drafter", "revision": "draft-pin"}],
        ),
        target="org/m",
    )
    assert order == [
        ("org/main", "main-pin"),
        ("org/drafter", "draft-pin"),
        "docker run",
    ]



def test_serve_refuses_when_the_disk_cannot_hold_the_weights(tmp_path, monkeypatch):
    """Two numbers before anything starts, instead of ENOSPC halfway through a 360 GB
    fetch — which does not fail loudly, it leaves a partial cache that then reads as
    complete."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    monkeypatch.setattr(container_cli, "_revision_size", lambda ref: 360_000_000_000)
    monkeypatch.setattr(container_cli, "_bytes_on_disk", lambda ref: 63_000_000_000)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: _Usage(24_000_000_000))
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: pytest.fail("must not start a download that cannot fit"))
    with pytest.raises(container_cli.ContainerCliError) as e:
        container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                      target="org/m")
    assert "not enough disk space" in str(e.value)
    assert "297.0 GB more" in str(e.value) and "24.0 GB free" in str(e.value)
    assert not started, "the container must not start"


class _Usage:
    def __init__(self, free):
        self.total = self.used = 0
        self.free = free


def test_an_unknown_revision_size_does_not_block_serving(tmp_path, monkeypatch):
    """Offline, gated, or an old huggingface_hub: the preflight is advisory and must
    degrade to 'try it', never to a serve nobody can run."""
    monkeypatch.setattr(container_cli, "_revision_size", lambda ref: None)
    container_cli._space_preflight(_wref())  # must not raise


def test_no_weights_keeps_the_in_container_download(tmp_path, monkeypatch, capsys):
    """The escape hatch: --no-weights leaves the fetch to the model, with the advisory
    note rather than a silent boot."""
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: pytest.fail("must not download"))
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m", no_weights=True)
    out = capsys.readouterr().out
    assert "not in your local HF cache" in out
    assert "hf download org/w" in out


def test_no_weights_reports_each_missing_auxiliary_checkpoint(tmp_path, monkeypatch, capsys):
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "_cached_locally", lambda ref: None)
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: False)
    container_cli.serve_container(
        _manifest(
            tmp_path,
            weights={"repo": "org/main"},
            auxiliary_weights=[{"repo": "org/drafter", "revision": "draft-pin"}],
        ),
        target="org/m",
        no_weights=True,
    )
    out = capsys.readouterr().out
    assert "org/main" in out
    assert "org/drafter@draft-p" in out
    assert "hf download org/drafter --revision draft-pin" in out


def test_local_only_never_reaches_the_network_for_weights(tmp_path, monkeypatch, capsys):
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: pytest.fail("must not download under --local-only"))
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m", local_only=True)
    assert "not in your local HF cache" in capsys.readouterr().out


def test_a_failed_weights_fetch_still_serves(tmp_path, monkeypatch, capsys):
    """Non-fatal, as on the pull path: the image is loaded and the model can fetch its own
    weights inside the container. A gate is one click away; refusing to serve would not
    help. But say what happened."""
    ran = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: ran.append(argv))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)

    def boom(ref, **kw):
        raise RuntimeError("hub exploded")
    monkeypatch.setattr(container_cli, "_download_weights", boom)
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m")
    assert ran, "a failed weights fetch must not stop the serve"


# -------------------------------------------------------------------- pull, out of space


def test_out_of_space_is_recognised_through_the_cause_chain(tmp_path):
    """huggingface_hub wraps the underlying OSError before it reaches us."""
    enospc = OSError(errno.ENOSPC, "No space left on device")
    assert container_cli._is_out_of_space(enospc)
    wrapped = RuntimeError("download failed")
    wrapped.__cause__ = enospc
    assert container_cli._is_out_of_space(wrapped)
    assert not container_cli._is_out_of_space(RuntimeError("gated"))
    assert not container_cli._is_out_of_space(OSError(errno.EACCES, "denied"))


def test_pull_fails_loudly_when_the_disk_fills_up(tmp_path, monkeypatch):
    """Staying non-fatal here is what produced a partial cache that a later serve mistook
    for a complete one — so this one failure must not be a warning."""
    monkeypatch.setattr(container, "preflight", lambda **k: [_req("docker", True, "ok")])
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)

    def boom(ref, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(container_cli, "_download_weights", boom)
    m = _manifest(tmp_path, weights={"repo": "org/w"})
    with pytest.raises(container_cli.ContainerCliError, match="ran out of disk space"):
        container_cli.pull_container("org/x", None, m)


def test_pull_still_warns_and_survives_a_gated_repo(tmp_path, monkeypatch, capsys):
    """The non-fatal contract stays for everything that is not a full disk."""
    monkeypatch.setattr(container, "preflight", lambda **k: [_req("docker", True, "ok")])
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)

    def boom(ref, **kw):
        raise RuntimeError("gated repo")
    monkeypatch.setattr(container_cli, "_download_weights", boom)
    m = _manifest(tmp_path, weights={"repo": "org/w"})
    container_cli.pull_container("org/x", None, m)  # must not raise
    assert "not downloaded" in capsys.readouterr().out


def _hf_repo(root: Path, repo_id: str) -> Path:
    d = root / f"models--{repo_id.replace('/', '--')}"
    (d / "blobs").mkdir(parents=True, exist_ok=True)
    (d / "refs").mkdir(parents=True, exist_ok=True)
    return d


def _hf_snapshot(repo_dir: Path, sha: str, files: dict) -> None:
    """Build a realistic HF snapshot: each file is a symlink into blobs/, keyed by content."""
    snap = repo_dir / "snapshots" / sha
    snap.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        blob = repo_dir / "blobs" / f"{name}-{sha}"
        blob.write_bytes(data)
        (snap / name).symlink_to(blob)


def test_bytes_on_disk_does_not_double_count_the_snapshot_symlinks(tmp_path, monkeypatch):
    """A snapshot is symlinks into blobs/; resolving them must count each shard once, not
    twice (which would inflate 'already present' and turn the preflight off)."""
    monkeypatch.setattr(container, "hub_cache", lambda: tmp_path)
    repo = _hf_repo(tmp_path, "org/w")
    (repo / "refs" / "main").write_text("sha1")
    _hf_snapshot(repo, "sha1", {"model.safetensors": b"x" * 1000})
    assert container_cli._bytes_on_disk(_wref()) == 1000


def test_bytes_on_disk_counts_only_the_pinned_revision(tmp_path, monkeypatch):
    """Regression for the space-preflight bypass: an unrelated cached revision of the same
    repo must NOT be counted as already-present, or `need` collapses and a download that
    cannot fit is waved through."""
    monkeypatch.setattr(container, "hub_cache", lambda: tmp_path)
    repo = _hf_repo(tmp_path, "org/w")
    (repo / "refs" / "main").write_text("pinnedsha")
    _hf_snapshot(repo, "pinnedsha", {"model.safetensors": b"x" * 1000})   # the pinned revision
    _hf_snapshot(repo, "oldsha", {"model.safetensors": b"y" * 5000})       # a stale, bigger one
    # revision=None resolves to refs/main -> pinnedsha; the 5000-byte old revision is ignored.
    assert container_cli._bytes_on_disk(_wref()) == 1000


def test_bytes_on_disk_includes_in_flight_partials(tmp_path, monkeypatch):
    """A resumable download in progress (blobs/*.incomplete) is bytes already on disk and
    counts toward `need`, even before any snapshot exists."""
    monkeypatch.setattr(container, "hub_cache", lambda: tmp_path)
    repo = _hf_repo(tmp_path, "org/w")
    (repo / "blobs" / "deadbeef.incomplete").write_bytes(b"z" * 700)
    assert container_cli._bytes_on_disk(_wref()) == 700


@pytest.mark.parametrize("extra,expected", [(["--no-weights"], True), ([], False)])
def test_serve_forwards_no_weights_to_the_first_time_auto_pull(tmp_path, monkeypatch, extra, expected):
    """Regression: a first-time `serve org/name` PULLS the package first, and that auto-pull —
    not serve_container — is what fetches the weights. `--no-weights` must reach it, or the flag
    is a silent no-op on an un-pulled package (weights download anyway, before it ever applies)."""
    from tt_kernel import cli
    remote = _manifest(tmp_path)                                   # a container manifest
    monkeypatch.setattr(container_cli, "resolve_target", lambda t: None)   # not yet pulled
    monkeypatch.setattr(cli.hub, "fetch_manifest", lambda rid, rev: remote)
    monkeypatch.setattr(cli.hub, "latest_revision", lambda *a, **k: "rev1")
    monkeypatch.setattr(container_cli, "load_pulled", lambda rid: remote)
    monkeypatch.setattr(container_cli, "serve_container", lambda m, **k: None)
    seen = {}

    def fake_pull(repo_id, revision, manifest, *, no_weights=False):
        seen["no_weights"] = no_weights
    monkeypatch.setattr(container_cli, "pull_container", fake_pull)

    res = runner.invoke(cli.app, ["serve", "org/x", "--no-update-check", *extra])
    assert res.exit_code == 0, res.output
    assert seen["no_weights"] is expected



# ------------------------------------------------------- one weights path, one policy
#
# pull --with-weights and serve both go through ensure_weights, so a full disk, a gated repo
# and a half-finished download cannot mean different things depending on which command the
# user typed. These pin the two places they used to diverge.


def test_serve_fails_when_the_disk_fills_up_mid_download(tmp_path, monkeypatch):
    """ENOSPC was fatal on the pull path but not on the serve path, so serve warned, booted,
    and died in the engine — the exact failure this is all about."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)

    def boom(ref, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(container_cli, "_download_weights", boom)
    with pytest.raises(container_cli.ContainerCliError, match="ran out of disk space"):
        container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                      target="org/m")
    assert not started, "the container must not start on a full disk"


def test_pull_delegates_to_the_same_weights_path(tmp_path, monkeypatch):
    """Not a copy of it: pull used to carry its own preflight/download/except block, so the
    out-of-disk rule had to be written twice and drifted."""
    seen = []
    monkeypatch.setattr(container, "preflight", lambda **k: [_req("docker", True, "ok")])
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container_cli, "ensure_weights",
                        lambda m, t, *a, **k: seen.append(t))
    container_cli.pull_container("org/x", None, _manifest(tmp_path, weights={"repo": "org/w"}))
    assert seen == ["org/x"]


def test_a_bare_pull_still_moves_no_weights(tmp_path, monkeypatch):
    """`--with-weights` is opt-in, and a bare pull must not advise about weights it was
    never asked to fetch."""
    monkeypatch.setattr(container, "preflight", lambda **k: [_req("docker", True, "ok")])
    monkeypatch.setattr(container, "loaded_digest", lambda ref: "sha256:" + "a" * 64)
    monkeypatch.setattr(container_cli, "ensure_weights",
                        lambda *a, **k: pytest.fail("must not touch weights"))
    container_cli.pull_container("org/x", None,
                                 _manifest(tmp_path, weights={"repo": "org/w"}),
                                 no_weights=True)



# --------------------------------------------------------------- review follow-ups (#85)



def test_the_weights_download_is_bridged_into_the_progress_row(tmp_path, monkeypatch):
    """Without the bridge, HF's own tqdm/xet writers put bars straight on the terminal, on
    top of whatever else owns the line."""
    seen = {}
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: seen.update(kw) or Path("/hf/x"))
    container_cli.ensure_weights(_manifest(tmp_path, weights={"repo": "org/w"}), "org/m")
    assert seen.get("tqdm_class") is not None, "download was not routed through the bridge"


def test_pull_always_resumes_rather_than_judging_the_cache_itself(tmp_path, monkeypatch):
    """`snapshot_download` holds the revision's real file list, so it is the only thing that
    can say what is missing. It is a metadata no-op when the cache is whole, so calling it
    unconditionally costs ~a second and removes every local guess about layout."""
    called = []
    monkeypatch.setattr(container_cli, "_cached_locally",
                        lambda ref: pytest.fail("the download path must not consult it"))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: called.append(ref.repo_id) or Path("/hf/x"))
    container_cli.ensure_weights(_manifest(tmp_path, weights={"repo": "org/w"}), "org/m")
    assert called == ["org/w"]


def test_no_weights_confirms_weights_that_are_already_on_host(tmp_path, monkeypatch, capsys):
    """With fetching off the table a local verdict is still needed, and a user who is told
    nothing cannot tell "present" from "about to be downloaded inside the container"."""
    monkeypatch.setattr(container_cli, "_cached_locally", lambda ref: Path("/hf/x"))
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: False)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: pytest.fail("must not download"))
    container_cli.ensure_weights(
        _manifest(tmp_path, weights={"repo": "org/w", "revision": "abcdef1234"}), "org/m",
        no_weights=True)
    assert "weights org/w@abcdef12 already on host" in capsys.readouterr().out


def test_a_partial_cache_still_warns_under_no_weights(tmp_path, monkeypatch, capsys):
    """A resolvable-but-partial snapshot would otherwise read as present and cost the user
    the one warning they can act on."""
    monkeypatch.setattr(container_cli, "_cached_locally", lambda ref: Path("/hf/x"))
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: True)
    monkeypatch.setattr(container_cli, "_bytes_on_disk", lambda ref: 104_000_000_000)
    container_cli.ensure_weights(_manifest(tmp_path, weights={"repo": "org/w"}), "org/m",
                                 no_weights=True)
    out = capsys.readouterr().out
    # DEVSTACK-470: an interrupted fetch is a different state from one that never started,
    # with a different fix (resume). "Not in your local HF cache" misread it.
    assert "a download was interrupted" in out
    assert "104.0 GB is on disk" in out          # Rich may wrap the rest of the line
    assert "to resume it first instead:  tt-model pull org/m --with-weights" in out
    assert "not in your local HF cache" not in out


def test_the_prefetch_runs_before_the_boot_checklist_opens(tmp_path, monkeypatch):
    """A few hundred GB is not a boot landmark, and inside the list HF's writers and the
    checklist spinner would both own the terminal row."""
    order = []
    real_checklist = container_cli.console.checklist
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: order.append("download") or Path("/hf/x"))
    monkeypatch.setattr(container_cli.console, "checklist",
                        lambda *a, **k: order.append("checklist") or real_checklist(*a, **k))
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m")
    assert order == ["download", "checklist"]


# ------------------------------------------------- resume, don't guess (review follow-up)
#
# The completeness heuristic this replaces reconstructed the revision's file list from index
# files and shard-name arithmetic. Every layout it did not anticipate was a wrong answer --
# `.bin` shards, GGUF, single-file, an unreadable index -- and a wrong "complete" is what let
# a serve boot on 19 of 131 shards and die in the engine. `snapshot_download` has the real
# list, so on any path allowed to call it we resume unconditionally and let it decide.


def test_has_partial_download_is_layout_independent(tmp_path, monkeypatch):
    """The one thing about completeness knowable locally without guessing: HF writes to
    blobs/<sha>.incomplete and only links the snapshot name once the bytes are all there."""
    repo = tmp_path / "models--org--w"
    (repo / "blobs").mkdir(parents=True)
    monkeypatch.setattr(container, "hub_cache", lambda: tmp_path)
    assert container_cli.has_partial_download(_wref()) is False
    (repo / "blobs" / ("a" * 64 + ".incomplete")).write_text("x")
    assert container_cli.has_partial_download(_wref()) is True


def test_has_partial_download_survives_an_absent_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "hub_cache", lambda: tmp_path / "nope")
    assert container_cli.has_partial_download(_wref()) is False


def test_a_resumed_download_says_so(tmp_path, monkeypatch, capsys):
    """'Resuming' reads as a stall otherwise, and the user is owed the reason their last
    attempt left bytes behind."""
    labels = []
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: True)
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights", lambda ref, **kw: Path("/hf/x"))
    monkeypatch.setattr(container_cli.console, "step",
                        lambda label, *a, **k: labels.append(label) or _NullStep())
    container_cli.ensure_weights(_manifest(tmp_path, weights={"repo": "org/w"}), "org/m")
    assert labels and "resuming a partial download" in labels[0]


class _NullStep:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def detail(self, text):
        pass


def test_an_unreachable_hub_with_a_partial_cache_warns_it_may_still_fail(tmp_path,
                                                                         monkeypatch, capsys):
    """Falling back to the cache is only safe if the cache is whole, and offline we cannot ask
    which files that would mean. Don't imply the fallback is equivalent."""
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: True)

    def offline(ref, **kw):
        raise OSError("Connection aborted")
    monkeypatch.setattr(container_cli, "_download_weights", offline)
    container_cli.ensure_weights(_manifest(tmp_path, weights={"repo": "org/w"}), "org/m")
    out = capsys.readouterr().out
    assert "may still fail on a missing shard" in out


def test_a_complete_cache_offline_is_not_a_failure(tmp_path, monkeypatch, capsys):
    """huggingface_hub falls back to the cache when the Hub is unreachable, so a fully cached
    model still serves air-gapped -- verified against a real cache. Nothing extra to warn
    about, and the serve must not be blocked."""
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: False)
    monkeypatch.setattr(container_cli, "_download_weights",
                        lambda ref, **kw: Path("/hf/x"))
    container_cli.ensure_weights(_manifest(tmp_path, weights={"repo": "org/w"}), "org/m")
    assert "may still fail" not in capsys.readouterr().out


def test_a_malicious_revision_cannot_escape_the_hf_cache(tmp_path, monkeypatch):
    """`revision` comes from the manifest, and a hand-crafted *pulled* manifest reaches
    `Manifest` without authoring validation — the threat `container._safe_name` already
    guards. Unchecked, `..` reads a file from outside the cache and treats its contents as a
    sha, and an absolute revision makes pathlib discard the cache prefix entirely, so
    `_bytes_on_disk` would walk that tree in full."""
    repo = tmp_path / "models--org--w"
    (repo / "snapshots" / "goodsha").mkdir(parents=True)
    (repo / "refs").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("goodsha")

    for bad in ("../../outside/secret", "/etc", "../..", "a/../../../x"):
        assert container_cli._pinned_snapshot_dir(repo, bad) is None, bad
    # the legitimate shapes still resolve, including a nested ref name
    assert container_cli._pinned_snapshot_dir(repo, "goodsha") == repo / "snapshots" / "goodsha"
    (repo / "refs" / "refs").mkdir()
    (repo / "refs" / "refs" / "pr").write_text("goodsha")
    assert container_cli._pinned_snapshot_dir(repo, "refs/pr") == \
        repo / "snapshots" / "goodsha"


def test_a_traversing_revision_counts_no_bytes(tmp_path, monkeypatch):
    """Fail closed: counting nothing over-estimates what is still needed, which errs toward
    refusing a download rather than waving one through."""
    monkeypatch.setattr(container, "hub_cache", lambda: tmp_path)
    repo = tmp_path / "models--org--w"
    (repo / "blobs").mkdir(parents=True)
    # `snapshots/` must exist, or the lookup returns early for an unrelated reason and the
    # guard is never reached -- which is exactly how the first version of this test passed
    # against unguarded code.
    (repo / "snapshots" / "goodsha").mkdir(parents=True)
    (repo / "snapshots" / "goodsha" / "model.safetensors").write_bytes(b"x" * 1000)
    assert container_cli._bytes_on_disk(_wref(revision="goodsha")) == 1000
    assert container_cli._bytes_on_disk(_wref(revision="/etc")) == 0
    assert container_cli._bytes_on_disk(_wref(revision="../../../etc")) == 0


# --------------------------------------------- a pinned weights path is a gate (DEVSTACK-470)
#
# Some packages pin the weights' snapshot path straight into the serve env
# (MISTRAL4_WEIGHTS_DIR=/hf/hub/models--org--w/snapshots/...) and the loader opens it
# directly. For those, "the model will download them inside the container" is false: an
# incomplete host cache dies in the engine on the first missing shard, after ~30s of device
# init. A serve that cannot make the cache whole -- the network is forbidden, or the fetch just
# failed -- must refuse before any of that, with a card. Packages without a pin keep the
# advisory (in-container download really is their supported fallback), `pull` never refuses,
# and `--no-weights` is the escape hatch.

PIN_REV = "a11f36be" + "0" * 32
PIN_ENV = {"MISTRAL4_WEIGHTS_DIR": f"/hf/hub/models--org--w/snapshots/{PIN_REV}"}


def _pinned(tmp_path, env=PIN_ENV):
    return _manifest(tmp_path, weights={"repo": "org/w", "revision": PIN_REV},
                     serve={"port": 8000, "block_size": 64, "env": env})


def _incomplete(monkeypatch, *, partial: bool, cached: bool = True):
    monkeypatch.setattr(container_cli, "_cached_locally",
                        lambda ref: Path("/hf/x") if cached else None)
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: partial)
    monkeypatch.setattr(container_cli, "_bytes_on_disk", lambda ref: 104_000_000_000)


def test_pinned_weights_env_names_the_variable_that_points_into_the_cache(tmp_path):
    spec = _pinned(tmp_path).container
    ref = _wref()
    assert container_cli._pinned_weights_env(ref, spec.resolve_profile()) == "MISTRAL4_WEIGHTS_DIR"
    # Another repo's cache dir is not this model's weights.
    other = _pinned(tmp_path, env={"X": "/hf/hub/models--org--other/snapshots/abc"}).container
    assert container_cli._pinned_weights_env(ref, other.resolve_profile()) is None
    # No env at all: the default kind of package, which fetches its own weights.
    plain = _manifest(tmp_path, weights={"repo": "org/w"}).container
    assert container_cli._pinned_weights_env(ref, plain.resolve_profile()) is None


def test_serve_refuses_a_pinned_package_on_a_partial_cache_under_local_only(tmp_path, monkeypatch):
    """The reporter's state: 1 of 3 shards linked, two still `.incomplete`. Under --local-only
    nothing can finish the download, so the boot would die in the engine after device init."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    _incomplete(monkeypatch, partial=True)
    with pytest.raises(container_cli.ContainerCliError) as ei:
        container_cli.serve_container(_pinned(tmp_path), target="org/m", local_only=True)
    e = ei.value
    assert not started, "the container must not start on an incomplete pinned cache"
    assert e.diagnosis is not None, "a card, not one warn row"
    assert e.diagnosis["cause"] == "weights download is incomplete"
    text = str(e)
    assert "104.0 GB is on disk" in text                      # partial, not "absent"
    assert "MISTRAL4_WEIGHTS_DIR" in text                     # why this package cannot self-download
    assert f"hf download org/w --revision {PIN_REV}" in text  # the exact resume command
    assert "tt-model pull org/m --with-weights" in text       # the managed equivalent
    assert "tt-model serve org/m --no-weights" in text        # the escape hatch
    assert "resumes the partial download" in text


def test_serve_refuses_a_pinned_package_when_the_fetch_fails_and_nothing_is_cached(tmp_path, monkeypatch):
    """A gated repo used to be a note-and-continue on serve too. For a pinned path that note
    described a fatal state as merely slower; now the gate's own actions lead the card."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    _incomplete(monkeypatch, partial=False, cached=False)

    def gated(ref, **kw):
        raise _gated_exc()
    monkeypatch.setattr(container_cli, "_download_weights", gated)
    with pytest.raises(container_cli.ContainerCliError) as ei:
        container_cli.serve_container(_pinned(tmp_path), target="org/m")
    assert not started
    d = ei.value.diagnosis
    assert d["cause"] == "weights are not on the host"
    assert "gated" in d["detail"].lower()
    assert any("hf download org/w" in a for a in d["actions"])
    assert d["evidence"].startswith("403")


def test_a_pinned_package_with_a_complete_cache_still_serves_offline(tmp_path, monkeypatch):
    """The gate is about an INCOMPLETE cache. huggingface_hub falls back to a whole cache when
    the Hub is unreachable, so an air-gapped serve of a pinned package must still boot."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    _incomplete(monkeypatch, partial=False, cached=True)

    def offline(ref, **kw):
        raise OSError("Connection aborted")
    monkeypatch.setattr(container_cli, "_download_weights", offline)
    container_cli.serve_container(_pinned(tmp_path), target="org/m")
    assert started


def test_a_package_without_a_pinned_path_keeps_the_advisory(tmp_path, monkeypatch, capsys):
    """In-container download is the supported fallback for a package that from_pretrains the
    HF id, so the same partial cache stays a note there -- and the note now says 'partial'."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    _incomplete(monkeypatch, partial=True)
    container_cli.serve_container(_manifest(tmp_path, weights={"repo": "org/w"}),
                                  target="org/m", local_only=True)
    assert started
    assert "a download was interrupted" in capsys.readouterr().out


def test_no_weights_is_the_escape_hatch_for_a_pinned_package(tmp_path, monkeypatch, capsys):
    """A user who knows better must never be blocked: --no-weights keeps the note and boots."""
    started = []
    _serving_ok(monkeypatch)
    monkeypatch.setattr(container, "run_checked", lambda argv, **kw: started.append(argv))
    _incomplete(monkeypatch, partial=True)
    container_cli.serve_container(_pinned(tmp_path), target="org/m", no_weights=True)
    assert started
    assert "a download was interrupted" in capsys.readouterr().out


def test_pull_never_refuses_over_a_pinned_path(tmp_path, monkeypatch, capsys):
    """`pull --with-weights` passes no profile: a failed fetch there stays the non-fatal note
    it always was (the image is loaded; nothing is about to boot)."""
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    _incomplete(monkeypatch, partial=True, cached=False)

    def gated(ref, **kw):
        raise _gated_exc()
    monkeypatch.setattr(container_cli, "_download_weights", gated)
    container_cli.ensure_weights(_pinned(tmp_path), "org/m")   # must not raise
    assert "not downloaded" in capsys.readouterr().out
# -- the card gate on push -----------------------------------------------------------
# Every route by which a push can END with the repo listed is gated: `--publish`, and a
# plain re-push of a repo that is already listed (which restores the listing the card
# overwrite just dropped). Refusals happen before the upload.


def _push_hub(monkeypatch, *, listed):
    order = []
    monkeypatch.setattr(container_cli, "push_container", lambda *a, **k: order.append("upload"))
    monkeypatch.setattr(cli, "_ensure_repo", lambda *a, **k: order.append("create"))
    monkeypatch.setattr(hub, "is_listed", lambda r: listed)
    monkeypatch.setattr(hub, "read_summary_if_exists", lambda r: None)
    monkeypatch.setattr(hub, "set_catalog_listing",
                        lambda repo_id, listed: order.append(("list", listed)))
    return order


_COMPLETE = {"performance": "41 ms/token", "limitations": "p150x4 only"}
_GAPPED = {"description": "just a blurb"}


def test_push_publish_refuses_a_card_missing_the_required_sections(tmp_path, monkeypatch):
    order = _push_hub(monkeypatch, listed=False)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_GAPPED)),
                                  "--public", "--publish"])
    assert res.exit_code != 0
    assert order == []            # nothing created, uploaded or listed
    assert "performance" in res.output and "limitations" in res.output
    assert "push <dir> --publish" in res.output


def test_push_publish_lists_a_bundle_whose_card_is_complete(tmp_path, monkeypatch):
    order = _push_hub(monkeypatch, listed=False)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_COMPLETE)),
                                  "--public", "--publish"])
    assert res.exit_code == 0, res.output
    assert order == ["create", "upload", ("list", True)]


def test_push_publish_refuses_a_staged_dir_from_before_card_sections(tmp_path, monkeypatch):
    """`container.card is None` is an exemption for `publish` (the bundle is in the wild)
    but a gap here: the directory is local, re-packaging is one command, and a manifest
    is a JSON file anyone can hand-edit to dodge the gate."""
    order = _push_hub(monkeypatch, listed=False)
    staged = _staged(tmp_path)                       # no card block → card None on the wire
    res = runner.invoke(cli.app, ["push", str(staged), "--public", "--publish"])
    assert res.exit_code != 0
    assert order == []
    assert "packaged before model cards" in res.output


def test_a_plain_push_of_a_listed_repo_is_held_to_the_same_bar(tmp_path, monkeypatch):
    """The ordinary update workflow — publish once, later drop a section, push — used to
    keep the listing through the ungated restore branch. It is the same catalog state the
    gate exists to prevent, reached without ever typing --publish."""
    order = _push_hub(monkeypatch, listed=True)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_GAPPED))])
    assert res.exit_code != 0
    assert order == []            # refused BEFORE the upload
    assert "re-pushing would leave raahem/qwen listed" in res.output
    assert "tt-model unpublish raahem/qwen" in res.output


def test_a_plain_push_of_a_listed_repo_with_a_complete_card_restores_the_listing(
    tmp_path, monkeypatch
):
    order = _push_hub(monkeypatch, listed=True)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_COMPLETE))])
    assert res.exit_code == 0, res.output
    assert order == ["create", "upload", ("list", True)]


def test_a_plain_push_of_an_unlisted_repo_does_not_check_the_card(tmp_path, monkeypatch):
    """The gate is on LISTING, not on pushing: a private or in-progress bundle is exactly
    the case where the card is not finished yet."""
    order = _push_hub(monkeypatch, listed=False)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_GAPPED))])
    assert res.exit_code == 0, res.output
    assert order == ["create", "upload"]


def test_a_private_push_is_never_gated_because_it_delists(tmp_path, monkeypatch):
    """`--private` DELISTS the repo, so the catalog state the gate protects cannot be
    reached — and gating it would block the one action that fixes a bad listing.

    Named rather than left to a cardless fixture another test happens to use: that
    coverage was accidental, and editing that fixture would have removed it silently."""
    order = _push_hub(monkeypatch, listed=True)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path, card=_GAPPED)),
                                  "--private"])
    assert res.exit_code == 0, res.output
    assert order == ["create", "upload", ("list", False)]


def test_a_plain_repush_with_no_card_offers_unpublish_not_a_four_hour_rebuild(
    tmp_path, monkeypatch
):
    """The `card is None` arm has to branch on context like the gaps arm does.

    Unbranched it said "cannot be listed" about an already-listed repo, and offered
    `package --container` — the 2.5-4h cold build — as the only way out of a routine
    update, never mentioning the one-command `unpublish` its sibling arm offers. Every
    bundle staged before card sections meets this on its next ordinary push."""
    order = _push_hub(monkeypatch, listed=True)
    res = runner.invoke(cli.app, ["push", str(_staged(tmp_path))])   # no card block
    assert res.exit_code != 0
    assert order == []
    assert "re-pushing would leave raahem/qwen listed" in res.output
    assert "packaged before model cards" in res.output
    assert "tt-model unpublish raahem/qwen" in res.output
    assert "cannot be listed" not in res.output      # it IS listed


def test_the_package_warning_names_each_missing_section():
    from tt_kernel.container_cli import card_gap_warning

    assert card_gap_warning([]) is None
    one = card_gap_warning(["limitations"])
    assert one.startswith("the model card has no card.limitations")
    assert one.endswith("refused without it")
    both = card_gap_warning(["performance", "limitations"])
    assert "card.performance or card.limitations" in both
    assert both.endswith("refused without them")


@pytest.mark.parametrize(("card", "warned"), [(_GAPPED, True), (_COMPLETE, False)])
def test_package_emits_the_card_warning_at_its_call_site(
    tmp_path, monkeypatch, capsys, card, warned
):
    """The test above is pure, so it proved only that the STRING is right.

    Replacing the call in package_container with `pass` left the whole suite green: the
    warning could have been deleted, moved after an early return, or had its condition
    inverted and CI would not have noticed. This drives the real function with the build
    stubbed out."""
    from types import SimpleNamespace

    out = _staged(tmp_path, card=card)
    m = ContainerManifest.model_validate({**json.loads(json.dumps(BASE)), "card": card})
    staged = SimpleNamespace(
        manifest=m, ctx=tmp_path, out=out, image="x:y", built={},
        metal=SimpleNamespace(sha="a" * 40, branch="main", dirty=False, mode="local",
                              pushed=True),
        code_tree=["models/common"], code_skipped=[],
    )
    monkeypatch.setattr(container_cli, "stage", lambda *a, **k: staged)
    monkeypatch.setattr(container_cli, "run_build", lambda *a, **k: None)
    monkeypatch.setattr(container_cli, "finalize", lambda *a, **k: out)

    container_cli.package_container(str(tmp_path / "tt-model.yaml"))
    printed = capsys.readouterr().out
    assert ("the model card has no card." in printed) is warned, printed


def test_package_warns_once_per_retired_card_field(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    card = {**_COMPLETE, "risks": "Loops above 25k tokens."}
    out = _staged(tmp_path, card=card)
    m = ContainerManifest.model_validate({**json.loads(json.dumps(BASE)), "card": card})
    staged = SimpleNamespace(
        manifest=m, ctx=tmp_path, out=out, image="x:y", built={},
        metal=SimpleNamespace(sha="a" * 40, branch="main", dirty=False, mode="local",
                              pushed=True),
        code_tree=["models/common"], code_skipped=[],
    )
    monkeypatch.setattr(container_cli, "stage", lambda *a, **k: staged)
    monkeypatch.setattr(container_cli, "run_build", lambda *a, **k: None)
    monkeypatch.setattr(container_cli, "finalize", lambda *a, **k: out)

    container_cli.package_container(str(tmp_path / "tt-model.yaml"))
    printed = capsys.readouterr().out
    assert printed.count("is retired") == 1
    assert "card.risks is retired; its text was moved into card.limitations" in printed


def test_the_performance_warning_wording():
    from tt_kernel.container_cli import card_performance_warning
    from tt_kernel.container_manifest import PERFORMANCE_COLUMNS

    assert card_performance_warning([]) is None
    assert card_performance_warning(["e2el"]) == "card.performance's table has no E2EL column"
    assert (card_performance_warning(["concurrency", "decode"])
            == "card.performance's table has no concurrency, decode columns")
    assert "has no table" in card_performance_warning(list(PERFORMANCE_COLUMNS))


@pytest.mark.parametrize(("performance", "warned"), [
    ("41 ms/token", True),
    ("| profile | ISL | OSL | concurrency | N | TTFT | prefill | decode | E2EL |\n"
     "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n", False),
])
def test_package_warns_about_an_incomplete_performance_table(
    tmp_path, monkeypatch, capsys, performance, warned
):
    from types import SimpleNamespace

    card = {**_COMPLETE, "performance": performance}
    out = _staged(tmp_path, card=card)
    m = ContainerManifest.model_validate({**json.loads(json.dumps(BASE)), "card": card})
    staged = SimpleNamespace(
        manifest=m, ctx=tmp_path, out=out, image="x:y", built={},
        metal=SimpleNamespace(sha="a" * 40, branch="main", dirty=False, mode="local",
                              pushed=True),
        code_tree=["models/common"], code_skipped=[],
    )
    monkeypatch.setattr(container_cli, "stage", lambda *a, **k: staged)
    monkeypatch.setattr(container_cli, "run_build", lambda *a, **k: None)
    monkeypatch.setattr(container_cli, "finalize", lambda *a, **k: out)

    container_cli.package_container(str(tmp_path / "tt-model.yaml"))
    printed = " ".join(capsys.readouterr().out.split())
    assert ("card.performance has no table" in printed) is warned, printed


def _fake_snapshot(tmp_path, sha="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"):
    snap = tmp_path / "hf" / "models--org--w" / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    return snap


def test_a_sha_pinned_download_gets_a_refs_main_pointer(tmp_path, monkeypatch):
    """snapshot_download(revision=<sha>) leaves snapshots/<sha>/ and no refs/. The container
    runs offline and names the weights by repo id, and vLLM 0.26 resolves that id through
    snapshot_download before it parses its arguments, which offline needs refs/main, so the
    serve died with LocalEntryNotFoundError over a complete cache (changh95/qwen3.8-27b-p150x2,
    2026 Sep 25)."""
    snap = _fake_snapshot(tmp_path)
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights", lambda ref, **kw: snap)
    container_cli.ensure_weights(
        _manifest(tmp_path, weights={"repo": "org/w", "revision": snap.name}), "org/m")
    ref_file = snap.parent.parent / "refs" / "main"
    assert ref_file.read_text() == snap.name


def test_an_existing_refs_main_is_left_alone(tmp_path, monkeypatch):
    """Which snapshot `main` names is the cache owner's business, not this download's."""
    snap = _fake_snapshot(tmp_path)
    refs = snap.parent.parent / "refs"
    refs.mkdir()
    (refs / "main").write_text("f" * 40)
    monkeypatch.setattr(container_cli, "_space_preflight", lambda ref: None)
    monkeypatch.setattr(container_cli, "_download_weights", lambda ref, **kw: snap)
    container_cli.ensure_weights(
        _manifest(tmp_path, weights={"repo": "org/w", "revision": snap.name}), "org/m")
    assert (refs / "main").read_text() == "f" * 40


def test_already_cached_weights_get_the_pointer_on_the_offline_path(tmp_path, monkeypatch):
    """`--local-only` and `--no-weights` never download, but the container they launch has
    the same offline lookup to survive."""
    snap = _fake_snapshot(tmp_path)
    monkeypatch.setattr(container_cli, "_cached_locally", lambda ref: snap)
    monkeypatch.setattr(container_cli, "has_partial_download", lambda ref: False)
    container_cli.ensure_weights(
        _manifest(tmp_path, weights={"repo": "org/w", "revision": snap.name}), "org/m",
        local_only=True)
    assert (snap.parent.parent / "refs" / "main").read_text() == snap.name


def test_a_path_outside_an_hf_cache_layout_gets_no_pointer(tmp_path):
    """Only a `snapshots/<sha>` directory is a cache entry; anything else is left untouched."""
    other = tmp_path / "somewhere" / "weights"
    other.mkdir(parents=True)
    container_cli._ensure_default_ref(other)
    assert not (tmp_path / "somewhere" / "refs").exists()
    assert not (tmp_path / "refs").exists()


# ------------------------------------------- a later v6 pull supersedes a pulled container


def test_serve_prefers_a_later_v6_install_over_a_stale_pulled_container(tmp_path, monkeypatch):
    """A repo republished as a v6 bundle leaves the old pulled container manifest behind.
    The v6 pull re-records the repo in localdb, and that newest record must win."""
    from tt_kernel import cli, localdb

    d = container_cli.pull_dir("org/x")
    d.mkdir(parents=True, exist_ok=True)
    (d / "tt_kernel_manifest.json").write_text(_manifest(tmp_path).to_json())
    localdb.record("org/x", {"repo_id": "org/x", "self_contained": True,
                             "install_dir": str(tmp_path), "run_script": str(tmp_path / "run.sh")})
    served = []
    monkeypatch.setattr(cli, "_serve_self_contained",
                        lambda entry, **kw: served.append(entry["repo_id"]))
    monkeypatch.setattr(container_cli, "serve_container",
                        lambda *a, **k: pytest.fail("served the stale container"))

    res = runner.invoke(cli.app, ["serve", "org/x", "--local-only"])
    assert res.exit_code == 0, res.output
    assert served == ["org/x"]
    assert container_cli.resolve_target("org/x") is None
