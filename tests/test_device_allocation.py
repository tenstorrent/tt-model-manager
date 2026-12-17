# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The free-chip scan/picker: what makes ``serve`` share a board safely.

This is the safety-critical half of the device-scoping fix -- whether a foreign
container (tt-studio, tt-inference-server, a bare ``docker run``) reads as claiming the
right chips is what stands between "boots immediately" and "hangs forever on the UMD
lock" for a concurrent serve. Golden-string tests on the scan's inputs and outputs, not
on any real docker daemon.
"""

import json
import os
from pathlib import Path

import pytest

from tt_kernel import container
from tt_kernel.container_manifest import ContainerManifest
from tt_kernel.launchers import launcher_for

from test_container_manifest import BASE


class _R:
    def __init__(self, stdout="", rc=0):
        self.stdout, self.returncode = stdout, rc


def _fake_docker(monkeypatch, *, ps_ids=(), inspected=(), ps_rc=0, inspect_rc=0,
                 inspect_stdout=None):
    """Stub ``container._run`` for exactly the two calls ``_claimed_devices`` makes:
    ``docker ps -q`` and ``docker inspect <ids...>`` (never ``--format``, which is every
    OTHER docker call in this module -- distinguished so this fake can't accidentally
    swallow an unrelated call)."""
    def fake(argv, **kw):
        if argv[:3] == ["docker", "ps", "-q"]:
            return _R("\n".join(ps_ids), ps_rc)
        if argv[:2] == ["docker", "inspect"] and "--format" not in argv:
            stdout = inspect_stdout if inspect_stdout is not None else json.dumps(list(inspected))
            return _R(stdout, inspect_rc)
        if argv[:2] == ["docker", "info"]:
            return _R("[]")  # a rootful daemon: no name=rootless in SecurityOptions
        raise AssertionError(f"unexpected docker call: {argv}")
    monkeypatch.setattr(container, "_run", fake)


def _dev_root(tmp_path, ids=(0, 1, 2, 3)):
    root = tmp_path / "tenstorrent"
    root.mkdir()
    for i in ids:
        (root / str(i)).touch()
    return root


def _container(*, labels=None, devices=None, mounts=None, ipc="host", privileged=False):
    return {
        "Config": {"Labels": labels or {}},
        "HostConfig": {
            "IpcMode": ipc,
            "Privileged": privileged,
            "Devices": devices or [],
        },
        "Mounts": mounts or [],
    }


# --------------------------------------------------------------- _claimed_from_container


def test_own_label_is_read_back_exactly_regardless_of_mounts():
    info = _container(labels={container.DEVICES_LABEL: "2,3"}, ipc="private")
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {2, 3}


def test_a_label_can_only_ever_add_to_the_real_grant_never_mask_it():
    """Labels are user-controllable -- anything can `docker run --label
    org.tenstorrent.tt-model.devices=0` while actually holding chip 1. Trusting one over the
    grant would let metadata HIDE a held chip and hand it straight to the next serve."""
    info = _container(labels={container.DEVICES_LABEL: "0"},
                      devices=[{"PathOnHost": "/dev/tenstorrent/1"}])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {0, 1}


def test_a_lying_label_cannot_free_a_whole_directory_grant():
    info = _container(labels={container.DEVICES_LABEL: "0"},
                      devices=[{"PathOnHost": "/dev/tenstorrent"}])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {0, 1, 2, 3}


def test_a_foreign_container_with_specific_device_nodes_claims_just_those():
    info = _container(devices=[
        {"PathOnHost": "/dev/tenstorrent/1", "PathInContainer": "/dev/tenstorrent/1"},
    ])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {1}


def test_a_foreign_bind_mount_of_a_node_is_caught_too():
    """Some tools bind-mount a node with --mount/--volume instead of --device."""
    info = _container(mounts=[{"Source": "/dev/tenstorrent/2", "Destination": "/dev/tenstorrent/2"}])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {2}


def test_a_foreign_whole_directory_device_mount_claims_every_id():
    info = _container(devices=[{"PathOnHost": "/dev/tenstorrent"}])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {0, 1, 2, 3}


def test_a_foreign_whole_directory_bind_mount_claims_every_id():
    info = _container(mounts=[{"Source": "/dev/tenstorrent"}])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {0, 1, 2, 3}


def test_an_ancestor_grant_claims_every_id_too():
    """`--volume /dev:/dev` (or a bare `--device /dev`) exposes every node just as
    completely as the device directory itself, while matching neither exact path."""
    for grant in ("/dev", "/"):
        assert container._claimed_from_container(
            _container(mounts=[{"Source": grant}]), all_ids=[0, 1, 2, 3]) == {0, 1, 2, 3}
        assert container._claimed_from_container(
            _container(devices=[{"PathOnHost": grant}]), all_ids=[0, 1, 2, 3]) == {0, 1, 2, 3}


def test_a_sibling_path_that_merely_shares_a_prefix_claims_nothing():
    """The guard is an ancestor test, not a string prefix: /dev/tenstorrent-foo is a
    different path and must not be read as the whole board."""
    assert container._claimed_from_container(
        _container(mounts=[{"Source": "/dev/tenstorrent-foo"}]), all_ids=[0, 1]) == set()


def test_a_private_ipc_container_claims_nothing_even_with_the_whole_directory_bound():
    """The tt-studio-backend case: broad device access for telemetry, but it cannot share
    the UMD lock without --ipc host, so it must not make every chip look busy."""
    info = _container(devices=[{"PathOnHost": "/dev/tenstorrent"}], ipc="private")
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == set()


def test_a_privileged_host_ipc_container_claims_everything_even_with_no_devices_listed():
    """--privileged reaches every node via the disabled device cgroup without any of it
    appearing in Devices/Mounts, so it must be treated as claiming the whole board."""
    info = _container(privileged=True, devices=[], mounts=[])
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == {0, 1, 2, 3}


def test_a_privileged_but_private_ipc_container_still_claims_nothing():
    info = _container(privileged=True, ipc="private")
    assert container._claimed_from_container(info, all_ids=[0, 1, 2, 3]) == set()


# ------------------------------------------------------------------------ _claimed_devices


def test_claimed_devices_aggregates_across_every_running_container(monkeypatch):
    _fake_docker(monkeypatch, ps_ids=["a", "b"], inspected=[
        _container(labels={container.DEVICES_LABEL: "0"}),
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/2"}]),
    ])
    assert container._claimed_devices([0, 1, 2, 3]) == {0, 2}


def test_a_container_joining_a_host_ipc_namespace_still_claims_its_chips(monkeypatch):
    """`--ipc container:<id>` pointing at an --ipc host container lands in the SAME host
    namespace, so it is just as exposed to the UMD lock as asking for host directly."""
    holder = _container(ipc="host")
    holder["Id"] = "deadbeefcafe"
    joiner = _container(ipc="container:deadbeefcafe",
                        devices=[{"PathOnHost": "/dev/tenstorrent/2"}])
    joiner["Id"] = "0ther"
    _fake_docker(monkeypatch, ps_ids=["a", "b"], inspected=[holder, joiner])
    assert container._claimed_devices([0, 1, 2, 3]) == {2}


def test_a_container_joining_a_private_namespace_claims_nothing(monkeypatch):
    holder = _container(ipc="private")
    holder["Id"] = "deadbeefcafe"
    joiner = _container(ipc="container:deadbeefcafe",
                        devices=[{"PathOnHost": "/dev/tenstorrent/2"}])
    joiner["Id"] = "0ther"
    _fake_docker(monkeypatch, ps_ids=["a", "b"], inspected=[holder, joiner])
    assert container._claimed_devices([0, 1, 2, 3]) == set()


def test_an_unresolvable_ipc_target_is_treated_as_shared(monkeypatch):
    """It joined a namespace we cannot see. The safe answer when we cannot tell is
    "it might be contending"."""
    joiner = _container(ipc="container:vanished",
                        devices=[{"PathOnHost": "/dev/tenstorrent/1"}])
    joiner["Id"] = "0ther"
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[joiner])
    assert container._claimed_devices([0, 1, 2, 3]) == {1}


def test_claimed_devices_is_empty_when_nothing_is_running(monkeypatch):
    _fake_docker(monkeypatch, ps_ids=[])
    assert container._claimed_devices([0, 1, 2, 3]) == set()


def test_claimed_devices_returns_none_when_docker_ps_fails(monkeypatch):
    _fake_docker(monkeypatch, ps_ids=["a"], ps_rc=1)
    assert container._claimed_devices([0, 1, 2, 3]) is None


def test_claimed_devices_returns_none_when_inspect_fails(monkeypatch):
    _fake_docker(monkeypatch, ps_ids=["a"], inspect_rc=1)
    assert container._claimed_devices([0, 1, 2, 3]) is None


def test_claimed_devices_returns_none_on_unparsable_inspect_output(monkeypatch):
    _fake_docker(monkeypatch, ps_ids=["a"], inspect_stdout="not json")
    assert container._claimed_devices([0, 1, 2, 3]) is None


@pytest.mark.parametrize("stdout", ['{"Id": "a"}', '[["Id", "a"]]', "null"])
def test_claimed_devices_returns_none_on_a_wrong_shaped_inspect_answer(monkeypatch, stdout):
    """Valid JSON that is not the documented list-of-objects is "could not be asked", not
    "nothing is claimed" -- the latter would hand out a chip somebody else is holding."""
    _fake_docker(monkeypatch, ps_ids=["a"], inspect_stdout=stdout)
    assert container._claimed_devices([0, 1, 2, 3]) is None

# ------------------------------------------------------------------------ pick_free_devices


def test_pick_free_devices_returns_the_lowest_free_ids_ascending(tmp_path, monkeypatch, real_picker):
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/0"}]),
    ])
    assert container.pick_free_devices(2, dev_root=_dev_root(tmp_path)) == [1, 2]


def test_pick_free_devices_raises_a_capacity_error_naming_whats_busy(tmp_path, monkeypatch, real_picker):
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent"}]),
    ])
    with pytest.raises(container.ContainerError, match="only 0 of 4"):
        container.pick_free_devices(1, dev_root=_dev_root(tmp_path))


def test_pick_free_devices_raises_scan_unavailable_when_the_host_cant_be_read(tmp_path, monkeypatch, real_picker):
    _fake_docker(monkeypatch, ps_ids=["a"], ps_rc=1)
    with pytest.raises(container.DeviceScanUnavailable):
        container.pick_free_devices(1, dev_root=_dev_root(tmp_path))


def _sys_root(tmp_path, serials=None):
    """A fake ``/sys/class/tenstorrent``: a QB2 by default (two P300 boards, two chips each)."""
    root = tmp_path / "sys-tenstorrent"
    for chip, serial in (serials or {0: "BOARD-A", 1: "BOARD-A", 2: "BOARD-B", 3: "BOARD-B"}).items():
        (root / f"tenstorrent!{chip}").mkdir(parents=True)
        (root / f"tenstorrent!{chip}" / "tt_serial").write_text(serial + "\n")
    return root


def test_chip_boards_reads_each_chips_board_serial(tmp_path):
    assert container.chip_boards(_sys_root(tmp_path)) == {
        0: "BOARD-A", 1: "BOARD-A", 2: "BOARD-B", 3: "BOARD-B"}


def test_chip_boards_is_empty_without_sysfs(tmp_path):
    assert container.chip_boards(tmp_path / "nope") == {}


def test_a_two_chip_pick_takes_a_whole_board_not_the_lowest_free_ids(tmp_path, monkeypatch, real_picker):
    """Chip 0 busy on a QB2: [1, 2] would straddle both boards, which a 1x2 mesh cannot open."""
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/0"}]),
    ])
    assert container.pick_free_devices(
        2, dev_root=_dev_root(tmp_path), sys_root=_sys_root(tmp_path)) == [2, 3]


@pytest.mark.parametrize("count, busy, want", [
    (2, [], [0, 1]),
    (4, [], [0, 1, 2, 3]),
    (1, [], [0]),
    (1, [0], [1]),   # fill the part-used board, keep {2, 3} whole for a 2-chip serve
    (1, [2], [3]),
])
def test_board_aware_choices(tmp_path, monkeypatch, real_picker, count, busy, want):
    _fake_docker(monkeypatch, ps_ids=["a"] if busy else [], inspected=[
        _container(devices=[{"PathOnHost": f"/dev/tenstorrent/{c}"} for c in busy]),
    ])
    assert container.pick_free_devices(
        count, dev_root=_dev_root(tmp_path), sys_root=_sys_root(tmp_path)) == want


def test_a_multi_chip_pick_refuses_free_chips_that_straddle_boards(tmp_path, monkeypatch, real_picker):
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/1"}, {"PathOnHost": "/dev/tenstorrent/2"}]),
    ])
    with pytest.raises(container.ContainerError, match="whole boards"):
        container.pick_free_devices(2, dev_root=_dev_root(tmp_path), sys_root=_sys_root(tmp_path))


def test_without_board_info_the_pick_stays_lowest_first(tmp_path, monkeypatch, real_picker):
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/0"}]),
    ])
    assert container.pick_free_devices(
        2, dev_root=_dev_root(tmp_path), sys_root=tmp_path / "nope") == [1, 2]


def test_single_chip_cards_are_picked_lowest_first(tmp_path, monkeypatch, real_picker):
    """Four p150 cards: every board is one chip, so any free chips make a valid set."""
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/0"}]),
    ])
    serials = {0: "S0", 1: "S1", 2: "S2", 3: "S3"}
    assert container.pick_free_devices(
        2, dev_root=_dev_root(tmp_path), sys_root=_sys_root(tmp_path, serials)) == [1, 2]


# ------------------------------------------------------------------------ ensure_devices_free


def test_ensure_devices_free_passes_when_nothing_claims_the_requested_ids(tmp_path, monkeypatch):
    _fake_docker(monkeypatch, ps_ids=[])
    # dev_root, not the real /dev/tenstorrent: ensure_devices_free inventories the host now,
    # so without this the test depends on the runner having a card.
    container.ensure_devices_free([0, 1], dev_root=_dev_root(tmp_path))  # must not raise


def test_ensure_devices_free_refuses_an_already_claimed_pin(tmp_path, monkeypatch):
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(devices=[{"PathOnHost": "/dev/tenstorrent/1"}]),
    ])
    with pytest.raises(container.ContainerError, match="chip.*1.*already in use"):
        container.ensure_devices_free([0, 1], dev_root=_dev_root(tmp_path))


def test_ensure_devices_free_raises_scan_unavailable_on_a_broken_scan(tmp_path, monkeypatch):
    _fake_docker(monkeypatch, ps_ids=["a"], inspect_rc=1)
    with pytest.raises(container.DeviceScanUnavailable):
        container.ensure_devices_free([0], dev_root=_dev_root(tmp_path))


def test_ensure_devices_free_refuses_a_chip_this_host_does_not_have(tmp_path, monkeypatch):
    """`--device-id 99` on a four-chip box otherwise passes every earlier check and fails
    minutes later inside docker -- the late failure the flag exists to prevent."""
    _fake_docker(monkeypatch, ps_ids=[])
    with pytest.raises(container.ContainerError, match="does not have"):
        container.ensure_devices_free([99], dev_root=_dev_root(tmp_path))


# ------------------------------------------------ scan failures the preview must tolerate


def test_an_absent_device_root_is_scan_unavailable_not_a_capacity_error(tmp_path):
    """`serve --print` on a machine with no card falls back to the whole-directory preview,
    which it can only do if this is classified as not-knowing rather than a refusal."""
    with pytest.raises(container.DeviceScanUnavailable):
        container.all_device_ids(tmp_path / "nope")


def test_a_missing_docker_binary_reads_as_a_scan_failure(monkeypatch):
    """With no docker at all `_run` raises instead of returning non-zero; `--print` has to
    keep working there, so it must normalise to the same None as an unreachable daemon."""
    def boom(argv, **kw):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(container, "_run", boom)
    assert container._claimed_devices([0, 1]) is None


# ------------------------------------------------------- scoped docker run / reset composition


def _wire(**over):
    raw = json.loads(json.dumps(BASE))
    raw.update(over)
    m = ContainerManifest.model_validate(raw)
    m.validate_semantics()
    return m.to_wire(image_tag="tt-model/my-model:abc123", tt_metal_version="0.72.1",
                     tt_kernel_version="0.1.0", hostname="h",
                     created_at="2026-01-01T00:00:00+00:00")


_SINGLE_CHIP = [{"name": "p150", "hardware": "p150", "mesh_device": "P150",
                 "max_num_seqs": 32, "max_model_len": 131072}]


def _run_argv(m, **kw):
    profile = m.container.resolve_profile()
    launcher = launcher_for(m.container.kind)
    return container.compose_run(
        m, profile, launcher.serve_argv(m, profile), launcher.serve_env(m, profile),
        hf_home_dir=Path("/home/u/.cache/huggingface"),
        cache_dir=Path("/home/u/c"), weight_cache_dir=Path("/home/u/w"),
        tensor_cache_dir=Path("/home/u/t"), include_hf_token=False, **kw,
    )


def _device_flags(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--device"]


def test_scoped_ids_become_one_device_flag_per_chip():
    argv = _run_argv(_wire(), device_ids=[1, 2])
    assert _device_flags(argv) == [
        "/dev/tenstorrent/1:/dev/tenstorrent/1",
        "/dev/tenstorrent/2:/dev/tenstorrent/2",
    ]
    assert "/dev/tenstorrent" not in argv  # never the whole directory alongside them


def test_scoped_ids_are_recorded_as_a_label_for_stop_to_read_back():
    argv = _run_argv(_wire(), device_ids=[1, 2])
    assert f"{container.DEVICES_LABEL}=1,2" in argv


def test_no_ids_keeps_the_whole_directory_and_writes_no_devices_label():
    argv = _run_argv(_wire())
    assert _device_flags(argv) == ["/dev/tenstorrent"]
    assert not [a for a in argv if a.startswith(f"{container.DEVICES_LABEL}=")]


def test_a_single_chip_scope_adds_the_generic_mesh_graph_descriptor():
    """One ASIC of a fused board (half a P300) reports its real board type, which tt-metal
    cannot match to a preset -- without a descriptor it refuses to open the mesh at all."""
    argv = _run_argv(_wire(serve_profiles=_SINGLE_CHIP), device_ids=[3])
    assert ("TT_MESH_GRAPH_DESC_PATH=/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/"
            "p150_mesh_graph_descriptor.textproto") in argv


def test_a_multi_chip_scope_does_not_override_the_real_fabric_topology():
    argv = _run_argv(_wire(), device_ids=[0, 1, 2, 3])
    assert not [a for a in argv if a.startswith("TT_MESH_GRAPH_DESC_PATH=")]


def test_an_author_set_mesh_graph_descriptor_is_never_overridden():
    profiles = json.loads(json.dumps(_SINGLE_CHIP))
    profiles[0]["env"] = {"TT_MESH_GRAPH_DESC_PATH": "/custom/mine.textproto"}
    argv = _run_argv(_wire(serve_profiles=profiles), device_ids=[0])
    assert "TT_MESH_GRAPH_DESC_PATH=/custom/mine.textproto" in argv
    assert len([a for a in argv if a.startswith("TT_MESH_GRAPH_DESC_PATH=")]) == 1


def test_the_reset_container_is_scoped_to_the_same_ids():
    argv = container.compose_reset_mesh("img", device_ids=[2, 3])
    assert _device_flags(argv) == [
        "/dev/tenstorrent/2:/dev/tenstorrent/2",
        "/dev/tenstorrent/3:/dev/tenstorrent/3",
    ]



# ------------------------------------------------- chips held by a host process (v5/v6 serve)


def test_claimed_devices_includes_chips_a_host_process_holds(monkeypatch):
    # A v5/v6 bundle serves as a plain host process, which docker cannot see.
    _fake_docker(monkeypatch, ps_ids=["a"], inspected=[
        _container(labels={container.DEVICES_LABEL: "0"}),
    ])
    monkeypatch.setattr(container, "_host_claimed_devices", lambda: {1}, raising=False)
    assert container._claimed_devices([0, 1, 2, 3]) == {0, 1}
    _fake_docker(monkeypatch)  # nothing in docker at all
    assert container._claimed_devices([0, 1, 2, 3]) == {1}


def test_host_claimed_devices_reads_open_device_fds(tmp_path):
    proc = tmp_path / "proc"
    (proc / "100" / "fd").mkdir(parents=True)
    os.symlink("/dev/tenstorrent/2", proc / "100" / "fd" / "7")
    os.symlink("/dev/null", proc / "100" / "fd" / "0")
    (proc / "200" / "fd").mkdir(parents=True)
    os.symlink("/dev/tenstorrent/3", proc / "200" / "fd" / "9")
    (proc / "300").mkdir()  # exited between listing and reading: no fd dir
    (proc / "self").mkdir()  # not a pid
    locked = proc / "400" / "fd"
    locked.mkdir(parents=True)
    os.symlink("/dev/tenstorrent/0", locked / "3")
    locked.chmod(0)  # another user's process: unreadable, skipped rather than failing
    try:
        found = container._host_claimed_devices(proc)
    finally:
        locked.chmod(0o755)
    assert {2, 3} <= found and 1 not in found
    if not os.access(locked, os.R_OK):
        assert 0 not in found


# ------------------------------------------------------------------------ chips_in_use
#
# Whether a dirty stop may widen its reset to the host's other chips. Every check has to
# clear a chip; one that cannot answer keeps it out of the reset (another user's live mesh).

TID = 0x1234  # a live holder's thread id in the low 30 bits of the mutex word
OWNER_DIED = 0x40000000  # what the kernel leaves when the holder exits without unlocking


def _host(monkeypatch, *, claimed=frozenset(), holders=(), words=None, rdev=None):
    monkeypatch.setattr(container, "all_device_ids", lambda dev_root=None: [0, 1, 2, 3])
    monkeypatch.setattr(container, "_container_claimed_devices",
                        lambda ids: None if claimed is None else set(claimed))
    monkeypatch.setattr(container, "_device_holders",
                        lambda: None if holders is None else list(holders))
    monkeypatch.setattr(container, "_host_lock_word", lambda chip: (words or {}).get(chip, 0))
    monkeypatch.setattr(container, "_device_number",
                        lambda chip: (rdev or {}).get(chip, 500 + chip))


def test_a_chip_every_check_clears_is_free(monkeypatch):
    _host(monkeypatch)
    assert container.chips_in_use([0, 1]) == {}


def test_a_chip_a_container_claims_is_in_use(monkeypatch):
    _host(monkeypatch, claimed={1})
    assert list(container.chips_in_use([0, 1])) == [1]


def test_nothing_is_free_when_docker_cannot_be_asked(monkeypatch):
    _host(monkeypatch, claimed=None)
    assert list(container.chips_in_use([0, 1])) == [0, 1]


def test_nothing_is_free_without_a_scan_of_every_process(monkeypatch):
    """Without root or passwordless sudo another user's server is invisible (rootless docker,
    unreadable /proc/<pid>/fd): such a chip looks free and must still not be reset."""
    _host(monkeypatch, holders=None)
    busy = container.chips_in_use([0, 1])
    assert list(busy) == [0, 1] and "sudo" in busy[0]


@pytest.mark.parametrize("word, held", [(TID, True), (OWNER_DIED | TID, True),
                                        (OWNER_DIED, False), (0, False), (None, True)])
def test_the_hosts_umd_lock_word_decides(monkeypatch, word, held):
    """The kernel clears the holder's id when it dies, so only live holders count; a lock
    file that cannot be read counts as held."""
    _host(monkeypatch, words={0: word})
    assert (0 in container.chips_in_use([0])) is held


def test_a_process_holding_the_umd_lock_in_its_own_namespace_holds_the_chip(monkeypatch):
    """A container with a private ipc namespace keeps the lock in its own /dev/shm, so the host
    file is clean: the scan reads the lock where that process sees it."""
    _host(monkeypatch, holders=[(77, 500, TID, "python3")])
    assert "77" in container.chips_in_use([0, 1])[0]
    assert 1 not in container.chips_in_use([0, 1])


def test_a_process_with_the_node_open_but_no_lock_does_not_hold_it(monkeypatch):
    """A telemetry daemon keeps every chip open without UMD's lock; it runs no device."""
    _host(monkeypatch, holders=[(9, 500, 0, "tt_telemetry_co"), (9, 501, OWNER_DIED, "x")])
    assert container.chips_in_use([0, 1]) == {}


def test_tt_smi_with_the_node_open_holds_it(monkeypatch):
    """tt-smi and tt-flash take no UMD lock, but a reset must not cut a reset or flash short."""
    _host(monkeypatch, holders=[(5, 501, 0, "tt-smi"), (6, 502, 0, "tt-flash")])
    assert sorted(container.chips_in_use([0, 1, 2])) == [1, 2]


def test_holders_are_matched_by_device_number_not_by_the_path_they_opened(monkeypatch):
    """A container may map host chip 2 as /dev/tenstorrent/0; its fd still names chip 2's
    device number."""
    _host(monkeypatch, holders=[(8, 502, TID, "server")])
    assert list(container.chips_in_use([0, 2])) == [2]


#: The host's own mounts, as on a QuietBox 2: /dev/shm is tmpfs 0:29, mounted on /dev.
HOST_MOUNTS = ("33 2 259:2 / / rw - ext4 /dev/nvme0n1p2 rw\n"
               "29 33 0:7 / /dev rw - devtmpfs udev rw\n"
               "35 29 0:29 / /dev/shm rw - tmpfs tmpfs rw\n")


def _kmd(monkeypatch, tmp_path, openers, procs, *, me="NSpid:\t4242"):
    """Without root: the driver lists ``openers[chip]`` pids; ``procs[pid]`` is (comm, NSpid
    line[, mountinfo]) with the host's mounts by default, or None for a /proc entry that cannot
    be read."""
    monkeypatch.setattr(container, "KMD_CHIP_PIDS", str(tmp_path / "kmd" / "{}" / "pids"))
    monkeypatch.setattr(container, "PROC_ROOT", tmp_path / "proc")
    for chip, pids in openers.items():
        (tmp_path / "kmd" / str(chip)).mkdir(parents=True)
        (tmp_path / "kmd" / str(chip) / "pids").write_text("".join(f"{p}\n" for p in pids))
    for pid, info in {"self": ("tt-model", me), **procs}.items():
        d = tmp_path / "proc" / str(pid)
        d.mkdir(parents=True)
        if info is not None:
            comm, nspid, mounts = (*info, HOST_MOUNTS)[:3]
            (d / "comm").write_text(comm + "\n")
            (d / "status").write_text(f"Name:\t{comm}\n{nspid}\nPPid:\t1\n")
            (d / "mountinfo").write_text(mounts)


def test_without_root_a_chip_only_a_host_telemetry_daemon_has_open_is_free(monkeypatch, tmp_path):
    """#228: without root or passwordless sudo no idle chip could be proven free, so a dirty
    stop never reset the rest of the board. The driver lists who has each chip open; a host
    process (tt_telemetry_server keeps every chip open) keeps its UMD lock in the host /dev/shm,
    which is free."""
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [9, 9], 1: []}, {9: ("tt_telemetry_se", "NSpid:\t9")})
    assert container.chips_in_use([0, 1]) == {}


#: A pod with hostPID, as tt_telemetry_server runs on p11t07: its own root and mount ids, but
#: the host's /dev/shm (0:29) mounted in.
POD_MOUNTS = ("6323 2764 0:93 / / rw - overlay overlay rw\n"
              "6351 6323 0:435 / /dev rw - tmpfs tmpfs rw\n"
              "6607 6351 0:29 / /dev/shm rw - tmpfs tmpfs rw\n")


def test_without_root_a_host_pid_pod_that_shares_the_hosts_dev_shm_is_judged_free(monkeypatch,
                                                                                tmp_path):
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [9]}, {9: ("tt_telemetry_se", "NSpid:\t9", POD_MOUNTS)})
    assert container.chips_in_use([0]) == {}


@pytest.mark.parametrize("mounts", [
    # a hostPID pod or a `docker run --pid=host` without the host's /dev/shm: its own tmpfs
    POD_MOUNTS.replace("0:29", "0:600"),
    # the host's tmpfs, but a directory inside it bind-mounted as /dev/shm
    POD_MOUNTS.replace("0:29 / /dev/shm", "0:29 /pod-7 /dev/shm"),
    # no /dev/shm mount at all (apptainer --contain style /dev)
    "".join(POD_MOUNTS.splitlines(keepends=True)[:2]),
    # `unshare -m` then a fresh tmpfs over the host's /dev/shm: the later mount is on top
    HOST_MOUNTS + "900 35 0:601 / /dev/shm rw - tmpfs none rw\n",
    # `unshare -m` then a fresh /dev over /dev, which hides the host's /dev/shm
    HOST_MOUNTS + "901 29 0:602 / /dev rw - tmpfs none rw\n",
], ids=["own-tmpfs", "subdir-bind", "no-shm-mount", "tmpfs-over-shm", "dev-over-dev"])
def test_without_root_a_host_pid_process_with_its_own_dev_shm_holds_the_chip(monkeypatch, tmp_path,
                                                                             mounts):
    """Nate #18 review: a process can share the host's pid namespace and still keep its UMD
    lock in a /dev/shm of its own, which the host lock check never sees. Its mountinfo, which
    anyone can read, tells; any /dev/shm but tt-model's own counts as holding the chip."""
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [9]}, {9: ("python3", "NSpid:\t9", mounts)})
    assert container.chips_in_use([0]) == {
        0: "process 9 (python3) has it open with a /dev/shm of its own (only root can see "
           "whether it runs a device)"}


def test_without_root_a_process_whose_mounts_cannot_be_read_holds_the_chip(monkeypatch, tmp_path):
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [9]}, {9: ("tt_telemetry_se", "NSpid:\t9")})
    (tmp_path / "proc" / "9" / "mountinfo").unlink()
    assert "cannot be inspected" in container.chips_in_use([0])[0]


def test_without_root_a_process_in_a_container_holds_the_chip(monkeypatch, tmp_path):
    """Its UMD lock is in its own /dev/shm, which only root can read."""
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [77]}, {77: ("python", "NSpid:\t77\t1")})
    assert "process 77 (python) in a container" in container.chips_in_use([0])[0]


def test_without_root_tt_smi_holds_the_chip(monkeypatch, tmp_path):
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [5]}, {5: ("tt-smi", "NSpid:\t5")})
    assert container.chips_in_use([0]) == {0: "process 5 (tt-smi) is using it"}


def test_without_root_a_process_that_cannot_be_inspected_holds_the_chip(monkeypatch, tmp_path):
    """hidepid, or another user's process: not proven idle, so not reset."""
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [31]}, {})
    assert "cannot be inspected" in container.chips_in_use([0])[0]


def test_without_root_the_host_lock_still_decides_first(monkeypatch, tmp_path):
    _host(monkeypatch, holders=None, words={0: TID})
    _kmd(monkeypatch, tmp_path, {0: []}, {})
    assert container.chips_in_use([0]) == {0: "a process holds its UMD lock"}


def test_tt_model_in_a_container_cannot_judge_the_drivers_pids(monkeypatch, tmp_path):
    """The driver's pids are the host's; inside a container /proc names other processes."""
    _host(monkeypatch, holders=None)
    _kmd(monkeypatch, tmp_path, {0: [9], 1: []}, {9: ("tt_telemetry_se", "NSpid:\t9")},
         me="NSpid:\t4242\t12")
    busy = container.chips_in_use([0, 1])
    assert list(busy) == [0] and "runs in a container" in busy[0]


def test_device_holders_parses_the_root_scan(monkeypatch):
    seen = []

    def fake(argv, **kw):
        seen.append(argv)
        return _R("761 1ff:2 40000000 tt_telemetry_co\n88 1ff:0 0000002a my server\n")
    monkeypatch.setattr(container, "_run", fake)
    monkeypatch.setattr(container.os, "geteuid", lambda: 1000)
    assert container._device_holders() == [
        (761, os.makedev(0x1ff, 2), OWNER_DIED, "tt_telemetry_co"),
        (88, os.makedev(0x1ff, 0), 0x2a, "my server"),
    ]
    assert seen[0][:3] == ["sudo", "-n", "sh"]  # never prompts


def test_an_unreadable_scan_counts_as_incomplete(monkeypatch):
    """stop() runs this after the container is gone and before its own chips are reset; a
    scan line it cannot parse must make every other chip held, not raise."""
    monkeypatch.setattr(container, "_run", lambda argv, **kw: _R("761 garbage\n"))
    monkeypatch.setattr(container.os, "geteuid", lambda: 1000)
    assert container._device_holders() is None


def test_device_holders_runs_without_sudo_as_root(monkeypatch):
    seen = []
    monkeypatch.setattr(container, "_run", lambda argv, **kw: seen.append(argv) or _R(""))
    monkeypatch.setattr(container.os, "geteuid", lambda: 0)
    assert container._device_holders() == [] and seen[0][0] == "sh"


def test_device_holders_is_none_when_sudo_needs_a_password(monkeypatch):
    monkeypatch.setattr(container, "_run", lambda argv, **kw: _R("", 1))
    monkeypatch.setattr(container.os, "geteuid", lambda: 1000)
    assert container._device_holders() is None


def test_host_lock_word_reads_the_first_word(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "UMD_CHIP_LOCK", str(tmp_path / "lock_{}"))
    (tmp_path / "lock_0").write_bytes((OWNER_DIED | TID).to_bytes(4, "little") + bytes(52))
    (tmp_path / "lock_1").write_bytes(b"\0\0")  # being created
    assert container._host_lock_word(0) == OWNER_DIED | TID
    assert container._host_lock_word(1) is None
    assert container._host_lock_word(2) == 0  # no UMD locked chip 2 since boot
