# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Shared fixtures for the whole suite."""

import pytest

from tt_kernel import cli, container, hub


@pytest.fixture(autouse=True)
def _no_forced_color(monkeypatch):
    """Keep the offline suite's output deterministic regardless of the runner.

    Rich/click force ANSI colour when they detect a CI environment (``GITHUB_ACTIONS`` /
    ``CI`` / ``FORCE_COLOR``), even for output that is piped, not a TTY. That breaks the
    ``test_cli_output`` "no escape codes when piped" assertions on a GitHub runner while they
    pass on a developer box where those vars are unset. Remove the colour-forcing signals so
    piped output is judged the way a plain pipe would be — the behaviour the tests assert.
    """
    for var in ("GITHUB_ACTIONS", "CI", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _hugepages_reachable(monkeypatch):
    """Treat the real ``/dev/hugepages-1G`` as reachable so device tests stay hermetic.

    The rootless preflight checks writability of ``HUGEPAGES_MOUNT`` with a real
    ``os.access`` (``_reachable_in_userns``), which passes on a provisioned TT host but fails
    on a runner that has no such mount — flagging ``hugepages`` in tests that only mean to
    exercise the device checks. Stub only the real default path; a test that exercises
    hugepages reachability points ``HUGEPAGES_MOUNT`` at its own tmp fake and is unaffected.
    """
    real = container._reachable_in_userns

    def _stub(path, *, mode):
        if str(path) == "/dev/hugepages-1G":
            return True
        return real(path, mode=mode)

    monkeypatch.setattr(container, "_reachable_in_userns", _stub)


#: Captured at import, before any fixture can stub it, so a test that wants the genuine
#: picker (against a faked docker + a temporary device root) can ask for it by fixture.
_REAL_PICK_FREE_DEVICES = container.pick_free_devices


@pytest.fixture
def real_picker(monkeypatch):
    """Undo ``_no_real_device_scan`` for a test that exercises the picker itself."""
    monkeypatch.setattr(container, "pick_free_devices", _REAL_PICK_FREE_DEVICES)
    return _REAL_PICK_FREE_DEVICES


_REAL_PREFETCH_BUNDLE_WEIGHTS = cli._prefetch_bundle_weights


@pytest.fixture(autouse=True)
def _no_bundle_weights_prefetch(monkeypatch):
    """Stop a bundle serve from downloading the manifest's (often real) weights repo.

    ``serve`` prefetches a v5/v6 bundle's weights before run.sh; fixtures that pin a real
    public repo would otherwise download gigabytes. Tests of the prefetch opt back in with
    ``real_bundle_prefetch``.
    """
    monkeypatch.setattr(cli, "_prefetch_bundle_weights", lambda entry, **kw: None)


@pytest.fixture
def real_bundle_prefetch(monkeypatch):
    """Undo ``_no_bundle_weights_prefetch``; the Hub counts as reachable unless re-patched."""
    monkeypatch.setattr(cli, "_prefetch_bundle_weights", _REAL_PREFETCH_BUNDLE_WEIGHTS)
    monkeypatch.setattr(hub, "reachable", lambda timeout=5.0: True)


@pytest.fixture(autouse=True)
def _no_real_device_scan(monkeypatch):
    """Stub the free-chip picker so no test shells out to docker or reads /dev/tenstorrent.

    ``container.pick_free_devices`` is the one thing ``serve_container``'s real-launch path
    calls that per-test setup doesn't already mock, and it genuinely inspects the host
    (``docker ps``/``inspect``, ``/dev/tenstorrent``) — exactly what a unit test must not
    depend on. Ascending indices match the picker's own real contract, so tests asserting on
    device flags see the same low numbers an uncontended host would produce. A test that
    exercises the picker itself re-patches this within its own body.
    """
    monkeypatch.setattr(container, "pick_free_devices",
                        lambda count, dev_root=None: list(range(count)))


@pytest.fixture(autouse=True)
def _no_real_proc_scan(monkeypatch):
    """Keep ``_claimed_devices`` from reading this host's real ``/proc`` for open chip fds.

    A box running a real TT workload would otherwise make chips look claimed in every test.
    Tests of the scan itself call it with their own ``proc_root``.
    """
    real = container._host_claimed_devices
    monkeypatch.setattr(container, "_host_claimed_devices",
                        lambda proc_root=None: real(proc_root) if proc_root else set())


#: The real label listing, for the tests that exercise it against a faked ``_run``.
_REAL_LABELLED_CONTAINERS = container.labelled_containers


@pytest.fixture(autouse=True)
def _no_real_container_listing(monkeypatch):
    """Keep ``labelled_containers`` from asking this host's docker which containers exist."""
    monkeypatch.setattr(container, "labelled_containers", lambda **kw: [])


@pytest.fixture
def real_labelled_containers(monkeypatch):
    monkeypatch.setattr(container, "labelled_containers", _REAL_LABELLED_CONTAINERS)
    return _REAL_LABELLED_CONTAINERS
@pytest.fixture(autouse=True)
def _no_real_board_scan(monkeypatch, tmp_path_factory):
    """Keep ``chip_boards`` off this host's real sysfs; board tests pass their own ``sys_root``."""
    monkeypatch.setattr(container, "TT_SYS_CLASS", str(tmp_path_factory.getbasetemp() / "no-tt-sysfs"))


@pytest.fixture(autouse=True)
def _no_real_hub_api(monkeypatch):
    """Forbid accidental live Hub I/O in offline tests; Hub tests stub ``hub._api``."""
    def _blocked():
        raise AssertionError("Offline test attempted live Hugging Face Hub I/O via hub._api()")

    monkeypatch.setattr(hub, "_api", _blocked)
