# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Compose and drive ``docker`` invocations for a container (v5.1) package.

Everything here is either pure argv composition — unit-testable, and asserted through
``serve --print`` — or a thin subprocess wrapper. Nothing in this module imports ttnn,
reads a manifest file, or touches the Hub.

The docker flags are not folklore; each one is load-bearing:

- ``--device`` — scoped to the specific chip(s) a profile needs (picked by
  ``pick_free_devices``, or pinned with ``--device-id``), not the whole
  ``/dev/tenstorrent`` directory. tt-metal/UMD takes a host-wide lock on every chip it can SEE
  during cluster bring-up, not just the one it computes on, and holds it for the container's
  whole life — so handing over the whole directory means a second container, even one that
  wants a different chip, hangs forever the moment it opens its own cluster.
- ``--ipc host`` — shared memory with the host. This is also why the device scoping above
  matters: it is what makes that UMD lock visible across containers in the first place.
- the hugepages mount, **verbatim**: umd matches ``/proc/mounts`` against
  ``^(nodev|hugetlbfs) (/dev/hugepages-1G) hugetlbfs …$``, so binding a subdirectory or
  a different dst silently fails that regex and device-open fails minutes later.
- the HF cache mounted **read-write** at ``HF_HOME``: model classes call
  ``snapshot_download`` at load time, and ``--trust-remote-code`` writes to
  ``HF_MODULES_CACHE``. Weights are the only thing that ever touches the host.
- a per-model host dir at ``TT_METAL_CACHE``: the JIT kernel/trace cache. Persisting it
  across boots is the difference between a ~6-minute and a ~15-minute start.
- ``--user``: everything the container writes lands in bind mounts the host user owns
  (the HF cache, the kernel cache), so it must write AS that user. A baked-in uid cannot
  work — 1000 and 1001 are both common — and mismatched ownership fails as ``Permission
  denied`` from the JIT, minutes into a boot. The value is NOT simply the host uid:
  ``--user`` names an identity in the CONTAINER's user namespace, so under rootless
  Docker it has to be ``0:0``. See ``container_user``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from . import compat
from .manifest import DEFAULT_PORT, Manifest, ServeProfile

#: Docker label applied to every container and used to find ours again.
LABEL = "org.tenstorrent.tt-model"

#: Which specific chip indices a container was launched with (absent => the whole
#: directory). Read back by ``stop`` to scope a dirty-mesh reset, and by ``pick_free_devices``
#: to know exactly what one of our own containers holds without re-parsing its device mounts.
DEVICES_LABEL = f"{LABEL}.devices"
#: Instance name of a serve started with ``--name``, so one model+profile can run more than once.
INSTANCE_LABEL = f"{LABEL}.instance"
_INSTANCE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")

#: Namespace for DESCRIPTIVE labels a UI (e.g. TT Studio) reads so it does not have to
#: reverse-engineer a served package from its repo name, image name, or routes (issue #140).
#: Distinct from the ``org.tenstorrent.tt-model.*`` labels above, which are operational (we use
#: them to FIND and manage our own containers). Only facts the manifest already knows are emitted;
#: a semantic task taxonomy (chat / image_generation / ...) needs a manifest field and is a
#: deliberate follow-up, so it is NOT guessed here.
DESCRIPTOR_LABEL_NS = "tt.model"


def descriptor_labels(m: Manifest, profile: ServeProfile, port: int) -> Dict[str, str]:
    """The ``tt.model.*`` descriptor labels for a container serve, derived from the manifest.

    Answers a UI's "what is this package?" from what the manifest already encodes: the serving
    stack (``kind``), whether it speaks the OpenAI chat API (``launchers.openai_compatible``:
    the kind's fact, or a co-host group's members), whether tool calling / reasoning parsing are on for this profile, the
    port, and the schema. It does not invent a ``task`` value — that
    would need a new authored field (#140 open question) — so an image-gen package is reported as
    ``kind=tt-dit-server`` / ``openai_compatible=false`` (enough to stop a consumer registering it
    as chat) rather than mislabelled.
    """
    from .launchers import openai_compatible  # deferred: launchers -> boot_progress -> container

    spec = m.container
    assert spec is not None
    caps = profile.capabilities
    return {
        f"{DESCRIPTOR_LABEL_NS}.kind": spec.kind,
        f"{DESCRIPTOR_LABEL_NS}.openai_compatible": _b(openai_compatible(spec.kind, spec.runtime)),
        f"{DESCRIPTOR_LABEL_NS}.tool_calling": _b(bool(caps and caps.tool_parser)),
        f"{DESCRIPTOR_LABEL_NS}.reasoning": _b(bool(caps and caps.reasoning_parser)),
        f"{DESCRIPTOR_LABEL_NS}.port": str(port),
        f"{DESCRIPTOR_LABEL_NS}.manifest_schema": m.schema_version,
    }


def published_ports(m: Manifest, profile: ServeProfile) -> List[int]:
    """Host ports a serve publishes: the profile's port, or every member's for a co-host kind."""
    from .launchers import launcher_for  # deferred: launchers -> boot_progress -> container

    spec = m.container
    assert spec is not None
    hook = getattr(launcher_for(spec.kind), "published_ports", None)
    return hook(m, profile) if hook else [profile.port or DEFAULT_PORT]


def port_span(m: Manifest, profile: ServeProfile) -> int:
    """How many consecutive host ports from the serve's port it publishes. A co-host profile's
    member ports can leave gaps (members 0 and 2, then the status port), so a free-port walk
    must check the whole range, not just as many ports as are published."""
    ports = published_ports(m, profile.model_copy(update={"port": DEFAULT_PORT}))
    return max(ports) - DEFAULT_PORT + 1


def _b(value: bool) -> str:
    return "true" if value else "false"

# SIGTERM lets the server close the mesh on its way out; SIGKILL does not, and leaves the
# devices needing a reset before anything can open them again. Boot alone is ~10 minutes,
# so the grace period is deliberately generous.
STOP_TIMEOUT_S = 120
#: The grace for a server whose log never showed its ready line: one stuck in boot (at device
#: open, or spinning in a load) does not act on SIGTERM, and waiting the full grace only
#: delays the kill and the reset that follow anyway.
STOP_TIMEOUT_UNREADY_S = 15

# 128 + SIGKILL(9): docker's grace period expired and it hard-killed the server.
SIGKILL_EXIT_CODE = "137"

#: Cap on the dirty-mesh `tt-smi -r` a dirty `stop` runs. Generous (a real reset is tens of
#: seconds) but finite, so a wedged reset container cannot hang `tt-model stop` forever.
RESET_TIMEOUT_S = 180

#: How long `serve` WATCHES the container for the launcher's ready line before it stops
#: watching. It bounds the watch, not the container: on expiry the container keeps booting
#: and the user is pointed at `tt-model logs -f` / `tt-model stop`. It is long because
#: everything after `docker run` is on this clock -- a cold JIT (~10 min), a large multi-chip
#: load, and, with `--no-weights` / `--local-only`, a multi-hundred-GB weight download inside
#: the container on whatever link the box has. `TT_MODEL_READY_TIMEOUT=<seconds>` overrides
#: it (see ``ready_timeout_s``); `--detach` skips the wait entirely.
READY_TIMEOUT_S = 4 * 3600


class ContainerError(RuntimeError):
    """A docker operation that must not proceed. The message is user-facing."""


class DeviceScanUnavailable(ContainerError):
    """The host couldn't be inspected to see which tt devices are free (docker
    unreachable, unparsable output) -- distinct from a successful scan finding too few
    free chips, so a caller that can tolerate not knowing (``serve --print``'s best-effort
    preview) can fall back for THIS reason without also swallowing a genuine "board's too
    busy" refusal, which must still surface as an error.
    """


# --------------------------------------------------------------------------- preflight

#: Docker < 25 does not emit an OCI layout from `docker save`, which `oci.save` requires.
MIN_DOCKER_MAJOR = 25

#: umd matches /proc/mounts against this exact mount point. A subdirectory, a different
#: dst, or 2M hugepages all fail that match — and the failure surfaces as a device-open
#: error MINUTES into a boot, nowhere near the cause.
HUGEPAGES_MOUNT = "/dev/hugepages-1G"

TT_DEVICE = "/dev/tenstorrent"
#: sysfs class of the KMD; each ``tenstorrent!N`` entry has the chip's board ``tt_serial``.
TT_SYS_CLASS = "/sys/class/tenstorrent"


@dataclass(frozen=True)
class Requirement:
    name: str
    ok: bool
    detail: str      # what was found
    fix: str = ""    # what to do about it, when not ok


def _docker_version() -> Optional[str]:
    if shutil.which("docker") is None:
        return None
    r = _run(["docker", "version", "--format", "{{.Server.Version}}"],
             capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def docker_is_rootless() -> bool:
    """Check if the daemon is running rootless.

    Asked of the DAEMON, because the alternatives are only conventions: a context can be
    named anything, and DOCKER_HOST pointing into /run/user is a habit, not a guarantee.
    Returns False when docker is missing or unreachable, so callers that must work on any
    host (``serve --print``) can probe unconditionally.
    """
    if shutil.which("docker") is None:
        return False
    try:
        r = _run(["docker", "info", "--format", "{{.SecurityOptions}}"],
                 capture_output=True, text=True)
    except OSError:
        return False
    return r.returncode == 0 and "name=rootless" in (r.stdout or "")


def container_user(*, rootless: bool) -> str:
    """The ``--user`` value that makes container writes land as the host user.

    ``--user`` selects an identity in the CONTAINER's user namespace; ``os.getuid()`` is a
    HOST identity. With no namespace in play the two coincide, which is why the plain host
    uid is right for a rootful daemon. Rootless Docker maps the invoking user to container
    uid 0, so passing the host uid there selects an identity that maps back out to an
    unrelated subuid (100000 + uid - 1) owning nothing: every bind mount becomes
    unwritable and the host user's own files read as root.
    """
    return "0:0" if rootless else f"{os.getuid()}:{os.getgid()}"


def _reachable_in_userns(path: Path, *, mode: int) -> bool:
    """Would the container's mapped identity have ``mode`` (an ``os.access`` mask) here?

    Not ``os.access``: that consults our SUPPLEMENTARY groups, and a rootless container
    gets a single gid mapping rather than the host user's group list — so access granted
    only by group membership (the usual ``root:tenstorrent`` device story) disappears
    inside the namespace. Judged the way the kernel will judge it there: owner bits when
    we own the file, group bits only for our PRIMARY gid, otherwise other bits.
    """
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_uid == os.getuid():
        shift = 6
    elif st.st_gid == os.getgid():
        shift = 3
    else:
        shift = 0
    want = 0
    if mode & os.R_OK:
        want |= 0o4
    if mode & os.W_OK:
        want |= 0o2
    if mode & os.X_OK:
        want |= 0o1
    return (st.st_mode >> shift) & want == want


# What to do about a path a rootless container cannot reach. Group membership is
# deliberately NOT offered: it is the reflex fix, and it does not work here.
_ROOTLESS_DEVICE_FIX = (
    "under rootless Docker the container's identity is your own uid, and your "
    "supplementary groups are NOT mapped into its namespace — so adding yourself to a "
    "group does not help. The nodes must be readable/writable by you directly.\n"
    "  now:      sudo setfacl -m u:$USER:rw /dev/tenstorrent/*\n"
    "  persist:  tt-kmd ships /lib/udev/rules.d/udev-50-tenstorrent.rules with "
    '`SUBSYSTEM=="tenstorrent", MODE="0666"` — restore that (udev recreates the nodes '
    "on every boot), then `sudo udevadm control --reload && sudo udevadm trigger "
    "--subsystem-match=tenstorrent`\n"
    "  or:       serve against a rootful daemon instead (unset DOCKER_HOST)"
)

_ROOTLESS_HUGEPAGES_FIX = (
    "the mount must be writable by your uid directly — a rootless container does not "
    "carry your supplementary groups into its namespace.\n"
    f"  now:      sudo mount -o remount,mode=0777 {HUGEPAGES_MOUNT}\n"
    "  persist:  tt-metal's mount unit already uses mode=0777 — check "
    "`systemctl cat 'dev-hugepages\\x2d1G.mount'` and restore that option if it has "
    "been changed\n"
    "  or:       serve against a rootful daemon instead (unset DOCKER_HOST)"
)


def _unreachable_devices(dev_root: Path) -> List[str]:
    """Which /dev/tenstorrent nodes a rootless container could not open read-write.

    The directory needs search, then every numbered node needs read-write: umd opens all
    of them, so one unreachable board is a failed boot rather than a smaller mesh.
    """
    if not _reachable_in_userns(dev_root, mode=os.R_OK | os.X_OK):
        return [str(dev_root)]
    try:
        nodes = sorted(p for p in dev_root.iterdir() if p.name.isdigit())
    except OSError:
        return [str(dev_root)]
    return [p.name for p in nodes
            if not _reachable_in_userns(p, mode=os.R_OK | os.W_OK)]


def preflight(*, need_devices: bool, proc_mounts: Optional[Path] = None,
              dev_root: Optional[Path] = None,
              rootless: Optional[bool] = None) -> List[Requirement]:
    """Check what this host must have, before anything slow or opaque happens.

    Every one of these fails LATE and unhelpfully if left unchecked: a missing hugepages
    mount surfaces as a device-open error ten minutes into a boot, and an old Docker only
    shows up when ``oci.save`` finds no OCI layout after a multi-hour build.

    ``need_devices`` is False for operations that only move bytes (``pull``, ``push``):
    those work fine on a machine with no card attached.

    Under a rootless daemon the device and hugepage checks get stricter: the container's
    identity there cannot rely on group membership, so a host that a rootful run handles
    fine may be unusable — and that failure would otherwise land minutes into a boot.
    """
    out: List[Requirement] = []
    if rootless is None:
        rootless = docker_is_rootless()

    version = _docker_version()
    if version is None:
        out.append(Requirement(
            "docker", False, "not found or daemon unreachable",
            "install Docker and ensure the daemon is running; add yourself to the "
            "`docker` group (`sudo usermod -aG docker $USER`, then log out and in) so it "
            "works without sudo",
        ))
    else:
        m = re.match(r"(\d+)", version)
        major = int(m.group(1)) if m else 0
        ok = major >= MIN_DOCKER_MAJOR
        out.append(Requirement(
            # the mode rides along in the detail rather than as its own row: it is not a
            # pass/fail, but it decides what --user must be and is worth seeing.
            "docker", ok, f"{version} (rootless)" if rootless else version,
            "" if ok else (
                f"Docker >= {MIN_DOCKER_MAJOR} is required: earlier versions do not emit "
                "an OCI layout from `docker save`, which packaging and loading rely on "
                "(installing `skopeo` is an alternative)"
            ),
        ))

    if not need_devices:
        return out

    dev = Path(dev_root) if dev_root is not None else Path(TT_DEVICE)
    if not dev.exists():
        out.append(Requirement(
            "tt devices", False, "missing",
            f"{TT_DEVICE} does not exist — the Tenstorrent kernel driver (tt-kmd) is not "
            "loaded, or this is not a machine with a card",
        ))
    else:
        unreachable = _unreachable_devices(dev) if rootless else []
        out.append(Requirement(
            "tt devices", not unreachable,
            str(dev) if not unreachable else
            f"{', '.join(unreachable)} not accessible to your uid",
            "" if not unreachable else _ROOTLESS_DEVICE_FIX,
        ))

    mounts = Path(proc_mounts) if proc_mounts is not None else Path("/proc/mounts")
    try:
        text = mounts.read_text()
    except OSError:
        text = ""
    mounted = any(
        len(parts) > 2 and parts[1] == HUGEPAGES_MOUNT and parts[2] == "hugetlbfs"
        for parts in (ln.split() for ln in text.splitlines())
    )
    if mounted and rootless and not _reachable_in_userns(
            Path(HUGEPAGES_MOUNT), mode=os.W_OK | os.X_OK):
        out.append(Requirement(
            "hugepages", False, f"{HUGEPAGES_MOUNT} not writable by your uid",
            _ROOTLESS_HUGEPAGES_FIX,
        ))
        return out
    out.append(Requirement(
        "hugepages", mounted,
        HUGEPAGES_MOUNT if mounted else f"{HUGEPAGES_MOUNT} not mounted",
        "" if mounted else (
            f"mount 1G hugepages at exactly {HUGEPAGES_MOUNT} — umd matches that path in "
            "/proc/mounts, so a different mount point silently fails and the container "
            "then dies on device open, minutes into the boot. This is normally set up by "
            "the tt-metal host provisioning (see tt-metal's installation docs)"
        ),
    ))
    return out


def preflight_failures(reqs: List[Requirement]) -> List[Requirement]:
    return [r for r in reqs if not r.ok]


# Device Allocation
# Matches one numbered chip node, however a container's device access is granted --
# either `--device` (HostConfig.Devices) or a bind mount (Mounts) point at it directly.
_TT_NODE_RE = re.compile(r"^/dev/tenstorrent/(\d+)$")


def _grant_claims_everything(path: str) -> bool:
    """Does this host path hand over the WHOLE board rather than one node?

    ``/dev/tenstorrent`` itself obviously does, but so does any ANCESTOR of it -- a
    ``--volume /dev:/dev`` or a bare ``--device /dev`` exposes every ``/dev/tenstorrent/*``
    node just as completely, while matching neither the directory nor the per-node pattern.
    Reading such a grant as "claims nothing" is the failure that matters here, so anything
    at or above the device root counts as the whole board.

    Compared segment by segment rather than by string prefix: a prefix test has to special-
    case the root (``/``) and still says yes to ``/dev/tenstorrent-foo``, which is a
    different directory entirely.
    """
    if not path:
        return False
    want = TT_DEVICE.strip("/").split("/")        # ["dev", "tenstorrent"]
    have = [seg for seg in path.split("/") if seg]  # "/" -> [], "/dev" -> ["dev"]
    return len(have) <= len(want) and have == want[:len(have)]


def _parse_device_ids(raw: str) -> Optional[List[int]]:
    """A comma list of ints from a docker label value, or None if it is absent or malformed.

    All-or-nothing on purpose. Dropping the tokens that fail to parse would silently NARROW
    the scope -- ``0,garbage`` would reset chip 0 and leave chip 1 dirty -- whereas None
    falls back to the whole-directory reset, which is over-broad but never leaves a chip
    unrecovered. The label is the only scope metadata left once the container is gone.
    """
    fields = [x.strip() for x in raw.split(",") if x.strip()]
    if not fields or not all(f.isdigit() for f in fields):
        return None
    return [int(f) for f in fields]


def _shares_host_ipc(info: dict, by_id: Dict[str, dict]) -> bool:
    """Does this container end up in the HOST ipc namespace, directly or by joining?

    ``IpcMode`` is ``host``, ``private``, ``shareable``, or ``container:<id>`` -- and that
    last one is why this is not a string compare: a container that joins a ``--ipc host``
    container's namespace is just as exposed to the UMD lock as if it had asked for the host
    namespace itself. The chain is followed through the containers we inspected, and anything
    that cannot be resolved (a target we cannot see, a cycle) is treated as shared, because
    the safe answer when we cannot tell is "it might be contending".
    """
    mode = ((info.get("HostConfig") or {}).get("IpcMode") or "")
    seen: Set[str] = set()
    while mode.startswith("container:"):
        ref = mode.split(":", 1)[1]
        if ref in seen:
            return True
        seen.add(ref)
        target = by_id.get(ref) or next(
            (v for k, v in by_id.items() if k.startswith(ref)), None)
        if target is None:
            return True
        mode = ((target.get("HostConfig") or {}).get("IpcMode") or "")
    return mode == "host"


def _claimed_from_container(info: dict, all_ids: Sequence[int], *,
                            host_ipc: Optional[bool] = None) -> Set[int]:
    """Chip ids one ``docker inspect`` entry claims (every id, if it holds the whole
    directory) -- from any container, ours or not.

    A claim is read from the container's ACTUAL grant: ``HostConfig.Devices`` covers
    ``--device``, ``Mounts`` covers a bind mount used instead (some tools mount a node with
    ``--mount``/``--volume``) -- but only when it shares the HOST ipc namespace
    (``--ipc host``), which is the one thing that actually exposes it to the UMD lock this
    scheme protects against. A container with a private ipc namespace cannot contend for that
    lock no matter what it has mounted, so it claims nothing here -- this is what keeps a
    device-management service (e.g. tt-studio's backend, which mounts the whole directory for
    telemetry but runs with a private namespace) from making every chip look permanently busy.

    ``DEVICES_LABEL`` (written by ``compose_run``) is UNIONED in, never substituted for the
    grant. Labels are attacker- and accident-controllable — anything can `docker run --label
    org.tenstorrent.tt-model.devices=0` while actually mounting chip 1 — so treating one as
    authoritative would let metadata HIDE a held chip and hand it to the next serve. Folded in
    this way it can only ever over-claim, which is the direction that fails safe. For our own
    containers the two agree, so this changes nothing about them.

    A ``--privileged`` container is a separate case: it can reach every ``/dev/tenstorrent/*``
    node through the disabled device cgroup without any of it appearing in ``Devices`` or
    ``Mounts`` at all, so (combined with ``--ipc host``) it is conservatively treated as
    claiming everything rather than silently reading as free.
    """
    labels = (info.get("Config") or {}).get("Labels") or {}
    own = labels.get(DEVICES_LABEL) or ""
    ids: Set[int] = {int(x) for x in own.split(",") if x.strip().isdigit()}

    host_config = info.get("HostConfig") or {}
    if not (host_config.get("IpcMode") == "host" if host_ipc is None else host_ipc):
        return ids
    if host_config.get("Privileged"):
        return set(all_ids)

    granted = [(d.get("PathOnHost") or "") for d in host_config.get("Devices") or []]
    granted += [(mnt.get("Source") or "") for mnt in info.get("Mounts") or []]
    for path in granted:
        path = path.rstrip("/") or "/"
        if _grant_claims_everything(path):
            return set(all_ids)
        m = _TT_NODE_RE.match(path)
        if m:
            ids.add(int(m.group(1)))
    return ids


def _host_claimed_devices(proc_root: Path = Path("/proc")) -> Set[int]:
    """Chip ids a host process holds open (a ``/proc/<pid>/fd`` link to ``/dev/tenstorrent/N``).

    Covers what docker cannot see, chiefly a v5/v6 bundle server, which is a plain host
    process. Best-effort: an unreadable or vanished process is skipped, never an error.
    """
    ids: Set[int] = set()
    try:
        pids = [p for p in proc_root.iterdir() if p.name.isdigit()]
    except OSError:
        return ids
    for pid in pids:
        try:
            fds = list((pid / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                m = _TT_NODE_RE.match(os.readlink(fd))
            except OSError:
                continue
            if m:
                ids.add(int(m.group(1)))
    return ids


def _claimed_devices(all_ids: Sequence[int]) -> Optional[Set[int]]:
    """Chip ids already claimed by ANY running container or host process, or None on a scan
    failure (see ``_container_claimed_devices``)."""
    claimed = _container_claimed_devices(all_ids)
    return None if claimed is None else claimed | _host_claimed_devices()


def _container_claimed_devices(all_ids: Sequence[int]) -> Optional[Set[int]]:
    """Chip ids already claimed by ANY running container, or None on a scan failure.

    Host-wide by design, not scoped to ``label={LABEL}``: the UMD lock this whole scheme
    protects against is shared through ``--ipc host`` regardless of who launched the other
    container, so a tt-studio or tt-inference-server container has to count too. None means
    docker itself could not be asked (not installed, daemon unreachable, unparsable output)
    -- callers must refuse to guess then, not silently proceed as if nothing were claimed.
    ``OSError`` is normalised into that same None: with no docker binary at all ``_run``
    raises rather than returning non-zero, and ``serve --print`` has to keep working there.
    """
    try:
        ps = _run(["docker", "ps", "-q"], capture_output=True, text=True)
        if ps.returncode != 0:
            return None
        ids = ps.stdout.split()
        if not ids:
            return set()
        inspected = _run(["docker", "inspect", *ids], capture_output=True, text=True)
        if inspected.returncode != 0:
            return None
    except OSError:
        return None
    try:
        containers = json.loads(inspected.stdout)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    # Shape-check before indexing: a daemon that answers with anything but the documented
    # list-of-objects is "could not be asked", not "nothing is claimed".
    if not isinstance(containers, list) or not all(isinstance(c, dict) for c in containers):
        return None
    by_id = {info["Id"]: info for info in containers if info.get("Id")}
    claimed: Set[int] = set()
    for info in containers:
        claimed |= _claimed_from_container(
            info, all_ids, host_ipc=_shares_host_ipc(info, by_id))
    return claimed


def all_device_ids(dev_root: Optional[Path] = None) -> List[int]:
    """Every numbered chip node under ``/dev/tenstorrent``, sorted.

    An unreadable/absent root is ``DeviceScanUnavailable``, not a plain ``ContainerError``:
    "this machine has no tt devices to inventory" is the same class of not-knowing as "docker
    could not be asked", and ``serve --print`` has to stay usable on a machine with no card.
    """
    root = dev_root or Path(TT_DEVICE)
    try:
        return sorted(int(p.name) for p in root.iterdir() if p.name.isdigit())
    except OSError as e:
        raise DeviceScanUnavailable(f"could not list {root}: {e}") from e


def chip_boards(sys_root: Optional[Path] = None) -> Dict[int, str]:
    """Chip id -> board serial from sysfs (both chips of a P300 share one); {} when unreadable."""
    root = sys_root or Path(TT_SYS_CLASS)
    boards: Dict[int, str] = {}
    try:
        entries = list(root.iterdir())
    except OSError:
        return boards
    for entry in entries:
        m = re.fullmatch(r"tenstorrent!(\d+)", entry.name)
        if not m:
            continue
        try:
            serial = (entry / "tt_serial").read_text().strip()
        except OSError:
            continue
        if serial:
            boards[int(m.group(1))] = serial
    return boards


def _choose_chips(free: Sequence[int], count: int, boards: Dict[int, str]) -> Optional[List[int]]:
    """Pick ``count`` of the ``free`` chips: whole boards for a multi-chip mesh, and a chip
    from an already part-used board for a smaller one. None when no whole boards are left."""
    members: Dict[str, List[int]] = {}
    for chip, serial in boards.items():
        members.setdefault(serial, []).append(chip)
    sizes = {len(m) for m in members.values()}
    if not boards or not set(free) <= set(boards) or len(sizes) != 1:
        return sorted(free)[:count]
    size = sizes.pop()
    if count >= size > 1 and count % size == 0:
        whole = sorted((sorted(m) for m in members.values() if set(m) <= set(free)), key=min)
        if len(whole) < count // size:
            return None
        return sorted(c for m in whole[:count // size] for c in m)
    # Fewer chips than a board: fill boards that are already partly in use first.
    free_on_board = {s: sum(c in free for c in m) for s, m in members.items()}
    return sorted(sorted(free), key=lambda c: (free_on_board[boards[c]], c))[:count]


def free_hugepages_1g(sys_root: Path = Path("/sys/kernel/mm/hugepages/hugepages-1048576kB")) -> Optional[int]:
    """Free 1G hugepages (UMD maps one per opened chip), or None when the pool cannot be read."""
    try:
        return int((sys_root / "free_hugepages").read_text().strip())
    except (OSError, ValueError):
        return None


def pick_free_devices(count: int, *, dev_root: Optional[Path] = None,
                      sys_root: Optional[Path] = None) -> List[int]:
    """``count`` chip indices not already claimed by any running container, chosen by
    ``_choose_chips``: whole boards for a multi-chip mesh, else the lowest free ids.

    Ascending and deterministic: the common, uncontended case always lands on the same low
    indices, which matches what a model's own hardcoded env (if any) is likely to assume --
    a mismatch then only surfaces under actual contention, and fails fast at device-open
    rather than silently. Raises rather than guesses when the host can't be read or doesn't
    have enough free chips; the alternative is the silent, indefinite UMD lock hang this
    replaces.

    Advisory, not a reservation: nothing is held between this returning and the container
    actually starting (~100ms later), so two serves launched within that window could pick
    the same chip. Deliberately not locked. A host-wide lock around "scan then docker run"
    closes that sliver, but only by making every docker call inside it able to pin a lock
    that blocks EVERY serve on the box -- a worse failure than the one it prevents, which
    is one container hung on the UMD lock and recoverable with `tt-model stop`. Races
    between two serves of the same model+profile are already excluded by docker's own
    container-name uniqueness.
    """
    all_ids = all_device_ids(dev_root or Path(TT_DEVICE))
    claimed = _claimed_devices(all_ids)
    if claimed is None:
        raise DeviceScanUnavailable(
            "could not determine which tt devices are already in use (docker ps/inspect "
            "failed) — refusing to guess"
        )
    free = [i for i in all_ids if i not in claimed]
    if len(free) < count:
        raise ContainerError(
            f"only {len(free)} of {len(all_ids)} tt device(s) are free "
            f"(chip(s) {', '.join(map(str, sorted(claimed))) or 'none'} in use); "
            f"this profile needs {count}"
        )
    chosen = _choose_chips(free, count, chip_boards(sys_root))
    if chosen is None:
        raise ContainerError(
            f"chip(s) {', '.join(map(str, free))} are free but do not make up {count} chip(s) "
            "on whole boards, which a multi-chip mesh needs; stop the serve that shares a "
            "board with them, or pin chips with --device-id"
        )
    return chosen


def ensure_devices_free(device_ids: Sequence[int], *,
                        dev_root: Optional[Path] = None) -> None:
    """Refuse an explicit ``--device-id`` pin naming a chip this host doesn't have or one
    already in use.

    There is no picker to avoid either for an explicit pin, so the same inventory and
    host-wide scan ``pick_free_devices`` applies runs here too -- the operator's choice gets
    checked rather than trusted blind, up front instead of after the image and weight work.
    """
    inventory = all_device_ids(dev_root or Path(TT_DEVICE))
    unknown = sorted(set(device_ids) - set(inventory))
    if unknown:
        raise ContainerError(
            f"--device-id names chip(s) {', '.join(map(str, unknown))}, which this host does "
            f"not have (it has {', '.join(map(str, inventory)) or 'none'})"
        )
    claimed = _claimed_devices(inventory)
    if claimed is None:
        raise DeviceScanUnavailable(
            "could not determine which tt devices are already in use (docker ps/inspect "
            "failed) — refusing to guess"
        )
    busy = sorted(set(device_ids) & claimed)
    if busy:
        raise ContainerError(f"chip(s) {', '.join(map(str, busy))} already in use by another container")


def _require_container(m: Manifest):
    if m.container is None:
        raise ContainerError(
            f"{m.name} is not a container package (schema {m.schema_version}); "
            "this path serves v5.1 packages only"
        )
    return m.container


def image_ref(m: Manifest) -> str:
    """The image reference to run.

    For an HF-hosted image this is the local tag that ``docker load`` produced. For a
    package whose image lives in a real registry it is the ``docker pull`` reference, so
    the same composition works for both without the caller knowing which it got.
    """
    image = _require_container(m).image
    return image.pull_ref or image.tag


def check_instance_name(instance: str) -> None:
    """Refuse an instance name docker or a hostname-style label would choke on."""
    if not _INSTANCE_RE.match(instance):
        raise ContainerError(
            f"instance name {instance!r}: use 1-32 lowercase letters, digits and dashes, "
            "starting with a letter or digit"
        )


def container_name(m: Manifest, profile: ServeProfile, instance: Optional[str] = None) -> str:
    """One container per (model, profile, instance); the ``.`` keeps an instance from
    colliding with a dash-named profile."""
    base = f"tt-model-{m.name}-{profile.name}"
    return f"{base}.{instance}" if instance else base


def labelled_containers(*, model: Optional[str] = None, instance: Optional[str] = None,
                        all_states: bool = False) -> List[Dict[str, str]]:
    """tt-model containers (running only, unless ``all_states``) with the labels that say
    which model, profile, instance, port and chips each one is."""
    labels = {"model": LABEL, "profile": f"{LABEL}.profile", "instance": INSTANCE_LABEL,
              "port": f"{DESCRIPTOR_LABEL_NS}.port", "devices": DEVICES_LABEL}
    fmt = "\t".join(["{{.Names}}", "{{.Status}}"]
                    + [f'{{{{.Label "{v}"}}}}' for v in labels.values()])
    argv = ["docker", "ps", "--filter", f"label={LABEL}={model}" if model else f"label={LABEL}"]
    if instance:
        argv += ["--filter", f"label={INSTANCE_LABEL}={instance}"]
    if all_states:
        argv.append("--all")
    rows = []
    for line in run_or_empty(argv + ["--format", fmt]).splitlines():
        parts = line.split("\t")
        if len(parts) == 2 + len(labels):
            rows.append(dict(zip(["name", "status", *labels], parts)))
    return rows


def hf_home() -> Path:
    return Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))


def _is_within(child: Path, parent: Path) -> bool:
    """Is ``child`` inside ``parent``? Resolved, so a symlinked cache is judged by where it
    actually lands rather than by how it was spelled."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def hub_cache() -> Path:
    """Where ``snapshot_download`` actually writes, resolved the way huggingface_hub does.

    Normally this is ``<HF_HOME>/hub`` and therefore already inside the ``/hf`` mount. But
    ``HF_HUB_CACHE`` can point it somewhere else entirely (a big scratch disk), and it is a
    documented HF variable that ``hf_home()`` alone cannot see. Ask the library rather than
    re-deriving the precedence: getting it wrong means the host downloads weights to one
    place and the container looks in another, and the model silently re-downloads them.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)
    except Exception:  # noqa: BLE001 — old/absent hub: the documented default
        return hf_home() / "hub"


def _safe_name(name: str) -> str:
    """Refuse a name that would escape the managed cache dir when used as a path component.

    ``model_cache_dir`` and ``model_weight_cache_dir`` both build a path from
    ``manifest.name``; ``remove_container`` deletes their shared parent with ``rmtree``, and
    both are ``mkdir``'d and bind-mounted before a run. Authoring validates the name (see
    ``ContainerManifest``), but a hand-crafted *pulled* ``tt_kernel_manifest.json`` reaches
    ``Manifest`` directly, so guard here too — a ``../..`` or absolute name must never drive
    an rmtree, an mkdir, or a mount outside the cache root.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name or ""):
        raise ContainerError(
            f"unsafe container name {name!r}: refusing to derive a filesystem path from it "
            "(expected a lowercase slug). Re-publish the package with a valid name."
        )
    return name


def model_cache_dir(m: Manifest) -> Path:
    """Host-side JIT kernel cache, per model. Survives container removal on purpose."""
    return compat.cache_dir() / _safe_name(m.name) / "cache"


def model_weight_cache_dir(m: Manifest) -> Path:
    """Host-side converted-weight cache, per model. Survives container removal.

    Distinct from the JIT kernel cache above: this holds weights already converted to
    device layout. Without it a diffusion model reconverts them on every start. Measured
    on FLUX.2 (32B transformer + 24B encoder, 2x2 mesh): 291s to ready while writing the
    cache, 80s reading it.

    It costs disk roughly equal to the weights themselves — 105 GB for FLUX.2, on top of
    the ~106 GB the HF cache already holds — because converted tensors are stored per
    checkpoint, parallel config and mesh shape. That is a real tradeoff on a small disk,
    not a free win. Delete this directory to reclaim it; the next boot reconverts.

    Keyed per model to match ``model_cache_dir`` — same ``_safe_name`` guard, same parent,
    which is what lets ``remove_container`` drop both in one rmtree; tt_dit keys its own
    subdirectories by checkpoint, parallel config and mesh shape, so nothing collides
    inside one tree.
    """
    return compat.cache_dir() / _safe_name(m.name) / "weights"


def model_tensor_cache_dir(m: Manifest) -> Path:
    """Host-side tt_transformers tensor cache, per model. Survives container removal.

    ``tt_transformers`` writes weights converted to device layout here (its ``TT_CACHE_PATH``),
    the direct analogue of ``model_weight_cache_dir`` for the tt_dit stack. Without a bind mount
    it lands in the container's writable layer and is discarded by the ``docker rm`` in
    ``remove_container`` on every ``stop`` — so the cache is cold on *every* boot, not just the
    first, and every ``serve`` regenerates it from scratch.

    Keyed per model to match ``model_cache_dir`` — same ``_safe_name`` guard, same parent — so
    ``remove_container``'s single rmtree of that parent drops this too, with no extra bookkeeping.
    """
    return compat.cache_dir() / _safe_name(m.name) / "tensors"


def compose_run(
    m: Manifest,
    profile: ServeProfile,
    argv: List[str],
    env: Dict[str, str],
    *,
    detach: bool = True,
    device_ids: Optional[Sequence[int]] = None,
    hf_home_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    weight_cache_dir: Optional[Path] = None,
    tensor_cache_dir: Optional[Path] = None,
    hub_cache_dir: Optional[Path] = None,
    include_hf_token: Optional[bool] = None,
    rootless: bool = False,
    instance: Optional[str] = None,
) -> List[str]:
    """The full ``docker run`` argv for one serve profile.

    Pure: the only environment it reads is ``HF_HOME``/``HF_HUB_CACHE``/``HF_TOKEN``, and
    all can be overridden by the caller so tests never depend on the developer's shell.
    ``rootless`` is passed in rather than probed here for the same reason — the caller
    resolves it with ``docker_is_rootless()``; the safe default matches a rootful daemon.

    ``device_ids``, when given, scopes the container to exactly those ``/dev/tenstorrent/<N>``
    nodes instead of the whole directory -- see the module docstring for why that matters.
    The caller supplies it from ``pick_free_devices`` or an explicit ``--device-id`` in the
    normal case; ``None`` is the whole-directory fallback for a caller that has no chip
    count to work with at all (e.g. a non-container launcher).
    """
    _require_container(m)
    port = profile.port or DEFAULT_PORT
    hf = Path(hf_home_dir) if hf_home_dir is not None else hf_home()
    cache = Path(cache_dir) if cache_dir is not None else model_cache_dir(m)
    weights = Path(weight_cache_dir) if weight_cache_dir is not None else model_weight_cache_dir(m)
    tensors = Path(tensor_cache_dir) if tensor_cache_dir is not None else model_tensor_cache_dir(m)
    # Derived from an explicitly-passed hf_home_dir rather than the environment: a caller
    # that pins the HF root has pinned the whole story, and reading the real HF_HUB_CACHE
    # here would make composition depend on the developer's shell.
    if hub_cache_dir is not None:
        hub = Path(hub_cache_dir)
    elif hf_home_dir is not None:
        hub = hf / "hub"
    else:
        hub = hub_cache()
    if include_hf_token is None:
        include_hf_token = bool(os.environ.get("HF_TOKEN"))

    cmd = ["docker", "run"]
    if detach:
        cmd += ["--detach"]
    # Bind-mount sources must exist before `docker run`, or the daemon creates them as
    # ROOT and the container (running as the host user) cannot write them.
    cmd += [
        "--name", container_name(m, profile, instance),
        # write as the host user: see `container_user`
        "--user", container_user(rootless=rootless),
        "--label", f"{LABEL}={m.name}",
        "--label", f"{LABEL}.profile={profile.name}",
    ]
    if instance:
        cmd += ["--label", f"{INSTANCE_LABEL}={instance}"]
    # Descriptive labels so a UI can read what this package is instead of guessing (issue #140).
    for k, v in descriptor_labels(m, profile, port).items():
        cmd += ["--label", f"{k}={v}"]
    if device_ids is not None:
        cmd += ["--label", f"{DEVICES_LABEL}={','.join(str(d) for d in device_ids)}"]
        for d in device_ids:
            cmd += ["--device", f"{TT_DEVICE}/{d}:{TT_DEVICE}/{d}"]
    else:
        cmd += ["--device", TT_DEVICE]
    cmd += [
        "--ipc", "host",
        # verbatim src AND dst — umd regex-matches this line in /proc/mounts
        "--mount", "type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G",
        "--volume", f"{hf}:/hf",
        "--env", "HF_HOME=/hf",
        "--volume", f"{cache}:/cache",
        "--env", "TT_METAL_CACHE=/cache",
        # Converted weights. The variable lives beside its mount on purpose: split
        # across two files they drift, and a cache dir with no variable pointing at it
        # is silently ignored — which is exactly how this went unnoticed.
        "--volume", f"{weights}:/weight-cache",
        "--env", "TT_DIT_CACHE_DIR=/weight-cache",
        # tt_transformers' converted-weight cache. Same reasoning as TT_DIT_CACHE_DIR above:
        # variable beside its mount, or the cache lands in the container's writable layer and
        # is lost to `docker rm` on every stop — cold on EVERY boot, not just the first.
        "--volume", f"{tensors}:/tensor-cache",
        "--env", "TT_CACHE_PATH=/tensor-cache",
    ]
    for p in published_ports(m, profile):
        cmd += ["--publish", f"{p}:{p}"]
    # HF_HOME=/hf makes the container resolve its hub cache to /hf/hub, which is already
    # inside the mount above -- so in the default and HF_HOME-only setups there is nothing
    # more to do. Only when HF_HUB_CACHE points OUTSIDE HF_HOME does the container need a
    # second mount, and its own HF_HUB_CACHE, to reach the weights the host just wrote.
    # Mounted at a sibling path rather than nested under /hf/hub so the result never
    # depends on how the daemon orders overlapping bind mounts.
    if not _is_within(hub, hf):
        cmd += [
            "--volume", f"{hub}:/hf-hub",
            "--env", "HF_HUB_CACHE=/hf-hub",
        ]
    if include_hf_token:
        # name only: the value is inherited from the caller's environment rather than
        # being written into an argv that `--print` would display and `ps` would leak.
        cmd += ["--env", "HF_TOKEN"]
    merged_env = dict(env)
    if device_ids is not None and len(device_ids) == 1:
        # A lone chip that is physically one ASIC of a multi-chip board (e.g. one half of a
        # P300) reports its real board type (P300, not P150) to tt-metal's Cluster bring-up,
        # which can't match "P300 board, 1 chip visible" to any built-in preset and refuses
        # with "CUSTOM cluster type ... must specify a fabric mesh graph descriptor" --
        # confirmed live: this is the exact fatal a bare single-chip scope hits. The fix
        # (verified against a running tt-inference-server deployment on this same class of
        # hardware) is this generic, tt-metal-shipped single-chip descriptor, which sidesteps
        # board-shape auto-detection entirely. Never overrides an author-set value, and is a
        # no-op on genuine standalone single-chip hardware (which never reaches the CUSTOM
        # branch in the first place).
        merged_env.setdefault(
            "TT_MESH_GRAPH_DESC_PATH",
            "/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto",
        )
    for k, v in sorted(merged_env.items()):
        cmd += ["--env", f"{k}={v}"]
    cmd += [image_ref(m)]
    cmd += argv
    return cmd


def ensure_mount_sources(m: Manifest, *, hf_home_dir: Optional[Path] = None,
                         cache_dir: Optional[Path] = None,
                         weight_cache_dir: Optional[Path] = None,
                         tensor_cache_dir: Optional[Path] = None,
                         hub_cache_dir: Optional[Path] = None) -> None:
    """Create the bind-mount source dirs, as the host user, before ``docker run``.

    If they do not exist the docker daemon creates them itself — owned by ROOT — and the
    container, which runs as the host user, then cannot write them. The JIT fails with
    ``Permission denied`` several minutes into a boot, nowhere near the cause.

    Kept out of ``compose_run`` deliberately: that function is pure argv composition and
    is asserted through ``serve --print``, which must not touch the filesystem.
    """
    hf = Path(hf_home_dir) if hf_home_dir is not None else hf_home()
    cache = Path(cache_dir) if cache_dir is not None else model_cache_dir(m)
    weights = Path(weight_cache_dir) if weight_cache_dir is not None else model_weight_cache_dir(m)
    tensors = Path(tensor_cache_dir) if tensor_cache_dir is not None else model_tensor_cache_dir(m)
    if hub_cache_dir is not None:
        hub = Path(hub_cache_dir)
    elif hf_home_dir is not None:
        hub = hf / "hub"
    else:
        hub = hub_cache()
    for d in (hf, cache, weights, tensors, hub):
        d.mkdir(parents=True, exist_ok=True)


def port_is_free(port: int) -> bool:
    """Can this host port be bound right now?

    Checked the way docker will bind it — the wildcard address — so a listener on any
    interface counts as taken. A best-effort snapshot: the port can still be claimed
    between this check and ``docker run``, in which case docker's own "address already
    in use" error surfaces as before.
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


def pick_free_port(preferred: int, *, attempts: int = 100, span: int = 1) -> int:
    """First port at or above ``preferred`` with ``span`` free ports from it (a co-host group
    serves one port per member).

    The Next.js behavior: 20000 busy → try 20001, 20002, ... rather than failing with
    "port is already allocated" and making the user pick one by hand.
    """
    last = min(preferred + attempts, 65536 - span + 1) - 1
    for port in range(preferred, last + 1):
        if all(port_is_free(port + i) for i in range(span)):
            return port
    what = "free port" if span == 1 else f"run of {span} free ports"
    raise ContainerError(
        f"no {what} found in {preferred}-{last + span - 1}; pass one explicitly with --port"
    )


def compose_pull(m: Manifest) -> Optional[List[str]]:
    """``docker pull`` argv for a registry-hosted image, or None for an HF-hosted one
    (whose bytes arrive with the repo snapshot and are loaded from the OCI layout)."""
    ref = _require_container(m).image.pull_ref
    return ["docker", "pull", ref] if ref else None


# ------------------------------------------------------------------ thin wrappers


def _run(argv: List[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(argv, **kw)


def run_checked(argv: List[str]) -> str:
    """Run a docker command, raising ContainerError with its stderr on failure.

    docker's own messages are the useful diagnosis here (no such image, port in use,
    device busy), so they are surfaced verbatim rather than reworded.
    """
    r = _run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip()
        raise ContainerError(detail or f"`{' '.join(argv[:2])}` failed (exit {r.returncode})")
    return r.stdout


def running(name_filter: Optional[str] = None) -> List[Dict[str, str]]:
    """tt-model containers present on this host (running or exited).

    ``name_filter`` is an EXACT container name, never a substring. Every caller passes a
    full ``container_name()``; matching by substring made ``stop`` (which walks every
    profile's name when no ``--profile`` is given) see ``tt-model-x-p300`` inside
    ``tt-model-x-p300x2`` and report a clean stop of a container that never existed.
    """
    fmt = "{{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
    out = _run(
        ["docker", "ps", "--all", "--filter", f"label={LABEL}", "--format", fmt],
        capture_output=True, text=True,
    ).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and (not name_filter or name_filter == parts[0]):
            rows.append({
                "name": parts[0], "image": parts[1], "status": parts[2],
                "ports": parts[3] if len(parts) > 3 else "",
            })
    return rows


def images() -> List[Dict[str, str]]:
    """Locally loaded tt-model images."""
    fmt = "{{.Repository}}:{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}"
    out = _run(
        ["docker", "images", "--filter", f"label={LABEL}", "--format", fmt],
        capture_output=True, text=True,
    ).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append({
                "image": parts[0], "size": parts[1],
                "created": parts[2] if len(parts) > 2 else "",
            })
    return rows


def run_or_empty(argv: List[str]) -> str:
    """stdout of a docker query, or "" if it fails. For display only — never for control
    flow, where a silent empty string would hide a real problem."""
    r = _run(argv, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def container_exists(name: str) -> bool:
    """Does a container with this exact name exist, in ANY state?

    ``docker run`` creates the container before it binds ports, so a failed start (a busy
    port, most commonly) leaves one behind in ``Created`` — holding the name and blocking
    every retry.
    """
    return _run(["docker", "container", "inspect", name],
                capture_output=True).returncode == 0


def is_running(name: str) -> bool:
    """Is it actually running? Asked via inspect rather than by matching `docker ps`
    status text, because "Created" and "Exited (1)" both mean "not running" and only the
    state field says so unambiguously."""
    r = _run(["docker", "inspect", "--format", "{{.State.Running}}", name],
             capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


#: Open MPI (tt-metal's distributed runtime) keeps a 16 MB segment per process in /dev/shm, the
#: host's under ``--ipc host``, named ``sm_segment.<hostname>.<uid>.<job>.<rank>``. Only
#: MPI_Finalize unlinks it, so a server killed or exiting mid-boot leaves it in RAM for good.
SHM_DIR = Path("/dev/shm")
#: docker's default hostname: the container's short id, which no other container shares
_CONTAINER_HOSTNAME = re.compile(r"[0-9a-f]{12}")


def remove(name: str, *, force: bool = False) -> bool:
    """``docker rm``, then unlink the MPI segments the container left in the host /dev/shm."""
    host = _run(["docker", "inspect", "--format", "{{.Config.Hostname}}", name],
                capture_output=True, text=True).stdout.strip()
    argv = ["docker", "rm"] + (["--force"] if force else []) + [name]
    if _run(argv, capture_output=True, text=True).returncode != 0:
        return False
    remove_mpi_segments(host)
    return True


def remove_mpi_segments(hostname: str) -> None:
    """Unlink the MPI segments of a removed container; its hostname names them."""
    if not _CONTAINER_HOSTNAME.fullmatch(hostname):
        return
    for seg in SHM_DIR.glob(f"sm_segment.{hostname}.*"):
        try:
            seg.unlink()
        except OSError:  # another user's container: /dev/shm is sticky
            pass


def loaded_digest(ref: str) -> Optional[str]:
    """docker's id for the image currently under ``ref``, or None if it is absent.

    ``image_present`` only answers "is something under this name". With digest tags that is
    usually enough, but a hand-tagged or hand-loaded image can sit under the right name and
    be the wrong image — so where correctness matters, compare ids. The id is the config
    digest on the classic image store and the manifest digest on the containerd store; see
    ``container_cli._image_is_current`` for how the two are reconciled.
    """
    r = _run(["docker", "image", "inspect", ref, "--format", "{{.Id}}"],
             capture_output=True, text=True)
    out = r.stdout.strip() if r.returncode == 0 else ""
    return out if out.startswith("sha256:") else None


def remove_image(ref: str) -> bool:
    return _run(["docker", "image", "rm", ref], capture_output=True, text=True).returncode == 0


def image_present(ref: str) -> bool:
    return _run(["docker", "image", "inspect", ref], capture_output=True).returncode == 0


@dataclass(frozen=True)
class StopOutcome:
    """What ``stop`` did — so the caller can say what actually happened, not guess.

    ``clean`` is the old return value (True == the server closed the mesh itself on SIGTERM).
    ``reset`` says what became of a *dirty* mesh, and it is the whole point of issue #107: the
    three not-clean cases need three different things said to the user, and the old bool
    collapsed them into one message that was wrong for two of them.

    - ``"not_needed"`` — clean shutdown; nothing to recover.
    - ``"ran"``        — dirty; ``tt-smi -r`` returned success. Still not a guarantee (a
      force-kill can leave the device wedged until a host reboot — #107), but the reset itself
      completed.
    - ``"failed"``     — dirty; ``tt-smi -r`` returned nonzero or timed out (or there was no
      image to run it from). The mesh is *still dirty*: the next boot needs a host reboot.
    - ``"skipped"``    — dirty, but another container has since claimed these chips, so the
      reset was deliberately NOT run (it would have wiped that live sibling's mesh). This
      container's mesh is still dirty; the remedy is to stop the sibling first, or reboot.

    ``also_reset`` lists this host's other chips the reset covered too, because nothing held
    them; ``left_out`` the ones it did not, because something holds them or that could not be
    ruled out. A later mesh spanning a left-out chip and a reset one can fail to bring up its
    fabric until every chip is reset.
    """

    clean: bool
    reset: str = "not_needed"
    left_out: Tuple[int, ...] = ()
    also_reset: Tuple[int, ...] = ()
    #: why each ``left_out`` chip may be in use (``chips_in_use``'s reasons)
    why_left_out: Dict[int, str] = field(default_factory=dict, compare=False)

    def __bool__(self) -> bool:  # ergonomic: `if stop(...)` still means "was it clean?"
        return self.clean


def stop(name: str, image: Optional[str] = None, *, grace_s: int = STOP_TIMEOUT_S,
         on_reset: Optional[Callable[[Optional[List[int]]], None]] = None) -> StopOutcome:
    """SIGTERM-first stop. Reports whether the shutdown was clean and, if not, what became
    of the dirty mesh (see ``StopOutcome``).

    ``grace_s`` is how long the server gets to exit before it is killed (see
    ``STOP_TIMEOUT_UNREADY_S``). ``on_reset(chips)`` is called just before a reset starts,
    with the chips it covers (None: the whole directory), so a caller can say what it waits on.

    ``docker stop`` sends SIGTERM and escalates to SIGKILL after the timeout. A kill means
    the server never closed the mesh — eth cores are left dirty — so in that case the mesh is
    reset with ``tt-smi -r all`` in a throwaway container from the same image. That is why no
    host tt-smi is needed: the image already has one. (Best-effort recovery, not a guarantee:
    see issue #107 — a force-killed teardown can leave a device only a host reboot restores.
    ``StopOutcome.reset`` reports whether that reset actually ran, failed, or was skipped, so
    the caller never claims a repair that did not happen.)

    The one thing this adds over resetting blind is SCOPE: the chips are read back from the
    ``DEVICES_LABEL`` set at launch, so recovering one container's dirty mesh resets its own
    chips instead of every chip on the board — which is what an unscoped `tt-smi -r all` does
    to every sibling container still running.

    Unsynchronized against a concurrent serve, like the picker itself (see
    ``pick_free_devices``): a serve landing between the removal and the reset could pick one
    of these chips and have its fresh mesh reset. Narrow, and the alternative — a host-wide
    lock spanning `docker stop` and a reset container neither of which can be bounded from
    here — fails worse. Scoping alone already removes the damage this path did routinely.
    """
    inspect = _run(
        ["docker", "inspect", "--format",
         '{{.State.Running}}\t{{index .Config.Labels "' + DEVICES_LABEL + '"}}', name],
        capture_output=True, text=True,
    )
    # strip("\n"), not strip(): the fields are positional, and a plain strip() would eat an
    # empty LEADING field and shift every value one place left.
    parts = inspect.stdout.strip("\n").split("\t") if inspect.returncode == 0 else []
    was_running = bool(parts) and parts[0] == "true"
    device_ids = _parse_device_ids(parts[1]) if len(parts) > 1 else None

    _run(["docker", "stop", "--timeout", str(grace_s), name],
         capture_output=True, text=True)

    clean = True
    if was_running:
        code = _run(
            ["docker", "inspect", "--format", "{{.State.ExitCode}}", name],
            capture_output=True, text=True,
        ).stdout.strip()
        clean = code not in (SIGKILL_EXIT_CODE, "")
    remove(name)

    if clean:
        return StopOutcome(True, "not_needed")
    if not image:
        # Nothing to run tt-smi from, so the dirty mesh could not be reset at all.
        return StopOutcome(False, "failed")

    # Re-scan immediately before resetting. Removing the container released its chips,
    # so a serve can have taken one in the interval and be mid-bring-up on it -- and a
    # `tt-smi -r` aimed at that chip would wipe a LIVE mesh. Checked rather than locked,
    # for the reason in ``pick_free_devices``: this shrinks the exposure from the whole
    # reset (tens of seconds) to the few ms between the check and the reset starting,
    # and turns the remaining failure from destructive into a skipped recovery.
    # Only a POSITIVE "someone else has it" skips: a scan that cannot answer means
    # docker is unwell, not that the chip is taken, and refusing to recover then would
    # leave a dirty mesh for no reason.
    taken = _claimed_devices(device_ids) if device_ids else None
    if taken and set(device_ids) & taken:
        return StopOutcome(False, "skipped")
    # A reset of only these chips can leave the fabric to the host's other chips stale, so a
    # later mesh spanning both fails to come up. The other chips join the reset when nothing
    # holds them (see ``chips_in_use``); the rest are reported for the caller to warn about.
    others = _left_out(device_ids)
    in_use = chips_in_use(others) if others else {}
    also = tuple(c for c in others if c not in in_use)
    scope = None if device_ids is None else sorted({*device_ids, *also})
    if on_reset is not None:
        on_reset(scope)
    # reset_mesh's bool is the whole fix for #107: a nonzero/timed-out tt-smi means the mesh
    # is still dirty, and the caller must say "reboot", not "a reset was attempted".
    reset = "ran" if reset_mesh(image, device_ids=scope) else "failed"
    return StopOutcome(False, reset, tuple(in_use), also, in_use)


def reached_ready(name: str, probe: str) -> bool:
    """Did the container's log ever show the launcher's ready line?

    True when the log cannot be read: only a server known never to have come up gets the
    short grace. Streamed, and stopped at the first match, since a long-lived server's log is big.
    """
    try:
        proc = subprocess.Popen(["docker", "logs", name], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
    except OSError:
        return True
    with proc:
        found = any(probe in line for line in proc.stdout)  # type: ignore[union-attr]
        if found:
            proc.kill()
    return found or proc.returncode != 0


def _left_out(device_ids: Optional[Sequence[int]]) -> Tuple[int, ...]:
    """The host's chips outside a scoped reset (none for a whole-directory reset)."""
    if device_ids is None:
        return ()
    try:
        return tuple(i for i in all_device_ids() if i not in device_ids)
    except DeviceScanUnavailable:
        return ()


#: UMD's per-chip lock, a process-shared robust pthread mutex. glibc keeps the holder's thread
#: id in the low 30 bits of the mutex's first word and the kernel clears them when the holder
#: dies, so non-zero bits mean a live process runs a device on that chip. Read, never taken.
UMD_CHIP_LOCK = "/dev/shm/TT_UMD_LOCK.CHIP_IN_USE_{}_PCIe"
_FUTEX_TID_MASK = 0x3FFFFFFF

#: Tools that open a chip without UMD's lock, doing something a reset must not cut short.
_RESET_TOOLS = ("tt-smi", "tt-flash")

#: tt-kmd (2.x) lists, readable by anyone, the pid of every process that has the chip open.
KMD_CHIP_PIDS = "/proc/driver/tenstorrent/{}/pids"
PROC_ROOT = Path("/proc")

#: Run as root: one line per open tt device on the host, "<pid> <major>:<minor> <lock word>
#: <comm>". The lock word is read from the process's OWN /dev/shm (a container with a private
#: ipc namespace has its own), keyed by the chip number as that process sees it.
_HOLDER_SCAN = r"""
for fd in $(find /proc/[0-9]*/fd -mindepth 1 -maxdepth 1 -lname '/dev/tenstorrent/*' 2>/dev/null); do
  pid=${fd#/proc/}; pid=${pid%%/*}
  node=$(readlink "$fd") || continue
  dev=$(stat -L -c '%t:%T' "$fd" 2>/dev/null) || continue
  word=$(od -An -tx4 -N4 "/proc/$pid/root/dev/shm/TT_UMD_LOCK.CHIP_IN_USE_${node##*/}_PCIe" 2>/dev/null)
  echo "$pid $dev ${word:-0} $(cat "/proc/$pid/comm" 2>/dev/null)"
done
exit 0
"""


def _device_holders() -> Optional[List[Tuple[int, int, int, str]]]:
    """Every process with a tt device open, as (pid, device number, its UMD lock word, comm).

    None unless the scan could read every process's fds: as root, or through passwordless
    ``sudo -n``. A plain user cannot read root's or another user's /proc/<pid>/fd, and that is
    exactly where another user's server shows up (under rootless docker it is invisible to
    ``docker inspect`` too).
    """
    argv = ["sh", "-c", _HOLDER_SCAN]
    if os.geteuid() != 0:
        argv = ["sudo", "-n", *argv]
    try:
        out = _run(argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    holders = []
    try:
        for line in out.stdout.splitlines():
            pid, dev, word, *comm = line.split(maxsplit=3)
            major, minor = (int(x, 16) for x in dev.split(":"))
            holders.append((int(pid), os.makedev(major, minor), int(word, 16), "".join(comm)))
    except ValueError:  # a scan it cannot read is not a full scan; never fail the stop over it
        return None
    return holders


def _host_lock_word(chip: int) -> Optional[int]:
    """The chip's UMD lock word in this host's /dev/shm: 0 if no UMD ever locked it since boot,
    None if it cannot be read."""
    try:
        raw = Path(UMD_CHIP_LOCK.format(chip)).read_bytes()[:4]
    except FileNotFoundError:
        return 0
    except OSError:
        return None
    return int.from_bytes(raw, "little") if len(raw) == 4 else None


def _device_number(chip: int) -> Optional[int]:
    """The chip node's device number, which names it the same way inside every container."""
    try:
        return os.stat(f"{TT_DEVICE}/{chip}").st_rdev
    except OSError:
        return None


def chips_in_use(chips: Sequence[int]) -> Dict[int, str]:
    """Which of ``chips`` something may still hold, each with the reason; the others are free.

    A chip is free only when every check clears it: no running container claims it (the same
    rules as the picker), its lock in this host's /dev/shm has no live holder, and no process
    that has it open holds UMD's lock for it (in that process's own /dev/shm) or is
    tt-smi/tt-flash. A process that only has the node open without the lock (a telemetry
    daemon) does not run a device there. Those processes come from a scan of every process's
    fds (root or ``sudo -n``), else from the driver's list (``_opener_in_use``). Anything a
    check cannot read counts as held: another user's chip can look free to docker and to an
    unprivileged /proc scan, and resetting it would wipe their live mesh.
    """
    claimed = _container_claimed_devices(all_device_ids())
    holders = _device_holders()
    busy: Dict[int, str] = {}
    for chip in chips:
        word, rdev = _host_lock_word(chip), _device_number(chip)
        if claimed is None:
            busy[chip] = "docker could not be asked"
        elif chip in claimed:
            busy[chip] = "a container claims it"
        elif rdev is None:
            busy[chip] = "its device node could not be read"
        elif word is None or word & _FUTEX_TID_MASK:
            busy[chip] = "a process holds its UMD lock"
        elif holders is None:
            why = _opener_in_use(chip)
            if why:
                busy[chip] = why
        else:
            for pid, dev, held, comm in holders:
                if dev == rdev and (held & _FUTEX_TID_MASK or comm.startswith(_RESET_TOOLS)):
                    busy[chip] = f"process {pid} ({comm}) is using it"
                    break
    return busy


def _opener_in_use(chip: int) -> Optional[str]:
    """Without root: why a process that has ``chip`` open may be using it, or None.

    The driver names every process with the chip open. One in this pid namespace that sees
    the same /dev/shm as tt-model keeps its UMD lock in the file the caller has found free, so
    it runs no device there unless it is tt-smi/tt-flash. One in a container or with a
    /dev/shm of its own (a hostPID pod, ``unshare -m``) keeps its lock where only root can
    look, and one whose /proc cannot be read cannot be judged: all count as using it.
    """
    try:
        pids = sorted({int(p) for p in Path(KMD_CHIP_PIDS.format(chip)).read_text().split()})
        judged_from_host = not pids or _in_root_pid_namespace("self")
        my_shm = _shm_mount("self") if pids else None
    except (OSError, ValueError):
        return "not every process could be checked (needs root or passwordless sudo)"
    if not judged_from_host:
        return "tt-model runs in a container, so the processes that have it open cannot be judged"
    for pid in pids:
        try:
            comm = (PROC_ROOT / str(pid) / "comm").read_text().strip()
            if comm.startswith(_RESET_TOOLS):
                return f"process {pid} ({comm}) is using it"
            if not _in_root_pid_namespace(str(pid)):
                return (f"process {pid} ({comm}) in a container has it open (only root can "
                        "see whether it runs a device)")
            shm = _shm_mount(str(pid))
            if shm is None or shm != my_shm:
                return (f"process {pid} ({comm}) has it open with a /dev/shm of its own (only "
                        "root can see whether it runs a device)")
        except (OSError, ValueError):
            return f"process {pid} has it open and cannot be inspected"
    return None


def _shm_mount(pid: str) -> Optional[Tuple[str, str]]:
    """What ``/proc/<pid>`` sees at /dev/shm, as (device, root within it), from its
    mountinfo, which anyone can read; None if /dev/shm is not a mount or a later /dev hides it."""
    top: Dict[str, Tuple[str, str, str, str]] = {}
    for line in (PROC_ROOT / pid / "mountinfo").read_text().splitlines():
        mount_id, parent, dev, root, point = line.split()[:5]
        top[point] = (mount_id, parent, dev, root)  # oldest first: the last one is on top
    shm, dev_dir = top.get("/dev/shm"), top.get("/dev")
    if shm is None or (dev_dir is not None and shm[1] != dev_dir[0]):
        return None
    return shm[2], shm[3]


def _in_root_pid_namespace(pid: str) -> bool:
    """Is ``/proc/<pid>`` a process of the host's own pid namespace (one NSpid entry)?"""
    for line in (PROC_ROOT / pid / "status").read_text().splitlines():
        if line.startswith("NSpid:"):
            return len(line.split()) == 2
    return False


def compose_reset_mesh(image: str, *, device_ids: Optional[Sequence[int]] = None) -> List[str]:
    cmd = ["docker", "run", "--rm"]
    if device_ids is not None:
        for d in device_ids:
            cmd += ["--device", f"{TT_DEVICE}/{d}:{TT_DEVICE}/{d}"]
    else:
        cmd += ["--device", TT_DEVICE]
    cmd += [
        "--mount", "type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G",
        "--entrypoint", "tt-smi", image, "-r", "all",
    ]
    return cmd


def reset_command(image: str) -> str:
    """The command that resets every chip, as a user can paste it: the same throwaway
    container ``stop`` runs, so it needs no tt-smi on the host."""
    return shlex.join(compose_reset_mesh(image))


def reset_mesh(image: str, *, device_ids: Optional[Sequence[int]] = None) -> bool:
    """Run ``tt-smi -r all`` inside a throwaway container from the given image.

    Bounded by ``RESET_TIMEOUT_S`` -- the subprocess timeout is the only bound here, since
    ``stop`` deliberately takes no lock. A real reset takes tens of seconds; one still going
    after that is wedged, and waiting longer would not have recovered the device either
    (issue #107). Note the timeout kills the local docker CLI, not the reset container it
    started, so this reports failure rather than guaranteeing the reset has stopped.
    """
    try:
        return _run(compose_reset_mesh(image, device_ids=device_ids),
                    capture_output=True, text=True,
                    timeout=RESET_TIMEOUT_S).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def logs(name: str, follow: bool = False) -> int:
    argv = ["docker", "logs"]
    if follow:
        argv.append("--follow")
    argv.append(name)
    return _run(argv).returncode


def ready_timeout_s() -> int:
    """``READY_TIMEOUT_S``, or ``TT_MODEL_READY_TIMEOUT`` (whole seconds, > 0) when set.

    Resolved by ``serve`` BEFORE ``docker run`` so a typo in the variable fails fast instead
    of after a container has been started. The legacy ``TT_KERNEL_`` spelling is honoured by
    ``compat.env`` like every other ``TT_MODEL_*`` variable.
    """
    raw = compat.env("TT_MODEL_READY_TIMEOUT")
    if raw is None or not raw.strip():
        return READY_TIMEOUT_S
    try:
        value = int(raw.strip())
    except ValueError:
        raise ContainerError(
            f"TT_MODEL_READY_TIMEOUT must be a whole number of seconds, got {raw!r}"
        ) from None
    if value <= 0:
        raise ContainerError(f"TT_MODEL_READY_TIMEOUT must be > 0 seconds, got {value}")
    return value


#: How often ``wait_ready`` wakes on a silent log to check its deadline and ``stalled``.
LOG_POLL_S = 5.0


@dataclass(frozen=True)
class ReadyResult:
    """Why the wait ended. ``ready`` alone cannot say WHY it failed, and "the server did
    not report ready" is a useless thing to print when the container actually crashed."""

    ready: bool
    exited: bool           # the log stream closed => the container is gone
    tail: List[str]        # last lines seen, for a failure card
    elapsed_s: float = 0.0  # how long the wait took, for the ready line
    stalled: bool = False  # the wait gave up on a boot stuck where ``stalled`` said


def wait_ready(name: str, probe: str, timeout_s: int = READY_TIMEOUT_S,
               on_line=None, stalled=None) -> ReadyResult:
    """Follow the container's logs until the launcher's ready line appears.

    ``on_line(text)`` sees every line (tqdm ``\r`` fragments arrive as separate lines:
    the pipe is read in text mode with universal newlines). It is how the caller turns
    the stream into progress without this module knowing anything about rendering.
    ``stalled(last_line, silent_s)`` is asked while the log is silent, and ends the wait
    when it says the boot is stuck (``boot_progress.stalled_at_device``).

    The default deadline is ``READY_TIMEOUT_S`` (see its comment for why it is hours, not
    minutes); callers that honour ``TT_MODEL_READY_TIMEOUT`` pass ``ready_timeout_s()``.
    """
    import queue
    import threading
    import time

    started = time.monotonic()
    deadline = started + timeout_s
    # errors="replace": one undecodable byte in a log line used to raise inside the reader
    # thread, which then never queued its EOF sentinel -- and the caller sat out the full
    # timeout on a container that had already exited.
    proc = subprocess.Popen(
        ["docker", "logs", "--follow", name],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    )
    assert proc.stdout is not None
    # Read the log on a thread so the deadline is honoured even while the container is
    # SILENT. The old `for line in proc.stdout` only checked the deadline after a line
    # arrived, so a booted-but-hung container (no output, no crash) blocked forever.
    lines: "queue.Queue[Optional[str]]" = queue.Queue()
    tail: List[str] = []

    def _pump() -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
        finally:
            lines.put(None)  # EOF sentinel: the log stream closed => the container exited

    threading.Thread(target=_pump, daemon=True).start()
    last_at = started
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ReadyResult(False, False, tail[-20:], time.monotonic() - started)
            try:
                line = lines.get(timeout=min(remaining, LOG_POLL_S))
            except queue.Empty:
                # silent container: re-check the deadline and keep waiting, unless stuck
                if stalled is not None and stalled(tail[-1] if tail else "",
                                                   time.monotonic() - last_at):
                    return ReadyResult(False, False, tail[-20:], time.monotonic() - started,
                                       stalled=True)
                continue
            last_at = time.monotonic()
            if line is None:
                # EOF: the container exited before the probe appeared. The reason is in
                # what it printed on the way out, so hand that back rather than a bare
                # "not ready".
                return ReadyResult(False, True, tail[-20:], time.monotonic() - started)
            stripped = line.rstrip("\n")
            tail.append(stripped)
            if on_line is not None:
                on_line(stripped)
            if probe in line:
                return ReadyResult(True, False, tail[-20:], time.monotonic() - started)
    finally:
        proc.terminate()
