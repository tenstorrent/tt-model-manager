# Multi-host (cross-box) mesh: design of record

> **Status.** The hard *hardware* unknown is settled: cross-host fabric trains and computes.
> A `1x4` mesh spanning two hosts (host A and host B, two Blackhole chips each, 800G card cables)
> was opened under `FABRIC_1D` and ran a real op with a Pearson correlation coefficient (PCC) of
> 0.9999. The log showed `Fabric Initialized` and `MESH OPENED shape=[1,4] num_devices=4` with no
> handshake timeout. The fabric therefore works. What remains is packaging, deployment, and one
> vLLM-build dependency (see the critical path).

---

## 1. Why the current model can't express it

Both `tt-model` launch paths assume **one process, on one host**:

- v6 thin `run.sh` runs `python -m vllm.entrypoints.openai.api_server` (one process).
- v5.1 container runs `docker run` (one container).

PCIe does not cross the chassis: a process on host A can only open host A's local chips. A mesh
whose chips span two hosts therefore needs **one process per host**, joined into one job, which
neither generator can produce.

## 2. The verified launch contract

A cross-box mesh is launched by TT-Metalium™'s Message Passing Interface (MPI) launcher
**`tt-run`** (already present in the `ttnn` wheel at `bin/tt-run`, so a v6 venv has it). Two
deploy-specific artifacts drive it. Both are cluster-specific and therefore cannot be baked into
a portable bundle:

**a) Mesh graph descriptor (MGD)** (`.textproto`, via `TT_MESH_GRAPH_DESC_PATH`) maps the logical
mesh to physical `(host, chip)` positions. The one that passed on host A and host B:

```
mesh_descriptors {
  name: "M0"
  arch: BLACKHOLE
  device_topology { dims: [ 1, 4 ] }   # the logical 1x4
  host_topology   { dims: [ 1, 2 ] }   # 2 hosts, each owning a 1x2 slice
  channels        { count: 4 policy: STRICT }
}
top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }
```

**b) Rank binding** (`rank_bindings.yaml`) has one entry per host-rank, plus a pointer to the MGD.
`tt-run` generates this from the MGD and `--hosts`; the vLLM plugin also accepts it directly:

```
rank_bindings:
  - { rank: 0, mesh_id: 0, mesh_host_rank: 0, env_overrides: { TT_VISIBLE_DEVICES: "0,1" } }
  - { rank: 1, mesh_id: 0, mesh_host_rank: 1, env_overrides: { TT_VISIBLE_DEVICES: "0,1" } }
mesh_graph_desc_path: /abs/path/to/mgd_1x4.textproto
```

**Two entry points, same fabric underneath:**

- Bare bring-up (what proved the fabric): `tt-run --mesh-graph-descriptor <mgd> --hosts hostA,hostB <program>`.
- **vLLM serve** (what `tt-model` must drive): the plugin already has the multi-host path.
  `vllm_tt_plugin` installs `TTCoreEngineLauncher` when it sees explicit MPI launch, driven through
  `--additional-config` under the `tt` key: `tt.rank_binding` (path to the YAML above),
  `tt.mpi_args`, and the `nnodes` / `node_rank` parallel-config fields
  (`launcher.py: parse_tt_mpi_params`, `_requires_tt_mpi_rank_binding`; `platform.py:
  _uses_explicit_tt_mpi_launch`). It shells out to `tt_run_launch(...)` from the rank-0 host,
  which SSHes into the peer and launches the process there.

So the serving logic is largely already in the plugin. The gap is in packaging and deployment
rather than in the plugin, with one exception: the critical path below.

## 3. The critical path: one hard dependency

The plugin's multi-host path refuses to run unless the vLLM build exposes an engine-core
launcher hook:

> `NotImplementedError`: "TT MPI multi-host launch … needs an engine-core launcher hook
> (`ParallelConfig.engine_core_launcher_cls` and `vllm.v1.engine.utils.CoreEngineLauncher`) that
> this vLLM build does not provide."

Nothing `tt-model` emits can matter until a vLLM build with that hook is pinned and a real
multi-host serve is validated end to end. That is tracked in `tenstorrent/vllm-tt-plugin#23`, and
it is the gate for this whole effort. Implementing packaging vocabulary before it is speculative,
so the sequence below puts validation first.

## 4. What `tt-model` must add (packaging design)

The portable bundle can only carry the **authored intent** (the mesh is multi-host, and its shape).
The specific hosts, MGD, and rank binding are the operator's deployment, supplied at serve time.
They name real machines and cannot live in a repo anyone can pull.

**Manifest vocabulary (portable):**
- `mesh.hosts: int = 1`: the number of hosts the mesh spans. `> 1` marks a multi-host bundle.
- (`mesh.topology` / a `host_topology` already describe the shape; the MGD is derived from these
  plus the operator's cluster, not stored.)

**Launch generation:**
- v6 thin `run.sh`: when `mesh.hosts > 1`, extend the exact `--additional-config` emit point,
  adding `tt.rank_binding` alongside `tt.fabric_config`. The value is an operator-supplied
  path (a `TT_RANK_BINDING` env or serve flag), guarded so a multi-host bundle served without it
  fails with one clear sentence rather than silently single-hosting. The launch still runs once on
  rank 0; the plugin fans out.
- v5.1 container: harder, because MPI must cross the container boundary (host networking and an
  MPI-reachable `sshd`, or launching both ranks from one side). The v6 venv path is friendlier and
  should go first; the non-container venv has no boundary for `tt-run` to punch through.

**Deployment (documented, not automated by the bundle):**
- `pull` the same bundle on **both** hosts, giving an identical venv and weights at a matching
  absolute path (MPI launches the same path remotely). This requires the same Unix user and an
  identical absolute install path on both hosts (for example `/home/<user>/...`).
- Host prerequisites `tt-run` needs and the wheel cannot carry: system OpenMPI (`mpirun` is not in
  the wheel), passwordless SSH between hosts, the fabric trained (proven), and the vLLM-build hook
  from section 3. This breaks v6's promise of needing nothing on the host but card, firmware, and
  SFPI, so multi-host must be documented as a distinct deployment mode with its own prereqs rather
  than the "just pull and run" contract single-host v6 offers.

## 5. Correctness requirements for a multi-host per-step loop

The launch contract above gets the ranks running; it does not make a per-step model *correct*
across hosts. A bundle whose serving loop steps the device once per iteration (a diffusion
denoise loop, any iterative sampler) must also obey the rules below. They were found the hard way
during the MOSS-Image cross-host bring-up (a pure-`ttnn` text-to-image DiT run on two Blackhole
hosts, host A and host B, `1x4` `FABRIC_1D`, a 2+2 split). Each is a real failure that single-host
testing cannot surface.

**a) Re-align the ranks before every traced step.**
A blocking `ttnn.to_torch` already waits for its readback, so the host tensor is safe to use when
it returns. The hazard is between steps: per-step host work (refreshing inputs, the gather, CFG)
lets the ranks drift apart, and the next `execute_trace` then runs its cross-host collectives with
the ranks out of step. In the MOSS bring-up this failed on one host and not the other, and only
showed up reliably under a hardened malloc. Fix it one of two ways:

- Before each `execute_trace`, call `ttnn.synchronize_device(mesh)` and then
  `ttnn.distributed_context_barrier()`. This is what MOSS runs. On tt-metal v0.81
  `synchronize_device` already ends with a barrier across the mesh's hosts, so the second call
  may be redundant there.
- Or keep the loop state **on device** and gather to host **once** after the loop. The ranks
  still need the same rendezvous each step, but no data moves, which removes the per-step gather
  that otherwise dominates latency.

The single-rank path needs no rendezvous (see (b)), so single-host testing never runs this code.
Test the multi-rank path on two hosts before you ship it.

**b) Branch single- vs multi-host on rank count, not mesh shape.**
Select the path on the distributed-context rank count (`ttnn.distributed_context_get_size()`),
**not** on the mesh shape: a `1x4` may be one host or a 2+2 split, so the shape tells you nothing
about how many processes are in the job. One rank → no MPI exchange and no barrier. More than one
rank → the per-step cross-host exchange plus a barrier (`ttnn.synchronize_device` already ends
with one across the mesh's hosts).

**c) Operational notes for bringing the hosts up.**
These belong with the deployment steps in section 4 — they are how an operator makes a multi-host
serve start cleanly and stay honest:

- **Reset by rebooting every participating host, then make `open_mesh_device` the first fabric
  operation of the process.** `tt-smi -r` does not reliably retrain a cross-host link: it can leave
  stale device discovery that surfaces, on a marginal link, as `unordered_map::at` thrown from
  `set_fabric_config` / `open_mesh_device`. In testing, a warm reboot did not always
  retrain it either.
- **If mesh-open fails, stop the job on every host and relaunch; do not retry in-process.** A
  cross-host open can time out in `Fabric Router Sync` and wedge the MPI job instead of failing
  cleanly, so put an outer timeout on the launch. Count link-train failures separately from run
  failures so a flaky link does not look like a flaky model.
- **Make sure `PYTHONPATH` reaches every rank, and do not launch with `python -I`.** `tt-run`
  already forwards `PYTHONPATH` to each rank; a hand-rolled `mpirun` needs `-x PYTHONPATH`.
  Isolated mode strips `PYTHONPATH`, which makes the bundle's `extra_code/` imports fail on
  every rank.
- **Require an identical absolute install path and the same Unix user on every host.** MPI launches
  the same path remotely; a mismatch launches nothing. (This is the deployment requirement in
  section 4, restated as a hard precondition.)
- **Use `num_links=1` for the small per-step exchange.** It is sync/rendezvous-bound, not
  bandwidth-bound, so more links buy nothing there; large, bandwidth-bound gathers can use more
  (`num_links=2` worked cross-host for `all_gather_async`). Keep the loop traced and on device.

> **Source.** These rules are the model-side findings from the MOSS-Image cross-host RCA — a
> pure-`ttnn` DiT brought up multi-host on host A and host B under `FABRIC_1D`. The main failure
> was the rank drift in (a); the rest are the operational rules that made a repeatable two-host
> run possible.

## 6. Sequenced slices

| Slice | What | Depends on | Testable now? |
|---|---|---|---|
| **0** | Single-host multi-chip fabric emit (`fabric_config`/`trace_region`) | none | ✅ done in #86 |
| **1** | Validate a real multi-host vLLM serve on two hosts (pin the vLLM build with the launcher hook; confirm correct output rather than only launch) | plugin **#23** | ❌ hardware + #23 |
| **2** | Manifest vocabulary (`mesh.hosts`) + v6 `run.sh` emits `tt.rank_binding` (extends #86's block) | Slice 1 (so the emitted config is known-correct) | ✅ offline once the contract from Slice 1 is fixed |
| **3** | Deployment docs + a `serve`-time rank-binding input (peer discovery: a `--rank-binding` flag / small deploy config) | Slice 2 | ✅ |
| **4** | v5.1 container multi-host (MPI across the container boundary) | Slices 1 to 3 | later |

Slice 1 must come before Slice 2. Emitting `tt.rank_binding` before a real serve is validated
risks encoding a contract that turns out subtly wrong. The fabric is proven; the serve is not.

## 7. Open design questions
- **Peer discovery.** How does a pulled bundle learn its second host? A `serve`-time `--rank-binding
  <file>` (operator hands over the YAML and MGD) is the minimal answer; auto-generating the rank
  binding from `--hosts a,b` via `tt-run`'s own generator is the richer one.
- **Container multi-host.** Whether to solve the container boundary at all, or declare multi-host a
  v6-venv-only deployment mode.
- **Topology validity.** A 2+2 commodity-desktop `1x4` matched a committed `2x2_Mesh_flat`. Whether
  arbitrary cross-box shapes are supported MGD templates is a fabric-team question rather than a packaging
  one.

## References
- Proven on hardware: `tt-metal/tests/scale_out/node45/` (`mgd_node45_1x4.textproto`, `test_mesh_1x4.py`),
  `tt-metal/python_env/bin/tt-run`, `tt_metal/fabric/MGD_README.md`.
- Plugin: `vllm-tt-plugin/src/vllm_tt_plugin/{platform,launcher}.py`
  (`_uses_explicit_tt_mpi_launch`, `parse_tt_mpi_params`, `_requires_tt_mpi_rank_binding`,
  `tt_run_launch`, `TTCoreEngineLauncher`).
- Blocking dependency: `tenstorrent/vllm-tt-plugin#23`. Single-host precursor: #86.
