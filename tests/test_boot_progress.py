# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The boot-log parser behind `serve`'s progress view, against REAL boots.

tests/fixtures/boot_logs holds two captured container logs (ANSI stripped, tqdm `\\r`
fragments split onto their own lines, exactly as wait_ready's text-mode pipe yields them):

- vllm_fork_llama31_8b.log — a tt-inference-server (vllm-fork style) Llama-3.1-8B boot on
  two chips that reached ready. That runner silences uvicorn, so the stock ready line is
  appended at the end (marked with a comment line).
- vllm_plugin_qwen3_device_held.log — a stock `vllm serve` boot that died in the engine core
  because another process held the card.
"""

from pathlib import Path

import pytest

from tt_kernel.boot_progress import (DEVICE_STALL_S, BootTracker, TQDM_RE, TT_DIT_PHASES,
                                     VLLM_PHASES, diagnose_boot, stalled_at_device, summarize)

FIXTURES = Path(__file__).parent / "fixtures" / "boot_logs"
READY = "Application startup complete"


def _replay(name, phases=VLLM_PHASES, probe=READY):
    t = BootTracker(phases, probe)
    events = []
    for line in (FIXTURES / name).read_text().splitlines():
        events += t.feed(line)
    return t, events


class TestLlamaBoot:
    def test_walks_every_landmark_in_order_and_ends_ready(self):
        t, events = _replay("vllm_fork_llama31_8b.log")
        starts = [e[1] for e in events if e[0] == "start"]
        assert starts == ["engine", "device", "weights", "kv", "warmup", "server"]
        dones = [e[1] for e in events if e[0] == "done"]
        assert dones == starts, "every started phase must be finished"
        assert events[-1] == ("ready",) and t.ready
        assert sum(1 for e in events if e == ("ready",)) == 1

    def test_details_are_extracted_from_the_lines_that_state_them(self):
        t, events = _replay("vllm_fork_llama31_8b.log")
        done = {e[1]: e[3] for e in events if e[0] == "done"}
        assert done["device"] == "2 chips · mesh (1, 2)"
        assert done["kv"] == "133,120 tokens"
        assert done["warmup"] == "86s of warmup"
        assert done["engine"].startswith("vLLM 0.1.dev"), done["engine"]

    def test_the_firmware_version_is_not_mistaken_for_the_engine_version(self):
        """UMD logs `firmware bundle version: 19.13.1` in the same window."""
        _, events = _replay("vllm_fork_llama31_8b.log")
        assert not any(e[0] == "detail" and "19.13" in e[1] for e in events)

    def test_tqdm_progress_attaches_to_the_phase_that_owns_it(self):
        _, events = _replay("vllm_fork_llama31_8b.log")
        phase = None
        seen = {}
        for e in events:
            if e[0] == "start":
                phase = e[1]
            elif e[0] == "progress":
                seen.setdefault(phase, []).append((e[1], e[2]))
        assert seen["weights"][-1] == (32, 32)      # per-layer conversion to device
        assert seen["kv"][-1] == (32, 32)           # `Allocating TT kv caches ... 32/32`
        assert "warmup" not in seen and "server" not in seen

    def test_a_phase_with_no_extracted_fact_reports_its_final_count(self):
        _, events = _replay("vllm_fork_llama31_8b.log")
        done = {e[1]: e[3] for e in events if e[0] == "done"}
        assert done["weights"] == "32/32"
        assert done["server"] is None               # nothing to say; say nothing

    def test_side_channel_chatter_produces_no_events(self):
        t = BootTracker(VLLM_PHASES, READY)
        t.feed("INFO 09-02 [__init__.py] Platform plugin tt is activated")
        assert t.feed("2026-09-02 17:34:43,613 - utils.prompt_client - INFO - 🔄 Tensor cache "
                      "generation in progress. Waited 30.0s, next check in 10.0s") == []
        assert t.feed("utils.cache_monitor - INFO - 🔍 No cache content found") == []


class TestQwenCrash:
    def test_stops_in_the_device_phase_and_never_reports_ready(self):
        t, events = _replay("vllm_plugin_qwen3_device_held.log")
        assert [e[1] for e in events if e[0] == "start"] == ["engine", "device"]
        assert not t.ready
        assert t.current is not None and t.current.key == "device"
        assert {e[1]: e[3] for e in events if e[0] == "done"}["engine"] == "vLLM 0.24.0"

    def test_the_cause_survives_250_lines_of_traceback(self):
        """The line that says WHY scrolls out of any sane tail; the tracker keeps it aside."""
        t, _ = _replay("vllm_plugin_qwen3_device_held.log")
        assert len(t.tail) == 40 and not any("CHIP_IN_USE" in ln for ln in t.tail)
        diag = diagnose_boot(t.evidence(), exited=True, target="org/x")
        assert "another process is holding the Tenstorrent device" in diag["cause"]
        assert "CHIP_IN_USE" in diag["evidence"]
        assert any("tt-smi -r" in a for a in diag["actions"])


class TestDiagnosis:
    def test_a_passthrough_flag_is_blamed_by_name(self):
        diag = diagnose_boot(["vllm: error: unrecognized arguments: --refresh"], exited=True,
                             target="org/x", extra_args=["--refresh"])
        assert "rejected a flag" in diag["cause"]
        assert "--refresh was passed through to the engine" in diag["detail"]
        assert "must come BEFORE the target" in diag["detail"]

    def test_a_taken_port_names_the_port(self):
        diag = diagnose_boot(["ERROR:    [Errno 98] error while attempting to bind on address "
                              "('0.0.0.0', 8000): address already in use",
                              "OSError: [Errno 98] Address already in use"],
                             exited=True, target="org/x")
        assert "port" in diag["cause"]
        assert any("lsof" in a for a in diag["actions"])

    def test_still_running_is_not_reported_as_a_crash(self):
        # No timeout_s: the card's default must be the SAME deadline the wait uses, or the
        # card names a figure that never expired. 30 min was too short for a real boot
        # (JIT + a large load + an in-container weight download), so it is hours now.
        diag = diagnose_boot(["still booting"], exited=False, target="org/x")
        assert "did not report ready within 4 h" in diag["cause"]
        assert "30 min" not in diag["cause"]
        assert "still running" in diag["detail"]
        assert "TT_MODEL_READY_TIMEOUT" in diag["detail"]
        assert any("tt-model stop org/x" in a for a in diag["actions"])

    def test_the_deadline_reads_in_the_unit_it_was_set_in(self):
        def cause(seconds):
            return diagnose_boot(["x"], exited=False, target="org/x", timeout_s=seconds)["cause"]
        assert cause(5400).endswith("within 1 h 30 min")
        assert cause(900).endswith("within 15 min")
        assert cause(45).endswith("within 45 s")
        assert "240 min" not in cause(14400)

    def test_an_unknown_crash_quotes_the_last_error_line_not_the_traceback(self):
        tail = ["(EngineCore pid=60) Traceback (most recent call last):",
                '(EngineCore pid=60)   File "/x.py", line 1, in f',
                "(EngineCore pid=60) RuntimeError: boom: could not open device"]
        diag = diagnose_boot(tail, exited=True, target="org/x")
        assert "container exited" in diag["cause"]
        assert diag["evidence"] == "RuntimeError: boom: could not open device"

    def test_summary_carries_cause_evidence_actions_and_tail(self):
        diag = diagnose_boot(["boom"], exited=True, target="org/x")
        text = summarize(diag, ["boom"])
        assert "container exited" in text and "boom" in text and "try:" in text


class TestShapes:
    def test_tqdm_regex_reads_counts_not_the_rounded_percent(self):
        m = TQDM_RE.search(" 97%|█████████▋| 31/32 [01:17<00:02,  2.49s/it]")
        assert (int(m.group(2)), int(m.group(3))) == (31, 32)

    def test_a_later_landmark_finishes_the_current_phase(self):
        """Log order is the truth: a missing or reworded completion line must not leave a
        phase spinning forever."""
        t = BootTracker(VLLM_PHASES, READY)
        t.feed("Opening user mode device driver")
        events = t.feed("Checkpoint directory: /weights")
        assert events[0][:3] == ("done", "device", "Tenstorrent device opened")
        assert events[1][:2] == ("start", "weights")

    def test_a_repeated_start_line_does_not_restart_the_phase(self):
        t = BootTracker(VLLM_PHASES, READY)
        t.feed("Warming up prefill for sequence length: 128")
        assert t.feed("Warming up prefill for sequence length: 1024") == []

    def test_unknown_boots_produce_no_rows_but_still_reach_ready(self):
        t = BootTracker(TT_DIT_PHASES, READY)
        for ln in ["something unrelated", "more of it"]:
            assert t.feed(ln) == []
        assert t.feed("INFO:     Application startup complete.") == [("ready",)]

    @pytest.mark.parametrize("phases", [VLLM_PHASES, TT_DIT_PHASES])
    def test_phase_tables_have_unique_keys(self, phases):
        keys = [p.key for p in phases]
        assert len(keys) == len(set(keys))


# ------------------------------------------- the vLLM warmup row must tell the truth, with
#                                             the duration the log actually gives away
#
# The row was never dark -- log order closes a phase whatever its done pattern says (see
# the module docstring), so the `server` phase's start always finished `warmup`. What was
# wrong was narrower and worth guarding:
#   detail -- `_detail_warmup` matched only "took N seconds", while vLLM 0.24.0+ logs
#             "took %.2f s" in every branch of v1/engine/core.py (on our stack with a
#             "(compilation: N s)" tail). So the row closed with a BLANK detail on every
#             current boot; only the older fork build in fixtures says "seconds". Widening
#             it -- and the `done` pattern beside it, so the phase closes on its own line
#             instead of on the next phase's -- is what this half of the change buys.
#   start  -- must stay ANCHORED to lines a TT warmup really emits. A bare "[Ww]arming up"
#             also catches the `server` phase's "Warming up chat template processing...",
#             and since `feed` scans forward, the earlier `warmup` phase wins it -- a
#             "model warmed up" row for a boot that ran no warmup at all. An absent row is
#             honest; a false one is not.

def _warmup_phase():
    from tt_kernel.boot_progress import VLLM_PHASES
    return next(p for p in VLLM_PHASES if p.key == "warmup")


@pytest.mark.parametrize("line", [
    "init engine (profile, create kv cache, warmup model) took 86.22 seconds",
    "init engine (profile, create kv cache, warmup model) took 86.22 s",
    "init engine (profile, create kv cache, warmup model) took 86.22 s (compilation: 4.10 s)",
])
def test_the_warmup_phase_closes_on_either_vllm_unit_suffix(line):
    assert any(r.search(line) for r in _warmup_phase().done)


def test_a_bare_number_is_not_mistaken_for_a_duration():
    assert not any(r.search("init engine ... took 86.22 sx") for r in _warmup_phase().done)


@pytest.mark.parametrize("line", [
    "Warming up prefill for sequence length: 128 for batch size: 1",  # tt_transformers
    "Warming up decode for sampling params: None",                    # tt_transformers
    "Starting decode warmup",                                         # common warmup helper
    "Done Compiling Model",                                           # trace compile
    "Capturing trace for decode",                                     # lowercase variant
])
def test_the_warmup_phase_opens_on_the_tt_stacks_wording(line):
    assert any(r.search(line) for r in _warmup_phase().start)


@pytest.mark.parametrize("line", [
    "WARNING Skipping model warmup",                 # vllm_tt_plugin, warmup disabled
    "Warming up chat template processing...",        # SERVER phase — must NOT open warmup
    "Compile and warming up model for size 8",       # vLLM CUDA worker — never runs on TT
    "Warming up model",                              # vLLM CPU worker — never runs on TT
])
def test_the_warmup_phase_does_not_open_on_a_foreign_line(line):
    """The start patterns stay anchored to real TT warmup lines. Widen them to a bare
    "[Ww]arming up" and the server phase's "Warming up chat template processing..." is caught
    too -- announcing a warmed-up model for a boot that skipped warmup. The CUDA/CPU
    phrasings are excluded for a different reason: neither worker executes on this backend."""
    assert not any(r.search(line) for r in _warmup_phase().start)


def test_a_warmup_disabled_fork_boot_invents_no_warmup_row():
    """The invariant the anchoring protects, at tracker level rather than regex level. On a
    vllm-fork boot with enable_model_warmup:false the engine logs "Skipping model warmup", and
    the only "warming up" text left in the whole boot belongs to the server phase. Feed exactly
    that shape: the tracker must go straight from kv to server and emit no warmup event, so the
    checklist shows no row instead of a false one. Widening `start` is what would break this."""
    t = BootTracker(VLLM_PHASES, READY)
    events = []
    for line in [
        "INFO core.py Initializing a V1 LLM engine (v0.26.0)",
        "INFO Opening user mode device driver",
        "multidevice with 4 devices and grid (1, 4) is created",
        "INFO Loading weights",
        "INFO KV cache size: 133,120 tokens",
        "WARNING vllm_tt_plugin.worker Skipping model warmup",
        "INFO core.py init engine (profile, create kv cache, warmup model) took 22.94 s",
        "INFO serving.py Warming up chat template processing...",
        "INFO Application startup complete",
    ]:
        events += t.feed(line)
    starts = [e[1] for e in events if e[0] == "start"]
    assert "warmup" not in starts, starts
    assert starts == ["engine", "device", "weights", "kv", "server"], starts
    assert t.ready


@pytest.mark.parametrize("line,expected", [
    ("core.py init engine (profile, create kv cache, warmup model) took 32.90 s", "33s of warmup"),
    ("core.py init engine (...) took 22.94 s (compilation: 9.36 s)", "23s of warmup"),
    ("core.py init engine (profile, create kv cache, warmup model) took 86.22 seconds", "86s of warmup"),
])
def test_the_warmup_detail_reads_current_and_legacy_duration_spellings(line, expected):
    """The payoff of the done/detail widening: `took N s` (current vLLM, with or without the
    `(compilation: N s)` tail) and the legacy `took N seconds` all yield a duration. Before,
    the detail regex still required "seconds", so the row closed with no duration beside it on
    every current boot -- the one user-visible thing this half of the change delivers."""
    from tt_kernel.boot_progress import _detail_warmup
    assert _detail_warmup(line) == expected


# ------------------------------------------------------------------ a boot stuck at device open
#
# Seen through `tt robotics serve` on a QuietBox 2: "opening the Tenstorrent device" for 10 min
# with one thread spinning and no new log line, on chips an earlier run had left without a
# reset; ready in 49 s once they were reset. Healthy opens print their next line within a
# second (tt-metal's UMD lines, measured on live boots on the same box).

UMD_LINE = ("2026-12-14 19:22:14.087 | info     |             UMD | Starting devices in cluster "
            "(cluster.cpp:1042)")


@pytest.mark.parametrize("line, silent, stuck", [
    (UMD_LINE, DEVICE_STALL_S, True),
    ("2026-12-14 19:22:14.060 | info     |          Device | Opening user mode device driver "
     "(tt_cluster.cpp:225)", DEVICE_STALL_S + 1, True),
    ("(EngineCore pid=108) INFO [tt/worker.py:855] Attempting to open mesh device with grid "
     "shape (1, 1)", 600, True),
    (UMD_LINE, DEVICE_STALL_S - 1, False),
    # a long silence anywhere else is a slow step (a JIT compile, a weight conversion), not this
    ("2026-12-14 19:22:14.945 | info     |           Metal | Enabling program cache on "
     "MeshDevice 1 (mesh_device.cpp:998)", 3600, False),
    ("[xvla.server] Loading weights from /hf/hub/models--lerobot--xvla-base", 3600, False),
    ("", 3600, False),
])
def test_a_boot_is_stuck_at_device_open_only_after_a_device_line(line, silent, stuck):
    assert stalled_at_device(line, silent) is stuck


def test_the_stall_card_says_what_happened_and_the_commands_that_clear_it():
    diag = diagnose_boot(["...", UMD_LINE], exited=False, target="org/x", stalled=True)
    assert diag["cause"] == "stuck at device open, no output for 2 min"
    assert "still running" in diag["detail"] and "resets its chips" in diag["detail"]
    assert "Starting devices in cluster" in diag["evidence"]
    assert diag["actions"][0].endswith("tt-model stop org/x")
    assert diag["actions"][1].endswith("tt-model serve org/x")
    assert "reboot the host" in diag["actions"][2]
    text = summarize(diag)
    assert "did not report ready within" not in text


@pytest.mark.parametrize("stalled", [True, False], ids=["stalled", "timed-out"])
def test_a_card_for_a_server_the_caller_already_stopped_offers_only_the_rerun(stalled):
    """`deploy up` stops a member that did not come up before it prints the card; telling the
    user it still runs, or to `tt-model stop org/x` (every instance of it), would be wrong."""
    diag = diagnose_boot(["...", UMD_LINE], exited=False, target="org/x", stalled=stalled,
                         rerun="tt-model deploy up d.yaml")
    text = summarize(diag)
    assert "It has been stopped" in diag["detail"] and "still running" not in text
    assert "tt-model stop" not in text and "tt-model serve" not in text
    assert diag["actions"][0].endswith("tt-model deploy up d.yaml")
