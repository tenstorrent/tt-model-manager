# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`tt-model bench`: cx-tools' consistency sweep and gates (vendored in ``tt_kernel.bench``) against a served model.

Measurement, statistics, floors and verdicts are cx-tools' own code; this module only feeds it an endpoint,
prompt text and options, and reads the results back.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import __version__, bench, console
from .bench import client, gates, prompts, sweep

# The contract's settings (cx-tools' sweep defaults); tests shrink them so a sweep takes seconds.
OSL, OSL_LONG = 128, 256
WARMUPS = 2
MAX_REPEATS = 5
CANARY = list(sweep.DEFAULT_CANARY)
SWITCH_INTERVAL_S = 0.0002  # as cx's CLI sets it: a client thread woken in recv stamps its event promptly
TEXT_SUFFIXES = (".md", ".txt", ".rst", ".py")
MIN_TEXT_CHARS = 4 * prompts.PIECE_CHARS  # enough for three sources of at least one piece each
SWEEP_EXITS = {sweep.EXIT_CANARY: "canary drift over 2%: the server's speed changed during the run",
               sweep.EXIT_ERRORS: "request errors (resume with the same --out once the server is healthy)"}
MARKS = {"PASS": "✓", "FAIL": "✗", "INVALID": "!", "N/A": "○"}


# ------------------------------------------------------------------------------------------------ prompt text
def text_files(paths: List[Path]) -> List[Path]:
    """Each file as given, and a directory's text files (recursively, sorted, hidden ones skipped)."""
    out: List[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in TEXT_SUFFIXES
                          and not any(part.startswith(".") for part in f.relative_to(p).parts))
        else:
            out.append(p)
    return out


def bundle_files(root: Optional[Path]) -> List[Path]:
    """A pulled bundle's own text: its markdown, model.py and extra_code/ sources."""
    if not root:
        return []
    files = sorted(root.glob("*.md")) + [root / "model.py"] + sorted((root / "extra_code").rglob("*.py"))
    return [f for f in files if f.is_file()]


def shipped_texts() -> List[str]:
    """Text tt-model ships that does not change between its releases: the vendored cx-tools sources."""
    root = Path(bench.__file__).parent
    return [_read(f, root.parent) for f in sorted(root.glob("*.py"))]


def _read(path: Path, root: Optional[Path] = None) -> str:
    return f"--- {path.relative_to(root) if root else path.name} ---\n" + \
        path.read_text(encoding="utf-8", errors="replace")


def prompt_sources(texts: List[str]) -> Dict[str, str]:
    """Three prompt sources from real text, pooled in order and cut in three at line ends."""
    pool = "\n\n".join(t for t in texts if t.strip())
    if len(pool) < MIN_TEXT_CHARS:
        raise ValueError(f"only {len(pool)} characters of prompt text; need at least {MIN_TEXT_CHARS}")
    cuts = [0]
    for k in (1, 2):
        at = len(pool) * k // 3
        nl = pool.find("\n", at, at + prompts.PIECE_CHARS)
        cuts.append(nl + 1 if nl >= 0 else at)
    cuts.append(len(pool))
    return {f"text{k + 1}": pool[a:b] for k, (a, b) in enumerate(zip(cuts, cuts[1:]))}


def sources_for(paths: Optional[List[Path]], bundle: Optional[Path]) -> "tuple[Dict[str, str], str]":
    """Prompt sources and where their text came from: ``paths``, else the bundle's text and ``shipped_texts``."""
    if paths:
        files = text_files(paths)
        return prompt_sources([_read(f) for f in files]), f"{len(files)} file(s) from --prompts"
    files = bundle_files(bundle)
    where = f"the bundle's {len(files)} doc and code file(s) and " if files else ""
    return prompt_sources([_read(f, bundle) for f in files] + shipped_texts()), f"{where}the cx-tools sources"


# ------------------------------------------------------------------------------------------------ the run
def served_max_context(url: str, api_key: Optional[str] = None) -> Optional[int]:
    """The served model's context length, as vLLM's ``/v1/models`` reports it (``max_model_len``)."""
    try:
        return int(client.Endpoint(url, api_key=api_key).json("GET", "/v1/models")["data"][0]["max_model_len"])
    except Exception:  # noqa: BLE001 - not every server reports it
        return None


def fitting_isls(names: List[str], max_context: Optional[int]) -> List[str]:
    """The prompt lengths whose prompt and reply fit ``max_context`` (an inventory's capacity does this otherwise)."""
    cap = sweep.context_limit(None, max_context)
    keep = []
    for n in names:
        isl = sweep.parse_isl(n, cap, OSL_LONG)
        if 0 < isl and isl + sweep.osl_for(isl, OSL, OSL_LONG) <= cap:
            keep.append(n)
    return keep


def job_id(thermal: Optional[Path]) -> Optional[str]:
    """The perf job a thermal log belongs to: its name, as ``<job>.thermal.jsonl``."""
    return thermal.name.removesuffix(".jsonl").removesuffix(".thermal") if thermal else None


class _Sweep(sweep.Sweep):
    """cx-tools' sweep, with its log lines handed to ``progress`` instead of printed."""

    def __init__(self, args, progress: Callable[[str], None]):
        self.progress = progress
        super().__init__(args)

    def log(self, msg):
        self.log_f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{self.session}] {msg}\n")
        self.log_f.flush()
        self.progress(msg)


def run(url: str, out: Path, *, sources: Dict[str, str], inventory: Optional[Path] = None,
        isl: Optional[List[str]] = None, users: Optional[List[int]] = None, repeats: int = 3,
        thermal: Optional[Path] = None, api_key: Optional[str] = None, subject: str = "", judge: bool = True,
        progress: Callable[[str], None] = lambda msg: None) -> dict:
    """Sweep ``url`` into ``out`` and judge the gates; returns the report the CLI prints."""
    names = isl or list(sweep.DEFAULT_ISL)
    max_context = None
    if not inventory:
        max_context = served_max_context(url, api_key)
        fit = fitting_isls(names, max_context)
        if not fit:
            raise ValueError(f"no prompt length in {names} fits the server's {max_context}-token context")
        if len(fit) < len(names):
            progress(f"ISL {[n for n in names if n not in fit]} left out: over the server's "
                     f"{max_context}-token context")
        names = fit
    args = argparse.Namespace(
        url=url, api_key=api_key, kind="chat", out=str(out), counter="server",
        label=[f"subject={subject}", f"source={bench.SOURCE}", f"runner=tt-model {__version__}"],
        count_cache=None, inventory=str(inventory) if inventory else None, dram=None, isl=names,
        users=users or list(sweep.DEFAULT_USERS), osl=OSL, osl_long=OSL_LONG, repeats=repeats,
        max_repeats=max(MAX_REPEATS, repeats), warmups=WARMUPS, seed=1, first=[],
        max_context=max_context, identical=False, no_ignore_eos=False, speculation="off",
        thermal=str(thermal) if thermal else None, job=job_id(thermal), canary=CANARY, canary_ref=None,
        sources=sources)
    old = sys.getswitchinterval()
    sys.setswitchinterval(SWITCH_INTERVAL_S)
    try:
        rc = _Sweep(args, progress).run()
    finally:
        sys.setswitchinterval(old)
    rep = {"tool": f"cx-tools v{bench.VERSION}", "source": bench.SOURCE, "url": url, "out": str(out),
           "sweep_exit": rc, "exit": rc}
    if rc == sweep.EXIT_RESUME:
        return rep
    s = sweep.write_summary(str(out))
    gate_list, gates_rc, report, not_judged, not_contract = None, 0, None, None, []
    if not judge:
        not_judged = "--no-gates"
    elif not s["inventory"]:
        not_judged = "no inventory"
    else:
        report = out / "gates"
        ns = argparse.Namespace(sweep=str(out), sweep_spec=None, arrivals=[], default_budget=None, cohost=None,
                                cohost_events=None, invariance=None, compare=[], a3=None, inventory=None, dram=None,
                                out=str(report), allow_nonperf=thermal is None, allow_partial_grid=False)
        with contextlib.redirect_stdout(io.StringIO()):  # run() prints its report too; it is in gates.md
            gates_rc = gates.run(ns)
        gate_list = json.loads(report.with_suffix(".json").read_text())["gates"]
        if not thermal:
            not_contract.append("no thermal log: the perf-run requirement was waived")
        elif not s["perf_run"]:
            not_contract.append("not a perf run: the thermal log misses some cells")
    rep.update(model=s["meta"]["dialect"]["model"], exit=rc or gates_rc,
               contract_result=gate_list is not None and not not_contract, not_contract=not_contract,
               gates_not_judged=not_judged, perf_run=s["perf_run"], canary_drift=s["canary_drift"],
               inventory=s["inventory"], dram_gbps=s["dram_gbps"], dram_source=s["meta"].get("dram_source"),
               grid=s["meta"].get("grid"), sweep_invalid=s["invalid"], missing=s["missing"], cells=s["rows"],
               gates=gate_list, gates_report=str(report.with_suffix(".md")) if report else None)
    return rep


def finite(obj):
    """``obj`` with inf and nan as None, so it dumps as strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


# ------------------------------------------------------------------------------------------------ output
def say(msg: str) -> None:
    """One sweep log line as a progress note."""
    warn = msg.startswith(("warning", "resume refused", "three request errors"))
    console.note(msg, marker="!" if warn else "", style="warning" if warn else "muted", wrap=False)


def _f(v, fmt: str) -> str:
    return format(v, fmt) if isinstance(v, (int, float)) and math.isfinite(v) else "-"


def _columns(rows: List[List[str]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        console.raw("  " + "  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip())


def render(rep: dict) -> None:
    """The per-cell table, the gate verdicts, and what the verdicts are not."""
    eff = bool(rep["inventory"])
    rows = [["ISL", "users", "TTFT ms", "TPOT ms", "tok/s/user"] + (["efficiency"] if eff else []) + ["reps", "notes"]]
    for r in rep["cells"]:
        rows.append([str(r["isl"]), str(r["users"]), _f(r["ttft_ms"], ".0f"), _f(r["tpot_ms"], ".2f"),
                     _f(r.get("user_tok_s"), ".1f")] + ([_f(r.get("efficiency"), ".3f")] if eff else [])
                    + [f"{r['good']}/{r['repeats']}", " ".join(r["flags"] + r["invalid"])])
    console.raw()
    _columns(rows)
    console.raw()
    if eff:
        console.note(f"efficiency against {rep['dram_gbps']} GB/s per chip: {rep['dram_source']}")
    if rep["sweep_exit"]:
        console.note(f"the sweep exited {rep['sweep_exit']}: {SWEEP_EXITS[rep['sweep_exit']]}",
                     marker="✗", style="error")
    if rep["gates"]:
        _columns([[f"{MARKS[g['verdict']]} {g['gate']}", g["verdict"],
                   g["detail"] if len(g["detail"]) <= 100 else g["detail"][:99] + "…"] for g in rep["gates"]])
        console.raw()
    if rep["gates_not_judged"]:
        console.note(f"gates not judged: {rep['gates_not_judged']}"
                     + (" (pass --inventory FILE, schema cx-inventory/1)" if not eff else ""))
    if rep["gates_report"]:
        console.note(f"full report: {rep['gates_report']}", wrap=False)
    if rep["not_contract"]:
        console.note(f"not a contract result ({'; '.join(rep['not_contract'])})", marker="!", style="warning")
