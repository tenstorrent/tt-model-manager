# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Gate report: P1-P4, A1-A5 and J from sweep, arrivals, invariance and compare results (contract v1).

Verdicts: PASS, FAIL, INVALID (the measurement can't decide: a required cell is missing, flagged or short of
repeats; the canary drifted; not a perf run; identical prompts; speculation on), N/A (not measured). Only PASS
passes. Thresholds live in THRESHOLDS; changing any of them is a contract version bump.

A3 input (from the quality lane), JSON: {"kl": {"short": x, "8k": y, "32k": z}, "needles": {"engine": n,
"reference": m}, "gsm8k": {"users1": a, "users8": b}}. 32k is required unless the sweep's inventory caps the engine
below 32K;
gsm8k is required unless A1 passed bitwise (compared by logprobs or logits hashes), and is reported, not gated.
P4 events input, JSON: {"neighbor_kill9": {"victim_ok": bool, ...}, "other_board_reset": {"victim_ok": bool, ...}}.
"""

import json
import os

from . import roofline, sweep

THRESHOLDS = {
    "P1": [(8192, 0.95), (32768, 0.90), (1 << 40, 0.85)],  # efficiency(L) / efficiency(2K), L up to the key
    "P1_ref_isl": 2048,
    "P2": 0.85,                 # efficiency(B) / efficiency(1)
    "P3_stall_cap_ms": 1000.0,  # stall <= 2 x step + one budgeted chunk, and never above this
    "P3_prefill": 0.8,          # prefill rate at L / at 2K
    "P3_budgets": ["0", "16", "64", "256", "full"],
    "P4": 0.05,                 # |TPOT with neighbor / alone - 1|
    "A1_groups": [2, 4, 8],
    "A3_kl": 1.2,               # KL at 8K/32K <= 1.2 x short windows
    "compare_min_probes": 3,
    "A5_devices": ["0", "1", "2", "3"],  # the box's chips (two boards)
    "kl_bound_cap": 0.05,       # the largest drift bound a declared fast mode / path may claim (top-20 KL, nats)
    "J": 1.2,                   # per-user gap p99/p50 in steady cells
}
ORDER = {"FAIL": 0, "INVALID": 1, "N/A": 2, "PASS": 3}
ALLOW = {"partial": False}  # set by --allow-partial-grid (development only)


def p1_threshold(isl):
    for limit, t in THRESHOLDS["P1"]:
        if isl <= limit:
            return t
    return THRESHOLDS["P1"][-1][1]


def gate(name, verdict, value=None, threshold=None, detail="", rows=None):
    return {"gate": name, "verdict": verdict, "value": value, "threshold": threshold, "detail": detail,
            "rows": rows or []}


def rows_by(s):
    return {(r["isl"], r["users"]): r for r in s["rows"]}


def sweep_problems(s, allow_nonperf=False, ignore=()):
    """Reasons a sweep can't gate at all."""
    if ALLOW["partial"]:
        ignore = tuple(ignore) + ("grid short",)
    out = [r for r in s["invalid"] if not any(r.startswith(i) for i in ignore)]
    if not s["perf_run"] and not allow_nonperf:
        out.append("not a perf run (no bin/hw --perf job or no thermal samples)")
    if s["missing"]:
        out.append(f"missing cells {s['missing']}")
    if not s.get("inventory"):
        out.append("no inventory (efficiency needs floors)")
    return out


def cell_problem(rb, key):
    r = rb.get(key)
    if r is None:
        return f"{key}: no cell"
    if not r["valid"] or r.get("efficiency") is None:
        return f"{key}: {'; '.join(r['invalid']) or 'no TPOT'} {r['flags']}"
    return None


def gate_p1(s, allow_nonperf=False):
    name = "P1 context"
    probs = sweep_problems(s, allow_nonperf)
    if probs:
        return gate(name, "INVALID", detail="; ".join(probs))
    ref_isl = THRESHOLDS["P1_ref_isl"]
    grid = s["meta"]["grid"]
    if ref_isl not in grid["isls"]:
        return gate(name, "INVALID", detail=f"no {ref_isl}-token reference in the grid")
    rb = rows_by(s)
    points = [tuple(p) for p in grid["points"]]
    out, worst, fail, bad = [], None, False, []
    for b in sorted({p[1] for p in points}):
        longer = [p for p in points if p[1] == b and p[0] > ref_isl]
        if not longer:
            continue
        pr = cell_problem(rb, (ref_isl, b))
        if pr:
            bad.append(pr)
            continue
        ref = rb[(ref_isl, b)]
        for key in longer:
            pr = cell_problem(rb, key)
            if pr:
                bad.append(pr)
                continue
            r = rb[key]
            ratio = r["efficiency"] / ref["efficiency"]
            t = p1_threshold(key[0])
            fail |= ratio < t
            worst = ratio if worst is None else min(worst, ratio)
            out.append({"users": b, "isl": key[0], "ratio": ratio, "threshold": t, "ok": ratio >= t,
                        "eff": r["efficiency"], "eff_ref": ref["efficiency"], "tpot_ms": r["tpot_ms"],
                        "floor_ms": r["floor_ms"]})
    if fail:
        verdict = "FAIL"
    elif bad:
        verdict = "INVALID"
    elif not out:
        return gate(name, "N/A", detail="no cells longer than the reference")
    else:
        verdict = "PASS"
    return gate(name, verdict, worst, "0.95 to 8K, 0.90 to 32K, 0.85 above",
                f"efficiency at L / at {ref_isl}" + (f"; unusable: {bad}" if bad else ""), out)


def gate_p2(s, spec=None, allow_nonperf=False):
    name = "P2 users"
    probs = sweep_problems(s, allow_nonperf)
    if probs:
        return gate(name, "INVALID", detail="; ".join(probs))
    grid = s["meta"]["grid"]
    rb = rows_by(s)
    points = [tuple(p) for p in grid["points"]]
    out, worst, fail, bad, notes = [], None, False, [], []
    if grid.get("outside_users"):
        fail = True
        cap = (roofline.load_inventory(s["inventory"]).get("capacity") or {}).get("max_users")
        notes.append(f"serializes: the engine takes at most {cap} user(s); users {sorted({p[1] for p in grid['outside_users']})} "
                     f"not served together")
    for key in sorted(p for p in points if p[1] > 1):
        one = (key[0], 1)
        r = rb.get(key)
        if r and r.get("tpot_ms") is None and "no_overlap" in r["flags"] and "error" not in r["flags"]:
            fail = True
            out.append({"isl": key[0], "users": key[1], "ratio": None, "ok": False,
                        "note": "no window where all users decode, even at 4x output: a serializing server"})
            continue
        pr = cell_problem(rb, key) or cell_problem(rb, one)
        if pr:
            bad.append(pr)
            continue
        ratio = r["efficiency"] / rb[one]["efficiency"]
        fail |= ratio < THRESHOLDS["P2"]
        worst = ratio if worst is None else min(worst, ratio)
        out.append({"isl": key[0], "users": key[1], "ratio": ratio, "ok": ratio >= THRESHOLDS["P2"],
                    "tpot_ms": r["tpot_ms"], "tpot1_ms": rb[one]["tpot_ms"], "agg_tok_s": r["agg_tok_s"],
                    "experts_per_layer": r.get("experts_per_layer"), "floor_ratio": r["floor_ms"] / rb[one]["floor_ms"]})
    spec_rows = []
    if spec:
        sprobs = sweep_problems(spec, allow_nonperf, ignore=("speculation",))
        if sprobs:
            bad.append("speculation-on sweep: " + "; ".join(sprobs))
        sb = rows_by(spec)
        for key in sorted(points):
            r, o = rb.get(key), sb.get(key)
            if not (r and r["valid"] and r.get("tpot_ms")):
                continue
            if not (o and o["valid"] and o.get("tpot_ms")):
                bad.append(f"speculation-on {key}: no usable cell")
                continue
            loses = o["tpot_ms"] > r["tpot_ms"] * (1 + sweep.spread_bound(key[0]))
            fail |= loses
            spec_rows.append({"isl": key[0], "users": key[1], "tpot_off_ms": r["tpot_ms"], "tpot_on_ms": o["tpot_ms"],
                              "tokens_per_event_on": o.get("tokens_per_event"), "loses": loses})
    verdict = "FAIL" if fail else "INVALID" if bad else "PASS" if out else "N/A"
    detail = "efficiency(B)/efficiency(1), distinct prompts, speculation off" + \
        ("; speculation on vs off checked" if spec else "") + (f"; {'; '.join(notes)}" if notes else "") + \
        (f"; unusable: {bad}" if bad else "")
    g = gate(name, verdict, worst, THRESHOLDS["P2"], detail, out)
    g["speculation"] = spec_rows
    return g


def gate_p3(dirs, default_budget, allow_nonperf=False):
    name = "P3 arrivals"
    curve, metas = [], []
    for d in dirs:
        with open(os.path.join(d, "summary.json")) as f:
            s = json.load(f)
        metas.append(s["meta"])
        for r in s["rows"]:
            curve.append(dict(r, dir=d))
    if not curve:
        return gate(name, "N/A", detail="no arrivals runs")
    budgets = sorted({str(r["budget"]) for r in curve})
    missing_budgets = [b for b in THRESHOLDS["P3_budgets"] if b not in budgets]
    if default_budget is None:
        return gate(name, "INVALID", detail="no --default-budget given", rows=curve)
    dflt = [r for r in curve if str(r["budget"]) == str(default_budget)]
    if not dflt:
        return gate(name, "INVALID", detail=f"no run at the default budget {default_budget!r}", rows=curve)
    bad = []
    if not allow_nonperf and not all(m.get("job") for m in metas):
        bad.append("not a perf run")
    fail, worst = False, None
    for r in dflt:
        if r["good"] < r["points"] or not r["good"]:
            bad.append(f"ISL {r['isl']}: {r['good']}/{r['points']} usable points")
            continue
        if not r.get("running_outlasted", False):
            bad.append(f"ISL {r['isl']}: running users finished before the new user's first token")
            continue
        r["stall_ok"] = (r["stall_max_ms"] <= r["stall_bound_ms"] and
                         r["stall_max_ms"] <= THRESHOLDS["P3_stall_cap_ms"])
        eff = r.get("prefill_eff_vs_2k")
        r["prefill_ok"] = eff >= THRESHOLDS["P3_prefill"] if eff is not None else r["isl"] == 2048
        fail |= not (r["stall_ok"] and r["prefill_ok"])
        q = r["stall_max_ms"] / r["stall_bound_ms"]
        worst = q if worst is None else max(worst, q)
    verdict = "FAIL" if fail else "INVALID" if bad else "PASS"
    detail = f"default budget {default_budget}; curve over budgets {budgets}"
    if missing_budgets:
        detail += f" (not measured: {missing_budgets})"
    if bad:
        detail += f"; unusable: {bad}"
    return gate(name, verdict, worst, "stall/bound <= 1, stall <= 1 s, prefill >= 0.8x 2K", detail, curve)


def gate_p4(base, cohost, events_path, allow_nonperf=False):
    name = "P4 co-host"
    if not cohost:
        return gate(name, "N/A", detail="no co-host sweep")
    probs = sweep_problems(base, allow_nonperf) + ["co-host sweep: " + p for p in sweep_problems(cohost, allow_nonperf)]
    if probs:
        return gate(name, "INVALID", detail="; ".join(probs))
    rb, rc = rows_by(base), rows_by(cohost)
    out, worst, fail, bad = [], None, False, []
    for key in sorted(tuple(p) for p in base["meta"]["grid"]["points"]):
        r, c = rb.get(key), rc.get(key)
        if not (r and r["valid"] and r.get("tpot_ms")) or not (c and c["valid"] and c.get("tpot_ms")):
            bad.append(f"{key}: no usable cell in both sweeps")
            continue
        d = c["tpot_ms"] / r["tpot_ms"] - 1.0
        ok = abs(d) <= THRESHOLDS["P4"]
        fail |= not ok
        worst = d if worst is None or abs(d) > abs(worst) else worst
        out.append({"isl": key[0], "users": key[1], "tpot_alone_ms": r["tpot_ms"], "tpot_cohost_ms": c["tpot_ms"],
                    "change": d, "ok": ok})
    events = {}
    if events_path:
        with open(events_path) as f:
            events = json.load(f)
    survival = {k: events.get(k, {}).get("victim_ok") for k in ("neighbor_kill9", "other_board_reset")}
    for k, v in survival.items():
        if v is False:
            fail = True
        elif v is None:
            bad.append(f"no {k} result")
    verdict = "FAIL" if fail else "INVALID" if bad else "PASS"
    return gate(name, verdict, worst, "|change| <= 5% and victim survives",
                f"survival {survival}" + (f"; unusable: {bad}" if bad else ""), out)


def gate_a1(d):
    name = "A1 batch invariance"
    if not d:
        return gate(name, "N/A", detail="no invariance run")
    with open(os.path.join(d, "summary.json")) as f:
        s = json.load(f)
    reached = {int(k): v for k, v in s.get("max_together_by_group", {}).items()}
    detail = (f"{s['mismatches']}/{s['compared']} probe runs differ from alone (compared by "
              f"{s['meta']['compared_by']}); requests decoding together by group {reached}; joins "
              f"{s['joins_covered']}, leaves {s['leaves_covered']} during probes; alone repeat identical "
              f"{s['alone_repeat_identical']}; co-request errors {s.get('co_errors')}")
    if s["mismatches"] or not s["alone_repeat_identical"]:
        return gate(name, "FAIL", s["mismatches"], 0, detail, s["first_mismatches"])
    if reached and max(reached.values()) <= 1:
        return gate(name, "N/A", detail="the server never decoded two requests together; " + detail)
    bad = []
    missing = [g for g in THRESHOLDS["A1_groups"] if g not in reached]
    if missing:
        bad.append(f"group sizes {missing} not run")
    short = {g: v for g, v in reached.items() if v < g}
    if short:
        bad.append(f"groups never reached their size: {short}")
    if not s["joins_covered"] or not s["leaves_covered"]:
        bad.append("no join or no leave during a probe")
    if s.get("co_errors"):
        bad.append(f"{s['co_errors']} co-request errors")
    if not s["pass"]:
        bad.append("alone runs errored")
    return gate(name, "INVALID" if bad else "PASS", s["mismatches"], 0,
                detail + (f"; unusable: {bad}" if bad else ""), s["first_mismatches"])


def gate_compare(name, files):
    what = name.split()[0]
    rows = []
    for p in files:
        try:
            with open(p) as f:
                c = json.load(f)
        except (OSError, ValueError):
            c = None
        kind = str(c.get("what") or "").strip().upper() if isinstance(c, dict) else None
        if kind in ("A2", "A4", "A5") and kind != what:
            continue
        # A compare file is the tool's own output; anything else (or a file no gate can take) is unusable, never a pass.
        labels = [c.get("labels_a", {}), c.get("labels_b", {})] if kind else []
        if not (kind == what and isinstance(c.get("identical"), bool) and _count(c.get("comparable")) and
                all(isinstance(x, dict) and all(isinstance(v, (str, type(None))) for v in x.values()) for x in labels) and
                (c.get("kl_top_max") is None or (not isinstance(c["kl_top_max"], str) and _kl(c["kl_top_max"]))) and
                (c.get("divergent_without_kl") is None or _count(c["divergent_without_kl"])) and
                all(isinstance(c.get(k), (str, int, type(None))) and not isinstance(c.get(k), bool)
                    for k in ("chunk_a", "chunk_b")) and
                all(x.get("kl_bound") is None or _kl(x["kl_bound"]) for x in labels)):
            c = {"what": what, "b": p, "identical": False, "comparable": 0, "labels_a": {}, "labels_b": {},
                 "kl_top_max": None, "malformed": True}
        rows.append(c)
    if not rows:
        return gate(name, "N/A", detail="no compare results")
    fail, bad, configs, full_box = False, [], set(), False
    for c in rows:
        la, lb = c.get("labels_a") or {}, c.get("labels_b") or {}
        if what == "A2":
            ka, kb = _chunk(c.get("chunk_a")), _chunk(c.get("chunk_b"))
            differs = ka is not None and kb is not None and ka != kb
            configs |= {ka, kb}
        elif what == "A5":
            da, db = chips(la.get("device")), chips(lb.get("device"))
            # Two placements of one engine: same chip count, no shared chip, every chip on the box.
            differs = (da is not None and db is not None and len(da) == len(db) and not set(da) & set(db) and
                       set(da) | set(db) <= set(THRESHOLDS["A5_devices"]))
            if da is not None and da == db == tuple(THRESHOLDS["A5_devices"]):
                full_box, c["ok"] = True, False
                continue
            configs |= {da, db}
        else:
            pa, pb = _path(la.get("path")), _path(lb.get("path"))
            differs = pa is not None and pb is not None and pa != pb
            configs |= {pa, pb}
        c["ok"] = False
        if c.get("malformed"):
            bad.append(f"{c.get('b')}: malformed compare file (not the tool's output)")
            continue
        if not differs:
            bad.append(f"{c.get('b')}: not two different configurations (A5: equal-size, disjoint chip sets on the box)")
            continue
        if c.get("comparable", 0) < THRESHOLDS["compare_min_probes"]:
            bad.append(f"{c.get('b')}: {c.get('comparable', 0)} comparable probes")
            continue
        # Both sides may declare a bound: the tighter one holds. A divergence without a KL can't be held to a bound.
        bounds = [float(x["kl_bound"]) for x in (la, lb) if x.get("kl_bound") is not None]
        bound = min(bounds) if bounds else None
        declared = bound is not None and (what == "A4" or lb.get("mode") == "fast" or la.get("mode") == "fast") \
            and what != "A5" and bound <= THRESHOLDS["kl_bound_cap"]
        # Files without divergent_without_kl (before 2f60f22) can't show every divergence has a KL.
        c["ok"] = c["identical"] or (declared and c["kl_top_max"] is not None and c.get("divergent_without_kl") == 0
                                     and c["kl_top_max"] <= bound)
        fail |= not c["ok"]
    configs.discard(None)
    if what == "A5":
        # Every placement must be tied to every other by identical comparisons (one connected set). 1-chip engines:
        # all four chips; engines on a chip set (label like "0,1"): at least two sets, e.g. both boards.
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                x = parent[x]
            return x
        for c in rows:
            if c.get("ok"):
                parent[find(chips(c["labels_a"]["device"]))] = find(chips(c["labels_b"]["device"]))
        sets = any(len(x) > 1 for x in configs)
        if full_box and not configs:
            return gate(name, "N/A", detail="an engine on every chip has one placement")
        need = sorted(configs) if sets else [(d,) for d in THRESHOLDS["A5_devices"]]
        if sets and len(configs) < 2:
            bad.append("fewer than two chip sets compared")
        groups = {find(d) for d in need}
        if [d for d in need if d not in parent] or len(groups) > 1:
            bad.append(f"placements {need} not all tied together by identical comparisons")
    verdict = "FAIL" if fail else "INVALID" if bad else "PASS"
    return gate(name, verdict, max([c.get("kl_top_max") or 0 for c in rows]), "identical or KL <= declared bound",
                f"{len(rows)} comparisons over {sorted(map(str, configs))}" + (f"; unusable: {bad}" if bad else ""),
                [{k: c.get(k) for k in ("a", "b", "chunk_a", "chunk_b", "identical", "kl_top_max", "comparable", "ok")}
                 for c in rows])


def _count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _kl(v):
    """A KL value or bound: a finite number >= 0, rounding aside (labels carry it as a string)."""
    if isinstance(v, bool) or not isinstance(v, (str, int, float)):
        return False
    try:
        return -1e-12 <= float(v) < float("inf")
    except ValueError:
        return False


def _chunk(v):
    """A2 chunk label: "64", " 064" and 64 are one chunk size; anything else compares as folded text."""
    if v is None:
        return None
    t = str(v).strip().lower()
    try:
        f = float(t)
        return str(int(f)) if f.is_integer() else t
    except (ValueError, OverflowError):
        return t or None


def _path(v):
    return None if v is None else str(v).strip().casefold() or None


def chips(label):
    """A device label as a sorted tuple of chip numbers: "2" -> ("2",), "1,0" -> ("0", "1"), "0-3" -> ("0".."3")."""
    if label is None:
        return None
    out = set()
    try:
        for part in str(label).replace(" ", "").split(","):
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if not 0 <= hi - lo <= 64:
                    return None
                out |= set(range(lo, hi + 1))
            elif part:
                out.add(int(part))
    except ValueError:
        return None
    return tuple(str(i) for i in sorted(out)) if out else None


def gate_a3(path, a1_bitwise, inv=None, overridden=False):
    name = "A3 long-context quality"
    if not path:
        return gate(name, "N/A", detail="no A3 input")
    if overridden:
        return gate(name, "INVALID", detail="the sweep's inventory was overridden; the 32K requirement can't be decided")
    with open(path) as f:
        a3 = json.load(f)
    kl = a3.get("kl", {})
    short = kl.get("short")
    reach = ((inv or {}).get("capacity") or {}).get("max_context", 1 << 30)
    need = ["8k"] + (["32k"] if reach >= 32768 + 256 else [])
    rows, fail, bad = [], False, []
    if not short:
        bad.append("no short-window KL")
    for k in need:
        if k not in kl:
            bad.append(f"no {k} KL")
        elif short:
            ratio = kl[k] / short
            fail |= ratio > THRESHOLDS["A3_kl"]
            rows.append({"what": f"KL {k}", "value": kl[k], "reference": short, "ratio": ratio,
                         "ok": ratio <= THRESHOLDS["A3_kl"]})
    n = a3.get("needles")
    if not n:
        bad.append("no needles result")
    else:
        ok = n["engine"] >= n["reference"]
        fail |= not ok
        rows.append({"what": "needles", "value": n["engine"], "reference": n["reference"], "ok": ok})
    g8 = a3.get("gsm8k")
    if g8:
        rows.append({"what": "GSM8K 8 vs 1 user (reported)", "value": g8.get("users8"), "reference": g8.get("users1")})
    elif not a1_bitwise:
        bad.append("A1 is not bitwise, so GSM8K at 8 vs 1 user is required")
    verdict = "FAIL" if fail else "INVALID" if bad else "PASS"
    return gate(name, verdict, max([r.get("ratio", 0) for r in rows] or [0]), THRESHOLDS["A3_kl"],
                "teacher-forced KL vs short windows; needles vs the reference model" +
                (f"; unusable: {bad}" if bad else ""), rows)


def gate_j(s, allow_nonperf=False):
    name = "J jitter"
    probs = sweep_problems(s, allow_nonperf)
    if probs:
        return gate(name, "INVALID", detail="; ".join(probs))
    out, worst, fail, bad = [], None, False, []
    rb = rows_by(s)
    for key in sorted(tuple(p) for p in s["meta"]["grid"]["points"]):
        r = rb.get(key)
        # Jitter itself spreads repeats, so a cell whose only problem is spread still counts here.
        problems = [w for w in r["invalid"] if not w.startswith("spread")] if r else ["no cell"]
        if problems or r.get("jitter_p99_p50") is None:
            bad.append(f"{key}: {'; '.join(problems) or 'no jitter value'} {r['flags'] if r else ''}")
            continue
        ok = r["jitter_p99_p50"] <= THRESHOLDS["J"]
        fail |= not ok
        worst = r["jitter_p99_p50"] if worst is None else max(worst, r["jitter_p99_p50"])
        out.append({"isl": r["isl"], "users": r["users"], "p99_p50": r["jitter_p99_p50"], "ok": ok,
                    "nagle": "nagle_40ms" in r["flags"]})
    verdict = "FAIL" if fail else "INVALID" if bad or not out else "PASS"
    return gate(name, verdict, worst, THRESHOLDS["J"],
                "per-user gap p99/p50 (median over repeats of the worst user)" +
                (f"; unusable: {bad}" if bad else ""), out)


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    return "-" if v is None else str(v)


def report_md(rep):
    lines = [f"# Gate report (cx-tools v{rep['version']} {rep.get('tool_sha') or ''})", ""]
    if rep.get("sweep"):
        lines += [f"sweep {rep['sweep']}; inventory {rep.get('inventory')}; DRAM {rep.get('dram_gbps')} GB/s "
                  f"({rep.get('dram_source')})" + ("; **non-perf runs allowed (not a contract result)**"
                                                    if rep.get("allow_nonperf") else "") +
                  ("; **partial grid allowed (not a contract result)**" if rep.get("allow_partial_grid") else ""), ""]
    for line in rep.get("physics", []):
        lines.append(f"- physics: {line}")
    lines += ["", "| gate | verdict | worst | threshold | detail |", "|---|---|---|---|---|"]
    for g in rep["gates"]:
        lines.append(f"| {g['gate']} | **{g['verdict']}** | {fmt(g['value'])} | {fmt(g['threshold'])} | {g['detail']} |")
    for g in rep["gates"]:
        if not g["rows"]:
            continue
        lines += ["", f"## {g['gate']}", ""]
        keys = [k for k in g["rows"][0] if k not in ("dir", "records")]
        lines += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        for r in g["rows"]:
            lines.append("| " + " | ".join(fmt(r.get(k)) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def run(a):
    s = sweep.summarize(a.sweep, a.inventory, a.dram) if a.sweep else None
    spec = sweep.summarize(a.sweep_spec, a.inventory, a.dram) if a.sweep_spec else None
    co = sweep.summarize(a.cohost, a.inventory, a.dram) if a.cohost else None
    nop = a.allow_nonperf
    ALLOW["partial"] = a.allow_partial_grid
    a1 = gate_a1(a.invariance)
    a1_bitwise = False
    if a.invariance and a1["verdict"] == "PASS":
        with open(os.path.join(a.invariance, "summary.json")) as f:
            a1_bitwise = json.load(f)["meta"]["compared_by"] in ("logprobs", "logits_hash")
    gates = [gate_p1(s, nop) if s else gate("P1 context", "N/A", detail="no sweep"),
             gate_p2(s, spec, nop) if s else gate("P2 users", "N/A", detail="no sweep"),
             gate_p3(a.arrivals, a.default_budget, nop),
             gate_p4(s, co, a.cohost_events, nop) if s else gate("P4 co-host", "N/A", detail="no sweep"),
             a1,
             gate_compare("A2 chunk invariance", a.compare),
             gate_a3(a.a3, a1_bitwise, roofline.load_inventory(s["inventory"]) if s and s.get("inventory") else None,
                     bool(s) and any(r.startswith("inventory overridden") for r in s["invalid"])),
             gate_compare("A4 path invariance", a.compare),
             gate_compare("A5 placement", a.compare),
             gate_j(s, nop) if s else gate("J jitter", "N/A", detail="no sweep")]
    rep = {"version": sweep.VERSION, "tool_sha": sweep.git_sha(os.path.dirname(os.path.dirname(__file__))),
           "sweep": a.sweep, "gates": gates, "thresholds": THRESHOLDS, "allow_nonperf": nop,
           "allow_partial_grid": a.allow_partial_grid}
    if s:
        rep.update(inventory=s.get("inventory"), dram_gbps=s.get("dram_gbps"),
                   dram_source=s["meta"].get("dram_source"), sweep_invalid=s["invalid"], missing=s["missing"])
        if s.get("inventory"):
            rep["physics"] = roofline.physics_lines(roofline.load_inventory(s["inventory"]), s["dram_gbps"])
    md = report_md(rep)
    if a.out:
        with open(a.out + ".json", "w") as f:
            json.dump(rep, f, indent=1)
        with open(a.out + ".md", "w") as f:
            f.write(md)
    print(md)
    verdicts = {g["verdict"] for g in gates}
    return 1 if "FAIL" in verdicts else 2 if "INVALID" in verdicts else 0
