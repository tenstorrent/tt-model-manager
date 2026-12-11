# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The ISL x users sweep (contract protocol v1).

For each point: one short warmup request just before it (idle clocks drop within seconds), then B clients with
distinct prompts start at a barrier; greedy, fixed output length. Every request carries a fresh 9-digit session
number at the start of its prompt, so no request reuses another's prefix cache. Points run as repeats in shuffled
order; a cell whose spread across repeats exceeds 2% (5% at >= 32K) gets more repeats, up to --max-repeats. A cell
whose users never all decode together for 64 steps is rerun with 2x, then 4x the output length (servers that
prefill one prompt at a time); one that hits a request error or a thermal sag is retried up to twice. Canary points
run at the start and the end of every session; >2% drift between them, or between this session's start and the
first session's, marks the sweep failed. Every point is written as it finishes (raw event times included), so an
interrupted sweep resumes, but only against the same server (fingerprint checked). summary.json is recomputed from
the cell files.
"""

import hashlib
import json
import os
import random
import socket
import subprocess
import threading
import time
import uuid

from . import VERSION, client, prompts, roofline, stats, thermal

DEFAULT_ISL = ["128", "1k", "2k", "4k", "8k", "32k", "max"]
DEFAULT_USERS = [1, 2, 4, 8]
DEFAULT_CANARY = ["1k:1"]
EXIT_CANARY, EXIT_ERRORS, EXIT_RESUME = 5, 6, 7
MIN_REPEATS = 3  # the protocol's floor, whatever --repeats says
CONTRACT_ISL = ["128", "1k", "2k", "4k", "8k", "32k", "max"]
CONTRACT_USERS = [1, 2, 4, 8]
ONE_CHIP_CAP = 32768 + 256 + 64  # 1-chip baselines cap at 32K


class ResumeRefused(Exception):
    pass
RETRY_FLAGS = ("error", "thermal")
WINDOW_FLAGS = ("no_overlap", "empty_window", "window<64")
# A cell with any of these flags is measured but not usable for a gate.
INVALID_FLAGS = ("error", "thermal", "short_output", "no_overlap", "empty_window", "window<64", "tokens_unverified",
                 "isl_mismatch", "overlong_output")
MAX_STRETCH = 4


def parse_isl(name, max_context, osl_long):
    n = str(name).lower()
    if n == "max":
        return max_context - osl_long - 64
    if n.endswith("k"):
        return int(float(n[:-1]) * 1024)
    return int(n)


def osl_for(isl, osl, osl_long):
    return osl_long if isl >= 32768 else osl


def spread_bound(isl):
    return 0.05 if isl >= 32768 else 0.02


def capacity_reason(inv, isl, users, osl):
    """None if (isl, users) fits the engine's capacity table, else 'users' or 'context'."""
    cap = (inv or {}).get("capacity") or {}
    if users > cap.get("max_users", 1 << 30):
        return "users"
    limit = cap.get("max_context", 1 << 30)
    for u, ctx in sorted(cap.get("table", [])):
        if users <= u:
            limit = min(limit, ctx)
            break
    return None if isl + osl <= limit else "context"


def git_sha(path):
    try:
        sha = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_point(ep, dialect, prompt_texts, osl, keep_text=True):
    """B users at a barrier. Returns (records, wall start, wall end)."""
    b = len(prompt_texts)
    kind = dialect.get("kind", "chat")
    socks, recs = [None] * b, [None] * b
    for u in range(b):
        try:
            socks[u] = ep.connect()
        except OSError as e:
            recs[u] = {"t_send_us": None, "chunks": [], "error": f"connect: {e}", "user": u}
    t0 = [0]

    def release():
        t0[0] = client.now_us()
    barrier = threading.Barrier(b, action=release)

    def user(u):
        barrier.wait()
        if recs[u] is not None:
            return
        body = client.build_body(dialect, prompt_texts[u], osl, dialect["model"], kind)
        try:
            recs[u] = client.stream_request(ep, body, kind, sock=socks[u], t0_us=t0[0], keep_text=keep_text)
        except Exception as e:  # noqa: BLE001 - a thread must leave a record, whatever went wrong
            recs[u] = {"t_send_us": None, "chunks": [], "error": f"client: {e!r}"}
        recs[u]["user"] = u
    wall0 = time.time()
    threads = [threading.Thread(target=user, args=(u,)) for u in range(b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return recs, wall0, time.time()


def warmup(ep, dialect, text, tokens=4):
    body = client.build_body(dialect, text, tokens, dialect["model"], dialect.get("kind", "chat"))
    return client.stream_request(ep, body, dialect.get("kind", "chat"), keep_text=False)


def server_fingerprint(ep, dialect):
    """Model ids and dialect (not the whole /v1/models body: some servers stamp a fresh "created" time in it)."""
    try:
        models = sorted(m.get("id") for m in ep.json("GET", "/v1/models")["data"])
    except Exception:  # noqa: BLE001
        models = None
    return hashlib.sha256(json.dumps([models, dialect], sort_keys=True).encode()).hexdigest()[:16]


def cell_flags(m, records, prompt_meta, osl, tolerance_tokens=4):
    """Extra flags from comparing a cell's records with what was asked."""
    for r, p in zip(records, prompt_meta):
        if r.get("error"):
            continue
        if r.get("completion_tokens") is None:
            m["flags"].append("tokens_unverified")
        elif r["completion_tokens"] > osl + 1:
            m["flags"].append("overlong_output")
        pt = r.get("prompt_tokens")
        if pt is not None and abs(pt - p["tokens"]) > max(tolerance_tokens, p["tokens"] // 100):
            m["flags"].append("isl_mismatch")
    m["flags"] = sorted(set(m["flags"]), key=m["flags"].index)
    return m


class Sweep:
    def __init__(self, args):
        self.a = args
        self.out = args.out
        os.makedirs(os.path.join(self.out, "cells"), exist_ok=True)
        os.makedirs(os.path.join(self.out, "failed"), exist_ok=True)
        self.ep = client.Endpoint(args.url, api_key=args.api_key)
        self.inv = roofline.load_inventory(args.inventory) if args.inventory else None
        self.thermal_path = args.thermal
        self.log_f = open(os.path.join(self.out, "sweep.log"), "a")
        self.session = uuid.uuid4().hex[:8]
        self.rng_salt = random.Random()

    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{self.session}] {msg}"
        print(line, flush=True)
        self.log_f.write(line + "\n")
        self.log_f.flush()

    def save_meta(self, m):
        tmp = os.path.join(self.out, "meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "meta.json"))

    def meta(self):
        path = os.path.join(self.out, "meta.json")
        if os.path.exists(path):
            with open(path) as f:
                m = json.load(f)
            self.dialect = m["dialect"]
            fp = server_fingerprint(self.ep, self.dialect)
            if fp != m["server_fingerprint"]:
                raise ResumeRefused(f"server fingerprint {fp} != {m['server_fingerprint']} "
                                 f"(different model or server); start a new --out")
            if bool(self.inv) != bool(m.get("inventory")) or \
                    (self.inv and file_sha(self.inv["_path"]) != m["inventory"]["sha256"]):
                raise ResumeRefused("the inventory changed since the sweep started")
            return m
        self.dialect = client.probe_dialect(self.ep, self.a.kind)
        if self.a.no_ignore_eos:
            self.dialect["ignore_eos"] = False
        gbps, src = roofline.dram_rate_gbps(self.inv, self.a.dram) if self.inv else (None, None)
        m = {"tool": "cx-tools", "version": VERSION, "tool_sha": git_sha(os.path.dirname(os.path.dirname(__file__))),
             "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": socket.gethostname(),
             "url": self.a.url, "dialect": self.dialect, "server_fingerprint": server_fingerprint(self.ep, self.dialect),
             "labels": dict(kv.split("=", 1) for kv in self.a.label),
             "inventory": self.inv and {"path": self.inv["_path"], "sha256": file_sha(self.inv["_path"]),
                                        "name": self.inv["name"]},
             "dram_gbps": gbps, "dram_source": src, "job": self.a.job,
             "thermal_log": self.thermal_path, "counter": self.a.counter, "kind": self.a.kind,
             "osl": self.a.osl, "osl_long": self.a.osl_long, "repeats": self.a.repeats,
             "max_repeats": self.a.max_repeats, "seed": self.a.seed, "identical_prompts": self.a.identical,
             "fixed_length": "ignore_eos" if self.dialect.get("ignore_eos") else "long-essay prompts",
             "speculation": self.a.speculation, "canary": self.a.canary, "canary_ref": self.a.canary_ref,
             "sessions": []}
        self.save_meta(m)
        return m

    def cell_path(self, isl, b, rep):
        return os.path.join(self.out, "cells", f"isl{isl}-b{b}-r{rep}.json")

    def texts(self, isl, b):
        ps = self.sets[isl]
        chosen = ps[:1] * b if self.a.identical else ps[:b]
        return [prompts.salted(p["text"], self.rng_salt.randrange(1, 10 ** 9)) for p in chosen], chosen

    def point(self, isl, b, rep, tag="cell"):
        osl = osl_for(isl, self.a.osl, self.a.osl_long)
        stretch = 1
        while True:
            texts, chosen = self.texts(isl, b)
            warmup(self.ep, self.dialect, prompts.salted(self.warm_text, self.rng_salt.randrange(1, 10 ** 9)))
            recs, w0, w1 = run_point(self.ep, self.dialect, texts, osl * stretch)
            m = stats.cell_metrics(recs, osl * stretch)
            cell_flags(m, recs, chosen, osl * stretch)
            if (stretch < MAX_STRETCH and any(f in WINDOW_FLAGS for f in m["flags"])
                    and not any(f in m["flags"] for f in ("error", "short_output"))):
                stretch *= 2
                self.log(f"ISL {isl} B={b}: {m['flags']}: rerun with {osl * stretch} output tokens")
                continue
            break
        th = thermal.summarize(thermal.read(self.thermal_path), w0, w1) if self.thermal_path else {"samples": 0}
        if th.get("throttled"):
            m["flags"].append("thermal")
        return {"kind": tag, "session": self.session, "isl": isl, "users": b, "rep": rep, "osl": osl * stretch,
                "osl_stretch": stretch, "wall": [w0, w1],
                "prompts": [{k: p[k] for k in ("user", "source", "start_piece", "tokens", "sha256")} for p in chosen],
                "metrics": m, "thermal": th, "records": recs}

    def write(self, path, cell):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cell, f)
        os.replace(tmp, path)

    def canary(self, which):
        """The canary points, 3 repeats each: {"ISL:B": median TPOT}."""
        path = os.path.join(self.out, f"canary-{which}-{self.session}.json")
        res = {"which": which, "session": self.session, "points": {}, "cells": []}
        for isl, b in self.canary_points:
            reps = [self.point(isl, b, r, "canary") for r in range(3)]
            tp = [c["metrics"].get("tpot_ms_median") for c in reps]
            good = [t for t in tp if t]
            res["points"][f"{isl}:{b}"] = {"tpot_ms": tp, "tpot_ms_median": stats.median(good) if good else None}
            res["cells"] += reps
            self.log(f"canary {which} ISL {isl} B={b}: TPOT {res['points'][f'{isl}:{b}']['tpot_ms_median']} ms ({tp})")
        self.write(path, res)
        return res

    def run(self):
        try:
            return self._run()
        except ResumeRefused as e:
            self.log(f"resume refused: {e}; start a new --out")
            return EXIT_RESUME

    def _run(self):
        meta = self.meta()
        max_ctx = context_limit(self.inv, self.a.max_context)
        isls = sorted({parse_isl(n, max_ctx, self.a.osl_long) for n in self.a.isl})
        users = sorted(set(self.a.users))
        grid = {"isls": isls, "users": users, "points": [], "outside_users": [], "outside_context": []}
        for L in isls:
            for b in users:
                why = capacity_reason(self.inv, L, b, osl_for(L, self.a.osl, self.a.osl_long))
                grid["points" if why is None else f"outside_{why}"].append([L, b])
        if meta.get("grid") and meta["grid"] != grid:
            raise ResumeRefused(f"the grid differs from the one this sweep started with: {meta['grid']}")
        meta["grid"] = grid
        points = [tuple(p) for p in grid["points"]]
        if grid["outside_users"] or grid["outside_context"]:
            self.log(f"outside the capacity table: users {grid['outside_users']}, context {grid['outside_context']}")
        counter = prompts.Counter(self.a.counter, self.ep, self.dialect,
                                  cache_path=self.a.count_cache or os.path.join(self.out, "token-counts.json"))
        pset = prompts.PromptSet(counter, self.a.sources)
        if meta.get("prompt_fingerprint") not in (None, pset.fingerprint()):
            raise ResumeRefused("the prompt sources changed since the sweep started")
        meta["prompt_fingerprint"] = pset.fingerprint()
        self.canary_points = [(parse_isl(c.split(":")[0], max_ctx, self.a.osl_long), int(c.split(":")[1]))
                              for c in self.a.canary]
        bmax = max(users + [b for _, b in self.canary_points])
        lengths = sorted({p[0] for p in points} | {c[0] for c in self.canary_points})
        self.log(f"building prompts for ISL {lengths}, {bmax} users ({self.a.counter})")
        self.sets = {L: pset.build_set(bmax, L) for L in lengths}
        for L, ps in self.sets.items():
            off = [p["tokens"] - L for p in ps]
            if any(abs(o) > max(2, L // 100) for o in off):
                self.log(f"warning: ISL {L} prompt counts off target by {off}")
        self.warm_text = prompts.wrap(prompts.short_prompt(99), 99)
        sess = {"id": self.session, "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "job": self.a.job}
        meta["sessions"].append(sess)
        self.save_meta(meta)
        canary0 = self.canary("start")
        sess["canary_start"] = canary0["points"]
        earlier = [x for x in meta["sessions"][:-1] if x.get("canary_start")]
        if earlier:
            first = earlier[0]["canary_start"]
            sess["drift_vs_first_session"] = canary_drift({"points": first}, canary0) if first else float("inf")
            if sess["drift_vs_first_session"] > 0.02:
                self.save_meta(meta)
                self.log(f"resume refused: canary drift {sess['drift_vs_first_session']:.2%} vs the first session")
                return EXIT_RESUME
        self.save_meta(meta)
        done_warm = set()
        rng = random.Random(self.a.seed)
        order = [(L, b, r) for (L, b) in points for r in range(self.a.repeats)]
        rng.shuffle(order)
        first_isl = {parse_isl(n, max_ctx, self.a.osl_long) for n in self.a.first}
        order.sort(key=lambda p: p[0] not in first_isl)
        reps = {p: self.a.repeats for p in points}
        attempts = {}
        consecutive_errors = 0
        while order:
            retry = []
            for (L, b, r) in order:
                path = self.cell_path(L, b, r)
                if os.path.exists(path):
                    continue
                if L not in done_warm:
                    for i in range(self.a.warmups):
                        text = self.sets[L][i % len(self.sets[L])]["text"]
                        warmup(self.ep, self.dialect, prompts.salted(text, self.rng_salt.randrange(1, 10 ** 9)), 8)
                    done_warm.add(L)
                cell = self.point(L, b, r)
                m = cell["metrics"]
                self.log(f"ISL {L} B={b} rep {r}: TPOT {m.get('tpot_ms_median') or float('nan'):.3f} ms, "
                         f"TTFT {stats.median([t for t in m['ttft_ms'] if t is not None] or [0]):.1f} ms, "
                         f"flags {m['flags']}")
                bad = [f for f in m["flags"] if f in RETRY_FLAGS]
                if bad:
                    n = attempts[(L, b, r)] = attempts.get((L, b, r), 0) + 1
                    self.write(os.path.join(self.out, "failed", f"isl{L}-b{b}-r{r}-{self.session}-{n}.json"), cell)
                    consecutive_errors += "error" in bad
                    if consecutive_errors >= 3:
                        self.log("three request errors in a row: the server looks down; stopping (resume later)")
                        self.save_meta(meta)
                        return EXIT_ERRORS
                    if n < 3:
                        retry.append((L, b, r))
                    continue
                consecutive_errors = 0
                self.write(path, cell)
            order = retry
            if not order:
                for p in points:
                    tp = [self.load_cell(p[0], p[1], r)["metrics"].get("tpot_ms_median") for r in range(reps[p])
                          if os.path.exists(self.cell_path(p[0], p[1], r))]
                    if stats.spread(tp) > spread_bound(p[0]) and reps[p] < self.a.max_repeats:
                        order.append((p[0], p[1], reps[p]))
                        reps[p] += 1
            rng.shuffle(order)
        canary1 = self.canary("end")
        sess["canary_end"] = canary1["points"]
        sess["drift"] = canary_drift(canary0, canary1)
        if self.a.canary_ref:
            # A perf window spans several sweeps: the end of this one against the window's first canary.
            with open(self.a.canary_ref) as f:
                sess["drift_vs_ref"] = canary_drift(json.load(f), canary1)
        sess["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.save_meta(meta)
        summary = write_summary(self.out)
        drift = summary["canary_drift"]
        self.log(f"done: canary drift {drift:.2%}; summary {os.path.join(self.out, 'summary.md')}")
        self.log_f.close()
        if drift > 0.02:
            return EXIT_CANARY
        return EXIT_ERRORS if any("error" in r["flags"] for r in summary["rows"]) else 0

    def load_cell(self, isl, b, rep):
        with open(self.cell_path(isl, b, rep)) as f:
            return json.load(f)


def canary_drift(c0, c1):
    """Largest |TPOT end / start - 1| over the canary points both runs have; inf if a point has no TPOT."""
    drifts = []
    for k, p in c0["points"].items():
        q = c1["points"].get(k)
        if q is None:
            continue
        if not p["tpot_ms_median"] or not q["tpot_ms_median"]:
            return float("inf")
        drifts.append(abs(q["tpot_ms_median"] / p["tpot_ms_median"] - 1.0))
    return max(drifts) if drifts else float("inf")


def load_cells(out):
    cells = []
    d = os.path.join(out, "cells")
    for name in sorted(os.listdir(d)):
        if name.endswith(".json"):
            with open(os.path.join(d, name)) as f:
                cells.append(json.load(f))
    return cells


def context_limit(inv, max_context=None):
    """Largest context a sweep may use: the capacity table's, capped at 32K (+ output) for 1-chip engines."""
    cap = (inv or {}).get("capacity", {}).get("max_context", max_context or 131072)
    if inv and inv.get("chips") == 1:
        cap = min(cap, ONE_CHIP_CAP)
    return min(cap, max_context) if max_context else cap


def contract_points(inv, osl, osl_long):
    """The contract grid inside the engine's capacity: ISL {128, 1K, 2K, 4K, 8K, 32K, max} x users {1, 2, 4, 8}.
    Points outside because of users stay required for P2 (they show up as outside_users)."""
    max_ctx = context_limit(inv)
    isls = sorted({parse_isl(n, max_ctx, osl_long) for n in CONTRACT_ISL})
    return [[L, b] for L in isls for b in CONTRACT_USERS
            if capacity_reason(inv, L, b, osl_for(L, osl, osl_long)) in (None, "users")]


def contract_shortfall(inv, meta):
    grid = meta.get("grid") or {}
    if not inv or not grid:
        return []
    have = {tuple(p) for p in grid.get("points", []) + grid.get("outside_users", [])}
    return [p for p in contract_points(inv, meta.get("osl", 128), meta.get("osl_long", 256)) if tuple(p) not in have]


def sweep_validity(meta, cells, inv_override=None):
    """Sweep-level reasons the results can't gate (empty = usable), and whether it was a perf run."""
    reasons = []
    sessions = meta.get("sessions", [])
    drifts = []
    # An interrupted session (no end canary) is fine if a later one finished: every session's start canary is checked
    # against the first session's, and the last session must end with a canary.
    if sessions and sessions[-1].get("drift") is None:
        reasons.append(f"the last session ({sessions[-1]['id']}) has no end canary")
    for s in sessions:
        drifts += [s.get(k) for k in ("drift", "drift_vs_first_session", "drift_vs_ref") if s.get(k) is not None]
    measured = {c.get("session") for c in cells}
    started = [s for s in sessions if s.get("canary_start")]
    for s in sessions:
        # A session stopped during its start canary measured nothing and doesn't count.
        if s["id"] in measured and (not s.get("canary_start") or (s is not started[0] and
                                                                   s.get("drift_vs_first_session") is None)):
            reasons.append(f"session {s['id']} measured cells without a start canary check")
    if not sessions:
        reasons.append("no session record")
    if drifts and max(drifts) > 0.02:
        reasons.append(f"canary drift {max(drifts):.2%} > 2%")
    if meta.get("identical_prompts"):
        reasons.append("identical prompts (footnote only)")
    if meta.get("speculation", "off") != "off":
        reasons.append(f"speculation {meta['speculation']} (gates use speculation off)")
    perf = bool(meta.get("job")) and bool(cells) and all(c.get("thermal", {}).get("samples", 0) > 0 for c in cells)
    if inv_override:
        reasons.append(f"inventory overridden ({inv_override})")
    return reasons, perf, (max(drifts) if drifts else None)


def summarize(out, inventory=None, dram=None):
    """Per (ISL, users): medians over repeats, recomputed from the raw records of every cell file, with a validity
    verdict per row and for the sweep."""
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    inv_path = (meta.get("inventory") or {}).get("path")
    override = None
    if inventory:
        if not meta.get("inventory") or file_sha(inventory) != meta["inventory"]["sha256"]:
            override = f"{os.path.abspath(inventory)} sha {file_sha(inventory)[:12]}"
        inv_path = inventory
    elif inv_path and file_sha(inv_path) != meta["inventory"]["sha256"]:
        override = f"{inv_path} changed since the sweep (sha {file_sha(inv_path)[:12]})"
    inv = roofline.load_inventory(inv_path) if inv_path else None
    gbps = meta.get("dram_gbps")
    if inv and (dram or not gbps):
        gbps = roofline.dram_rate_gbps(inv, dram)[0]
    cells = load_cells(out)
    groups = {}
    for c in cells:
        m = stats.cell_metrics(c["records"], c["osl"])
        cell_flags(m, c["records"], c["prompts"], c["osl"])
        if c.get("thermal", {}).get("throttled"):
            m["flags"].append("thermal")
        groups.setdefault((c["isl"], c["users"]), []).append((c, m))
    rows = []
    for (isl, b), items in sorted(groups.items()):
        good = [(c, m) for c, m in items if m.get("tpot_ms_median") and not any(f in INVALID_FLAGS for f in m["flags"])]
        tp = [m["tpot_ms_median"] for _, m in good]
        osl = items[0][0]["osl"]
        row = {"isl": isl, "users": b, "osl": osl, "repeats": len(items), "good": len(good),
               "tpot_ms": stats.median(tp) if tp else None, "tpot_ms_reps": tp,
               "spread": stats.spread(tp), "spread_ok": stats.spread(tp) <= spread_bound(isl),
               "ttft_ms": stats.median([t for _, m in good for t in m["ttft_ms"] if t is not None] or [None]),
               "agg_tok_s": stats.median([m["agg_tok_s"] for _, m in good]) if good else None,
               "gap_p95_ms": stats.median([m["gap_p95_ms"] for _, m in good]) if good else None,
               "jitter_p99_p50": stats.median([m["jitter_p99_p50_max"] for _, m in good]) if good else None,
               "window_steps": min([m["window_steps"] for _, m in good] or [0]),
               "isl_measured": stats.median([t for c, m in items for t in m["isl_measured"] if t] or [None]),
               "tokens_per_event": stats.median([u["tokens_per_chunk"] for _, m in good for u in m["per_user"]]
                                                or [None]),
               "flags": sorted({f for _, m in items for f in m["flags"]})}
        if row["tpot_ms"]:
            row["user_tok_s"] = 1000.0 / row["tpot_ms"]
        if inv and row["tpot_ms"]:
            # Each repeat's own output length (a stretched repeat reads more context).
            fl = stats.median([roofline.decode_floor_ms(inv, int(stats.median(m["isl_measured"]) or isl), b, c["osl"],
                                                        gbps) for c, m in good])
            row["floor_ms"] = fl
            row["efficiency"] = roofline.efficiency(fl, row["tpot_ms"])
            row["experts_per_layer"] = round(roofline.expert_union(inv, b), 2) if inv.get("routing") else None
        why = []
        need = max(MIN_REPEATS, meta.get("repeats", MIN_REPEATS))
        if row["good"] < need:
            why.append(f"{row['good']} good repeats < {need}")
        if not row["spread_ok"]:
            why.append(f"spread {row['spread']:.1%}")
        if row.get("efficiency") and row["efficiency"] > 1.05:
            why.append(f"efficiency {row['efficiency']:.2f} > 1.05 (inventory or token count wrong)")
        row["invalid"] = why
        row["valid"] = not why
        rows.append(row)
    have = {(r["isl"], r["users"]) for r in rows}
    grid = meta.get("grid") or {}
    missing = [p for p in grid.get("points", []) if tuple(p) not in have]
    reasons, perf, drift = sweep_validity(meta, cells, override)
    short = contract_shortfall(inv, meta)
    if short:
        reasons.append(f"grid short of the contract grid: {short}")
    return {"meta": meta, "inventory": inv and inv["_path"], "dram_gbps": gbps, "rows": rows, "missing": missing,
            "invalid": reasons, "perf_run": perf, "canary_drift": drift if drift is not None else float("inf")}


def write_summary(out, inventory=None, dram=None):
    s = summarize(out, inventory, dram)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(summary_md(s))
    return s


def summary_md(s):
    m = s["meta"]

    def f(v, fmt):
        return format(v, fmt) if isinstance(v, (int, float)) else "-"
    lines = [f"# Sweep {m['labels'].get('subject', '')} ({m['date']})", "",
             f"cx-tools v{m['version']} {m.get('tool_sha') or ''}; server {m['url']}; dialect "
             f"{ {k: v for k, v in m['dialect'].items() if k != 'kind'} }; fixed length by {m['fixed_length']}; "
             f"speculation {m.get('speculation')}; prompts {m.get('prompt_fingerprint')} "
             f"({'identical' if m.get('identical_prompts') else 'distinct'}); job {m.get('job')}; "
             f"perf run {s['perf_run']}",
             f"inventory {s.get('inventory')}; DRAM {s.get('dram_gbps')} GB/s ({m.get('dram_source')}); "
             f"canary drift {f(s.get('canary_drift'), '.2%')}; sessions {len(m.get('sessions', []))}", ""]
    if s["invalid"]:
        lines += [f"**Sweep not usable for gates:** {'; '.join(s['invalid'])}", ""]
    if s["missing"]:
        lines += [f"**Missing cells:** {s['missing']}", ""]
    lines += ["| ISL | users | TPOT ms (median) | user tok/s | agg tok/s | TTFT ms | p95 gap ms | p99/p50 | floor ms "
              "| efficiency | reps | spread | flags | invalid |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        lines.append(f"| {r['isl']} | {r['users']} | {f(r['tpot_ms'], '.3f')} | {f(r.get('user_tok_s'), '.1f')} | "
                     f"{f(r['agg_tok_s'], '.1f')} | {f(r['ttft_ms'], '.0f')} | {f(r['gap_p95_ms'], '.2f')} | "
                     f"{f(r['jitter_p99_p50'], '.2f')} | {f(r.get('floor_ms'), '.3f')} | "
                     f"{f(r.get('efficiency'), '.3f')} | {r['good']}/{r['repeats']} | {f(r['spread'], '.1%')} | "
                     f"{' '.join(r['flags'])} | {'; '.join(r['invalid'])} |")
    return "\n".join(lines) + "\n"
