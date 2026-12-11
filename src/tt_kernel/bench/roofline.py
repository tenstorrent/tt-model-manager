# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Decode floors from a per-model inventory (cx-inventory/1) and a DRAM read rate.

Floor time of one decode step at context L with B users = bytes read in that step / (streaming chips x rate):
  always-read weights + routed experts x union(B)/E + B x KV(L) + B x per-user state + B x embedding rows.
union(B) is the inventory's measured expert-set size when given, else the uniform formula E(1-(1-k/E)^B).
Recurrent state (kind "state") counts rw_factor times (2 = read and written each step). "draft" weights (a
speculative drafter) are left out: the gates' floors are one token per step with speculation off.
Each user gets one token per step, so the per-user TPOT floor equals the step floor.
"""

import json
import math
import os

SCHEMA = "cx-inventory/1"


def load_inventory(path):
    with open(path) as f:
        inv = json.load(f)
    if inv.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {inv.get('schema')!r}, want {SCHEMA}")
    for w in inv["weights"]:
        if w["read"] not in ("always", "routed", "row", "draft", "never"):
            raise ValueError(f"{path}: weight group {w['group']}: unknown read {w['read']!r}")
    if any(w["read"] == "routed" for w in inv["weights"]) and not inv.get("routing"):
        raise ValueError(f"{path}: routed weights without routing")
    inv["_path"] = os.path.abspath(path)
    return inv


def dram_rate_gbps(inv, dram_json=None):
    """(GB/s per chip, source). A calibration file counts only when it states a roofline read rate explicitly:
    {"roofline_gbps_per_chip": x, "date": ..., "method": ...} or {"devices": {"0": {"roofline_gbps": x}, ...}} (the
    slowest device counts). Any other file (e.g. a DRAM health check with a few tiles) is ignored, and the inventory's
    documented default is used and marked uncalibrated. P1-P4 are ratios, so the rate cancels out of every gate; it
    sets absolute efficiencies only."""
    note = ""
    if dram_json and os.path.exists(dram_json):
        with open(dram_json) as f:
            d = json.load(f)
        rate = d.get("roofline_gbps_per_chip")
        if rate is None and isinstance(d.get("devices"), dict):
            rates = [v.get("roofline_gbps") for v in d["devices"].values() if isinstance(v, dict)]
            rate = min(rates) if rates and None not in rates else None
        if rate:
            return float(rate), f"{os.path.abspath(dram_json)} ({d.get('date', 'undated')}, {d.get('method', '')})"
        note = f"; {os.path.abspath(dram_json)} has no roofline_gbps_per_chip, ignored"
    return float(inv["dram_gbps_default"]), \
        f"inventory default ({inv.get('dram_source', 'unsourced')}); uncalibrated{note}"


def expert_union(inv, users):
    r = inv.get("routing")
    if not r:
        return 0.0
    measured = r.get("measured_union") or {}
    if str(users) in measured:
        return float(measured[str(users)])
    e, k = r["experts"], r["top_k"]
    return e * (1.0 - (1.0 - k / e) ** users)


def streaming_chips(inv):
    return inv["chips"] if inv.get("parallel") == "tensor" else 1


def kv_bytes_per_user(inv, ctx):
    total = 0
    for g in inv.get("kv", []):
        if g.get("kind") == "state":
            total += g["bytes_per_user_per_layer"] * g["layers"] * g.get("rw_factor", 1)
            continue
        tokens = ctx if g.get("window") is None else min(ctx, g["window"])
        gran = g.get("read_granularity_tokens") or 1
        tokens = math.ceil(tokens / gran) * gran
        total += tokens * g["bytes_per_token_per_layer"] * g["layers"]
    return total


def step_bytes(inv, ctx, users):
    """Bytes one decode step reads, summed over chips, by part."""
    parts = {"always": 0, "routed": 0.0, "kv": 0, "rows": 0}
    r = inv.get("routing")
    for w in inv["weights"]:
        if w["read"] == "always":
            parts["always"] += w["bytes"]
        elif w["read"] == "routed":
            parts["routed"] += w["bytes"] * expert_union(inv, users) / r["experts"]
        elif w["read"] == "row":
            parts["rows"] += w.get("row_bytes", 0) * users
    parts["kv"] = kv_bytes_per_user(inv, ctx) * users
    parts["total"] = parts["always"] + parts["routed"] + parts["kv"] + parts["rows"]
    return parts


def step_floor_s(inv, ctx, users, gbps):
    return step_bytes(inv, ctx, users)["total"] / (streaming_chips(inv) * gbps * 1e9)


def decode_floor_ms(inv, isl, users, osl, gbps):
    """Mean per-user TPOT floor over a reply of osl tokens after an isl-token prompt (context grows each step)."""
    steps = max(osl - 1, 1)
    total = sum(step_floor_s(inv, isl + i, users, gbps) for i in range(steps))
    return total / steps * 1000.0


def floor_table(inv, isls, users_list, osl, gbps):
    rows = []
    for isl in isls:
        for b in users_list:
            parts = step_bytes(inv, isl + osl // 2, b)
            rows.append({"isl": isl, "users": b, "floor_ms": decode_floor_ms(inv, isl, b, osl, gbps),
                         "bytes_mid": {k: int(v) for k, v in parts.items()},
                         "experts_per_layer": round(expert_union(inv, b), 2)})
    return rows


def efficiency(floor_ms, measured_ms):
    return floor_ms / measured_ms if measured_ms else None


def physics_lines(inv, gbps, isls=(2048, 8192, 32768, 131072), users=(1, 4, 8)):
    """Plain statements of the floors: per-user floor growth with users (MoE expert union) and with context (KV)."""
    lines = []
    if inv.get("routing"):
        u = [expert_union(inv, b) for b in users]
        f = [step_floor_s(inv, 2048, b, gbps) for b in users]
        lines.append(f"{inv['name']}: experts read per layer at B={'/'.join(map(str, users))}: "
                     + " -> ".join(f"{x:.1f}" for x in u)
                     + f"; per-user floor at 2K grows {f[-1] / f[0]:.2f}x from B={users[0]} to B={users[-1]}")
    else:
        f1, f8 = step_floor_s(inv, 8192, users[0], gbps), step_floor_s(inv, 8192, users[-1], gbps)
        lines.append(f"{inv['name']}: dense; per-user floor at 8K grows {f8 / f1:.2f}x from B={users[0]} to "
                     f"B={users[-1]} (KV and per-user state only)")
    base = step_floor_s(inv, 128, 1, gbps)
    ctx = [f"{step_floor_s(inv, L, 1, gbps) / base:.2f}x at {L // 1024}K" for L in isls
           if L <= inv.get("capacity", {}).get("max_context", 1 << 30)]
    kv = sum(g["bytes_per_token_per_layer"] * g["layers"] for g in inv.get("kv", [])
             if g.get("kind") != "state" and g.get("window") is None)
    lines.append(f"{inv['name']}: KV {kv} B/token; 1-user floor vs 128 tokens: " + ", ".join(ctx))
    return lines
