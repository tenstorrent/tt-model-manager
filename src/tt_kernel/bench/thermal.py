# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Thermal samples from bin/hw --perf (jobs/<job>.thermal.jsonl, 1 Hz: {"t": epoch, "chips": {"0": {"temp_c",
"power_w", "aiclk", "trips"}}}) summarized over a time interval."""

import json
import os

IDLE_MHZ = 800


def read(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass  # the sampler may be mid-line
    return rows


def summarize(rows, t_start, t_end):
    """Per chip over [t_start, t_end]: max temp, busy clock min/max, trips delta, and a throttle flag (a busy sample
    more than 10% below the interval's peak clock, or a trip)."""
    sel = [r for r in rows if t_start - 1 <= r["t"] <= t_end + 1]
    if not sel:
        return {"samples": 0}
    out = {"samples": len(sel), "chips": {}, "throttled": False}
    for dev in sel[0]["chips"]:
        vals = [r["chips"][dev] for r in sel if dev in r["chips"]]
        busy = [v["aiclk"] for v in vals if v["aiclk"] > IDLE_MHZ]
        peak = max(busy) if busy else 0
        sag = sum(c < 0.9 * peak for c in busy)
        chip = {"temp_max_c": max(v["temp_c"] for v in vals), "power_max_w": max(v["power_w"] for v in vals),
                "aiclk_busy_min": min(busy) if busy else None, "aiclk_busy_max": peak or None,
                "trips": vals[-1]["trips"] - vals[0]["trips"], "sag_samples": sag}
        out["chips"][dev] = chip
        out["throttled"] |= chip["trips"] > 0 or sag > 0
    return out
