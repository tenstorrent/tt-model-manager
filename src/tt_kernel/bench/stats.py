# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Per-user latency metrics from raw stream events. Pure functions: verify.sh and the gates recompute from the same
records the sweep stores.

A stream record (one user, one request) holds:
  t_send_us        request sent, microseconds after the cell's barrier
  chunks           [[t_us, chars], ...] one entry per SSE event that carried text (role-only events are dropped)
  completion_tokens, prompt_tokens  from the server's usage (None if absent)
"""

import math

NAGLE_LO_US, NAGLE_HI_US = 36000, 44000
MIN_WINDOW_STEPS = 64


def percentile(values, q):
    """Linear-interpolated percentile, q in [0, 100]; None values are ignored."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median(values):
    return percentile(values, 50)


def tokens_per_chunk(record):
    """Tokens each text event carries: usage tokens over events (1.0 when the server streams one token per event)."""
    n = len(record["chunks"])
    if not n or not record.get("completion_tokens"):
        return 1.0
    return record["completion_tokens"] / n


def ttft_us(record):
    return record["chunks"][0][0] - record["t_send_us"] if record["chunks"] else None


def all_decoding_window(records):
    """(start, end) in us where every user is decoding: after the last user's first token, up to the first user's
    last token. None if the users never overlap."""
    if not records or any(not r["chunks"] for r in records):
        return None
    start = max(r["chunks"][0][0] for r in records)
    end = min(r["chunks"][-1][0] for r in records)
    return (start, end) if end > start else None


def user_window_stats(record, window):
    """TPOT and gaps of one user inside the window."""
    times = [t for t, _ in record["chunks"] if window[0] <= t <= window[1]]
    if len(times) < 2:
        return None
    gaps = [b - a for a, b in zip(times, times[1:])]
    tpc = tokens_per_chunk(record)
    return {
        "steps": len(gaps),
        "tpot_ms": (times[-1] - times[0]) / (len(gaps) * tpc) / 1000.0,
        "gap_p50_ms": median(gaps) / 1000.0,
        "gap_p95_ms": percentile(gaps, 95) / 1000.0,
        "gap_p99_ms": percentile(gaps, 99) / 1000.0,
        "gap_max_ms": max(gaps) / 1000.0,
        "jitter_p99_p50": percentile(gaps, 99) / median(gaps) if median(gaps) else None,
        "tokens_per_chunk": tpc,
        "gaps_us": gaps,
    }


def nagle_flag(gaps_us):
    """True when >=5% of gaps sit in 36-44 ms while the median gap does not: the signature of delayed ACK + Nagle."""
    if len(gaps_us) < 20:
        return False
    inband = sum(NAGLE_LO_US <= g <= NAGLE_HI_US for g in gaps_us) / len(gaps_us)
    med = median(gaps_us)
    return inband >= 0.05 and not (NAGLE_LO_US <= med <= NAGLE_HI_US)


def cell_metrics(records, osl):
    """Metrics of one point (B users started at a barrier)."""
    out = {"users": len(records), "flags": []}
    ttfts = [ttft_us(r) for r in records]
    out["ttft_ms"] = [None if t is None else t / 1000.0 for t in ttfts]
    out["isl_measured"] = [r.get("prompt_tokens") for r in records]
    out["completion_tokens"] = [r.get("completion_tokens") for r in records]
    if any(r.get("error") for r in records):
        out["flags"].append("error")
        return out
    short = [i for i, r in enumerate(records) if (r.get("completion_tokens") or len(r["chunks"])) < osl]
    if short:
        out["flags"].append(f"short_output:{short}")
    window = all_decoding_window(records)
    if window is None:
        out["flags"].append("no_overlap")
        return out
    per_user = [user_window_stats(r, window) for r in records]
    if any(u is None for u in per_user):
        out["flags"].append("empty_window")
        return out
    all_gaps = [g for u in per_user for g in u.pop("gaps_us")]
    out["window_ms"] = [window[0] / 1000.0, window[1] / 1000.0]
    out["window_steps"] = min(u["steps"] for u in per_user)
    if out["window_steps"] < MIN_WINDOW_STEPS:
        out["flags"].append(f"window<{MIN_WINDOW_STEPS}")
    out["per_user"] = per_user
    tpots = [u["tpot_ms"] for u in per_user]
    out["tpot_ms_median"] = median(tpots)
    out["tpot_ms_max"] = max(tpots)
    out["tpot_ms_min"] = min(tpots)
    out["gap_p50_ms"] = median(all_gaps) / 1000.0
    out["gap_p95_ms"] = percentile(all_gaps, 95) / 1000.0
    out["gap_p99_ms"] = percentile(all_gaps, 99) / 1000.0
    out["jitter_p99_p50_max"] = max(u["jitter_p99_p50"] or 0 for u in per_user)
    out["agg_tok_s"] = sum(1000.0 / t for t in tpots)
    out["user_tok_s_median"] = 1000.0 / out["tpot_ms_median"]
    if nagle_flag(all_gaps):
        out["flags"].append("nagle_40ms")
    return out


def spread(values):
    """(max - min) / median."""
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return 0.0
    return (max(vals) - min(vals)) / median(vals)
