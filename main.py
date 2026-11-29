#!/usr/bin/env python3
"""Classify a vibration time series and estimate the onset of any baseline change.

Reads every ``*.in`` file in MAKEFUN_INPUT_DIR (default ``/input``) and writes
one ``*.out`` file with the same stem to MAKEFUN_OUTPUT_DIR (default
``/output``).  Each input is one UTF-8 JSON line holding ``timestamps`` and
``values``; each output is one UTF-8 JSON line holding exactly ``label`` and
``onset_time``.

Method (all in log10 amplitude, where baselines, steps and rises are
multiplicative and heavy tails are tamed by medians):
  1. Separate inactive floor readings from active readings by the largest
     gap in the sorted log values, guarded so a genuine large step is never
     mistaken for a floor.
  2. Apply the insufficient-data gates (rules A and B) on active readings.
  3. Look for a spike: an elevated run of several readings over several
     days that then recovers toward the earlier baseline.
  4. Look for a level shift with a CUSUM scan confirmed by a median
     two-sample z-test; the onset is the first sustained departure from the
     early baseline, reported as the midpoint of the two readings bracketing
     the change.
  5. Classify a confirmed change by its post-onset behaviour (rise keeps
     rising, step plateaus, spike returns), and fall back to the rule-C tail
     check when no change is confirmed.

Standard library only; fully deterministic (no randomness anywhere).
"""

import json
import math
import os

# Tunables, in dex (log10 units) unless noted.
SPLIT_GAP = 0.6        # sorted-log gap that separates a floor cluster
MIN_SHIFT = 0.06       # smallest median level shift that counts as a change
Z_MIN = 5.0            # median-shift z-score needed to call a change
MAD_FLOOR = 0.005      # smallest MAD used in z-scores (avoids division by ~0)
SPIKE_ELEV = 0.2       # elevation above the pre level that counts as a spike
SPIKE_MIN_DAYS = 2.0   # a spike must stay elevated this long
SPIKE_MIN_READS = 4    # ... and for this many readings
TAIL_ELEV = 0.25       # elevation that counts as a clear tail departure


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad(xs, med):
    return median([abs(x - med) for x in xs])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    f = pos - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def smoothed(logs):
    """Three-reading running median (edges use the readings available)."""
    n = len(logs)
    out = []
    for i in range(n):
        lo = i - 1 if i > 0 else 0
        hi = i + 2 if i + 2 <= n else n
        out.append(median(logs[lo:hi]))
    return out


def split_floor(ts, logs):
    """Remove inactive floor readings, return (active_times, active_logs).

    Repeatedly split the active set at its largest sorted-log gap (>=
    SPLIT_GAP).  The low cluster is a floor when high readings exist on both
    sides of its time range (interior block), when it trails at the end, or
    when the high cluster itself holds another large gap (the low cluster
    cannot be a step then).  A low cluster at the start whose high cluster is
    internally clean and long enough on both sides is kept: that is a step,
    not a floor.
    """
    n = len(logs)
    active = [True] * n
    for _ in range(10):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 4:
            break
        vals = sorted(logs[i] for i in idx)
        best_gap = 0.0
        best_pos = -1
        for j in range(len(vals) - 1):
            g = vals[j + 1] - vals[j]
            if g > best_gap:
                best_gap = g
                best_pos = j
        if best_gap < SPLIT_GAP:
            break
        cut = vals[best_pos]
        low = [i for i in idx if logs[i] <= cut]
        high = [i for i in idx if logs[i] > cut]
        if not low or not high:
            break
        # A tiny minority on either side of a large gap is isolated
        # glitches, not a floor or a step: drop the minority side.
        if len(low) <= 3:
            for i in low:
                active[i] = False
            continue
        if len(high) <= 3:
            for i in high:
                active[i] = False
            continue
        lt = [ts[i] for i in low]
        ht = [ts[i] for i in high]
        # High readings inside the low cluster's time range: interior floor.
        if min(ht) < max(lt) and max(ht) > min(lt):
            for i in low:
                active[i] = False
            continue
        # Low cluster trails at the end: trailing inactive period.
        if min(ht) < min(lt):
            for i in low:
                active[i] = False
            continue
        # Low cluster leads at the start.  If the high cluster itself holds
        # another large gap, the low cluster is a floor, not a step.
        hvals = sorted(logs[i] for i in high)
        inner = 0.0
        for j in range(len(hvals) - 1):
            inner = max(inner, hvals[j + 1] - hvals[j])
        if inner >= SPLIT_GAP:
            for i in low:
                active[i] = False
            continue
        # Genuine step candidate: both blocks long enough to confirm.
        if (len(low) >= 6 and max(lt) - min(lt) >= 10.0
                and len(high) >= 7 and max(ht) - min(ht) >= 14.0):
            break
        for i in low:
            active[i] = False
    at = [ts[i] for i in range(n) if active[i]]
    al = [logs[i] for i in range(n) if active[i]]
    return at, al


def confirm(ts, idx):
    """A change at reading idx is confirmed when >=6 readings strictly
    before it span >=10 days and >=7 readings at/after it span >=14 days."""
    before = ts[:idx]
    after = ts[idx:]
    if len(before) < 6 or len(after) < 7:
        return False
    if before[-1] - before[0] < 10.0:
        return False
    if after[-1] - after[0] < 14.0:
        return False
    return True


def early_baseline(ts, logs):
    """High level and MAD of the first fifth of the active time span.

    The high level is the 85th percentile, not the median: a series can
    carry two recurring operating levels, and a change departs from the
    high one.  The MAD is still taken about the median.
    """
    span = ts[-1] - ts[0]
    cut = ts[0] + 0.2 * span
    early = [x for t, x in zip(ts, logs) if t < cut]
    if len(early) < 5:
        early = logs[:5]
    med = median(early)
    return quantile(early, 0.85), max(mad(early, med), MAD_FLOOR)


def first_departure(ts, logs, base, thresh, upto):
    """First index i <= upto where the 3-reading median exceeds base+thresh
    and the following readings stay above it; None when there is none."""
    n = len(logs)
    lim = min(upto, n - 2)
    for i in range(lim + 1):
        if median(logs[i:i + 3]) > base + thresh:
            nxt = logs[i + 3:i + 8]
            if len(nxt) >= 3 and median(nxt) <= base + thresh:
                continue
            return i
    return None


def find_spike(ts, logs):
    """An elevated run (smoothed) that then recovers toward the earlier
    baseline.  Returns the first raw reading index of the run, or None."""
    s = smoothed(logs)
    n = len(s)
    i = 0
    while i < n:
        pre = s[max(0, i - 10):i]
        if len(pre) < 5:
            i += 1
            continue
        base = quantile(pre, 0.75)
        if s[i] <= base + SPIKE_ELEV:
            i += 1
            continue
        j = i
        while j < n and s[j] > base + 0.15:
            j += 1
        strong = sum(1 for v in s[i:j] if v > base + SPIKE_ELEV)
        first_raw = i - 1 if i > 0 else 0
        last_raw = j if j < n else n - 1
        run_reads = last_raw - first_raw + 1
        run_span = ts[last_raw] - ts[first_raw]
        if (run_reads >= SPIKE_MIN_READS and run_span >= SPIKE_MIN_DAYS
                and strong >= 3):
            peak = max(s[i:j])
            after = logs[last_raw + 1:last_raw + 8]
            if len(after) >= 3:
                # Recovered mostly: closer to the pre level than to the peak.
                if median(after) - base < 0.5 * (peak - base):
                    return first_raw
        i = j if j > i else i + 1
    return None


def level_shift(ts, logs):
    """CUSUM scan for an upward level shift, verified by a median
    two-sample z-test.  Returns (split, z, med_before, med_after) or None."""
    n = len(logs)
    if n < 14:
        return None
    med_all = median(logs)
    mad_all = max(mad(logs, med_all), MAD_FLOOR)
    lo_c = med_all - 4.0 * 1.4826 * mad_all
    hi_c = med_all + 4.0 * 1.4826 * mad_all
    w = [min(max(x, lo_c), hi_c) for x in logs]
    mean_w = sum(w) / n
    best_k = -1
    best_c = 0.0
    c = 0.0
    for k in range(1, n):
        c += w[k - 1] - mean_w
        if 7 <= k <= n - 7 and c < best_c:
            best_c = c
            best_k = k
    if best_k < 0:
        return None
    cands = set()
    for dk in (-3, -2, -1, 0, 1, 2, 3):
        k = best_k + dk
        if 7 <= k <= n - 7:
            cands.add(k)
    best = None
    for k in sorted(cands):
        m1 = median(logs[:k])
        m2 = median(logs[k:])
        if m2 <= m1:
            continue
        d1 = max(mad(logs[:k], m1), MAD_FLOOR)
        d2 = max(mad(logs[k:], m2), MAD_FLOOR)
        se = 1.4826 * math.sqrt(d1 * d1 / k + d2 * d2 / (n - k))
        z = (m2 - m1) / se if se > 0 else 0.0
        if best is None or z > best[1]:
            best = (k, z, m1, m2)
    if best is None:
        return None
    k, z, m1, m2 = best
    if z < Z_MIN or (m2 - m1) < MIN_SHIFT:
        return None
    return best


def tail_departure(ts, logs):
    """Rule C (and unconfirmed tail rises): a clear upward departure only
    at the very end whose midpoint-to-last-reading span is under 14 days."""
    n = len(logs)
    for k in range(2, 11):
        if k >= n:
            break
        tail = logs[n - k:]
        pre = logs[:n - k]
        if len(pre) < 6:
            break
        base = median(pre)
        elev = [x for x in tail if x > base + TAIL_ELEV]
        if len(elev) >= 2 and median(tail) > base + TAIL_ELEV:
            first_elev_t = None
            for j in range(n - k, n):
                if logs[j] > base + TAIL_ELEV:
                    first_elev_t = ts[j]
                    break
            if first_elev_t is None:
                continue
            mid = 0.5 * (ts[n - k - 1] + first_elev_t)
            if ts[-1] - mid < 14.0:
                return True
    return False


def classify(ts, logs):
    """Return (label, onset_time) for active (times, log values)."""
    n = len(logs)
    # Rules A and B on active readings.
    if n < 15:
        return "insufficient_data", None
    if ts[-1] - ts[0] < 14.0:
        return "insufficient_data", None

    # 1. Spike: elevated run that recovers.
    sp = find_spike(ts, logs)
    if sp is not None:
        if confirm(ts, sp):
            onset = 0.5 * (ts[sp - 1] + ts[sp]) if sp > 0 else ts[sp]
            return "spike_recovery", onset
        if ts[-1] - ts[sp] < 14.0:
            return "insufficient_data", None
        return "no_change", None

    # 2. Level shift.
    sh = level_shift(ts, logs)
    if sh is None:
        if tail_departure(ts, logs):
            return "insufficient_data", None
        return "no_change", None
    k, z, m1, m2 = sh
    base, mad_b = early_baseline(ts, logs)
    thresh = max(0.03, 1.0 * mad_b)
    dep = first_departure(ts, logs, base, thresh, k)
    idx = dep if dep is not None else k
    if not confirm(ts, idx):
        if ts[-1] - ts[idx] < 14.0:
            return "insufficient_data", None
        return "no_change", None
    onset = 0.5 * (ts[idx - 1] + ts[idx]) if idx > 0 else ts[idx]

    # 3. Classify the confirmed change by its post-onset behaviour.
    # post_early is measured well after the onset (15-40% into the
    # post-onset span) so a finite ramp does not masquerade as a rise.
    pre = median(logs[max(0, idx - 10):idx]) if idx >= 5 else base
    span_post = ts[-1] - onset
    pe = [x for t, x in zip(ts, logs)
          if onset + 0.15 * span_post <= t < onset + 0.40 * span_post]
    pl = [x for t, x in zip(ts, logs) if t >= onset + 0.75 * span_post]
    post_early = median(pe) if len(pe) >= 3 else median(logs[idx:idx + 7])
    post_late = median(pl) if len(pl) >= 3 else median(logs[-7:])
    sm = smoothed(logs)
    peak = max(sm[idx:]) if idx < len(sm) else sm[-1]
    if peak - pre > 0.25 and (post_late - pre) < 0.5 * (peak - pre):
        return "spike_recovery", onset
    if post_late - post_early > 0.12:
        return "sustained_rise", onset
    return "step_stable", onset


def solve_one(data):
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    logs = [math.log10(v) if v > 0 else -9.0 for v in vs]
    at, al = split_floor(ts, logs)
    if len(at) < 2:
        return {"label": "insufficient_data", "onset_time": None}
    label, onset = classify(at, al)
    if onset is not None:
        onset = min(max(onset, ts[0]), ts[-1])
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        out = solve_one(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
