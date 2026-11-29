# Vibration Trend Classifier

Classify a vibration time series and estimate when its baseline changed.

Reads a series of elapsed-day timestamps and positive amplitudes, and
reports one of five labels — `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data` — plus the onset time
of the change (or `null` when there is none).

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `*.in` file in the input directory holds one UTF-8 JSON line with
`timestamps` and `values` (equal-length arrays, 4–30,000 elements). For
each, a `*.out` file with the same stem is written holding exactly one
UTF-8 JSON line: `{"label": ..., "onset_time": ...}`.

Python 3.13, standard library only, no network. Deterministic: the same
input always produces byte-identical output. A 30,000-reading series runs
in about 0.3 s (limit 1.2 s per case).

## Method

All analysis is in log10 amplitude, where baselines, steps and rises are
multiplicative and heavy tails are tamed by medians.

1. **Inactive floor removal.** Inactive periods log low floor readings
   (about 1–2 dex below the active baseline). The largest gap in the
   sorted log values splits the series; the low cluster is dropped when
   it is a floor block (active readings on both sides of its time range,
   or trailing at the end), while a low cluster at the start whose high
   cluster is internally clean is kept — that is a step, not a floor.
   Isolated readings on either side of a large gap are treated as sensor
   glitches and dropped.
2. **Insufficient-data gates (rules A and B).** Fewer than 15 active
   readings, or an active span under 14 days, gives
   `insufficient_data` regardless of shape.
3. **Spike.** A run of smoothed (3-reading median) values elevated by at
   least 0.2 dex for at least 4 readings over at least 2 days, which then
   recovers at least halfway toward the earlier baseline, is a
   `spike_recovery`. A brief decaying elevation right after a restart is
   not a spike.
4. **Level shift.** A CUSUM scan on winsorized logs finds the candidate
   split, verified by a median two-sample z-test (z ≥ 5) and a minimum
   median shift of 0.06 dex — small enough to catch a real step, large
   enough to ignore negligible drift. The onset is the first sustained
   departure of the 3-reading median from the high level of the early
   baseline, reported as the midpoint of the two readings bracketing
   the change (the house tolerance is ±4 days from that bracket).
5. **Confirmation.** A change counts only with at least 6 readings
   strictly before it spanning at least 10 days and at least 7 readings
   at or after it spanning at least 14 days. An unconfirmed change at
   the tail is `insufficient_data`; one in the middle is `no_change`.
6. **Rule C.** A clear upward departure only at the very end, with too
   few elevated readings and too short a span to confirm, is
   `insufficient_data`.
7. **Classification.** A confirmed change is a spike when the post-onset
   peak is far above the pre level but the late level has returned most
   of the way; a rise when the late level is still clearly above the
   level just after the transition; otherwise a step (including steps
   across a gap, along a finite ramp, or with a brief overshoot).

## Verification

- 8/8 on the provided development examples, checked with the house
  checker (`examples/reference/checker/main.ts`).
- 30/32 on a synthetic suite (in `/tmp`, not in this repo) covering
  every label and the edge cases: steps across gaps and ramps, tiny and
  noisy steps, spikes (full, partial, short), restart transients, lone
  glitches, two operating levels, weekly cycles, heavy-tail noise, long
  gaps, rule-B short spans, rule-C tail rises, 4-reading input, and a
  30,000-reading series. The two misses are deliberately sub-noise
  linear rises (0.009 and 0.0004 dex/day) whose kink moves less than
  the noise in the ±4-day tolerance window; both still get the label
  right.
