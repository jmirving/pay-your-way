# Local meter review demo

This offline, read-only tool screens fixed-width customer meter intervals and ranks **persistent measured use** for operator review. It does not identify leaks, dispatch work, contact customers, map infrastructure, or connect to any utility or model service. It does not calculate water saved.

Use a local CSV with exactly `meter_id,interval_end,gallons,known_use`. Use anonymous meter aliases, ISO 8601 timestamps with offsets, observed US gallons per interval (not a cumulative register), and explicit `true` or `false`. Here `false` means there is no supplied known-use annotation; it does not establish that the flow is abnormal. Blank gallons mean unknown; a numeric zero is an observation. Gaps, blanks, known use and below-threshold flow break runs; duplicate or overlapping intervals are rejected. Convert cumulative readings separately, check units, and leave intervals crossing gaps or resets blank rather than assigning zero.

`PYTHONPATH=src python -m pay_your_way.meter_screen examples/synthetic_meter_intervals.csv --minutes 1 --min-intervals 3 --min-gallons 0.25 --limit 2`

The illustrative settings are not production recommendations. The fixture ranks one synthetic meter; annotated use and a gap do not enter the queue. Each output says how many meters were assessed, how many had unknown coverage, and the volume, duration, and rate behind each listed candidate. No interval timestamps or raw readings are included in the report. Use the unit labels and keep the report and source exports under the data holder's control.

## What's established
In the synthetic fixture, ignoring known-use annotations fills two review slots (including ordinary use). Applying them yields one candidate. This isolates the effect of supplying known-use context; it is not independent evidence of better field accuracy.

A local smoke test also used two small samples of [Wilhelm et al. public research data](https://doi.org/10.5281/zenodo.7585347): a documented normal-use session and a no-appliance absence window. The conservative conversion left two normal-use intervals unknown. Neither real sample was flagged; a separate synthetic continuous-flow positive was flagged. No raw research records are bundled. The samples do not have confirmed customer repairs and cannot establish sensitivity, comparative accuracy, or any real-world savings.

The next validation is to replay anonymous meter windows alongside an ordinary continuous-flow baseline. Keep repair outcomes hidden until ranking is frozen, include negative controls and compare within the same review budget. Keep any operator-approved prospective field action and subsequent measured gallons separate from historical replay.
