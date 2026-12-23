"""Offline review queue for sustained flow in known-length customer meter intervals."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

FIELDS = ("meter_id", "interval_end", "gallons", "known_use")


@dataclass(frozen=True)
class Reading:
    end: datetime
    gallons: Decimal | None
    known_use: bool


def load(path: Path) -> dict[str, list[Reading]]:
    readings = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if (reader.fieldnames is None or len(reader.fieldnames) != len(FIELDS)
                or set(reader.fieldnames) != set(FIELDS)):
            raise ValueError("Expected columns: " + ", ".join(FIELDS))
        for number, row in enumerate(reader, 2):
            try:
                if None in row or any(row[key] is None for key in FIELDS):
                    raise ValueError("wrong number of columns")
                meter = row["meter_id"].strip()
                if not meter:
                    raise ValueError("missing meter alias")
                end = datetime.fromisoformat(row["interval_end"].strip())
                if end.utcoffset() is None:
                    raise ValueError("interval_end needs an explicit timezone")
                end = end.astimezone(timezone.utc)
                key = meter, end
                if key in seen:
                    raise ValueError("duplicate interval for a meter")
                seen.add(key)
                raw = row["gallons"].strip()
                gallons = Decimal(raw) if raw else None
                if gallons is not None and (not gallons.is_finite() or gallons < 0):
                    raise ValueError("gallons must be finite and nonnegative")
                use = row["known_use"].strip().lower()
                if use not in {"true", "false"}:
                    raise ValueError("known_use must be true or false")
                readings[meter].append(Reading(end, gallons, use == "true"))
            except (ValueError, InvalidOperation, OverflowError) as exc:
                raise ValueError(f"Row {number}: {exc}") from exc
    if not readings:
        raise ValueError("No meter rows; a blank file is not a clear result")
    return readings


def screen(readings, *, minutes: int, min_intervals: int, min_gallons: Decimal, limit: int) -> dict:
    if (minutes < 1 or min_intervals < 2 or limit < 1 or not min_gallons.is_finite()
            or min_gallons <= 0):
        raise ValueError("Use positive interval minutes, flow and limit, and at least two intervals")
    step = timedelta(minutes=minutes)
    reviewed = with_unknowns = known_use_intervals = 0
    candidates = []
    for meter, items in readings.items():
        previous = None
        count = 0
        volume = Decimal(0)
        best = None
        unknown = False
        for reading in sorted(items, key=lambda item: item.end):
            gap = previous is not None and reading.end - previous != step
            if previous is not None and reading.end - previous < step:
                raise ValueError("Overlapping intervals: check the configured interval length")
            previous = reading.end
            if gap or reading.gallons is None:
                unknown = True
                count, volume = 0, Decimal(0)
            if reading.known_use:
                known_use_intervals += 1
            if reading.gallons is None or reading.known_use or reading.gallons < min_gallons:
                count, volume = 0, Decimal(0)
                continue
            count += 1
            volume += reading.gallons
            if count >= min_intervals:
                rate = volume * 60 / (count * minutes)
                candidate = (rate, count, volume)
                if best is None or candidate > best:
                    best = candidate
        reviewed += 1
        with_unknowns += unknown
        if best is not None:
            rate, count, volume = best
            candidates.append((rate, meter, {
                "meter_id": meter,
                "observed_gallons_per_hour": str(rate.quantize(Decimal("0.01"))),
                "observed_minutes": count * minutes,
                "observed_gallons": str(volume),
                "action": "Review persistent flow and rule out legitimate use",
            }))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return {
        "meters_screened": reviewed,
        "meters_with_unknown_coverage": with_unknowns,
        "known_use_intervals_excluded": known_use_intervals,
        "candidate_count": len(candidates),
        "review_queue": [item[2] for item in candidates[:limit]],
        "meaning": "Observed use for human review, not confirmed leaks or gallons saved.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--minutes", type=int, required=True, help="Width of each input interval")
    parser.add_argument("--min-intervals", type=int, required=True)
    parser.add_argument("--min-gallons", type=Decimal, required=True, help="Minimum gallons per interval")
    parser.add_argument("--limit", type=int, default=5, help="Maximum review slots")
    args = parser.parse_args()
    try:
        report = screen(load(args.csv), minutes=args.minutes, min_intervals=args.min_intervals,
                        min_gallons=args.min_gallons, limit=args.limit)
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
