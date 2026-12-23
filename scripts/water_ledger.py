"""Validate and render the Pay Your Way ledger. All gallons are US liquid gallons."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- water-ledger:start -->"
END = "<!-- water-ledger:end -->"


def amount(raw):
    if isinstance(raw, bool) or not isinstance(raw, (str, int, Decimal)):
        raise ValueError("Amounts must be nonnegative decimals, or null for unknown consumption")
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal amount") from exc
    if not value.is_finite() or value < 0:
        raise ValueError("Amounts must be finite and nonnegative")
    return value


def required(row, name):
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {name}")
    return value


def totals(ledger):
    low, high, saved = Decimal(0), Decimal(0), Decimal(0)
    estimated = unknown = 0
    ids = set()
    for row in ledger["ai_commits"]:
        entry_id = required(row, "id")
        if entry_id in ids:
            raise ValueError(f"Duplicate ledger ID: {entry_id}")
        ids.add(entry_id)
        required(row, "basis")
        entry = row["gallons_consumed"]
        if entry is None:
            unknown += 1
            continue
        if not isinstance(entry, dict):
            raise ValueError("Consumption estimates require low and high bounds")
        floor, ceiling = amount(entry["low"]), amount(entry["high"])
        if floor > ceiling:
            raise ValueError(f"Reversed estimate range: {entry_id}")
        low += floor
        high += ceiling
        estimated += 1
    for row in ledger["verified_interventions"]:
        entry_id = required(row, "id")
        if entry_id in ids:
            raise ValueError(f"Duplicate ledger ID: {entry_id}")
        ids.add(entry_id)
        for field in ("baseline_period", "measurement_period", "field_action",
                      "evidence", "comparison", "tool_contribution"):
            required(row, field)
        saved += amount(row["gallons_saved"])
    return low, high, estimated, unknown, saved


def decimal_text(n):
    value = format(n, ",f")
    return value.rstrip("0").rstrip(".") if "." in value else value


def readme_block(ledger):
    low, high, estimated, unknown, saved = totals(ledger)
    if not estimated:
        consumption = "Unknown (no quantified estimates yet)"
        if unknown:
            consumption += f"; {unknown} unestimated AI {'commit' if unknown == 1 else 'commits'}"
    else:
        estimate = decimal_text(low)
        if low != high:
            estimate += "–" + decimal_text(high)
        consumption = f"{estimate} estimated US gal across {estimated} AI {'commit' if estimated == 1 else 'commits'}"
        if unknown:
            consumption += f"; {unknown} unestimated, excluded from the total"
    return (f"{START}\n"
            f"**Gallons consumed:** {consumption}.\n\n"
            f"**Gallons saved:** {decimal_text(saved)} verified US gal.\n"
            f"{END}")


def render(readme, ledger):
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError("README must have one water ledger block")
    prefix, _, rest = readme.partition(START)
    if END not in rest:
        raise ValueError("README ledger markers are out of order")
    _, _, suffix = rest.partition(END)
    return prefix + readme_block(ledger) + suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    args = parser.parse_args()
    path = ROOT / "README.md"
    try:
        ledger = json.loads((ROOT / "impact/ledger.json").read_text(encoding="utf-8"),
                            parse_float=Decimal)
        actual = path.read_text(encoding="utf-8")
        expected = render(actual, ledger)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        print(f"Water ledger: {exc}", file=sys.stderr)
        return 1
    if args.update:
        path.write_text(expected, encoding="utf-8")
    elif actual != expected:
        print("README ledger totals are stale. Run python scripts/water_ledger.py --update.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
