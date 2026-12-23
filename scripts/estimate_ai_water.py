"""Estimate usage-phase water for one metered AI request, without calling a model."""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from importlib.metadata import version
import json

LITRES_PER_US_GALLON = Decimal("3.785411784")


def gallon_range(litres):
    bounds = litres if isinstance(litres, dict) else {"min": litres, "max": litres}
    result = {}
    for key, source, rounding in (("low", "min", ROUND_FLOOR), ("high", "max", ROUND_CEILING)):
        gallons = Decimal(str(bounds[source])) / LITRES_PER_US_GALLON
        # Keep two significant digits and round outward, without hiding tiny nonzero values.
        value = gallons.quantize(Decimal(1).scaleb(gallons.adjusted() - 1), rounding=rounding)
        result[key] = format(value, "f") if value else "0"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="EcoLogits model ID, e.g. openai/gpt-4o")
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True,
                        help="Include provider-reported reasoning tokens, without double-counting")
    parser.add_argument("--provider", help="Hosting provider, if different from model developer")
    parser.add_argument("--zone", help="Known inference electricity zone, e.g. USA; not your own location")
    parser.add_argument("--latency", type=float, help="Measured request latency in seconds")
    args = parser.parse_args()
    try:
        from ecologits.estimations import text_impacts
    except ImportError:
        parser.error("Install the optional estimator: python -m pip install ecologits==0.12.0")
    try:
        result = text_impacts(args.model, args.input_tokens, args.output_tokens,
                              provider=args.provider, datacenter_location=args.zone,
                              request_latency=args.latency).model_dump(mode="json")
    except ValueError as exc:
        parser.error(str(exc))
    if result.get("errors"):
        parser.error(json.dumps(result["errors"]))
    water = (result.get("usage") or {}).get("wcf")
    if water is None or water.get("unit") != "L" or water.get("value") is None:
        parser.error("No usage-phase water estimate available; record unknown in the ledger.")
    gallons = gallon_range(water["value"])
    print(json.dumps({
        "gallons_consumed": gallons,
        "method": "EcoLogits " + version("ecologits") + "; usage phase, one request",
        "model": args.model,
        "provider": args.provider or "EcoLogits model-provider default",
        "datacenter_zone": args.zone or "EcoLogits provider default (not observed)",
        "input_tokens": args.input_tokens,
        "output_tokens": args.output_tokens,
        "latency_seconds": args.latency,
        "warnings": result.get("warnings") or [],
        "limitations": "Input tokens and caching are not modeled. Not measured usage; no hardware manufacturing water.",
    }, indent=2))


if __name__ == "__main__":
    main()
