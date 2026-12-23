from decimal import Decimal
import importlib.util
from pathlib import Path
import unittest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ledger = load_script("water_ledger")
estimate = load_script("estimate_ai_water")


class WaterLedgerTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "ai_commits": [
                {"id": "a", "basis": "metered estimate",
                 "gallons_consumed": {"low": "0.0001", "high": "0.0003"}},
                {"id": "b", "basis": "usage unknown", "gallons_consumed": None},
                {"id": "c", "basis": "metered estimate",
                 "gallons_consumed": {"low": "0.0002", "high": "0.0004"}},
            ],
            "verified_interventions": [],
        }

    def test_total_excludes_unknown_and_does_not_claim_savings(self):
        text = ledger.readme_block(self.data)
        self.assertIn("0.0003–0.0007 estimated", text)
        self.assertIn("1 unestimated", text)
        self.assertIn("0 verified", text)

    def test_no_measurement_cannot_be_recorded_as_saved(self):
        self.data["verified_interventions"].append({"id": "s", "gallons_saved": 99})
        with self.assertRaisesRegex(ValueError, "baseline_period"):
            ledger.totals(self.data)

    def test_duplicate_and_invalid_ranges_rejected(self):
        self.data["ai_commits"].append(self.data["ai_commits"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ledger.totals(self.data)
        self.data["ai_commits"].pop()
        self.data["ai_commits"][0]["gallons_consumed"]["high"] = "-1"
        with self.assertRaises(ValueError):
            ledger.totals(self.data)

    def test_litres_conversion_rounds_range_outwards(self):
        got = estimate.gallon_range({"min": "0.0005470779", "max": "0.0008940303"})
        self.assertLessEqual(Decimal(got["low"]), Decimal("0.0005470779") / estimate.LITRES_PER_US_GALLON)
        self.assertGreaterEqual(Decimal(got["high"]), Decimal("0.0008940303") / estimate.LITRES_PER_US_GALLON)
