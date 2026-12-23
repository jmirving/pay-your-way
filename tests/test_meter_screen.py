from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pay_your_way.meter_screen import load, screen


class MeterScreenTests(unittest.TestCase):
    def run_csv(self, rows, limit=5):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.csv"
            path.write_text("meter_id,interval_end,gallons,known_use\n" + rows)
            return screen(load(path), minutes=60, min_intervals=3, min_gallons=Decimal("0.5"),
                          limit=limit)

    @staticmethod
    def series(alias, volumes, flags=None, hours=None):
        flags = flags or ["false"] * len(volumes)
        hours = hours or list(range(1, len(volumes) + 1))
        return "".join(f"{alias},2026-01-01T{hour:02}:00:00Z,{volume},{flag}\n"
                       for hour, volume, flag in zip(hours, volumes, flags))

    def test_rank_and_limit(self):
        out = self.run_csv(self.series("a", [1, 2, 3]) + self.series("b", [4, 4, 4]), limit=1)
        self.assertEqual(out["candidate_count"], 2)
        self.assertEqual([r["meter_id"] for r in out["review_queue"]], ["b"])
        self.assertEqual(out["review_queue"][0]["observed_gallons"], "12")

    def test_gap_blank_zero_and_known_use_break_the_run(self):
        rows = self.series("a", [2, 2, 2], hours=[1, 2, 4])
        rows += self.series("b", [2, "", 2])
        rows += self.series("c", [2, 0, 2])
        rows += self.series("d", [2, 2, 2], flags=["false", "true", "false"])
        out = self.run_csv(rows)
        self.assertEqual(out["candidate_count"], 0)
        self.assertEqual(out["meters_with_unknown_coverage"], 2)
        self.assertEqual(out["known_use_intervals_excluded"], 1)

    def test_missing_rows_and_bad_inputs_are_not_clear_results(self):
        with self.assertRaisesRegex(ValueError, "No meter rows"):
            self.run_csv("")
        with self.assertRaisesRegex(ValueError, "duplicate interval"):
            self.run_csv(self.series("a", [2, 3], hours=[1, 1]))
        with self.assertRaisesRegex(ValueError, "known_use"):
            self.run_csv(self.series("a", [2], flags=["maybe"]))
