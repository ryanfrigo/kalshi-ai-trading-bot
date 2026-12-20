"""Stress the boundaries of the fixed, account-free starter export."""
import hashlib
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(str(ROOT / "scripts/export-practice.py"))
example = EXPORT["example"]


def run(quantity, fees, profit, *, checks=0, limited=0):
    return dict(days=30, open=0, open_cost=0, fills=80, settled=80, settled_contracts=quantity,
                fees=fees, settled_fees=fees, closed_pnl=profit, binary_settled=80, brier_gain=0,
                depth_checked=checks, depth_limited=limited, depth_missing=0, halted_days=0)


class Practice(unittest.TestCase):
    def setUp(self):
        self.record = dict(source="synthetic", seed=6, pnl_change=39.64,
                           unlimited=run(800, 11.02, -44.32),
                           displayed=run(503, 7.13, -4.68, checks=95, limited=66))
        self.bundled = json.loads((ROOT / "lib/practice.json").read_bytes())

    def test_no_account_fields_survive_export(self):
        self.record["extra"] = "unwanted"
        self.record["unlimited"]["note"] = "unwanted"
        row = example(self.record, 6, 10)
        self.assertEqual(row, self.bundled["runs"][-1])
        self.assertNotIn("unwanted", json.dumps(row))
        self.assertEqual(set(self.bundled), {"starter", "runs", "revision", "source"})
        self.assertEqual(hashlib.sha256(self.bundled["starter"].encode()).hexdigest(), EXPORT["STARTER_SHA"])

    def test_reject_mismatched_month_or_aggregate(self):
        for change in (dict(source="account"), dict(seed=6.0), dict(seed=5),
                       dict(pnl_change=-39.64), dict(pnl_change=39.6399), dict(pnl_change="39.64")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                example(dict(self.record, **change), 6, 10)

    def test_reject_incomplete_or_impossible_fill_data(self):
        for change in (dict(days=31), dict(depth_missing=1), dict(open=1), dict(open_cost=0.01),
                       dict(depth_checked=65), dict(depth_limited=-1), dict(depth_limited=True),
                       dict(settled_contracts=801), dict(settled_contracts=79), dict(settled=79),
                       dict(orders=1, fills=0), dict(halted_days=1), dict(binary_settled=79),
                       dict(fees=-7.13, settled_fees=-7.13), dict(fees=7.131, settled_fees=7.131),
                       dict(fees=7.12), dict(brier_gain=0.4), dict(brier_gain=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = dict(self.record["displayed"], **change)
                example(dict(self.record, displayed=row), 6, 10)

    def test_unlimited_run_needs_enough_contracts_and_no_depth_checks(self):
        for change in (dict(depth_checked=80), dict(settled_contracts=799), dict(open_cost=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = dict(self.record["unlimited"], **change)
                example(dict(self.record, unlimited=row), 6, 10)

    def test_cents_reject_invalid_units(self):
        for value in (True, None, "1.00", 1.001, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                EXPORT["cents"](value)


if __name__ == "__main__":
    unittest.main()
