"""Only complete fictional pairs may reach the site."""
from pathlib import Path
import json
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
export = runpy.run_path(str(ROOT / "scripts/export-practice-fills.py"))
receipts = export["receipts"]


def example():
    return [
        dict(ticker=f"DEMO-{n:03d}", opened="t1", closed="t3", price=0.4, side="yes",
             count=2, cost=0.8, proceeds=2.0, pnl=1.16, fee=0.04, won=True, how="settled")
        for n in range(1, 81)
    ]


class Receipts(unittest.TestCase):
    def test_discard_names_categories_and_other_extra_fields(self):
        left, right = example(), example()
        right[2].update(opened="t2", label="HIDDEN", count=1, cost=0.5, proceeds=1.0,
                        price=0.5, fee=0.02, pnl=0.48)
        pairs = receipts(left[::-1], right, {"t1": 1, "t2": 2}, 2)
        self.assertEqual(len(pairs), 80)
        self.assertEqual(pairs[2], [1, 40, 2, 50, 1, 100, 4, 2, 116, 48])
        self.assertNotIn("HIDDEN", json.dumps(pairs))
        self.assertNotIn("DEMO-", json.dumps(pairs))

    def test_reject_missing_duplicate_or_unpaired_markets(self):
        left = example()
        for bad in (left[1:], left + left[:1], [left[1]] + left[1:]):
            with self.assertRaises(ValueError):
                receipts(left, bad, {"t1": 1}, 2)

    def test_broken_receipts_cannot_cancel_out(self):
        for change in (
            dict(ticker="HIDDEN"), dict(count=True), dict(count=0), dict(count=3),
            dict(price=0.403), dict(price="0.4"), dict(price=True), dict(price=0.3),
            dict(cost=0.9), dict(fee=-0.04), dict(proceeds=1), dict(pnl=1.15),
            dict(won=1), dict(won=False, proceeds=0.0, pnl=-0.84), dict(side="no"),
            dict(closed="t4"), dict(how="sold"), dict(opened="t0"), dict(opened="other"),
            dict(price=0.5, cost=1.0, pnl=0.96),
        ):
            left, right = example(), example()
            right[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                receipts(left, right, {"t0": 1, "t1": 2}, 2)
        right = example()
        right[0]["pnl"] -= 0.01
        right[1]["pnl"] += 0.01
        with self.assertRaises(ValueError):
            receipts(example(), right, {"t1": 1}, 2)


if __name__ == "__main__":
    unittest.main()
