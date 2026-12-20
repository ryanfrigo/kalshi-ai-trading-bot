"""Only invented, minimal databases and fixed review codes belong in the help page."""

import base64
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import re
import runpy
import sqlite3
import unittest
from zipfile import ZipFile

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "lib/checkup-samples.json"


class CheckupSamples(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DATA.read_text())

    def test_known_code_sets(self):
        self.assertEqual(set(self.data), {"revision", "issues", "reasons", "examples"})
        self.assertRegex(self.data["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(
            set(self.data["issues"]),
            {
                "snapshot_changed",
                "account_read",
                "balance",
                "positions",
                "orders",
                "resting_match",
                "receipt_overlap",
                "gross_size",
                "basis",
                "held_size",
                "cash",
                "halt",
                "baseline",
                "policy",
                "journal",
                "pending",
                "database",
                "entries",
                "exits",
                "daily",
                "history",
                "runtime",
            },
        )
        self.assertEqual(
            set(self.data["reasons"]),
            {
                "copy_unavailable",
                "schema_incomplete",
                "entry_identity",
                "entry_pending",
                "entry_review",
                "entry_fee",
                "entry_record",
                "entry_position",
                "exit_identity",
                "exit_pending",
                "exit_resting",
                "exit_reference",
                "exit_fee",
                "exit_fills",
                "exit_inventory",
                "exit_record",
            },
        )
        for value in {**self.data["issues"], **self.data["reasons"]}.values():
            self.assertIsInstance(value, str)
            self.assertNotRegex(value, r"[/\\@{}\n<>]")

    def test_three_exact_local_only_outputs(self):
        expected = {
            "fee": {"entries": "entry_fee"},
            "exit": {"exits": "exit_pending"},
            "matched": {},
        }
        self.assertEqual(set(self.data["examples"]), set(expected))
        for key, reasons in expected.items():
            row = self.data["examples"][key]
            self.assertEqual(set(row), {"file", "sha256", "sqlite", "report", "text"})
            self.assertEqual(row["file"], key + "-sample.db")
            self.assertEqual(
                row["report"],
                dict(
                    scope="local_receipts",
                    coverage_verified=False,
                    review_required=bool(reasons),
                    issues=list(reasons),
                    reasons=reasons,
                ),
            )
            self.assertIn("Local receipts only", row["text"])
            self.assertNotRegex(row["text"], r"FICTION|\.db|/Users/|/tmp/")
            for section, reason in reasons.items():
                self.assertIn(
                    "["
                    + section
                    + " / "
                    + reason
                    + "] "
                    + self.data["reasons"][reason],
                    row["text"],
                )

    def test_each_file_has_only_the_invented_rows(self):
        for key, row in self.data["examples"].items():
            raw = base64.b64decode(row["sqlite"], validate=True)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
            self.assertLess(len(raw), 13000)
            self.assertTrue(raw.startswith(b"SQLite format 3\x00"))
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(raw)
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                self.assertEqual(
                    db.execute("PRAGMA integrity_check").fetchall(), [("ok",)]
                )
                self.assertEqual(
                    set(db.execute("SELECT type,name FROM sqlite_schema")),
                    {
                        ("table", name)
                        for name in (
                            "positions",
                            "entry_receipts",
                            "exit_receipts",
                            "exit_fills",
                        )
                    },
                )
                self.assertEqual(
                    db.execute("SELECT * FROM entry_receipts").fetchall(),
                    [
                        (
                            1,
                            "SAMPLE-BUY",
                            "FICTION",
                            "YES",
                            10,
                            42,
                            "filled",
                            "SAMPLE-ORDER",
                            "10.00",
                            "0.40",
                            None if key == "fee" else "0.01",
                        )
                    ],
                )
                self.assertEqual(
                    db.execute("SELECT market_id,quantity FROM positions").fetchall(),
                    [("FICTION", 10)],
                )
                self.assertEqual(
                    db.execute(
                        "SELECT client_order_id,state FROM exit_receipts"
                    ).fetchall(),
                    [("SAMPLE-EXIT", "pending")] if key == "exit" else [],
                )
                self.assertEqual(db.execute("SELECT * FROM exit_fills").fetchall(), [])
                self.assertNotRegex(
                    "\n".join(db.iterdump()), r"/Users/|KalshiBot|PRIVATE KEY|@|/tmp/"
                )
            # A single @ byte also occurs in SQLite's fixed binary header.
            self.assertIsNone(
                re.search(
                    rb"/Users/|KalshiBot|PRIVATE KEY|[a-z0-9.]+@[a-z0-9.]+|/tmp/", raw
                )
            )
            # Different SQLite releases may stamp a different library version
            # into the header. Verify the same schema, values and no hidden data.
            build = runpy.run_path(str(HERE / "scripts/export-checkup.py"))[
                "synthetic_copy"
            ]
            regenerated = build(key)
            self.assertEqual(raw[:96], regenerated[:96])
            self.assertEqual(raw[100:], regenerated[100:])


class QuarterlyRecords(unittest.TestCase):
    def setUp(self):
        info = json.loads((HERE / "lib/quarter-files.json").read_bytes())
        self.assertEqual(set(info), {"revision", "sha256", "archive"})
        self.revision = json.loads((HERE / "lib/quarter.json").read_bytes())["revision"]
        self.assertEqual(info["revision"], self.revision)
        data = base64.b64decode(info["archive"], validate=True)
        self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"])
        names = ["README.txt", "q1-plan.json"] + [
            f"{group}/2032-0{i}.jsonl"
            for group in ("ledger", "corrected", "matched", "conflict", "missing")
            for i in (1, 2, 3) if group != "missing" or i != 2
        ]
        with ZipFile(io.BytesIO(data)) as archive:
            self.assertEqual(archive.namelist(), sorted("fictional-quarter/" + n for n in names))
            self.assertLess(sum(f.file_size for f in archive.infolist()), 48000)
            self.assertTrue(all(f.external_attr >> 16 == 0o100644 for f in archive.infolist()))
            self.files = {n: archive.read("fictional-quarter/" + n) for n in names}

    def test_only_known_fictional_inputs_without_executables_or_results(self):
        expected = runpy.run_path(str(HERE / "scripts/export-checkup.py"))["QUARTER_GROUPS"]
        for group, digest in expected.items():
            parts = [self.files[f"{group}/2032-0{i}.jsonl"] for i in (1, 2, 3)]
            self.assertEqual(hashlib.sha256(b"".join(parts)).hexdigest(), digest)
            for rows in parts:
                for line in rows.splitlines():
                    self.assertEqual(json.loads(line)["scope"], "fiction")
        note = self.files["README.txt"].decode()
        self.assertIn(self.revision, note)
        self.assertEqual(note.count("python -B -m kalshi_toolbox.agent.months "), 5)
        self.assertNotRegex(note, r"(?i)/Users/|@|/tmp/|\.env|PRIVATE KEY|https?://(?!github\.com/)")

    def test_reporting_plan_keeps_all_three_months_and_the_invented_alias(self):
        plan = self.files["q1-plan.json"]
        self.assertEqual(plan, b'{"scope":"fiction","start":"2032-01","end":"2032-03"}\n')
        note = self.files["README.txt"].decode()
        for args in ("--start 2032-03 --end 2032-03", "--plan-file q1-plan.json"):
            self.assertIn("--receipts matched " + args + " --local-totals --json", note)
        self.assertIn("coverage_verified", note)

    def test_correction_only_changes_the_january_peak_mark(self):
        note = self.files["README.txt"].decode()
        self.assertIn("--before ledger matched --after corrected matched", note)
        for i in (1, 2, 3):
            name = f"/2032-0{i}.jsonl"
            first = self.files["ledger" + name]
            revised = self.files["corrected" + name]
            if i == 1:
                mark = b'"mark_dollars":"0.80"'
                self.assertEqual(first.count(mark), 1)
                self.assertEqual(revised, first.replace(mark, b'"mark_dollars":"0.90"'))
            else:
                self.assertEqual(first, revised)

    def test_one_omission_or_one_repeated_request_is_the_only_change(self):
        for i in (1, 2, 3):
            name = f"/2032-0{i}.jsonl"
            correct = self.files["matched" + name]
            changed = self.files["conflict" + name]
            if i == 3:
                token = b'"client_order_id":"r2"'
                self.assertEqual(correct.count(token), 1)
                self.assertEqual(changed, correct.replace(token, b'"client_order_id":"r1"'))
            else:
                self.assertEqual(correct, changed)
            if i == 2:
                replies = [json.loads(line) for line in correct.splitlines()]
                self.assertEqual([row["source"] for row in replies], ["cutoff", "historical", "portfolio", "cutoff"])
                for page in replies[1:-1]:
                    self.assertEqual(page["response"], {"fills": [], "cursor": ""})
            else:
                self.assertEqual(correct, self.files["missing" + name])


if __name__ == "__main__":
    unittest.main()
