"""Rebuild the checkup examples from invented rows and a pinned Git revision.

Run with Python 3.12+ and a trusted local clone of the public bot. Only committed
Python sources in the specified public revision are loaded. No local database,
checkout files, settings or account clients are required.
"""

from __future__ import annotations

import argparse
import ast
import base64
from contextlib import closing
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

REVISION = "cef358a552dbaa494969fabc64ad8f317efbe34b"
CHECKS = {
    "fee": {"entries": "entry_fee"},
    "exit": {"exits": "exit_pending"},
    "matched": {},
}

# Only the columns read by the receipt checker are needed for these examples.
# Never copy an operator database or use these samples to initialize a bot.
SCHEMA = """
CREATE TABLE positions(id, market_id, side, live, status, entry_price, quantity,
    exit_order_id, exit_order_filled, exit_order_read_failures, exit_request_id, timestamp);
CREATE TABLE entry_receipts(position_id, client_order_id, market_id, side, requested_count,
    limit_cents, state, order_id, fill_count, average_price, average_fee);
CREATE TABLE exit_receipts(client_order_id, position_id, market_id, side, entry_time, entry_price,
    starting_quantity, requested_count, limit_cents, state, order_id, ioc, filled,
    remaining, proceeds, fees, created_at, fill_evidence);
CREATE TABLE exit_fills(client_order_id, fill_id, order_id, trade_id, created, quantity,
    price, fee, is_taker);
"""


def synthetic_copy(case: str) -> bytes:
    if case not in CHECKS:
        raise ValueError("Unknown fixture")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA page_size=1024")
        db.executescript(SCHEMA)
        db.execute(
            "INSERT INTO positions VALUES (1,'FICTION','YES',1,'open',0.40,10,NULL,NULL,0,?,"
            "'2026-01-01T00:00:00')",
            ("SAMPLE-EXIT" if case == "exit" else None,),
        )
        db.execute(
            "INSERT INTO entry_receipts VALUES (1,'SAMPLE-BUY','FICTION','YES',10,42,"
            "'filled','SAMPLE-ORDER','10.00','0.40',?)",
            (None if case == "fee" else "0.01",),
        )
        if case == "exit":
            db.execute(
                "INSERT INTO exit_receipts VALUES ('SAMPLE-EXIT',1,'FICTION','YES',"
                "'2026-01-01T00:00:00',0.40,'10.00','2.00',52,'pending',NULL,1,"
                "NULL,NULL,NULL,NULL,'2026-01-02T00:00:00',NULL)"
            )
        db.commit()
        return db.serialize()


def messages(module: Path, variable: str) -> dict[str, str]:
    """Read only literal public review messages. Never import account modules."""
    for node in ast.parse(module.read_text(encoding="utf8")).body:
        if isinstance(node, ast.Assign) and any(
            getattr(n, "id", None) == variable for n in node.targets
        ):
            if isinstance(node.value, ast.Dict):
                return {
                    ast.literal_eval(k): ast.literal_eval(v)
                    for k, v in zip(node.value.keys, node.value.values)
                    if k is not None
                }
    raise ValueError("Missing diagnostic table")


DRIVER = """
import os,sys
sys.path.insert(0, sys.argv.pop(1))
def protect(event,args):
    if event.startswith('socket.') or event in ('subprocess.Popen','os.system'):
        raise AssertionError('No outside calls allowed')
    if event == 'open' and (str(args[0]).endswith('.env') or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
        raise AssertionError('Unexpected local access')
sys.addaudithook(protect)
if sys.argv[1] == "fictional_files":
    import json
    from kalshi_toolbox.agent.month_examples import examples, receipt_examples
    print(json.dumps(dict(ledger=examples(), corrected=examples(corrected=True), matched=receipt_examples(),
                          conflict=receipt_examples(conflict=True))))
    raise SystemExit(0)
if sys.argv[1] == "months":
    sys.argv.pop(1)
    from kalshi_toolbox.agent.months import main
elif sys.argv[1] == "revisions":
    sys.argv.pop(1)
    from kalshi_toolbox.agent.revisions import main
else:
    from kalshi_toolbox.cli import main
try:
    raise SystemExit(main())
finally:
    assert 'kalshi_toolbox.clients.kalshi_client' not in sys.modules
    assert 'kalshi_toolbox.config.settings' not in sys.modules
"""


def inspect(root: Path, file: Path, expected: dict[str, str]) -> dict:
    args = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-c",
        DRIVER,
        str(root),
        "checkup",
        "--database",
        file.name,
        "--explain",
    ]

    def run(*extra):
        result = subprocess.run(
            [*args, *extra],
            cwd=root,
            capture_output=True,
            timeout=12,
            env=dict(PATH=os.defpath, HOME=str(root)),
            encoding="utf8",
        )
        if result.returncode != int(bool(expected)) or result.stderr:
            raise ValueError("Unexpected checkup status. Review the pinned CLI.")
        return result.stdout.strip()

    raw = file.read_bytes()
    report = json.loads(run("--json"))
    text = run()
    if report != dict(
        scope="local_receipts",
        coverage_verified=False,
        review_required=bool(expected),
        issues=list(expected),
        reasons=expected,
    ):
        raise ValueError("The receipt diagnostic changed")
    if (
        raw != file.read_bytes()
        or file.name in text
        or "SAMPLE-" in text
        or "FICTION" in text
    ):
        raise ValueError("Unexpected fixture change or identifier in output")
    return dict(
        file=file.name,
        sha256=hashlib.sha256(raw).hexdigest(),
        sqlite=base64.b64encode(raw).decode(),
        report=report,
        text=text,
    )


JOURNAL_DRIVER = r"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile

root=Path.cwd()
sys.path.insert(0,str(root))
work=root/"samples"
tempfile.tempdir=str(work)

def protect(event,args):
    if event.startswith("socket.") or event in ("subprocess.Popen","os.system"):
        raise AssertionError("No outside calls allowed")
    if event=="open" and isinstance(args[0],str):
        path=Path(args[0]).resolve()
        if path.name==".env" or (
            args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT) and not path.is_relative_to(work)
        ):
            raise AssertionError("Unexpected local access")
sys.addaudithook(protect)

from kalshi_toolbox.agent import journal_check
from kalshi_toolbox.agent.journal_examples import example, overlap_example, restore_example
from kalshi_toolbox.agent.request_index import index_path
from kalshi_toolbox.utils.records import read_records

expected={"timeout":"pending","accepted":"no_receipt","partial":"matched","lost":"conflict"}
assert list(expected)==list(journal_check.EXAMPLES)
pairs=sys.argv[1]=="pairs"
if pairs:
    expected={"rollback":"restore_short","restored":"restore_matched","duplicate":"shared_ids",
              "shared":"shared_market","separate":"no_overlap"}
    assert list(expected)==list(journal_check.RESTORES+journal_check.OVERLAPS)

def labels(path):
    # Export only small aliases for the two known fictional records.
    return [dict(
        request={"sample-request":1,"second-request":2}[r["client_order_id"]],
        order={"sample-order":1,"second-order":2}[r["order_id"]],
        market={"EXAMPLE":1,"OTHER":2}[r["ticker"]],
    ) for r in read_records(path)]

assert not any(s.startswith(("kalshi_toolbox.config","kalshi_toolbox.clients")) for s in sys.modules)
result={}
for name,code in expected.items():
    with redirect_stdout(io.StringIO()) as out:
        rc=journal_check.main(["--example",name])
    report=json.loads(out.getvalue())
    assert report==dict(scope="fictional_example",example=name,code=code,
        message=journal_check.MESSAGES[code],review_required=code not in ("matched","restore_matched","no_overlap"))
    assert rc==int(report["review_required"])
    if pairs:
        restoring=name in journal_check.RESTORES
        source=restore_example if restoring else overlap_example
        compare=journal_check.check_restore if restoring else journal_check.check_overlap
        with source(name) as (left,right):
            checks=[journal_check.check_copy(p) for p in (left,right)]
            assert checks==["matched","matched"] and compare(left,right)==code
            result[name]=dict(report=report,checks=checks,left=labels(left),right=labels(right))
        continue
    with example(name) as path:
        assert journal_check.check_copy(path)==code
        rows=read_records(path)
        assert len(rows)==int(name!="lost")
        row=rows[0] if rows else {}
        receipt=row.get("terminal_receipt",{})
        limit=row.get("requested_price",row.get("price"))
        facts=dict(
            journal=path.exists(),index=index_path(path).exists(),acknowledged=bool(row.get("order_id")),
            requested=row.get("original_count",row.get("count")),limitCents=round(limit*100) if limit else None,
            filled=row.get("count") if receipt else None,fillCents=round(row["price"]*100) if receipt else None,
            remainderCanceled=receipt.get("status")=="canceled",
        )
        result[name]=dict(report=report,facts=facts)
assert not list(work.iterdir())
print(json.dumps(result))
"""


def journals(root: Path, *, pairs: bool = False) -> dict:
    (root / "samples").mkdir(mode=0o700)
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", JOURNAL_DRIVER, "pairs" if pairs else "single"],
        cwd=root,
        env=dict(PATH=os.defpath, HOME=str(root)),
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    if result.stderr or any(token in result.stdout for token in (
        "sample-request", "sample-order", "second-request", "second-order",
        "client_order_id", "rationale", str(root)
    )):
        raise ValueError("Unexpected content in fictional diagnostics")
    return dict(revision=REVISION, examples=json.loads(result.stdout))


def cost_example(root: Path) -> dict:
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", DRIVER, str(root), "costs", "--demo", "--json"],
        cwd=root, capture_output=True, timeout=12,
        env=dict(PATH=os.defpath, HOME=str(root)),
    )
    # Check the entire known demo before exporting any fields.
    digest = hashlib.sha256(result.stdout.replace(b"\r\n", b"\n")).hexdigest()
    if result.returncode or result.stderr or digest != (
        "cf68ee24595ef37c1210ec7884e74429fd6e9e53f51fbae041f446ffcfd7b2ec"
    ):
        raise ValueError("Review the fictional cost report before regenerating the guide")
    return dict(revision=REVISION, report=json.loads(result.stdout))


def quarter_example(root: Path) -> dict:
    """Allow only the reviewed, invented CLI outputs. No private files or paths."""
    cases = [
        ("correction", "--demo", 1, "78f186bac1c2f53e46ac72358d9cd2c438329ebea2a20a2c977baca1751ff512"),
        ("matched", "--demo", 0, "6aaf495bcd4284d73e0659cd713c0e10faf70d8ddaadfcfbc96f41ea00574b94"),
        ("missing", "--demo-missing", 2, "e54aeee0de7aead82cd6b5a08cfe9088ea879fd3a87604c6a8aa6a0da6a49a2b"),
        ("conflict", "--demo-conflict", 2, "555e4d15752de832292df07e634a28176b0a4e9cf3f708350dab4af65666f5ef"),
    ]
    examples = {}
    for key, flag, code, expected in cases:
        module = "revisions" if key == "correction" else "months"
        run = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", DRIVER, str(root), module, flag, "--json"],
            cwd=root, capture_output=True, timeout=12,
            env=dict(PATH=os.defpath, HOME=str(root)),
        )
        digest = hashlib.sha256(run.stdout.replace(b"\r\n", b"\n")).hexdigest()
        if run.returncode != code or run.stderr or digest != expected:
            raise ValueError("Review the fictional monthly statements before updating the site")
        examples[key] = json.loads(run.stdout)
    path = _curve(_quarter_records(root), examples["correction"])
    return dict(revision=REVISION, path=path, **examples)


QUARTER_GROUPS = {
    "ledger": "6815dab2b7361f944bed144cbc164ad8265d87a6b3ca4a7d6e1dddcd03533137",
    "corrected": "c27c49379392089453affe24722fedcf5ec9502aa1122c06123154264778f6d0",
    "matched": "c859e570168bc9935df1298b6f7e405ed51847dfcdc387f7894e6a1b4433d04c",
    "conflict": "d4977909c9b21c84a4f0094027fe0e7b031e5cebaaeee99af25f1f740bb85f4e",
}
QUARTER_NOTES = """KalshiBot  /  Fictional records  /  Q1 2032 UTC
=================================================

Use a new empty folder for these examples. The files contain invented records.
No credentials, account connection or real trades are involved. Never mix
these files with your own records. Keep any real statements private.

Read each JSONL file as one JSON object per line. Start with the ledger
folder. A deposit changes the balance and a settlement affects the result,
even though February has no new fills.

The corrected folder changes one January mark from $0.80 to $0.90.
The other three folders are alternative copies of the fill receipts.

  matched   Both February replies contain empty fill lists and end cursors.
  missing   The February file is absent. The ledger alone cannot replace it.
  conflict  One request label links two orders in January and March.

Compare matched/2032-02.jsonl with missing, then compare the two March files.
The receipt checker can only check supplied records. A match cannot establish
source completeness, executable marks or the owner of any order.

To check the files below, use the pinned Python package from the site.
In a terminal, enter the extracted folder containing this README. Use the
Python interpreter from the environment with the package installed.

{commands}

The matched case exits with code 0. The two withheld cases exit with code 2.
Look for receipt_input for missing and receipt_identity for conflict.
No partial monthly statement should appear for either case.

Can a winning month hide a loss? Run both checks on the same invented files.

python -B -m kalshi_toolbox.agent.months --directory ledger --receipts matched --start 2032-03 --end 2032-03 --local-totals --json

python -B -m kalshi_toolbox.agent.months --directory ledger --receipts matched --plan-file q1-plan.json --local-totals --json

March gained $1.45. The full quarter lost $3.65. Both sets of receipts match.
The second command uses the scope, start and end in q1-plan.json. It rejects
date overrides, an alias mismatch or a missing month. Compare the plan to an
independent record of the intended account and dates. A copied alias cannot
establish who owns an account. Both reports keep coverage_verified false.

Then compare the original and corrected versions against the same receipts.

python -B -m kalshi_toolbox.agent.revisions --before ledger matched --after corrected matched --start 2032-01 --end 2032-03 --local-totals --json

Exit 1 means the inputs changed. Compare quarterly profit and drawdown.
Exit 0 means unchanged input text. Exit 2 withholds the comparison.

Source https://github.com/ryanfrigo/kalshi-ai-trading-bot/tree/{revision}
"""


def _index_path(ledgers: dict[str, str]) -> dict[str, Fraction]:
    """Rebase the reviewed fictional account to $100, neutralizing transfers exactly."""
    points = {}
    units = Fraction(100)
    previous = None
    for data in ledgers.values():
        for line in data.splitlines():
            row = json.loads(line)
            if row["type"] != "checkpoint" or row["at"] in points:
                continue  # Adjacent months share a boundary.
            marks = sum(abs(Fraction(p["position_fp"])) * Fraction(p["mark_dollars"])
                        for p in row["positions"].values())
            equity = Fraction(row["cash"]) + marks
            if previous is not None:
                units *= equity / previous
            points[row["at"]] = units
            previous = equity + Fraction((row["flow_after"] or {}).get("amount", "0"))
    return points


def _curve(groups: dict, comparison: dict) -> list[dict]:
    before = _index_path(groups["ledger"])
    after = _index_path(groups["corrected"])
    if list(before) != list(after) or len(before) != 92:
        raise ValueError("Review the quarter boundaries")
    for label, path in (("before", before), ("after", after)):
        peak = drop = 0
        for level in path.values():
            peak = max(peak, level)
            drop = max(drop, 100 * (1 - level / peak))
        for metric, actual in (("max_observed_drawdown_pct", drop),
                               ("time_weighted_return_pct", level - 100)):
            if f"{float(actual):.6f}" != comparison["totals"][metric][label]:
                raise ValueError("The index disagrees with the monthly report")
    # Show equally spaced observations where the index moved, plus both boundaries.
    path = []
    previous = None
    for at, value in before.items():
        pair = value, after[at]
        if pair != previous or at == next(reversed(before)):
            path.append(dict(date=at[:10], before=round(float(value), 8),
                             after=round(float(after[at]), 8)))
        previous = pair
    return path


def _quarter_records(root: Path) -> dict:
    """Package only the reviewed example bytes. Never include files found on disk."""
    payload = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", DRIVER, str(root), "fictional_files"],
        cwd=root, capture_output=True, timeout=12, check=True,
        env=dict(PATH=os.defpath, HOME=str(root)),
    )
    groups = json.loads(payload.stdout)
    months = ["2032-01", "2032-02", "2032-03"]
    if payload.stderr or list(groups) != list(QUARTER_GROUPS):
        raise ValueError("Unexpected record groups")
    for name, digest in QUARTER_GROUPS.items():
        group = groups[name]
        raw = "".join(group.values()).encode()
        if list(group) != months or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Review fictional record bytes before changing the exercise")
    return groups


def quarter_files(root: Path) -> dict:
    files = {}
    for name, group in _quarter_records(root).items():
        for month, body in group.items():
            if not body.endswith("\n") or any(
                json.loads(line)["scope"] != "fiction" for line in body.splitlines()
            ):
                raise ValueError("Unexpected example scope")
            files[f"{name}/{month}.jsonl"] = body.encode()
            if name == "matched" and month != "2032-02":
                files[f"missing/{month}.jsonl"] = body.encode()
    commands = "\n\n".join(
        "python -B -m kalshi_toolbox.agent.months --directory ledger --receipts "
        + group + " --start 2032-01 --end 2032-03 --local-totals --json"
        for group in ("matched", "missing", "conflict")
    )
    files["q1-plan.json"] = b'{"scope":"fiction","start":"2032-01","end":"2032-03"}\n'
    files["README.txt"] = QUARTER_NOTES.format(commands=commands, revision=REVISION).encode()
    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        for name, body in sorted(files.items()):
            info = ZipInfo("fictional-quarter/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, body, ZIP_DEFLATED, 9)
    data = out.getvalue()
    return dict(revision=REVISION, sha256=hashlib.sha256(data).hexdigest(),
                archive=base64.b64encode(data).decode("ascii"))


def generate(repo: Path, *, journal: bool = False, costs: bool = False,
             pairs: bool = False, quarter: bool = False, records: bool = False) -> dict:
    archive = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), "archive", "--format=tar", REVISION, "kalshi_toolbox"],
        check=True,
        capture_output=True,
        timeout=25,
    )
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as source:
            for entry in source:
                if entry.isfile() and entry.name.endswith(".py"):
                    source.extract(entry, path=root, filter="data")
        if journal or pairs:
            return journals(root, pairs=pairs)
        if costs:
            return cost_example(root)
        if quarter:
            return quarter_example(root)
        if records:
            return quarter_files(root)
        agent = root / "kalshi_toolbox" / "agent"
        issues = messages(agent / "checkup.py", "REVIEW") | messages(
            agent / "receipt_check.py", "REVIEW"
        )
        reasons = messages(agent / "receipt_check.py", "REASONS")
        examples = {}
        for key, expected in CHECKS.items():
            file = root / (key + "-sample.db")
            with file.open("xb") as stream:
                stream.write(synthetic_copy(key))
            examples[key] = inspect(root, file, expected)
        return dict(
            revision=REVISION, issues=issues, reasons=reasons, examples=examples
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Local clone of the public toolkit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--costs", action="store_true", help="Generate the fictional meter comparison")
    group.add_argument("--journal", action="store_true", help="Generate the four fictional journal examples")
    group.add_argument("--pairs", action="store_true", help="Generate five fictional journal comparisons")
    group.add_argument("--quarter", action="store_true", help="Generate three fictional account checks")
    group.add_argument("--quarter-files", action="store_true", help="Package fictional source files for the checks and correction")
    args = parser.parse_args()
    bundle = generate(args.repo, journal=args.journal, costs=args.costs, pairs=args.pairs,
                      quarter=args.quarter, records=args.quarter_files)
    print(json.dumps(bundle, indent=2, ensure_ascii=False))
