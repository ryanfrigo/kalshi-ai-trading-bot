"""Compare separate fictional receipt pages across consecutive account ledgers."""

import json

import pytest

from kalshi_toolbox.agent import activity, fill_audit, month_examples, months
from tests.test_activity_replay import fill, month
from tests.test_activity_months import save
from tests.test_months_command import PERIODS, local_args, run


def _lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def _unpack(text):
    return [json.loads(line) for line in text.splitlines()]


def _receipts(items):
    return [r for line in items if "response" in line for r in line["response"]["fills"]]


def _write(directory, texts):
    directory.mkdir()
    for name, text in texts.items():
        (directory / (name + ".jsonl")).write_text(text.replace("fiction", "PRIVATE-MARKER"))
    return directory


def _copies(root):
    return (
        _write(root / "ledger", month_examples.examples()),
        _write(root / "fill-pages", month_examples.receipt_examples()),
    )


def _args(ledger, pages):
    return [*local_args(ledger), "--receipts", str(pages)]


def _snapshot(root):
    return {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_demo_and_counterexample_differ_only_in_a_request_reference(tmp_path):
    good = run(tmp_path, "--demo", "--json")
    assert good.returncode == 0
    out = json.loads(good.stdout)
    assert out["receipts"] == "matched" and out["coverage_verified"] is False
    bad = run(tmp_path, "--demo-conflict", "--json")
    assert bad.returncode == 2 and not bad.stderr
    result = json.loads(bad.stdout)
    assert result["status"] == "withheld" and result["reason"] == "receipt_identity"
    assert "months" not in result and "totals" not in result
    correct = month_examples.receipt_examples()
    conflict = month_examples.receipt_examples(conflict=True)
    assert correct["2032-01"] == conflict["2032-01"]
    assert correct["2032-02"] == conflict["2032-02"]
    # Each active month still looks fine in isolation.
    for key in ("2032-01", "2032-03"):
        assert (
            fill_audit.compare(month_examples.examples()[key], conflict[key])["status"] == "matched"
        )
    assert not list(tmp_path.iterdir())


def test_missing_receipts_for_a_quiet_month_match_an_incomplete_export(tmp_path):
    demo = run(tmp_path, "--demo-missing", "--json")
    assert demo.returncode == 2 and not demo.stderr
    result = json.loads(demo.stdout)
    assert result["status"] == "withheld" and result["reason"] == "receipt_input"
    assert set(result) == {"status", "reason", "note"}
    assert "2032" not in demo.stdout and not list(tmp_path.iterdir())

    # The activity file still exists. Only the independent zero-fill page is gone.
    ledger, pages = _copies(tmp_path)
    (pages / "2032-02.jsonl").rename(tmp_path / "outside")
    before = _snapshot(tmp_path)
    actual = run(tmp_path, *_args(ledger, pages), "--local-totals", "--json")
    assert actual.returncode == 2 and not actual.stderr and actual.stdout == demo.stdout
    assert _snapshot(tmp_path) == before


def test_missing_example_checks_real_pairs_without_changing_the_fixtures(monkeypatch, capsys):
    original = month_examples.receipt_examples()
    expected = dict(original)
    compared = []
    check = months._paired

    def inspect(data, ledgers, pages, **kwargs):
        assert list(ledgers) == PERIODS and data["months"]["2032-02"]["fills"] == 0
        compared.append(pages)
        return check(data, ledgers, pages, **kwargs)

    monkeypatch.setattr(months, "receipt_examples", lambda **kwargs: original)
    monkeypatch.setattr(months, "_paired", inspect)
    assert months.main(["--demo-missing"]) == 2
    assert "Withheld (receipt_input)" in capsys.readouterr().out
    assert compared == [{k: expected[k] for k in ("2032-01", "2032-03")}]
    assert original == expected


def test_cli_examples_are_reproducible_redacted_and_never_modify_a_copy(tmp_path):
    ledger, pages = _copies(tmp_path)
    before = _snapshot(tmp_path)
    for name in PERIODS:
        result = run(tmp_path, "--example-receipts", name)
        assert result.returncode == 0 and not result.stderr
        assert result.stdout == month_examples.receipt_examples()[name]
    for opts in ([], ["--json"]):
        result = run(tmp_path, *_args(ledger, pages), *opts)
        assert result.returncode == 0 and not result.stderr
        assert "matched" in result.stdout and "PRIVATE-MARKER" not in result.stdout
        assert not any(c.isdigit() for c in result.stdout)
    detailed = run(tmp_path, *_args(ledger, pages), "--local-totals", "--json")
    assert detailed.returncode == 0 and "PRIVATE-MARKER" not in detailed.stdout
    report = json.loads(detailed.stdout)
    assert report["receipts"] == "matched" and report["coverage_verified"] is False
    assert report["months"]["2032-02"]["fills"] == 0 and report["totals"]["fills"] == 3
    assert report["totals"]["net_pnl_usd"] == "-3.650000"
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "wrong_month",
        "scope",
        "cursor",
        "empty",
        "fee",
        "price",
        "request",
        "uncovered",
        "freshness",
        "duplicate",
        "market",
        "partition",
        "subaccount",
        "filter",
        "amount",
        "time",
        "invalid",
        "private_error",
        "failed_fill",
        "partial_fill_reply",
        "empty_fill_reply",
        "no_precision",
    ],
)
def test_a_bad_receipt_withholds_the_whole_period_even_with_private_totals(tmp_path, change):
    ledger, pages = _copies(tmp_path)
    path = pages / "2032-03.jsonl"
    rows = _unpack(path.read_text())
    fills = _receipts(rows)
    if change == "missing":
        (pages / "2032-02.jsonl").rename(tmp_path / "absent")
    elif change == "wrong_month":
        rows = _unpack((pages / "2032-02.jsonl").read_text())
    elif change == "scope":
        for row in rows:
            row["scope"] = "OTHER"
    elif change == "cursor":
        rows[-2]["response"]["cursor"] = "PRIVATE-MARKER"
    elif change == "empty":
        for row in rows[1:-1]:
            row["response"]["fills"] = []
    elif change == "fee":
        fills[0]["fee_cost"], fills[1]["fee_cost"] = fills[1]["fee_cost"], fills[0]["fee_cost"]
    elif change == "price":
        fills[0]["yes_price_dollars"] = "0.88"
    elif change == "request":
        fills[0]["client_order_id"] = _receipts(_unpack((pages / "2032-01.jsonl").read_text()))[0][
            "client_order_id"
        ]
    elif change == "uncovered":
        gap = pages / "2032-02.jsonl"
        gap.write_text(_lines(_unpack(gap.read_text())[:1] + _unpack(gap.read_text())[2:]))
    elif change == "freshness":
        rows[-1]["trades_created_ts"] = "2031-08-01T00:00:00Z"
    elif change == "duplicate":
        rows[1]["response"]["fills"].append(fills[0])
    elif change == "market":
        fills[0]["ticker"] = "ANOTHER"
    elif change == "partition":
        rows[1]["source"] = "unknown"
    elif change == "subaccount":
        fills[0]["subaccount_number"] = 1
    elif change == "filter":
        rows[1]["query"]["ticker"] = "MASK"
    elif change == "amount":
        fills[0]["count_fp"] = "2.25"
    elif change == "time":
        fills[0]["created_time"] = "2032-03-05T12:00:00Z"
    elif change == "private_error":
        rows[1]["response"]["error"] = "PRIVATE-MARKER"
    elif change == "failed_fill":
        fills[0]["success"] = "PRIVATE-MARKER"
    elif change == "partial_fill_reply":
        fills[1]["status_code"] = 206
    elif change == "empty_fill_reply":
        fills[1]["empty_body"] = True
    elif change == "no_precision":
        fills[1].update(no_price_dollars="0.25000", no_price=25)
    path.write_text(_lines(rows) if change != "invalid" else "PRIVATE-MARKER")
    before = _snapshot(tmp_path)
    result = run(tmp_path, *_args(ledger, pages), "--local-totals", "--json")
    assert not result.stderr and result.returncode == 2
    report = json.loads(result.stdout)
    assert report["status"] == "withheld" and report["reason"].startswith("receipt")
    assert "PRIVATE-MARKER" not in result.stdout and "2032" not in result.stdout
    assert not {"months", "totals"} & report.keys()
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "args",
    [
        ["--demo", "--receipts", "PRIVATE-MARKER"],
        ["--demo-missing", "--directory", "PRIVATE-MARKER"],
        ["--demo-missing", "--demo-conflict"],
        ["--demo-missing", "--local-totals"],
        ["--example-receipts", "2032-01", "--json"],
        ["--example-receipts", "PRIVATE-MARKER"],
        ["--example-month", "2032-02", "--example-receipts", "2032-02"],
        ["--directory", "x", "--start", "2032-01", "--end", "2032-03", "--receipts", ""],
        [
            "--directory",
            "x",
            "--start",
            "2032-01",
            "--end",
            "2032-03",
            "--receipts",
            "x",
            "--receipts",
            "PRIVATE-MARKER",
        ],
    ],
)
def test_invalid_inputs_never_echo_paths_or_fall_back_to_ledger_only(tmp_path, args):
    result = run(tmp_path, *args)
    assert result.returncode == 2 and not result.stderr
    assert "withheld" in result.stdout.lower() and "PRIVATE-MARKER" not in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change,code",
    [
        ("same", None),
        ("missing", None),
        ("request", "identity"),
        ("exchange", "partition"),
    ],
)
def test_one_order_can_span_months_when_supplied_links_agree(tmp_path, change, code):
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    pages = _write(tmp_path / "pages", month_examples.receipt_examples())
    for number in [1, 2, 3]:
        rows = month(2032, number, held=None)
        path = pages / f"2032-{number:02d}.jsonl"
        records = _unpack(path.read_text().replace("PRIVATE-MARKER", "fiction"))
        if number != 2:
            fills = [
                fill(1, f"in-{number}", "open", "A", "bid", "0.50", "0.45"),
                fill(2, f"out-{number}", f"close-{number}", "A", "ask", "0.50", "0.45"),
            ]
            receipts = []
            for event in fills:
                event["at"] = rows[0]["at"][:10] + event["at"][10:]
                receipts.append(
                    dict(
                        fill_id=event["id"],
                        order_id=event["order_id"],
                        created_time=event["at"],
                        client_order_id="req-" + event["order_id"],
                        exchange_index=0,
                        subaccount_number=0,
                        ticker="A",
                        book_side=event["book_side"],
                        count_fp="0.5",
                        yes_price_dollars="0.45",
                        fee_cost="0",
                    )
                )
            if number == 3:
                if change == "missing":
                    del receipts[0]["client_order_id"]
                elif change == "request":
                    receipts[0]["client_order_id"] = "new"
                elif change == "exchange":
                    receipts[0]["exchange_index"] = 1
            records[1]["response"]["fills"] = receipts
            rows[1]["events"] = 2
            rows[1:1] = fills
        path.write_text(_lines(records))
        save(ledger, rows)
    result = run(tmp_path, *_args(ledger, pages), "--json", "--local-totals")
    report = json.loads(result.stdout)
    if code:
        assert result.returncode == 2 and report["reason"] == "receipt_" + code
        assert "totals" not in report
    else:
        assert result.returncode == 0 and report["totals"]["fills"] == 4
        assert report["receipts"] == "matched" and report["coverage_verified"] is False


def test_every_month_empty_withholds_a_receipt_claim(tmp_path):
    ledger, pages = _copies(tmp_path)
    args = ["--directory", str(ledger), "--start", "2032-02", "--end", "2032-02", "--json"]
    assert run(tmp_path, *args).returncode == 0
    held = run(tmp_path, *args, "--receipts", str(pages), "--local-totals")
    report = json.loads(held.stdout)
    assert held.returncode == 2 and report["reason"] == "receipt_empty"
    assert "totals" not in report and "months" not in report


@pytest.mark.parametrize("change", ["directory", "file", "alias", "combined", "edited", "ledger"])
def test_each_set_must_be_stable_until_the_last_check(tmp_path, monkeypatch, capsys, change):
    ledger, pages = _copies(tmp_path)
    a = pages / "2032-01.jsonl"
    alias = tmp_path / "PRIVATE-MARKER"
    if change == "directory":
        alias.symlink_to(pages, target_is_directory=True)
        pages = alias
    elif change == "file":
        a.rename(alias)
        a.symlink_to(alias)
    elif change == "alias":
        alias.hardlink_to(a)
    elif change == "combined":
        # Each file fits. Only the combined UTF-8 page set is over the limit.
        for p in pages.iterdir():
            p.write_text(" " * 12000 + p.read_text())
        size = sum(p.stat().st_size for p in pages.iterdir())
        assert size > sum(p.stat().st_size for p in ledger.iterdir())
        monkeypatch.setattr(activity, "_LIMIT", size - 1)
    else:
        match = fill_audit._match

        def change_earlier(text, records, links):
            if "2032-03-02" in records:
                target = (ledger / a.name) if change == "ledger" else a
                target.write_bytes(target.read_bytes() + b"PRIVATE-MARKER")
            return match(text, records, links)

        monkeypatch.setattr(fill_audit, "_match", change_earlier)
    assert months.main([*_args(ledger, pages), "--json", "--local-totals"]) == 2
    out, err = capsys.readouterr()
    assert not err and "PRIVATE-MARKER" not in out and "2032" not in out
    report = json.loads(out)
    reason = "receipt_range" if change == "combined" else "receipt_input"
    assert report["reason"] == ("ledger_input" if change == "ledger" else reason)
    assert "totals" not in report and "months" not in report


def test_help_and_plain_conflict_teach_recovery(tmp_path):
    text = run(tmp_path, "--help").stdout
    for word in (
        "--demo-conflict",
        "--example-receipts",
        "--receipts",
        "quiet months",
        "per directory",
    ):
        assert word in " ".join(text.split())
    held = run(tmp_path, "--demo-conflict")
    assert held.returncode == 2 and not held.stderr
    assert "request" in held.stdout and "month" in held.stdout
    assert "Net P&L" not in held.stdout and "2032" not in held.stdout
