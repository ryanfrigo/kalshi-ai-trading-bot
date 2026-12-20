"""Two independent fictional sources. No settings, API client or portfolio access."""

from copy import deepcopy
from datetime import datetime
import json

import pytest

from kalshi_toolbox.agent import activity, fill_audit as audit
from kalshi_toolbox.agent.activity_example import DEMO


def stamp(hour, day=1):
    return f"2026-01-{day:02d}T{hour:02d}:00:00Z"


def seconds(hour, day=1):
    return int(datetime.fromisoformat(stamp(hour, day)).timestamp())


def rows(source=DEMO):
    return [json.loads(line) for line in source.splitlines()]


def encode(items):
    return "".join(json.dumps(row) + "\n" for row in items)


def execution(fid, oid, ticker, side, qty, px, fee, when):
    return {
        "fill_id": fid,
        "order_id": oid,
        "ticker": ticker,
        "book_side": side,
        "count_fp": qty,
        "yes_price_dollars": px,
        "fee_cost": fee,
        "created_time": stamp(when),
        "subaccount_number": 0,
        "exchange_index": 1,
    }


def page(name, parts, cursor="", next_page=""):
    query = {"min_ts": seconds(0), "max_ts": seconds(12, 2), "limit": 2, "subaccount": 0}
    if cursor:
        query["cursor"] = cursor
    return dict(
        scope="fiction", source=name, query=query, response=dict(fills=parts, cursor=next_page)
    )


def cut(when="2026-01-01T02:00:00.001Z"):
    return dict(scope="fiction", source="cutoff", trades_created_ts=when)


def evidence():
    a = execution("f1", "o1", "RED", "bid", "1.5", "0.4", "0.010000", 1)
    b = execution("f2", "o1", "RED", "bid", "0.5", "0.41", "0.005", 1)
    c = execution("f3", "o2", "BLUE", "ask", "1", "0.5", "0.01", 2)
    d = execution("f4", "o3", "RED", "ask", "0.50", "0.56", "0.01", 16)
    return [
        cut(),
        page("historical", [c, a], next_page="next"),
        page("historical", [b], "next"),
        page("portfolio", [d, dict(c)]),
        cut(),
    ]


def check(items, reason=None, ledger=DEMO):
    report = audit.compare(ledger, encode(items))
    expected = {"status": "withheld" if reason else "matched", "coverage_verified": False}
    if reason:
        expected["reason"] = reason
    assert report == expected


def test_overlap_counts_once_and_quiets_every_private_field():
    check(evidence())


def test_balanced_ledger_is_insufficient_when_two_fees_swap():
    ledger = rows()
    ledger[1]["fee_cost"], ledger[2]["fee_cost"] = ledger[2]["fee_cost"], ledger[1]["fee_cost"]
    changed = encode(ledger)
    assert activity.review_jsonl(DEMO) == activity.review_jsonl(changed)
    check(evidence(), "fee", changed)


def test_swapping_fill_ids_retains_correct_account_totals_but_breaks_receipts():
    ledger = rows()
    ledger[1]["id"], ledger[2]["id"] = ledger[2]["id"], ledger[1]["id"]
    changed = encode(ledger)
    assert activity.review_jsonl(DEMO) == activity.review_jsonl(changed)
    check(evidence(), "quantity", changed)


def test_early_ledger_error_withholds_the_match():
    ledger = rows()
    ledger[-1]["cash"] = "24.905"
    check(evidence(), "ledger", encode(ledger))


@pytest.mark.parametrize(
    "change,issue",
    [
        (dict(order_id="different"), "identity"),
        (dict(ticker="GREEN"), "identity"),
        (dict(book_side="bid"), "direction"),
        (dict(count_fp="0.51"), "quantity"),
        (dict(yes_price_dollars="0.57"), "price"),
        (dict(fee_cost="0.010001"), "fee"),
        (dict(created_time=stamp(17)), "time"),
        (dict(fill_id="other"), "missing"),
        (dict(exchange_index=-1), "execution"),
        (dict(subaccount_number=True), "execution"),
        (dict(subaccount=1), "execution"),
        (dict(count_fp="0"), "execution"),
        (dict(fee_cost=-1), "execution"),
        (dict(outcome_side="yes"), "execution"),
        (dict(count=1), "execution"),
        (dict(count=False), "execution"),
        (dict(exchange_index=True), "execution"),
        (dict(market_ticker="GREEN"), "execution"),
        (dict(no_price_dollars="0.56"), "execution"),
        (dict(created_time=stamp(0)), "window"),
        (dict(created_time=stamp(12, 2)), "window"),
    ],
)
def test_one_changed_fill_can_veto_an_otherwise_balanced_report(change, issue):
    items = evidence()
    items[3]["response"]["fills"][0].update(change)
    check(items, issue)


@pytest.mark.parametrize("field", list(evidence()[3]["response"]["fills"][0]))
def test_all_canonical_fields_required_in_saved_evidence(field):
    items = evidence()
    del items[3]["response"]["fills"][0][field]
    check(items, "execution")


@pytest.mark.parametrize("slot", range(5))
def test_check_account_on_every_line(slot):
    items = evidence()
    items[slot]["scope"] = "other"
    check(items, "scope")


def test_cutover_does_not_change_during_capture():
    items = evidence()
    items[-1] = cut(stamp(2))
    check(items, "cutoff")
    check(items[1:], "cutoff")
    check(items[:-1], "cutoff")


@pytest.mark.parametrize(
    "key,val",
    [
        ("max_ts", seconds(12, 2) - 1),
        ("min_ts", seconds(0) - 1),
        ("min_ts", float(seconds(0))),
        ("limit", 1),
        ("limit", True),
        ("limit", 1001),
        ("subaccount", False),
        ("subaccount", 1),
        ("ticker", "RED"),
        ("order_id", "o1"),
        ("exchange_index", 1),
    ],
)
def test_verify_unfiltered_query_and_range_on_each_page(key, val):
    items = evidence()
    items[1]["query"][key] = val
    check(items, "query")


def test_cursor_chain_including_terminal_and_empty_pages():
    items = evidence()
    items.insert(2, page("historical", [], "next", "more"))
    items[3]["query"]["cursor"] = "more"
    check(items)
    for change in ("next", "", False, "invalid cursor", None):
        items[2]["response"]["cursor"] = change
        check(items, "cursor")
    check(evidence()[:2] + evidence()[3:], "cursor")
    items = evidence()
    del items[3]["response"]["cursor"]
    check(items, "cursor")


def test_correct_partition_required_for_every_fill():
    items = evidence()
    items[1]["response"]["fills"].pop(0)
    check(items, "partition")
    items = evidence()
    items[2]["response"]["fills"].append(items[3]["response"]["fills"].pop(0))
    check(items, "partition")


@pytest.mark.parametrize(
    "field,value",
    [
        ("fee_cost", "0.02"),
        ("count_fp", "0.25"),
        ("exchange_index", 2),
        ("book_side", "bid"),
        ("created_time", stamp(3)),
        ("yes_price_dollars", "0.7"),
        ("order_id", "alt"),
        ("ticker", "X"),
    ],
)
def test_overlapping_id_requires_consistent_amounts_and_identity(field, value):
    items = evidence()
    items[3]["response"]["fills"][1][field] = value
    check(items, "overlap")


def test_extra_missing_and_duplicate_on_same_endpoint():
    items = evidence()
    items[2]["response"]["fills"].clear()
    check(items, "missing")
    items = evidence()
    other = items[1]["response"]["fills"][1]
    items[2]["response"]["fills"].append(other)
    check(items, "duplicate")
    items[2]["response"]["fills"][-1] = dict(other, fill_id="another")
    check(items, "extra")


def test_short_export_and_exact_cutoff_boundary():
    items = evidence()
    history = items[1]["response"]["fills"]
    latest = items[3]["response"]["fills"]
    latest[1].update(count_fp="1.00", fee_cost="0.0100")
    # At the cutoff, the current side is authoritative.
    history.pop(0)
    items[0] = items[-1] = cut(stamp(2))
    check(items)
    all_rows = history + items[2]["response"]["fills"] + latest
    for endpoint, at in [("portfolio", stamp(0)), ("historical", stamp(13, 2))]:
        pages = [page(endpoint, all_rows[:2], next_page="n"), page(endpoint, all_rows[2:], "n")]
        check([cut(at), *pages, cut(at)])
        check([cut(at), *pages[::-1], cut(at)], "cursor")


def test_reordering_a_page_or_deprecated_side_does_not_decide_identity():
    items = evidence()
    items[1]["response"]["fills"].reverse()
    item = items[1]["response"]["fills"][0]
    item.update(
        side="yes",
        action="sell",
        outcome_side="yes",
        no_price_dollars="0.60",
        yes_price=40,
        no_price=60,
        ts=seconds(1),
        trade_id=item["fill_id"],
        is_taker=True,
    )
    check(items)


@pytest.mark.parametrize(
    "change",
    [
        dict(ts=True),
        dict(ts=seconds(2)),
        dict(is_taker=1),
        dict(yes_price=55),
        dict(no_price=45),
        dict(trade_id=""),
        dict(client_order_id=None),
        dict(error="oops"),
    ],
)
def test_conflicting_optional_values_are_not_silently_discarded(change):
    pages = evidence()
    pages[3]["response"]["fills"][0].update(change)
    check(pages, "execution")


@pytest.mark.parametrize("page,offset", [(1, 1), (2, 0), (3, 0)])
@pytest.mark.parametrize(
    "change",
    [
        {"status_code": 206},
        {"status_code": 503},
        {"status_code": 200.0},
        {"status_code": None},
        {"success": False},
        {"success": 1},
        {"success": "PRIVATE-MARKER"},
        {"empty_body": True},
        {"empty_body": 0},
    ],
)
def test_complete_page_cannot_validate_a_failed_fill(page, offset, change):
    items = evidence()
    items[page]["response"]["fills"][offset].update(change)
    check(items, "execution")


@pytest.mark.parametrize("aliases", [False, True])
@pytest.mark.parametrize(
    "price,reason",
    [("0.44", None), ("0.4400", None), ("0.44000", "execution"), ("0.440000", "execution")],
)
def test_check_both_raw_prices_before_comparing_with_a_valid_ledger(aliases, price, reason):
    items = evidence()
    row = items[3]["response"]["fills"][0]
    row.update(no_price_dollars=price, status_code=200, success=True, empty_body=False)
    if aliases:
        row.update(yes_price=56, no_price=44)
    check(items, reason)


@pytest.mark.parametrize(
    "field,alias",
    [
        ("ticker", {"market_ticker": "RED"}),
        ("book_side", {"outcome_side": "no"}),
        ("subaccount_number", {"subaccount": 0}),
        ("yes_price_dollars", {"yes_price": 56, "no_price_dollars": "0.44"}),
        ("exchange_index", {}),
        ("created_time", {"ts": seconds(16)}),
        ("created_time", {"created_time": "2026-01-01T16:00:00+00:00"}),
        ("fee_cost", {}),
        ("trade_id", {"trade_id": "trade/other"}),
        ("client_order_id", {"client_order_id": "coid:request"}),
    ],
)
def test_statement_requires_explicit_fields_utc_and_restricted_ids(field, alias):
    items = evidence()
    row = items[3]["response"]["fills"][0]
    row.pop(field, None)
    row.update(alias)
    check(items, "execution")


def test_client_references_cannot_point_to_different_orders_or_change_mid_order():
    pages = evidence()
    pages[1]["response"]["fills"][1]["client_order_id"] = "q"
    pages[2]["response"]["fills"][0]["client_order_id"] = "q"
    check(pages)
    original = deepcopy(pages)
    pages[3]["response"]["fills"][0]["client_order_id"] = "q"
    check(pages, "identity")
    original[2]["response"]["fills"][0]["client_order_id"] = "r"
    check(original, "identity")


def test_page_or_ledger_must_not_change_while_its_peer_is_open(tmp_path, monkeypatch):
    a, b = tmp_path / "ledger", tmp_path / "pages"
    a.write_text(DEMO)
    b.write_text(encode(evidence()))
    assert audit.compare_files(a, b)["status"] == "matched"
    original = audit.compare
    for victim in (a, b):

        def changed(*args):
            result = original(*args)
            new_file = tmp_path / "substitute"
            new_file.write_bytes(victim.read_bytes())
            new_file.replace(victim)
            return result

        monkeypatch.setattr(audit, "compare", changed)
        assert audit.compare_files(a, b) == {
            "status": "withheld",
            "coverage_verified": False,
            "reason": "input",
        }


@pytest.mark.parametrize(
    "fault", ["hardlink", "symlink", "large", "encoding", "missing", "directory"]
)
def test_reject_unsafe_receipts(tmp_path, fault):
    a, b = tmp_path / "ledger", tmp_path / "pages"
    a.write_text(DEMO)
    if fault in ("hardlink", "symlink"):
        src = tmp_path / "source"
        src.write_text(encode(evidence()))
        if fault == "hardlink":
            b.hardlink_to(src)
        else:
            b.symlink_to(src)
    elif fault == "large":
        b.write_text(" " * (8 * 1024 * 1024) + encode(evidence()))
    elif fault == "encoding":
        b.write_bytes(b"\x80")
    elif fault == "directory":
        b.mkdir()
    assert audit.compare_files(a, b) == {
        "status": "withheld",
        "coverage_verified": False,
        "reason": "input",
    }


def test_empty_window_cannot_verify_absence():
    first = rows()[0]
    last = dict(first, at=stamp(2))
    item = page("portfolio", [])
    item["query"]["max_ts"] = seconds(2)
    check([cut(stamp(0)), item, cut(stamp(0))], "empty", encode([first, last]))


def test_bad_json_duplicate_keys_and_nonfinite_values_are_rejected():
    full = encode(evidence())
    for bad in [
        "\n" + full,
        full + "x",
        full.replace('"scope":', '"scope": "fiction", "scope":', 1),
        full.replace('"limit": 2', '"limit": NaN'),
        "[" * 1500 + "]" * 1500,
    ]:
        assert audit.compare(DEMO, bad) == {
            "status": "withheld",
            "coverage_verified": False,
            "reason": "pages",
        }
