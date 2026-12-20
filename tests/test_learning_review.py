"""Both entry points must verify past labels before making a recommendation."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import journal, learnings
from kalshi_toolbox.agent.settle import settlement_pnl
from kalshi_toolbox.utils.records import RecordError
from tests.test_cli_learnings_policy import FakeKalshi, _loser_journal, _losers, _raw

HIDDEN = "HIDDEN-MARKET"
LOG = Path(journal.DEFAULT_JOURNAL_PATH)
SAVED = Path(learnings.DEFAULT_LEARNINGS_PATH)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _input(case):
    raw = _losers(6)
    decisions = _loser_journal(6)
    decisions[0].update(ticker=HIDDEN, category=HIDDEN)
    raw[0].update(ticker=HIDDEN)
    labeled, n = learnings.reconcile_outcomes(decisions, [settlement_pnl(r) for r in raw])
    assert n == 6
    # Keep five clean unlabeled rows, enough for the rules in isolation.
    decisions[0] = labeled[0]
    if case == "fees":
        raw[0]["fee_cost"] = "0.01"
    elif case == "winner":
        raw[0] = _raw(HIDDEN)
    elif case == "missing":
        raw.pop(0)
    elif case == "older":
        raw = raw[1:] + [_raw(f"EXAMPLE-{i}") for i in range(295)] + raw[:1]
    elif case == "settled_time":
        raw[0]["settled_time"] = "2026-10-03T00:00:00Z"
    elif case == "legacy":
        decisions[0]["outcome"].pop("pnl_source")
    elif case == "manual":
        decisions[0]["outcome"] = None
        raw[0].update(no_count_fp="20", no_total_cost_dollars="18")
    elif case == "unrelated":
        raw.append(_raw("OTHER"))
    else:
        raise AssertionError
    journal.write_journal(decisions)
    return raw


def _read(surface, raw, dry, capsys):
    client = FakeKalshi(raw, page=150)
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=client):
        if surface == "cli":
            cli.cmd_learnings(argparse.Namespace(dry=dry, json=True))
            report = json.loads(capsys.readouterr().out)
        else:
            from kalshi_toolbox import mcp_server

            report = asyncio.run(mcp_server.learnings(dry=dry))
    assert client.closed == 1
    return report


@pytest.mark.parametrize(
    "case", ["fees", "winner", "missing", "older", "settled_time", "legacy", "manual"]
)
@pytest.mark.parametrize("surface", ["cli", "mcp"])
@pytest.mark.parametrize("dry", [True, False])
def test_unverified_coverage_blocks_the_entire_batch(case, surface, dry, capsys):
    raw = _input(case)
    original = LOG.read_bytes()
    with patch.object(learnings, "flag_rules", wraps=learnings.flag_rules) as flag:
        result = _read(surface, raw, dry, capsys)
    flag.assert_not_called()
    assert result["dry"] is dry
    assert result["review_required"] is True
    assert result["reconciled"] == 0
    assert result["unassigned_settlements"] == int(case == "manual")
    assert result["unverified_outcomes"] == int(case != "manual")
    assert result["settled_total"] is None
    assert result["calibration"] == [] and result["edges"] == {}
    assert not result["candidates"] and not result["new_learnings"]
    assert "withheld" in result["reason"].lower()
    assert HIDDEN not in json.dumps(result)
    assert LOG.read_bytes() == original and not SAVED.exists()


@pytest.mark.parametrize("surface", ["cli", "mcp"])
def test_other_account_activity_is_not_a_journal_candidate(surface, capsys):
    raw = _input("unrelated")
    preview = _read(surface, raw, True, capsys)
    assert not SAVED.exists()
    assert preview["review_required"] is False
    assert preview["settled_total"] == 6 and preview["reconciled"] == 5
    assert "OTHER" not in json.dumps(preview)
    saved = _read(surface, raw, False, capsys)
    assert preview["new_learnings"] == saved["new_learnings"]
    again = _read(surface, raw, False, capsys)
    assert again["candidates"] and not again["new_learnings"]


@pytest.mark.parametrize("surface", ["cli", "mcp"])
@pytest.mark.parametrize("dry", [True, False])
def test_damaged_candidate_history_stops_before_journal_write(surface, dry, capsys):
    raw = _input("unrelated")
    original = LOG.read_bytes()
    bad = b'{"kind":"' + HIDDEN.encode()
    SAVED.write_bytes(bad)
    with pytest.raises(RecordError if surface == "cli" else RuntimeError) as exc:
        _read(surface, raw, dry, capsys)
    assert HIDDEN not in str(exc.value)
    assert LOG.read_bytes() == original and SAVED.read_bytes() == bad


def test_human_output_never_reports_a_success_or_identifiers_on_a_hold(capsys):
    client = FakeKalshi(_input("winner"))
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=client):
        cli.cmd_learnings(argparse.Namespace(dry=False, json=False))
    out = capsys.readouterr().out
    assert "withheld" in out.lower() and "recent" in out.lower()
    assert "Appended" not in out and "none flagged" not in out and HIDDEN not in out


def test_cli_read_error_is_sanitized(capsys, monkeypatch):
    client = FakeKalshi(error=OSError(HIDDEN))
    monkeypatch.setattr(sys, "argv", ["kalshi-bot", "learnings", "--json"])
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=client):
        with pytest.raises(SystemExit) as error:
            cli.main()
    capture = capsys.readouterr()
    assert error.value.code == 1 and client.closed == 1
    assert not capture.out and "check" in capture.err.lower() and HIDDEN not in capture.err


@pytest.mark.parametrize("as_json", [True, False])
def test_cli_returns_nonzero_for_a_withheld_review(capsys, monkeypatch, as_json):
    client = FakeKalshi(_input("older"))
    args = ["kalshi-bot", "learnings", "--dry"] + (["--json"] if as_json else [])
    monkeypatch.setattr(sys, "argv", args)
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=client):
        with pytest.raises(SystemExit) as error:
            cli.main()
    capture = capsys.readouterr()
    assert error.value.code == 1 and client.closed == 1 and not capture.err
    assert "withheld" in capture.out.lower()
    if as_json:
        assert json.loads(capture.out)["review_required"] is True


def test_cli_clean_preview_still_exits_successfully(capsys, monkeypatch):
    client = FakeKalshi(_input("unrelated"))
    monkeypatch.setattr(sys, "argv", ["kalshi-bot", "learnings", "--dry", "--json"])
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=client):
        cli.main()
    result = json.loads(capsys.readouterr().out)
    assert not result["review_required"] and result["new_learnings"]
    assert client.closed == 1 and not SAVED.exists()


def test_concurrent_journal_change_stops_suggestions(capsys):
    raw = _input("unrelated")
    original_write = journal.write_journal

    def changed(rows, **kwargs):
        original_write(rows, **kwargs)
        original_write([*rows, dict(_loser_journal(1)[0], ticker="EXTRA", order_id="extra")])

    with patch.object(journal, "write_journal", side_effect=changed):
        with pytest.raises(RecordError, match="changed"):
            _read("cli", raw, False, capsys)
    assert not SAVED.exists() and len(journal.load_journal(strict=True)) == 7


def test_retry_after_interrupted_append_deduplicates_and_preserves_the_journal(capsys):
    raw = _input("unrelated")
    append = learnings.append_learnings

    def interrupted(rows):
        append(rows)
        raise OSError(HIDDEN)

    with patch.object(learnings, "append_learnings", side_effect=interrupted):
        with pytest.raises(RuntimeError) as error:
            _read("mcp", raw, False, capsys)
    assert HIDDEN not in str(error.value)
    before = LOG.read_bytes(), SAVED.read_bytes()
    again = _read("cli", raw, False, capsys)
    assert again["reconciled"] == 0 and again["candidates"] and not again["new_learnings"]
    assert before == (LOG.read_bytes(), SAVED.read_bytes())
