"""Interrupt simulated acknowledgements from disposable, account-free clients."""

import json

import pytest

from kalshi_toolbox.agent.journal import load_journal, make_decision_record
from tests.test_agent_toolbelt import _FillClient, _submit


def _change(rows, change):
    first, pending = rows
    if change == "remove":
        return [pending]
    if change == "swap":
        return [pending, first]
    if change == "number":
        first["count"] = float(first["count"])
    elif change == "replace":
        first["ticker"] = "SAMPLE-2"
    elif change == "same_market":
        rows.append(make_decision_record(pending["ticker"], "yes", 1, 0.5, order_id="another"))
    elif change == "same_market_lower":
        rows.append(
            make_decision_record(pending["ticker"].lower(), "no", 1, 0.2, order_id="another")
        )
    elif change == "other_pending":
        rows.append({**pending, "ticker": "OTHER", "client_order_id": "uncertain"})
    elif change == "invalid_extra":
        rows.append(make_decision_record("BROKEN RECORD", "no", 1, 0.2, order_id="another"))
    elif change == "bad_extra":
        rows.append({"order_id": "unknown", "rationale": "PRIVATE TEXT"})
    elif change == "prepend":
        rows.insert(0, make_decision_record("EXTRA", "no", 1, 0.2, order_id="other"))
    else:
        raise AssertionError
    return rows


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize(
    "change",
    [
        "remove",
        "swap",
        "number",
        "replace",
        "same_market",
        "same_market_lower",
        "other_pending",
        "invalid_extra",
        "bad_extra",
        "prepend",
    ],
)
async def test_changed_journal_cannot_release_an_inflight_request(tmp_path, action, change):
    path = tmp_path / "j.jsonl"
    assert (await _submit("buy", _FillClient({"order_id": "prior"}), tmp_path))["ok"]
    changed = []

    class OtherWriter(_FillClient):
        async def place_order(self, **kw):
            rows = load_journal(str(path), strict=True)
            assert rows[-1]["status"] == "pending"
            modified = _change(rows, change)
            path.write_text("".join(json.dumps(row) + "\n" for row in modified))
            changed.append(path.read_bytes())
            return await super().place_order(**kw)

    fake = OtherWriter({"order_id": "ack"})
    result = await _submit(action, fake, tmp_path)
    assert not result["ok"] and result["reason"] == "outcome_unknown"
    assert len(fake.placed) == 1 and "PRIVATE" not in str(result)
    assert changed == [path.read_bytes()]
    replay = _FillClient({"order_id": "forbidden"})
    after = await _submit(action, replay, tmp_path)
    assert not after["ok"] and after["reason"] == "pending_order"
    assert not replay.placed and changed == [path.read_bytes()]
