"""A strategy may tighten both entry checks at the final guard."""

import pytest

from kalshi_toolbox.agent.toolbelt import place_guarded_order
from tests.test_agent_toolbelt import (
    _ExposureClient, _Governor, _HAIRCUT_9599, _write_policy_full,
)


async def gated(client, folder, **changes):
    request = dict(
        ticker="T-A", side="no", count=5, price=0.50, est_prob=0.57,
        type_="market", dry=False, require_flat=True, min_net_edge_cents=5,
        journal_path=str(folder / "orders.jsonl"), policy_path=str(folder / "none.json"),
        governor=_Governor(),
    )
    return await place_guarded_order(client, **{**request, **changes})


@pytest.mark.parametrize("change", [
    {"require_flat": 0}, {"require_flat": 1}, {"require_flat": "true"}, {"require_flat": None},
    {"min_net_edge_cents": -1}, {"min_net_edge_cents": 100}, {"min_net_edge_cents": 1.0},
    {"min_net_edge_cents": "5"}, {"min_net_edge_cents": True}, {"est_prob": None},
])
async def test_invalid_requirements_fail_before_reads(tmp_path, change):
    result = await gated(object(), tmp_path, **change)
    assert result["ok"] is False
    assert not (tmp_path / "orders.jsonl").exists()


@pytest.mark.parametrize("kind", ["positions", "orders"])
@pytest.mark.parametrize("dry", [True, False])
async def test_any_same_side_exposure_on_later_pages_prevents_an_entry(tmp_path, kind, dry):
    field, row = ("market_positions", {"ticker": "T-A", "position_fp": "-0.01"}) if kind == "positions" else (
        "orders", {"ticker": "T-A", "order_id": "R1", "outcome_side": "no", "remaining_count_fp": "0.01"}
    )
    client = _ExposureClient(**{kind: {
        None: {field: [], "cursor": "next"}, "next": {field: [row]},
    }})
    refused = await gated(client, tmp_path, dry=dry)
    assert refused["ok"] is False and refused["reason"] == "existing_exposure"
    assert not client.placed and not (tmp_path / "orders.jsonl").exists()
    assert (await gated(client, tmp_path, dry=True, require_flat=False))["ok"]


@pytest.mark.parametrize("dry", [True, False])
@pytest.mark.parametrize("override", [True, False])
async def test_one_contract_fee_and_exact_floor_apply_even_to_larger_requests(tmp_path, dry, override):
    client = _ExposureClient()
    # Five contracts at 50c use a 9c fee estimate. A single fill can cost 2c.
    # Rounding 56.9999% up to 57% would also incorrectly allow this.
    for prob in (0.568, 0.569999):
        result = await gated(client, tmp_path, dry=dry, est_prob=prob, override_policy=override)
        assert result["ok"] is False and result["reason"] == "edge_below_minimum"
    assert not client.placed and not (tmp_path / "orders.jsonl").exists()
    passed = await gated(client, tmp_path, dry=dry, override_policy=override)
    assert passed["ok"] and passed["count"] == 5
    assert len(client.placed) == int(not dry)


async def test_haircut_keeps_raw_edge_positive_but_erases_required_margin(tmp_path):
    client = _ExposureClient()
    policy = _write_policy_full(tmp_path, haircuts=[_HAIRCUT_9599])
    terms = dict(policy_path=policy, est_prob=0.97, price=0.66)
    result = await gated(client, tmp_path, **terms)
    assert result["ok"] is False and result["reason"] == "edge_below_minimum"
    assert not client.placed and not (tmp_path / "orders.jsonl").exists()
    allowed = await gated(client, tmp_path, dry=True, min_net_edge_cents=4, **terms)
    assert allowed["ok"] and allowed["policy_note"]["est_prob_shrunk_to"] == 0.72


async def test_zero_is_an_explicit_break_even_check(tmp_path):
    client = _ExposureClient()
    below = await gated(client, tmp_path, min_net_edge_cents=0, est_prob=0.51)
    assert not below["ok"] and not client.placed
    assert (await gated(client, tmp_path, min_net_edge_cents=0, est_prob=0.52))["ok"]

async def test_calibration_cannot_increase_an_estimate_to_clear_the_floor(tmp_path):
    client = _ExposureClient()
    target = {"band": "[0.50,0.60)", "lo": 0.50, "hi": 0.60, "shrink_to": 0.59}
    policy = _write_policy_full(tmp_path, haircuts=[target])
    result = await gated(client, tmp_path, policy_path=policy, est_prob=0.56)
    assert result["ok"] is False and result["reason"] == "edge_below_minimum"
    assert not client.placed
