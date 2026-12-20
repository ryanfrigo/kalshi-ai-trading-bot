"""A failed exit journal write must revoke all siblings, even after a commit."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderBlocked
from kalshi_toolbox.config import trading_mode
from kalshi_toolbox.jobs.execute import PENDING_EXIT_PREFIX, place_sell_limit_order
from tests import test_execute_sell_paths as examples
from tests import test_exit_outcome_unknown as exits


@pytest.mark.parametrize("origin", ["exchange", "client", "mode"])
@pytest.mark.parametrize(
    "save",
    ["false", "none", "number", "error", "cancel", "committed_error", "committed_cancel", "ok"],
)
async def test_exit_refusal_requires_a_confirmed_commit_for_sibling_writes(
    tmp_path, monkeypatch, origin, save
):
    settings = SimpleNamespace(live_trading_enabled=True, paper_trading_mode=False)
    monkeypatch.setattr(trading_mode, "settings", SimpleNamespace(trading=settings))
    db = await exits._db(tmp_path)
    (pos,) = await db.get_open_live_positions()
    rejection = (
        KalshiAPIError("simulated refusal", status_code=400)
        if origin == "exchange"
        else KalshiOrderBlocked("simulated veto")
    )
    market = exits.Exchange(place_error=rejection)
    begin, finish = db.begin_exit, db.finish_exit
    committed = save.startswith("committed_") or save == "ok"

    async def claim(*args):
        assert await begin(*args)
        if origin == "mode":
            settings.paper_trading_mode = True
        return True

    async def refusal(*args):
        if committed:
            assert await finish(*args)
        if save.endswith("cancel"):
            raise asyncio.CancelledError
        if save.endswith("error"):
            raise OSError("synthetic interrupted write")
        return {"false": False, "none": None, "number": 1, "ok": True}[save]

    db.begin_exit = AsyncMock(side_effect=claim)
    db.finish_exit = AsyncMock(side_effect=refusal)
    sibling_store, sibling_market = examples._db(), examples._client()
    released = asyncio.Event()

    async def sibling():
        await released.wait()
        return await place_sell_limit_order(
            examples._pos(market_id="OTHER"), 0.60, sibling_store, sibling_market, live=True
        )

    with trading_mode.trading_scope(True):
        task = asyncio.create_task(sibling())
        try:
            pending = place_sell_limit_order(pos, 0.60, db, market, live=True)
            if save.endswith("cancel"):
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                assert not await pending
        finally:
            # A settings change back to the original value cannot renew this run.
            settings.paper_trading_mode = False
            released.set()
            permitted = await asyncio.wait_for(task, 2)
        allowed = save == "ok" and origin != "mode"
        assert permitted is allowed
        assert trading_mode.run_blocks_write() is not allowed
        assert sibling_store.begin_exit.await_count == int(allowed)
        assert sibling_market.place_order.await_count == int(allowed)

    db.begin_exit.assert_awaited_once()
    db.finish_exit.assert_awaited_once()
    assert len(market.sent) == int(origin != "mode")
    intent = db.begin_exit.await_args.args[1]
    state, quantity, reference, _, _ = await exits._row(db)
    assert (state, quantity) == ("open", 10)
    assert reference == (None if committed else PENDING_EXIT_PREFIX + intent.client_id)
    async with aiosqlite.connect(db.db_path) as conn:
        result = await conn.execute("SELECT client_order_id, state FROM exit_receipts")
        assert await result.fetchall() == [
            (intent.client_id, "rejected" if committed else "pending")
        ]
    if not committed:
        (held,) = await db.get_open_live_positions()
        assert not await place_sell_limit_order(held, 0.60, db, market, live=True)
        assert len(market.sent) == int(origin != "mode")
