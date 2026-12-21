"""Save only validated, private account observations."""
import json
import os

import pytest

from kalshi_toolbox.data.collector import append_snapshot, build_snapshot, snapshot_account


BALANCE = {"balance": 700, "portfolio_value": 12, "portfolio_value_dollars": "0.1210"}
HOLDING = {"ticker": "DEMO", "position_fp": "-0.01", "market_exposure_dollars": "0.003001"}


def page(*rows, cursor=""):
    return {"market_positions": list(rows), "cursor": cursor}


class Fake:
    def __init__(self, pages, balance=BALANCE):
        self.pages = list(pages)
        self.cursors = []
        self.balance = balance

    async def get_balance(self):
        return self.balance

    async def _make_authenticated_request(self, method, endpoint, params):
        assert method == "GET"
        return await self.get_positions(params["limit"], params.get("cursor"))

    async def get_positions(self, limit, cursor):
        assert limit == 200
        self.cursors.append(cursor)
        return self.pages.pop(0)


@pytest.mark.parametrize("bad", [
    {}, {"balance": 30}, {"balance": 0, "portfolio_value": True},
    {**BALANCE, "portfolio_value": 13}, {**BALANCE, "success": False},
])
async def test_no_partial_balance_before_or_after_a_trade(tmp_path, bad):
    client = Fake([page(HOLDING)], bad)
    path = tmp_path / "records"
    with pytest.raises(ValueError):
        await snapshot_account(client, "open", path=path)
    assert not path.exists() and not client.cursors


@pytest.mark.parametrize("bad", [
    {}, {"market_positions": []}, page(cursor="again"), page(cursor=None),
    page(HOLDING), page(None), page({"ticker": "OTHER"}),
    page({"ticker": "OTHER", "position_fp": "0.001"}),
    page({"ticker": "OTHER", "position_fp": "2", "position": 3}),
    page({"ticker": "OTHER", "position_fp": "1", "total_traded_dollars": "nan"}),
    {**page(), "error": "omit this"},
])
async def test_no_partial_snapshot_after_a_later_failure(tmp_path, bad):
    client = Fake([page(HOLDING, cursor="again"), bad])
    path = tmp_path / "records"
    path.write_bytes(b'{"old":true}\n')
    with pytest.raises((ValueError, RuntimeError)) as exc:
        await snapshot_account(client, "close", path=path)
    assert client.cursors == [None, "again"]
    assert "omit this" not in str(exc.value)
    assert path.read_bytes() == b'{"old":true}\n'


async def test_fractional_holding_and_both_balance_units_survive_the_file(tmp_path):
    path = tmp_path / "records"
    client = Fake([page(cursor="next"), page(HOLDING)])
    snap = await snapshot_account(client, "open", path=path, meta={"live": False})
    assert snap["position_value_dollars"] == 0.121
    assert snap["equity_cents"] == 712 and snap["equity_dollars"] == 7.121
    assert snap["n_positions"] == 1
    row, = snap["positions"]
    assert row["side"] == "NO" and row["count"] == 0.01
    assert row["traded_dollars"] is row["realized_pnl_dollars"] is None
    assert row["exposure_dollars"] == 0.003001
    assert json.loads(path.read_text()) == snap
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0


def test_a_partial_page_is_never_a_complete_input():
    with pytest.raises(ValueError):
        build_snapshot(BALANCE, page(HOLDING, cursor="more"), "daily", "test")


def test_a_new_snapshot_preserves_prior_bytes_and_has_one_line(tmp_path):
    path = tmp_path / "records"
    prior = b'{ "earlier":  5 }\n'
    path.write_bytes(prior)
    path.chmod(0o600)
    append_snapshot({"note": "line1\nline2"}, path)
    assert path.read_bytes().startswith(prior)
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), object()])
def test_unserializable_metadata_does_not_create_a_file(tmp_path, bad):
    with pytest.raises((ValueError, TypeError)):
        append_snapshot({"value": bad}, tmp_path / "records")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "incomplete", "broken"])
def test_no_append_to_a_link_or_interrupted_record(tmp_path, kind):
    target = tmp_path / "target"
    path = tmp_path / "records"
    if kind != "broken":
        target.write_bytes(b'{"demo":1}\n')
    if kind == "incomplete":
        path.write_bytes(b'{"broken":')
        path.chmod(0o600)
    elif kind == "hardlink":
        path.hardlink_to(target)
    else:
        path.symlink_to(target)
    with pytest.raises((OSError, ValueError)):
        append_snapshot({"next": 2}, path)
    if kind == "incomplete":
        assert path.read_bytes() == b'{"broken":'
    if kind == "broken":
        assert not target.exists()
    else:
        assert target.read_bytes() == b'{"demo":1}\n'


def test_daily_records_follow_the_runtime_and_leave_legacy_history_alone(tmp_path, monkeypatch):
    active = tmp_path / "active"
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(active))
    legacy = tmp_path / "data" / "backtest" / "snapshots.jsonl"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b'{"other":2}\n')
    for folder in (tmp_path, tmp_path / "elsewhere"):
        folder.mkdir(exist_ok=True)
        monkeypatch.chdir(folder)
        append_snapshot({"tag": "daily"})
    assert legacy.read_bytes() == b'{"other":2}\n'
    assert len((active / "snapshots.jsonl").read_text().splitlines()) == 2
    assert not (tmp_path / "elsewhere" / "data").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_do_not_append_to_a_shared_file(tmp_path):
    path = tmp_path / "shared"
    path.write_bytes(b'{"prior":"data"}\n')
    path.chmod(0o644)
    with pytest.raises(ValueError, match="permissions"):
        append_snapshot({"next": "private"}, path)
    assert path.read_bytes() == b'{"prior":"data"}\n'
    assert path.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("kind", ["path", "directory", "file"])
async def test_no_snapshot_in_a_replaced_runtime(tmp_path, monkeypatch, kind):
    active = tmp_path / "active"
    active.mkdir()
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(active))
    earlier = active / "snapshots.jsonl"
    prior = b'{"before": 1}\n'
    earlier.write_bytes(prior)
    earlier.chmod(0o600)

    class Changed(Fake):
        async def get_positions(self, **kwargs):
            if kind == "path":
                monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "different"))
            elif kind == "directory":
                active.rename(tmp_path / "backup")
                active.mkdir()
            else:
                earlier.rename(active / "other")
            return page(HOLDING)

    with pytest.raises(ValueError, match="changed"):
        await snapshot_account(Changed([]), "test")
    assert not (tmp_path / "different").exists()
    if kind == "path":
        assert earlier.read_bytes() == prior
    else:
        assert not earlier.exists()
