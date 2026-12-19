"""Exercise the CLI without environment discovery, an exchange client or a real file."""

import json
import sys
from pathlib import Path

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.utils.depth import demo_book, review_depth

PRIVATE = "fictional-input-sentinel"


def run(capsys, *argv, reject=False):
    args = cli.build_parser().parse_args(["depth", *argv])
    if reject:
        with pytest.raises(SystemExit) as status:
            args.func(args)
        assert str(status.value) and PRIVATE not in str(status.value)
        assert status.value.code != 0
    else:
        args.func(args)
    streams = capsys.readouterr()
    assert not streams.err and PRIVATE not in streams.out
    if reject:
        assert not streams.out
    return streams.out


def test_demo_break_even_and_amounts_are_visible(capsys):
    text = run(capsys, "--demo")
    assert all(
        s in text
        for s in ("Fictional", "6.50", "3.50", "$2.842000", "43.73%", "43.85%", "0.110875")
    )
    result = json.loads(run(capsys, "--demo", "--json"))
    assert result["source"] == "fictional" and result["model"] == "one_taker_fill_per_level"
    assert result["filled"] == "6.50" and result["remaining"] == "3.50"


def test_changing_order_side_limit_and_rate_keeps_inputs_in_place(capsys):
    result = json.loads(
        run(
            capsys,
            "--demo",
            "--side",
            "no",
            "--contracts",
            "1.23",
            "--limit",
            "0.62",
            "--multiplier",
            "0.5",
            "--json",
        )
    )
    assert result.pop("source") == "fictional"
    assert result.pop("model") == "one_taker_fill_per_level"
    assert result == review_depth(
        demo_book(), side="no", limit="0.62", contracts="1.23", multiplier="0.5"
    )
    assert "N/A" in run(capsys, "--demo", "--limit", "0.01")


def test_local_snapshot_retains_no_filename_or_market_label(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = Path(PRIVATE)
    record.write_text(
        json.dumps({**demo_book(), "ticker": PRIVATE, "context": PRIVATE}), encoding="utf-8"
    )
    monkeypatch.setenv("KALSHI_API_KEY", PRIVATE)
    result = json.loads(run(capsys, "--file", record.name, "--json"))
    assert result["source"] == "local_unverified" and result["stop"] == "limit"
    assert "Local" in run(capsys, "--file", record.name)
    assert list(tmp_path.iterdir()) == [record.absolute()]


@pytest.mark.parametrize(
    "bad",
    [b'{"orderbook_fp":{},"orderbook_fp":{}}', b"[]", b"\xff", b"x" * (4 * 1024 * 1024 + 1)],
    ids=["duplicate", "array", "encoding", "too-big"],
)
def test_malformed_local_source_fails_privately(tmp_path, capsys, bad):
    source = tmp_path / PRIVATE
    source.write_bytes(bad)
    run(capsys, "--file", str(source), "--json", reject=True)


def test_links_and_missing_files_are_refused(tmp_path, capsys):
    source = tmp_path / PRIVATE
    run(capsys, "--file", str(source), reject=True)
    original = tmp_path / "book"
    original.write_text(json.dumps(demo_book()))
    source.symlink_to(original)
    run(capsys, "--file", str(source), reject=True)


@pytest.mark.parametrize("flag", ["--contracts", "--limit", "--multiplier"])
def test_unparseable_numeric_input_never_appears_in_the_error(flag, capsys):
    run(capsys, "--demo", flag, PRIVATE, reject=True)


def test_no_exchange_or_config_imports(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in (
        "kalshi_toolbox.config.settings",
        "kalshi_toolbox.clients.kalshi_client",
        "dotenv",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    run(capsys, "--demo", "--json")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("options", [[], ["--demo", "--file", "unused"], ["--demo", "--live"]])
def test_requires_one_source_and_has_no_live_mode(options):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["depth", *options])
