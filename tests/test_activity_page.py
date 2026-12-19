"""The public exercise cannot import an account or perform its own P&L calculation."""

import base64
import hashlib
import json
import stat
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import activity, activity_example, equity


def run(*options):
    args = cli.build_parser().parse_args(["equity", *options])
    args.func(args)


@pytest.mark.parametrize(
    "source",
    [
        ["--file", "private.csv"],
        ["--ledger", "private.jsonl"],
        ["--demo"],
        ["--example-csv"],
        ["--example-ledger"],
        ["--demo-ledger", "--local-totals"],
        ["--demo-ledger", "--previous-file", "private.jsonl"],
        ["--demo-ledger", "--month", "2026-01"],
        ["--demo-ledger", "--json"],
    ],
)
def test_export_rejected_before_any_private_read(tmp_path, monkeypatch, capsys, source):
    def forbidden(*a, **kw):
        pytest.fail("Read a user file while exporting the demo")

    monkeypatch.chdir(tmp_path)
    for module in (activity, equity):
        monkeypatch.setattr(module, "review_file", forbidden)
    with pytest.raises(SystemExit, match="--demo-ledger --html"):
        run(*source, "--html")
    assert capsys.readouterr().out == ""
    assert not list(tmp_path.iterdir())


def test_only_the_reviewed_example_enters_html(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KALSHI_API_KEY", "secret-marker")
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        run("--demo-ledger", "--html")
    path = Path("data/reports/account-replay.html")
    assert str(path) in capsys.readouterr().out
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    html = path.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>\n<!-- kalshi-toolbox:fictional-activity-v1 -->\n")
    assert "secret-marker" not in html and str(tmp_path) not in html
    assert "default-src 'none'" in html and "connect-src 'none'" in html
    assert '<input type="file"' not in html and "fetch(" not in html
    script = html.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    data = json.loads(script.split("const lesson = ", 1)[1].split(";\n", 1)[0])
    assert data["example"] == activity_example.DEMO
    assert data["metrics"] == activity.review_jsonl(activity_example.DEMO)
    assert data["errors"] == {"inventory": 5, "cash": 5}
    points = data["points"]
    assert [p["row"] for p in points] == [1, 5, 12, 13]
    for name, expected in {
        "equity": ["20", "20.07", "29.915", "24.915"],
        "adjusted": ["20", "20.07", "19.915", "19.915"],
        "marks": ["0", "1.40", "0", "0"],
        "transfers": ["0", "0", "10", "5"],
    }.items():
        assert [Decimal(p[name]) for p in points] == list(map(Decimal, expected))
    run("--demo-ledger", "--html", str(path))
    assert path.read_text(encoding="utf-8") == html


def test_demo_verifies_both_mismatches_instead_of_assuming_the_verdict(monkeypatch):
    from kalshi_toolbox.agent.activity_page import render_replay

    verified = activity.review_jsonl(activity_example.DEMO)
    monkeypatch.setattr(activity, "review_jsonl", lambda data: verified)
    with pytest.raises(ValueError):
        render_replay()


def test_write_failure_keeps_paths_and_records_out_of_the_output(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = Path("sensitive.html")
    original = b"<!doctype html>\n<!-- kalshi-toolbox:fictional-book-v1 -->\n"
    path.write_bytes(original)
    with pytest.raises(SystemExit, match="HTML") as failure:
        run("--demo-ledger", "--html", str(path))
    assert path.read_bytes() == original
    assert "sensitive" not in str(failure.value)
    assert capsys.readouterr().out == ""
