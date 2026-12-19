"""The first-run download is reproducible using just the repository and Python."""

import base64
import hashlib
import json
import stat
from decimal import Inexact, localcontext
from pathlib import Path

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import activity, activity_example
from kalshi_toolbox.agent.activity_page import render_replay
from kalshi_toolbox.agent.investigation import fictional_case, render_investigation
from kalshi_toolbox.depth_review import render_lesson
from kalshi_toolbox.utils.depth import demo_book, review_depth
from tests.offline_cli import offline_cli

ROOT = Path(__file__).resolve().parents[1]


def unpack(html):
    assert html.startswith("<!doctype html>\n<!-- kalshi-toolbox:fictional-tour-v1 -->\n")
    assert html.count("<script>") == html.count("</script>") == 1
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    assert "default-src 'none'" in html and "connect-src 'none'" in html
    payload = script.split("const course = ", 1)[1].split(";\n", 1)[0]
    parent = html.replace(payload, "")
    assert not any(
        token in parent
        for token in (
            "__SCRIPT_HASH__",
            "__TOUR__",
            "fetch(",
            "XMLHttpRequest",
            "localStorage",
            "sessionStorage",
            "document.cookie",
            "eval(",
            "innerHTML",
            "<iframe",
            "<form",
        )
    )
    return json.loads(payload)


def test_no_installation_or_user_state_needed_and_public_copy_is_current(tmp_path):
    (tmp_path / ".env").write_bytes(b"\xff")
    name = "data/reports/tour.html"
    out = offline_cli(tmp_path, "tour", export=True)
    assert name in out and "fictional" in out
    export = tmp_path / name
    assert stat.S_IMODE(export.stat().st_mode) == 0o600
    handout = (ROOT / "docs/start.html").read_text(encoding="utf-8")
    assert export.read_text(encoding="utf-8") == handout
    assert str(tmp_path) not in export.read_text(encoding="utf-8")
    again = offline_cli(tmp_path, "tour", "--html", name, export=True)
    assert out == again and export.read_text(encoding="utf-8") == handout


def test_all_downloads_are_the_actual_standalone_lessons(monkeypatch, tmp_path):
    from kalshi_toolbox.tour import render_tour

    monkeypatch.setenv("KALSHI_API_KEY_ID", "secret-marker")
    monkeypatch.chdir(tmp_path)
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        html = render_tour()
    assert "secret-marker" not in html
    data = unpack(html)
    assert data["downloads"] == {
        "book-lab.html": render_lesson(),
        "investigation.html": render_investigation(),
        "account-replay.html": render_replay(),
    }
    assert not list(tmp_path.iterdir())
    assert len(html.encode()) < 300_000


def test_grading_data_agrees_with_the_ledger_and_depth_tools():
    from kalshi_toolbox.tour import render_tour

    data = unpack(render_tour())
    depth = review_depth(demo_book(), side="yes", contracts="10", limit="0.4300")
    case = fictional_case()
    assert data["depth"] == depth
    assert data["account"] == case["account_cents"]
    assert data["markets"] == case["markets"]
    assert data["matched"] == case["after"]["linked"]
    assert data["subtotal"] == case["after"]["linked_cents"]
    assert data["net"] == activity.review_jsonl(activity_example.DEMO)["net_pnl_usd"]
    checkpoints = [
        json.loads(line)
        for line in activity_example.DEMO.splitlines()
        if json.loads(line)["type"] == "checkpoint"
    ]
    assert data["cash"] == [p["cash"] for p in checkpoints]
    assert data["flows"] == [p["flow_after"]["amount"] for p in checkpoints if p["flow_after"]]


@pytest.mark.parametrize("filename", ["sensitive.html", "sensitive.md"])
def test_protects_existing_documents_and_redacts_failed_destinations(tmp_path, filename, capsys):
    dest = tmp_path / filename
    original = "<!doctype html>\n<!-- kalshi-toolbox:fictional-activity-v1 -->\n"
    dest.write_text(original)
    args = cli.build_parser().parse_args(["tour", "--html", str(dest)])
    with pytest.raises(SystemExit, match="HTML") as failure:
        args.func(args)
    assert "sensitive" not in str(failure.value)
    assert capsys.readouterr().out == "" and dest.read_text() == original
