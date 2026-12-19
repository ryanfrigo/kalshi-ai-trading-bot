"""The interactive lesson contains precomputed fictional results only."""

import base64
import hashlib
import json
import stat
from pathlib import Path

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.utils.depth import demo_book, review_depth


def run(*flags):
    args = cli.build_parser().parse_args(["depth", *flags])
    args.func(args)


@pytest.mark.parametrize(
    "option",
    [
        ["--file", "private-file.json"],
        ["--demo", "--contracts", "5"],
        ["--demo", "--side", "no"],
        ["--demo", "--limit", "0.9"],
        ["--demo", "--multiplier", "2"],
    ],
)
def test_export_requires_the_fixed_lesson(tmp_path, monkeypatch, option):
    from kalshi_toolbox import depth_review

    def forbidden(_):
        pytest.fail("must refuse before reading any supplied path")

    monkeypatch.setattr(depth_review, "_read", forbidden)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--demo --html"):
        run(*option, "--html")
    assert not list(tmp_path.iterdir())


def test_every_chart_state_uses_the_same_model_as_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KALSHI_API_KEY", "fictional-marker")
    run("--demo", "--html", "--json")
    page = Path("data/reports/book-lab.html")
    assert json.loads(capsys.readouterr().out)["html_written"]
    source = page.read_text(encoding="utf-8")
    assert source.startswith("<!doctype html>\n<!-- kalshi-toolbox:fictional-book-v1 -->")
    assert "fictional-marker" not in source and str(tmp_path) not in source
    assert stat.S_IMODE(page.stat().st_mode) == 0o600
    assert "default-src 'none'" in source and "connect-src 'none'" in source
    script = source.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert "script-src 'sha256-" + digest + "'" in source
    data = json.loads(script.split("const cases = ", 1)[1].split(";\n", 1)[0])
    assert len(data) == 66
    for item in data:
        expected = review_depth(
            demo_book(), side=item["side"], limit=item["limit_dollars"], contracts=item["contracts"]
        )
        assert item == expected
    run("--demo", "--html", str(page))
    assert source == page.read_text(encoding="utf-8")


def test_does_not_replace_an_unrelated_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dest = Path("private.html")
    dest.write_text("<!doctype html>\n<!-- kalshi-toolbox:fictional-investigation-v1 -->")
    original = dest.read_bytes()
    for path in (dest, Path("bad.md")):
        with pytest.raises(SystemExit, match="HTML"):
            run("--demo", "--html", str(path))
    assert dest.read_bytes() == original
