"""Public walkthrough. Every input is fictional and stored in this package."""

import base64
import hashlib
import json

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import attribution


def run(*opts):
    parsed = cli.build_parser().parse_args(["attribution", *map(str, opts)])
    parsed.func(parsed)


def test_recovering_a_partial_changes_the_sample_never_the_account():
    from kalshi_toolbox.agent.investigation import fictional_case

    case = fictional_case()
    before, after = case["before"], case["after"]
    assert before["sources"] == attribution.example()
    assert before["sources"]["orders"] == {
        "journal_linked": 2,
        "manual_confirmed": 1,
        "unassigned": 1,
    }
    assert set(before["sources"]["issues"]) == {"journal_gap", "mixed", "unassigned"}
    assert after["sources"]["orders"] == {"journal_linked": 3, "manual_confirmed": 1}
    assert after["sources"]["issues"] == ["mixed"]
    assert before["linked"] == ["BEACON"]
    assert after["linked"] == ["TRAIN", "BEACON"]
    assert before["linked_cents"] == 142 and after["linked_cents"] == -240
    assert case["account_cents"] == 1028
    assert case["fees_cents"] == 50
    assert case["recovery"]["requested"] == 10
    assert case["recovery"]["filled"] == 6
    assert sum(case["recovery"]["lots"]) == 6
    for state in (before, after):
        assert state["verdict"].startswith("ATTRIBUTION REVIEW REQUIRED")
        assert state["sources"]["review_required"]
        assert state["unassigned_settlements"] >= 1
        assert state["linked_cents"] + state["excluded_cents"] == case["account_cents"]
    assert after["linked_units"] == 11
    assert after["excluded_cents"] == 1268
    assert [row["net_cents"] for row in case["markets"]] == [1268, -382, 142]
    for row in case["markets"]:
        assert row["net_cents"] == row["revenue_cents"] - row["cost_cents"] - row["fee_cents"]
    assert case == fictional_case()


def test_offline_investigation_is_deterministic_without_keys_or_account_reads(
    tmp_path, monkeypatch, capsys
):
    async def forbidden(_):
        pytest.fail("offline demo tried to read the account")

    monkeypatch.setattr(attribution, "account_fills", forbidden)
    monkeypatch.setattr(attribution, "load_rows", forbidden)
    monkeypatch.chdir(tmp_path)
    marker = "private-sentinel-do-not-include"
    monkeypatch.setenv("KALSHI_API_KEY_ID", marker)
    run("--demo", "--html", "--json")
    output = json.loads(capsys.readouterr().out)
    assert output["source"] == "fictional" and output["investigation_written"]
    assert output["issues"] == attribution.example()["issues"]
    path = tmp_path / "data" / "reports" / "investigation.html"
    source = path.read_text()
    script = source.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert "script-src 'sha256-" + digest + "'" in source
    embedded = json.loads(script.split("const example = ", 1)[1].split(";\n", 1)[0])
    from kalshi_toolbox.agent.investigation import fictional_case

    assert embedded == fictional_case()
    assert embedded["before"]["sources"]["orders"] == output["orders"]
    assert source.startswith("<!doctype html>\n<!-- kalshi-toolbox:fictional-investigation-v1 -->")
    assert marker not in source and "default-src 'none'" in source
    assert "connect-src 'none'" in source and "form-action 'none'" in source
    assert "https://" not in source and "http://" not in source
    assert path.stat().st_mode & 0o077 == 0
    run("--demo", "--html")
    assert path.read_text() == source
    assert "data/reports/investigation.html" in capsys.readouterr().out


@pytest.mark.parametrize(
    "options",
    [
        ("--account-since", "2026-05-07", "--journal", "secret"),
        ("--fills", "secret", "--journal", "secret"),
        ("--demo", "--manual-ids", "secret"),
        ("--demo", "--journal", "secret"),
    ],
)
def test_export_rejects_private_inputs_before_any_read(tmp_path, monkeypatch, capsys, options):
    def forbidden(_):
        pytest.fail("read attempted before rejection")

    monkeypatch.setattr(attribution, "account_fills", forbidden)
    monkeypatch.setattr(attribution, "load_rows", forbidden)
    output = tmp_path / "private.html"
    with pytest.raises(SystemExit) as exc:
        run(*options, "--html", output, "--json")
    text = capsys.readouterr()
    assert exc.value.code == 1 and not output.exists()
    assert json.loads(text.out)["issues"] == ["demo_only"]
    assert "secret" not in text.out + text.err


def test_export_protects_other_reports_even_with_similar_headers(tmp_path, capsys):
    name = tmp_path / "different.html"
    name.write_text("<!doctype html>\n<!-- kalshi-toolbox:offline-review-v1:demo -->\nPreserve")
    link = tmp_path / "other.html"
    link.symlink_to(name)
    for path in (name, link, tmp_path / "unsafe.csv"):
        with pytest.raises(SystemExit) as exc:
            run("--demo", "--html", path)
        assert exc.value.code == 1 and "new .html" in capsys.readouterr().out
    assert name.read_text().endswith("Preserve") and link.is_symlink()


def test_cli_and_page_share_a_single_case(tmp_path, monkeypatch, capsys):
    from kalshi_toolbox.agent import investigation
    from unittest.mock import Mock

    monkeypatch.chdir(tmp_path)
    make = Mock(wraps=investigation.fictional_case)
    monkeypatch.setattr(investigation, "fictional_case", make)
    run("--demo", "--html", "--json")
    report = json.loads(capsys.readouterr().out)
    make.assert_called_once_with()
    assert report["source"] == "fictional" and report["investigation_written"]


def test_fictional_receipts_need_no_client_or_dependencies(tmp_path):
    from tests.offline_cli import offline_cli

    (tmp_path / ".env").write_bytes(b"\xff")
    output = offline_cli(tmp_path, "attribution", "--demo", "--json")
    assert json.loads(output)["source"] == "fictional"
    output = offline_cli(tmp_path, "attribution", "--demo", "--html", "--json", export=True)
    assert json.loads(output)["investigation_written"]
    assert (tmp_path / "data/reports/investigation.html").is_file()
