"""Keep the public simulator and its static release boundary in the Python CI suite."""

from pathlib import Path
import json
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def test_public_download_matches_the_standalone_module():
    data = json.loads((WEB / "lib/workbench-source.json").read_text(encoding="utf-8"))
    assert data["source"] == (ROOT / "kalshi_toolbox/workbench.py").read_text(encoding="utf-8")


def _release():
    return runpy.run_path(str(WEB / "scripts/static-output.py"))


@pytest.mark.parametrize(
    "path",
    [
        ".env.local",
        ".vercel/project.json",
        "__pycache__/workbench.pyc",
        "package.json",
        "account.csv",
        "report.html",
        "public/strategy.py",
        "orders.jsonl",
        "_next/server/index.js",
        "_next/static/chunks/page.js.map",
    ],
)
def test_only_static_site_assets_can_be_packaged(path):
    assert not _release()["allowed"](path)


@pytest.mark.parametrize("case", ["unexpected", "symlink", "marker", "missing"])
def test_invalid_exports_are_refused_before_writing(tmp_path, case):
    config = _release()
    source = tmp_path / "export"
    output = tmp_path / "release"
    source.mkdir()
    if case == "unexpected":
        (source / "recording.json").write_text("{}")
    elif case == "symlink":
        (source / "index.html").symlink_to(tmp_path / "outside")
    elif case == "marker":
        (source / "index.html").write_text("NEXT_PUBLIC_EXAMPLE")
    with pytest.raises(ValueError) as error:
        config["package"](source, output)
    expected = {
        "unexpected": "unexpected file",
        "symlink": "Symlinks",
        "marker": "marker",
        "missing": "Incomplete",
    }
    assert expected[case] in str(error.value)
    assert not output.exists()
