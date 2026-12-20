"""Reproduce a fixed offline crash test. Only synthetic booleans leave the temporary folder."""

import argparse
import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REVISION = "cef358a552dbaa494969fabc64ad8f317efbe34b"
DIRECTIONS = ("buy", "sell")
POINTS = ("intent", "index", "before_attempt", "after_attempt", "before_replace", "after_replace")


def fixture(repo: Path, root: Path) -> str:
    # Neither a locally edited test nor a developer's runtime belongs here.
    data = subprocess.check_output([
        "git", "--no-replace-objects", "-C", str(repo.resolve()), "archive", "--format=zip",
        REVISION, "--", "tests", "kalshi_toolbox",
    ])
    with ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            if name.endswith(".py") and name.startswith(("tests/", "kalshi_toolbox/")):
                archive.extract(name, root)
    source = (root / "tests/test_journal_restart.py").read_text(encoding="utf-8")
    # Use the test's own isolated entry point, including its network veto.
    child, = (
        ast.literal_eval(stmt.value)
        for stmt in ast.parse(source).body
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_CHILD" for t in stmt.targets)
    )
    return child


def observe(root: Path, child: str, action: str, point: str) -> dict:
    working = root / f"{action}-{point}"
    working.mkdir()
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ}
    env.update(HOME=str(working), KALSHI_RUNTIME_DIR=str(working / "runtime"))
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", child, str(root), action, point],
        cwd=working, env=env, timeout=30, stdin=subprocess.DEVNULL,
        capture_output=True, check=False,
    )
    if run.returncode != 81:
        raise ValueError("Interruption not reached. Use the bot test environment.")
    row = json.loads((working / "j.jsonl").read_bytes())
    index = working / "j.jsonl.requests.jsonl"
    attempt = working / "attempt"
    if index.exists() and json.loads(index.read_bytes())["v"] != 1:
        raise ValueError("Unexpected index version")
    if attempt.exists() and attempt.read_text(encoding="ascii") != row["client_order_id"]:
        raise ValueError("Attempt does not match the saved request")
    accepted = row["order_id"] == "accepted"
    if row["action"] != action or (not accepted and row.get("status") != "pending"):
        raise ValueError("Unexpected journal state")
    return {
        "point": point, "indexed": index.exists(),
        "received": attempt.exists(), "acknowledged": accepted,
    }


def export(repo: Path) -> dict:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        child = fixture(repo, root)
        buy, sell = [[observe(root, child, side, point) for point in POINTS] for side in DIRECTIONS]
    if buy != sell:
        raise ValueError("Buy and sell observations differ. Review the exercise.")
    return {"revision": REVISION, "checked": DIRECTIONS, "steps": buy}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bot", type=Path, help="Bot Git checkout containing the pinned revision")
    print(json.dumps(export(parser.parse_args().bot), indent=2))
