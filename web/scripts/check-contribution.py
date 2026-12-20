"""Reproduce the contributor exercise using two local Git snapshots. No network."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "__init__.py",
    "utils/__init__.py",
    "utils/orderbook.py",
    "utils/balances.py",
    "utils/pagination.py",
    "utils/account_scope.py",
)
EXPORT = """
import { cases, replyLines, revisions, filename, pythonFile } from './lib/contribute.ts';
const records = cases.map(c=>({
  id: c.id,
  body: JSON.parse(replyLines(c).map(line=>line.text).join('\\n')),
  expected: c.expected
}));
process.stdout.write(JSON.stringify({revisions,filename,pythonFile,records}));
"""
# Only evaluate the checked-in example and the exact historical readers below.
OBSERVE = """
import json
import test_book_reply as test
observed = {}
real = test.read_book
def read(data):
    observed[name] = data
    return real(data)
test.read_book = read
for name in sorted(n for n in dir(test.BookReplyTest) if n.startswith("test_")):
    case = test.BookReplyTest(name)
    try:
        getattr(case, name)()
    except AssertionError:
        pass
print(json.dumps(observed))
"""


def check(repo: Path):
    data = json.loads(
        subprocess.check_output(["node", "--input-type=module", "-e", EXPORT], cwd=ROOT)
    )
    before, after = data["revisions"]["before"], data["revisions"]["after"]
    assert before == "a14f50be00baae92bac6a61447821e1b1a857f26"
    assert after == "d1f2dc9333e5559024647481d8d61c4e7dc6a17f"
    assert data["filename"] == "test_book_reply.py"
    assert len(data["records"]) == 4
    payloads = {"test_" + r["id"]: r["body"] for r in data["records"]}
    expected = {"test_" + r["id"] for r in data["records"] if r["expected"] == "reject"}
    assert expected == {"test_empty", "test_failed", "test_partial"}

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=repo)

    assert git("rev-parse", after + "^").decode().strip() == before
    python = [sys.executable, "-E", "-s", "-S", "-B"]
    for revision in (before, after):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            for source in SOURCES:
                relative = "kalshi_toolbox/" + source
                path = folder / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(git("show", revision + ":" + relative))
            (folder / data["filename"]).write_bytes(data["pythonFile"].encode())
            seen = json.loads(
                subprocess.check_output(python + ["-c", OBSERVE], cwd=folder)
            )
            assert json.dumps(seen, sort_keys=True) == json.dumps(
                payloads, sort_keys=True
            )
            result = subprocess.run(
                python + [data["filename"]], cwd=folder, text=True, capture_output=True
            )
            failures = set(re.findall(r"^FAIL: (test_\w+) ", result.stderr, re.M))
            assert "Ran 4 tests" in result.stderr and "ERROR" not in result.stderr
            assert result.returncode == (1 if revision == before else 0)
            assert failures == (expected if revision == before else set())
            print(revision[:8], 4 - len(failures), "passed,", len(failures), "failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Local bot clone with both commits")
    if not __debug__:
        parser.error("Run without Python optimization so assertions remain active.")
    check(parser.parse_args().repo)
