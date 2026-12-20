"""Package a reviewed public standalone file for the browser and offline reader."""

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "842fa34bdd658e142f193b91523d5ddce37a05c5"
EXPECTED = "672bc436169080c026a61d6ad19d233dc47a1efe2da641db57f737393d59d299"
ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", nargs="?", type=Path, default=ROOT.parent / "kalshi_toolbox/workbench.py")
parser.add_argument("--write", action="store_true")
args = parser.parse_args()
data = args.source.read_bytes()
if hashlib.sha256(data).hexdigest() != EXPECTED:
    raise SystemExit("Source does not match the reviewed public workbench.")
target = ROOT / "lib/workbench-source.json"
text = json.dumps({"revision": REVISION, "source": data.decode()}, ensure_ascii=False) + "\n"
if args.write:
    target.write_text(text, encoding="utf-8")
elif text != target.read_text(encoding="utf-8"):
    raise SystemExit("Unexpected workbench bundle. Re-run with --write.")
