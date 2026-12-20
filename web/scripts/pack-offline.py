"""Build the free KalshiBot offline edition from reviewed site materials."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
NOTICES = {
    "React": "node_modules/react/LICENSE",
    "React DOM": "node_modules/react-dom/LICENSE",
    "Scheduler": "node_modules/scheduler/LICENSE",
    "Tailwind CSS": "node_modules/tailwindcss/LICENSE",
    "Geist and Geist Mono": "public/fonts/OFL.txt",
}
README = """KalshiBot  /  Offline edition

Extract the entire KalshiBot folder. Open index.html in your browser.
Keep the lessons folder beside it. Use Back to return from a lesson.

Try this in five minutes

1. Start in Builder. On sample 1, open Stress test. Select market 42 to
   explain its gain. How does the last group of 12 do without that market?
2. Select Forecast, set the cost to 1 cent and pin it as the baseline.
   Select Buy YES. Compare the gap before and after a 1 cent worse fill.
3. Open Run locally to save the rules. The comparison command needs a
   separate checkout of the repository. Download Python runs the full
   48-market sample on Python 3.12 or newer with no packages required.

Search for Response time to compare the same forecast across two quotes.
Change 1,000 ms to 1,001 ms and check how many contracts can fill.
Save the fictional requests to replay the same settings in Python.

The two-bot replay is a separate exercise. Open Compare all 6 seeds and
leave seed 2 out. Which bot now has the higher average? Select a result
to replay it. Save comparison downloads a printable report.

Open Add AI costs below the replay. On Signal bot seed 6, compare 12
and 10 scans a day. Save the selected JSON plan to check it in Python
or export all 300 cost scenarios as a CSV. Both use fictional data.

To explore a restart, search for Crash test. Compare steps 3 and 4.
Which order reached the test exchange? Look for the matching receipt.

For an account review, search for Quarterly statement. Remove February's
file and try to save the quarter. Restore it, then look for the losing month.
Open Report correction to see how a new January mark changes drawdown.
The full sample ZIP includes both versions and commands to check them.
Sample records downloads all four fictional cases for inspection.

For a first contribution, open Community and choose the contributor exercise.
Review four replies and save a Python test. The exercise works offline.
Running the test also needs Python and two source copies from GitHub.

If you get a warning, try Checkup guide in the footer. Practice on a missing
fee or look up a code. Use only the fictional samples for support questions.

The examples use fictional inputs. They cannot place orders or read accounts.
Keep private records out of the exercises. Reload to reset an example.
The interactive tools need JavaScript. The playbook also works without it.
Some mobile file viewers only show a document preview. Use a browser that
supports local HTML and JavaScript. Downloads depend on browser permissions.

GitHub, source links, official references and Python installation need internet.
The exercises work offline. This edition has no analytics or checkout.
The workbook page is a preview. The separate full workbook is not included.

SHA256SUMS lists the other {count} files. Compare with a trusted copy if needed.
See LICENSES.txt for third-party notices.
"""


def read_asset(name: str, root: Path = ROOT) -> bytes:
    """Accept only regular local inputs. Do not follow links out of the tree."""
    path = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or path.resolve() != path
        or not path.is_file()
    ):
        raise ValueError("Unexpected asset location")
    return path.read_bytes()


def validate_lesson(data: bytes) -> None:
    """Detect changes to the self-contained lesson format before packaging."""
    html = data.decode().replace("\r\n", "\n")
    policies = re.findall(
        r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html
    )
    if len(policies) != 1:
        raise ValueError("Expected one lesson policy")
    policy = {rule.strip() for rule in policies[0].split(";")}
    required = {
        f"{name} 'none'"
        for name in ("connect-src", "default-src", "base-uri", "form-action")
    }
    if not required <= policy or re.search(
        r"<(?:iframe|object|embed|base|link)\b|<[^>]*\s(?:src|srcset)\s*=", html, re.I
    ):
        raise ValueError("Unexpected network or embedded content in a lesson")
    blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
    if html.lower().count("<script") != len(blocks) or len(blocks) > 1:
        raise ValueError("Unexpected lesson script format")
    if blocks:
        digest = base64.b64encode(hashlib.sha256(blocks[0].encode()).digest()).decode()
        if f"script-src 'sha256-{digest}'" not in policy:
            raise ValueError(
                "The inline lesson script changed. Review it before packaging."
            )


def package() -> bytes:
    """Build only the site entry point, listed lessons, notices and checksums."""
    result = subprocess.run(
        ["node", "scripts/offline/build.mjs"],
        cwd=ROOT,
        env={
            key: os.environ[key]
            for key in ("PATH", "SystemRoot", "TEMP", "TMP")
            if key in os.environ
        },
        stdout=subprocess.PIPE,
        check=True,
    )
    entry = json.loads(result.stdout)
    lessons = entry["lessons"]
    if len(lessons) != 7 or set(lessons) != {
        "book-lab.html", "investigation.html", "order-effects.html",
        "paper-ledger.html", "playbook.html", "setup.html", "start.html",
    }:
        raise ValueError("Review the lesson inventory")
    files = {"index.html": entry["html"].encode()}
    notices = [
        name + "\n\n" + read_asset(path).decode() for name, path in NOTICES.items()
    ]
    files["LICENSES.txt"] = "\n\n".join(notices).encode()
    for name in lessons:
        if not re.fullmatch(r"[a-z-]+\.html", name):
            raise ValueError("Unexpected lesson path")
        page = read_asset("public/" + name)
        # The same tool can also generate a private report. Admit only the
        # unchanged example from the reviewed offline installation.
        if name == "paper-ledger.html":
            expected = json.loads(read_asset("lib/paper-example.json"))["sha256"]
            if hashlib.sha256(page).hexdigest() != expected:
                raise ValueError("Expected the reviewed fictional paper ledger")
        if name == "playbook.html":
            page = page.replace(b'href="/', b'href="../index.html#/')
        validate_lesson(page)
        files["lessons/" + name] = page
    files["README.txt"] = README.format(count=len(files) + 1).encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {path}\n"
        for path, data in sorted(files.items())
    ).encode()
    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo("KalshiBot/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, ZIP_DEFLATED, 9)
    return out.getvalue()


def write_kit(directory: Path, data: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(data).hexdigest()[:12]
    path = directory / f"kalshibot-offline-{key}.zip"
    try:
        with path.open("xb") as file:
            file.write(data)
    except FileExistsError:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    kit = package()
    destination = write_kit(args.output_dir, kit)
    print(f"{destination.name}  {len(kit):,} bytes")
    print("SHA-256", hashlib.sha256(kit).hexdigest())
