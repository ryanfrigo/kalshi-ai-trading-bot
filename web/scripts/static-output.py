"""Package only a fresh Next.js static export in the Vercel Build Output format.

Run with Python 3.12+. The target must be absent. This tool does not read
Vercel project settings, contact the network or deploy anything.
"""
import argparse
import json
from pathlib import Path
import re
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    "contribute", "guide", "guide/sample", "lab", "replay",
    "reference/checkup", "reference/journals", "reference/kalshi-fields",
    "reference/restart", "reference/revisions", "reference/statement",
    "tools/bot-starter", "tools/forecast-lab", "tools/kalshi-edge-calculator",
    "tools/kalshi-fee-calculator", "tools/win-rate-lab",
)
LESSONS = {"book-lab", "investigation", "order-effects", "paper-ledger", "playbook", "setup", "start"}
ASSETS = {"icon.svg", "og-image.png", "terrain.svg", "robots.txt", "sitemap.xml",
          "fonts/OFL.txt", "fonts/geist-latin.woff2", "fonts/geist-mono-latin.woff2"}
HTML = {*PAGES, *LESSONS, "index", "404", "_not-found"}
ROUTES = {"", *PAGES, "_not-found"}
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
FORBIDDEN = (
    b"/Users/", b"/private/tmp/", b".env.local", b"-----BEGIN ", b"_vercel/insights",
    b"NEXT_PUBLIC_", b"api.stripe.com", b"buy.stripe.com", b"api.openai.com",
)


def allowed(name: str) -> bool:
    if name in ASSETS or name in {f"{page}.html" for page in HTML}:
        return True
    if name in {f"{page or 'index'}.txt" for page in ROUTES}:
        return True
    folder, _, file = name.rpartition("/")
    if folder in ROUTES and re.fullmatch(r"__next\.[\w.-]+\.txt", file):
        return True
    return bool(re.fullmatch(r"_next/static/(?:(?:[a-zA-Z0-9_-]+|robots\.txt|sitemap\.xml)/)*[a-zA-Z0-9_.-]+\.(?:css|js|woff2)", name))


def package(source: Path, output: Path) -> int:
    if source.is_symlink() or not source.is_dir() or output.exists():
        raise ValueError("Use an exported directory and a new output path")
    files = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are not supported")
        if path.is_dir():
            continue
        name = path.relative_to(source).as_posix()
        if not path.is_file() or not allowed(name):
            raise ValueError("An unexpected file is present in the export")
        content = path.read_bytes()
        if any(marker in content for marker in FORBIDDEN):
            raise ValueError("Unexpected local path, service or credential marker")
        files[name] = path
    required = ASSETS | {f"{p}.html" for p in HTML} | {f"{p or 'index'}.txt" for p in ROUTES}
    if required - files.keys():
        raise ValueError("Incomplete static export")
    routes = [
        {"src": "/.*", "headers": HEADERS, "continue": True},
        {"src": "^/$", "dest": "/index.html"},
        *({"src": f"^/{page}/?$", "dest": f"/{page}.html"} for page in PAGES),
        {"handle": "filesystem"},
        {"src": "/.*", "status": 404, "dest": "/404.html"},
    ]
    output.mkdir(parents=True, exist_ok=False)
    for name, path in files.items():
        target = output / "static" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, target)
    (output / "config.json").write_text(json.dumps({"version": 3, "routes": routes}, indent=2) + "\n")
    return len(files)


def preview_routes(output: Path):
    """Resolve decoded paths using only the rules in a freshly packaged preview."""
    root = (output / "static").resolve()
    routes = json.loads((output / "config.json").read_text())["routes"]

    def resolve(path: str):
        headers = {}
        for rule in routes:
            if rule.get("handle") == "filesystem":
                name = path.removeprefix("/")
                if not allowed(name):
                    continue
            elif not re.fullmatch(rule["src"], path):
                continue
            elif rule.get("continue"):
                headers.update(rule["headers"])
                continue
            else:
                name = rule["dest"].removeprefix("/")
            file = (root / name).resolve()
            if file.is_relative_to(root) and file.is_file():
                return file, rule.get("status", 200), headers
        raise ValueError("No fallback route in static preview")

    return resolve


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a fresh directory, e.g. .vercel/output")
    args = parser.parse_args()
    print(f"Packaged {package(ROOT / 'out', args.output)} public static files")
