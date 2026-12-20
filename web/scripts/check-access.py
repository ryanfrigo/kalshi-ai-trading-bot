"""Compare the site's access guide with a trusted, pinned toolkit install.

Run with an isolated Python interpreter and the MCP extra. Only tool discovery
runs. The check neither starts a server nor invokes any of the registered tools.
"""

import argparse
import asyncio
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

REVISION = "cef358a552dbaa494969fabc64ad8f317efbe34b"
ROOT = Path(__file__).resolve().parent.parent
WRITERS = {"append", "update", "order"}


def verify_source(repo: Path, profiles: dict) -> None:
    def blob(path: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(repo), "show", REVISION + ":" + path],
            check=True,
            capture_output=True,
            timeout=20,
        ).stdout

    package = metadata.distribution("kalshi-ai-trading-bot")
    for name in ("mcp_cli", "lab_server", "review_server", "mcp_server"):
        path = f"kalshi_toolbox/{name}.py"
        if package.locate_file(path).read_bytes() != blob(path):
            raise ValueError("Reinstall the pinned archive before checking tool access")
    scripts = tomllib.loads(blob("pyproject.toml").decode())["project"]["scripts"]
    expected = {p["command"]: "kalshi_toolbox.mcp_cli:" + key for key, p in profiles.items()}
    if expected != {k: v for k, v in scripts.items() if k.endswith("-mcp")}:
        raise ValueError("The list of launchers changed")
    for name, target in expected.items():
        if [e.value for e in package.entry_points if e.name == name] != [target]:
            raise ValueError("The installed launcher changed")


def offline(event, args):
    if event in {"socket.bind", "socket.connect", "socket.getaddrinfo", "subprocess.Popen"}:
        raise RuntimeError("Discovery attempted external access")
    if event == "import" and args[0] in {"kalshi_toolbox.config.settings", "kalshi_toolbox.clients.kalshi_client"}:
        raise RuntimeError("Discovery attempted to import the account client")


def check_group(key, profile, tools):
    declared = {tool["name"]: tool["access"] for tool in profile["tools"]}
    if (len(declared) != len(profile["tools"]) or len(declared) != len(tools)
            or declared.keys() != {t.name for t in tools}):
        raise ValueError(f"{key} tool list changed")
    for tool in tools:
        access = declared[tool.name]
        hints = tool.annotations
        if hints is None or hints.readOnlyHint is not (access not in WRITERS):
            raise ValueError(f"{tool.name} read hint changed")
        if hints.openWorldHint is not (access not in {"example", "offline"}):
            raise ValueError(f"{tool.name} connection hint changed")
        if access in WRITERS and hints.destructiveHint is not (access != "append"):
            raise ValueError(f"{tool.name} write hint changed")
        fields = tool.inputSchema.get("properties", {})
        if access == "order" and fields["confirm"].get("default") is not False:
            raise ValueError("Order default changed")
        if access == "update" and fields["dry"].get("default") is not True:
            raise ValueError("Recording default changed")
        if tool.name == "hunt" and fields["top"].get("maximum") != 50:
            raise ValueError("Market scan limit changed")
        if tool.name == "history" and fields["limit"].get("maximum") != 500:
            raise ValueError("History limit changed")
    print(key, len(tools), "tool names and hints match")


async def discover(profiles):
    from kalshi_toolbox import lab_server, mcp_server, review_server

    check_group("lab", profiles["lab"], await lab_server.list_exercises())
    check_group("review", profiles["review"], await review_server.mcp.list_tools())
    check_group("trading", profiles["trading"], await mcp_server.mcp.list_tools())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Trusted local clone containing the pinned revision")
    args = parser.parse_args()
    profiles = json.loads((ROOT / "lib/server-access.json").read_text(encoding="utf8"))
    verify_source(args.repo, profiles)
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as temp:
        os.chdir(temp)
        try:
            os.environ.clear()
            os.environ["HOME"] = temp
            sys.addaudithook(offline)
            asyncio.run(discover(profiles))
            if list(Path(temp).iterdir()):
                raise RuntimeError("Discovery created local files")
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
