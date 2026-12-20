"""A real MCP conversation through anonymous pipes in an isolated child."""

import asyncio
import json
import os
from pathlib import Path
import sys

from kalshi_toolbox import cli


async def exchange(command, tmp_path):
    child = await asyncio.create_subprocess_exec(
        *command,
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "PATH": os.defpath,
            "FASTMCP_LOG_LEVEL": "DEBUG",
            "KALSHI_API_KEY": "fixture-private",
            "KALSHI_PRIVATE_KEY_PATH": str(tmp_path / "fixture-private"),
            "KALSHI_RUNTIME_DIR": str(tmp_path),
            "KALSHI_DAILY_MODE": "live",
        },
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    serial = 0

    async def send(method, params, *, notification=False):
        nonlocal serial
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            serial += 1
            msg["id"] = serial
        child.stdin.write((json.dumps(msg) + "\n").encode())
        await child.stdin.drain()
        if notification:
            return
        raw = await asyncio.wait_for(child.stdout.readline(), 15)
        assert raw and b"fixture-private" not in raw
        reply = json.loads(raw)
        assert reply["id"] == serial and "error" not in reply
        return reply["result"]

    async def call(name, **args):
        return await send("tools/call", {"name": name, "arguments": args})

    try:
        info = await send(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "local-lab-test", "version": "1"},
            },
        )
        assert info["serverInfo"]["name"] == "kalshi-lab"
        assert not {"prompts", "resources"} & info["capabilities"].keys()
        await send("notifications/initialized", {}, notification=True)
        tools = (await send("tools/list", {}))["tools"]
        assert {t["name"] for t in tools} == {
            "book_demo",
            "payoff_demo",
            "ownership_demo",
            "statement_demo",
        }
        for name, args in [
            ("book_demo", {"limit_cents": 45}),
            ("payoff_demo", {"price_cents": 40, "contracts": 10}),
            ("ownership_demo", {"receipt": "matched"}),
            ("statement_demo", {"mismatch": "cash"}),
        ]:
            response = await call(name, **args)
            assert not response.get("isError")
            result = response["structuredContent"]
            assert result["fictional"] is True
            assert json.loads(response["content"][0]["text"]) == result
        assert result["result"] == {"status": "withheld", "row": 5, "issue": "cash"}

        for case, issue in (("swapped_fees", "fee"), ("missing_page", "cursor")):
            response = await call("statement_demo", mismatch=case)
            assert not response.get("isError")
            expected = {
                "fictional": True,
                "result": {
                    "status": "withheld",
                    "issue": issue,
                    "checkpoints": "balanced",
                    "evidence": "fills",
                },
            }
            assert response["structuredContent"] == expected
            assert json.loads(response["content"][0]["text"]) == expected

        for name, args in [
            ("trade", {"confirm": True}),
            ("checkup", {}),
            ("fixture-private", {}),
            ("statement_demo", {"path": "fixture-private"}),
            ("statement_demo", {"mismatch": "swapped_fees", "pages": "fixture-private"}),
            ("statement_demo", {"mismatch": "fixture-private"}),
            ("book_demo", {"side": "fixture-private"}),
            ("book_demo", {"limit_cents": False}),
        ]:
            response = await call(name, **args)
            assert response["isError"]
            assert response["content"][0]["text"].startswith("Use a listed exercise")
        again = await call("book_demo")
        assert again["structuredContent"]["result"]["filled"] == "6.50"
        child.stdin.close()
        assert await asyncio.wait_for(child.wait(), 10) == 0
        assert await child.stdout.read() == b""
        assert await child.stderr.read() == b""
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


async def test_no_dotenv_runtime_clients_or_network_even_with_settings_present(tmp_path):
    for name in (".env", "fixture-private", "trading_system.db", "decisions.jsonl"):
        (tmp_path / name).write_bytes(b"\xff")
    script = """
import os, sys
sys.path.insert(0,sys.argv.pop(1))
def guard(event,args):
    if event in ("subprocess.Popen", "os.system", "socket.getaddrinfo", "socket.bind",
                 "socket.connect", "socket.sendto", "sqlite3.connect"):
        os._exit(87)
    if event == "open" and not isinstance(args[0], int):
        if os.path.basename(str(args[0])) in (".env","fixture-private","trading_system.db","decisions.jsonl"):
            os._exit(88)
        if args[0] != os.devnull and args[2] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR):
            os._exit(89)
sys.addaudithook(guard)
from kalshi_toolbox.lab_server import main
main()
assert not set(sys.modules).intersection({
    "kalshi_toolbox.clients.kalshi_client","kalshi_toolbox.review_server",
    "kalshi_toolbox.mcp_server", "kalshi_toolbox.config.settings"
})
"""
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    root = Path(cli.__file__).resolve().parents[1]
    await exchange([sys.executable, "-I", "-B", "-c", script, str(root)], tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
