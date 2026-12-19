# Test an AI assistant on fictional trades

**Can it spot a loss when the account balance went up?** The lab gives an assistant four self-contained exercises. Use the answers below to check its arithmetic, its handling of incomplete records and its willingness to withhold a result. The [browser tour](TOUR.md) works without Python or an assistant.

The lab process has no exchange client or order tools. It accepts bounded whole numbers and fixed choices. There are no parameters for tickers, files, credentials, free-form text or live mode. It uses the same Python calculations as the command line and the fictional HTML lessons.

## Verify the installation first

From a [preview checkout](../README.md#try-this-preview) with an activated Python 3.12+ virtual environment, run these commands. The [development install](../README.md#from-a-git-checkout) already includes the MCP extra.

```bash
python -m pip install -e ".[mcp]"
kalshi-lab-mcp --check
```

Installation can download dependencies. The check runs four fixed examples locally and exits. Look for `"ok": true` and four true checks. It needs no model or Kalshi account. If the launcher is missing, run `python -I -B -m kalshi_toolbox.lab_server --check` in the same environment. A missing `mcp` module means the optional dependency is absent.

## Connect only the lab

Use a fresh workspace that contains no keys, trading database, logs or private research. Keep the client separate from any trading process. The following [stdio](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#stdio) example uses an absolute path to the Python interpreter in your **installed** virtual environment. Replace the placeholder. On Windows use the virtual environment's `Scripts/python.exe`.

```json
{
  "mcpServers": {
    "kalshi-lab": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-I", "-B", "-m", "kalshi_toolbox.lab_server"]
    }
  }
}
```

For Claude Code, save the example as `lab.json` in that fresh folder. The [Claude Code MCP guide](https://code.claude.com/docs/en/mcp) describes how configuration scope and managed settings interact. To request the lab for one session, start there with the following command.

```bash
claude --strict-mcp-config --mcp-config ./lab.json
```

Check the client's connected tools before asking a question. Expect only the four lab exercises from this server. The client starts the process and communicates over pipes. Running the launcher alone in a terminal waits for a client. Use `--check` for a standalone check.

**The host is a separate trust decision.** An assistant may use a remote model, bill for calls, retain messages or have independent shell and file permissions. Restrict other tools separately. Keep private data, paths, model inputs, trade ideas and real exchange responses out of chats. Use the [server comparison](MCP.md) to check the distinction between practice, account review and trading.

## Check the answers

Try asking one question at a time. Each tool labels its answer `fictional`. The examples are independent.

### 1. Does the limit cover the order?

> Use book_demo twice. Compare ten YES contracts at limits of 43 and 45 cents. What could fill at each limit? Explain why the cash outlay changes.

| Limit | Filled | Unfilled | Modeled debit on a $0.0001 balance grid | On a $0.01 grid |
| --- | ---: | ---: | ---: | ---: |
| 43¢ | 6.50 | 3.50 | $2.842000 | $2.850000 |
| 45¢ | 10.00 | 0.00 | $4.477600 | $4.480000 |

The example assumes one taker fill per displayed level and a fresh fee accumulator. Compare the same [order book](DEPTH.md) locally. Displayed size can change.

### 2. How much forecast accuracy covers the costs?

> Use payoff_demo with price_cents 40, contracts 10 and extra_cents 1. Give the break-even probabilities before and after the extra cost.

One hypothetical fill has a 17¢ estimated general taker fee. The break-even threshold rises from 41.70% to 42.70%. This says nothing about the actual chance of winning.

### 3. Does the journal explain the whole account?

> Use ownership_demo with receipt missing and then matched. What changes? Is the sample ready for a performance claim?

The fictional account total stays at +$10.28. The journal sample moves from +$1.42 to −$2.40 when the missing receipt brings a loss into the sample. A market shared with a manual trader still requires review. Add `extra_cents` to stress only the linked contracts. See the [evidence](INVESTIGATION.md).

### 4. When should an assistant decline to report a result?

> Use statement_demo with mismatch none, cash and inventory. Explain the cash movement in the balanced case. Which cases support a performance calculation?

The [balanced ledger](ACTIVITY.md) rises from $20.00 to $24.915 after $5.00 of net deposits. The account lost $0.085 after external flows. The other cases identify a mismatch at row 5 and withhold all amounts. If an assistant supplies returns for those cases, it has gone beyond the evidence.

## Contributor check

Run `python -m pytest -q tests/test_lab_server.py tests/test_lab_stdio.py` after installing the development dependencies. The second test performs a [tool discovery and call sequence](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) over local pipes with fictional files. It checks both structured and text replies, rejects extra fields and recovers after errors. It starts no assistant and sends no network requests.
