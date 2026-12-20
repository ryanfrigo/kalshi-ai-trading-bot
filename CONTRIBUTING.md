# Contributing

This repo is a toolbox for building on Kalshi. Changes that make a tool more correct, safer or easier to reuse fit well. Strategy recipes and profit claims don't.

## What fits

- Fixes to the API clients when Kalshi changes a field or an endpoint (the v2 `*_fp` and `*_dollars` fields broke several readers in 2026).
- Risk and order-path fixes, with a test that fails before the fix.
- New building blocks that other strategies can reuse: data readers, fee or sizing maths, measurement.
- Docs and examples that run as written.

A new strategy is welcome as an example if it is small, uses the guarded order path, and makes no claim about returns.

## Setup

Start in a clean checkout of the branch you are reviewing. For this preview, follow the [preview checkout instructions](README.md#try-this-preview). Leave credentials and private files out of the checkout and environment.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev,mcp]"
kalshi-bot self-test
python -m pytest -q -m "not live"
```

The offline suite needs no credentials. Tests marked `live` can spend money. Keep them out of routine development and CI. The [test safety checks](tests/test_live_opt_in.py) exercise opt-in behavior in an isolated dummy project. See [the safety policy](SECURITY.md#test-suite-safety).

## A first contribution

Try the [fictional account exercise](docs/INVESTIGATION.md#contributor-exercise). It uses real reconciliation functions with invented receipts. Run `python -m pytest -q tests/test_investigation.py` to check the worked example. No keys or network access are needed.

The [tour](docs/TOUR.md#updating-the-exercises) bundles three fictional exercises. If you change any of them, regenerate the handout and include it with your patch. Never use a real account as a fixture.

### Simulating portfolio pages

Include a `cursor` in every fake response. An empty page can still lead to an order or position. Use an opaque string for the next page and an empty string on the last one. The [pagination guide](https://docs.kalshi.com/getting_started/pagination) explains the exchange convention.

```python
client.get_orders.side_effect = [
    {"orders": [], "cursor": "opaque-next"},
    {"orders": [fictional_order], "cursor": ""},
]
```

For incomplete replies, assert that guards block submission and that unresolved requests stay under review. See [the fake-client tests](tests/test_portfolio_pagination.py).

## Rules for a pull request

1. One change per pull request. Keep the diff small.
2. Add or update a test. For a bug, the test should fail on `main`.
3. Run the offline suite above. Format the Python files you changed with Black (line length 100). Keep unrelated formatting out of the patch.
4. Never commit keys, `.env`, account data or anything under `data/`.
5. Anything that can place an order must default to a dry run and go through `KalshiClient.place_order`, so the risk governor sees it. `tests/test_paper_live_boundary.py` lists every order call site; a new one fails that test until it is reviewed.
6. Use conventional commit prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`.

## Bugs and questions

For an install or demo bug, start with `kalshi-bot self-test --json`. The launcher also accepts `~/kalshi-ai-trading-bot/bot self-test --json`. From a checkout try `python cli.py self-test --json`. This runs entirely offline with fictional inputs.

Exit code 0 means the six checks passed. Exit code 1 means at least one failed. The JSON includes the Python minor version, operating system family, installed package version if known, check names and missing package names. It excludes paths, usernames, credentials, account details and exception text. A checkout can differ from installed package metadata, so include the short commit hash separately when available.

| Failed check | First step |
| --- | --- |
| `python` | Use a Python 3.12 or newer virtual environment. |
| `dependencies` | Run `python -m pip check` or `uv pip check` in that environment. The offline check discovers modules without importing or checking versions. |
| `reports` | Reinstall from a clean checkout. All bundled HTML templates must ship in the wheel. |
| `quote` or `receipt` | Keep trading paused. Try a fresh installation and report the failing fictional check. |
| `sqlite` | Check that the interpreter includes SQLite. The test uses an in-memory database and never opens the trading database. |

If the command cannot start, describe the failing step and Python version in your own words. Include expected behavior, actual behavior and a minimal fictional example. Review any diagnostic summary before sharing. Keep account information, private command arguments, real identifiers, paths, logs, `.env` files, screenshots and `health` output private.

Questions go in GitHub Discussions. Security problems go through the private route in [SECURITY.md](SECURITY.md), not a public issue.
