# Contributing

This repo is a toolbox for building on Kalshi. Changes that make a tool more correct, safer or easier to reuse fit well. Strategy recipes and profit claims don't.

## What fits

- Fixes to the API clients when Kalshi changes a field or an endpoint (the v2 `*_fp` and `*_dollars` fields broke several readers in 2026).
- Risk and order-path fixes, with a test that fails before the fix.
- New building blocks that other strategies can reuse: data readers, fee or sizing maths, measurement.
- Docs and examples that run as written.

A new strategy is welcome as an example if it is small, uses the guarded order path, and makes no claim about returns.

## Setup

```bash
git clone https://github.com/<you>/kalshi-ai-trading-bot.git
cd kalshi-ai-trading-bot
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
pytest -q
```

The suite needs no credentials. Tests marked `live` reach the real Kalshi API and some place orders; they stay skipped unless you set `RUN_LIVE_TESTS=1` and pass `-m live`. Don't run them on an account you can't afford to lose money in.

## A first contribution

Try the [fictional account exercise](docs/INVESTIGATION.md#contributor-exercise). It uses real reconciliation functions with invented receipts. Run `python -m pytest -q tests/test_investigation.py` to check the worked example. No keys or network access are needed.

## Rules for a pull request

1. One change per pull request. Keep the diff small.
2. Add or update a test. For a bug, the test should fail on `main`.
3. Run `pytest -q` and `black kalshi_toolbox tests` (line length 100) before you push.
4. Never commit keys, `.env`, account data or anything under `data/`.
5. Anything that can place an order must default to a dry run and go through `KalshiClient.place_order`, so the risk governor sees it. `tests/test_paper_live_boundary.py` lists every order call site; a new one fails that test until it is reviewed.
6. Use conventional commit prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`.

## Bugs and questions

Open an issue with the command you ran, what you expected, what happened, your Python version and the commit hash. Remove tickers and dollar amounts you don't want public.

Questions go in GitHub Discussions. Security problems go through the private route in [SECURITY.md](SECURITY.md), not a public issue.
