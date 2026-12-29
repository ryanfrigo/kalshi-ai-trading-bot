# Contributing

This repo is a toolbox for building on Kalshi. Changes that make a tool more correct, safer or easier to reuse fit well. Strategy recipes and profit claims don't.

## What fits

- Fixes to the API clients when Kalshi changes a field or an endpoint (the v2 `*_fp` and `*_dollars` fields broke several readers in 2026).
- Risk and order-path fixes, with a test that fails before the fix.
- New building blocks that other strategies can reuse: data readers, fee or sizing maths, measurement.
- Docs and examples that run as written.

A new strategy is welcome as an example if it is small, uses the guarded order path, and makes no claim about returns.

## First contribution

Try the [strategy builder](https://kalshi-community.vercel.app/) with sample 1 or run `python3 -SB -m kalshi_toolbox.paper --demo` from the repository root. Both use fictional data. Pick one behavior you can explain with a small example. A failing test for an empty book or a missed fee is useful on its own.

- For Python examples, start with the [strategy testing guide](docs/STRATEGY_TESTING.md).
- For the website, see the [development and browser checks](web/README.md).
- For questions, [ask in Q&A](https://github.com/ryanfrigo/kalshi-ai-trading-bot/discussions/categories/q-a). For a proposed tool or data format, [describe the workflow in Ideas](https://github.com/ryanfrigo/kalshi-ai-trading-bot/discussions/categories/ideas).

## Setup

```bash
git clone https://github.com/<you>/kalshi-ai-trading-bot.git
cd kalshi-ai-trading-bot
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
pytest -q
```

The suite needs no credentials. Tests marked `live` reach the real Kalshi API and some place orders; they stay skipped unless you set `RUN_LIVE_TESTS=1` and pass `-m live`. Don't run them on an account you can't afford to lose money in.

## Rules for a pull request

1. One change per pull request. Keep the diff small.
2. Add or update a test. For a bug, the test should fail on `main`.
3. Run `pytest -q` before you push, and `black <files you changed>` (line length 100). Most files were never formatted with black, so leave unrelated reformatting out of the diff.
4. Never commit keys, `.env`, account data or anything under `data/`.
5. Anything that can place an order must default to a dry run and go through `KalshiClient.place_order`, so the risk governor sees it. `tests/test_paper_live_boundary.py` lists every order call site; a new one fails that test until it is reviewed.
6. Use conventional commit prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`.

## Bugs and questions

Report reproducible bugs with the public commit, Python or browser version, steps and expected behavior. Use made-up inputs. Never post account logs, screenshots of balances, API responses from your account or private strategy files. Verify data rights before proposing a dataset. A schema and two invented rows usually suffice.

For possible security or order safety problems, [follow the private reporting instructions](SECURITY.md).
