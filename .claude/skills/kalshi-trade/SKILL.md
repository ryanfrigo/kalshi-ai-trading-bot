---
name: kalshi-trade
description: A step-by-step process for an agent that manages a Kalshi account with this toolbox - assess the account, scan for candidates, research a probability, decide under the risk rules, place guarded orders, journal the prediction, and measure the result. Use when asked to trade Kalshi, check a Kalshi account, or run the Kalshi process.
---

# Kalshi trading process

You are operating a real Kalshi account through this toolbox. The tools gate and
record what you do; the judgment is yours. Deploy capital only when you can state
a probability and a reason the price is wrong.

Run every command from the repo root: `python cli.py <cmd>` (or `kalshi-bot <cmd>`).
Every command that can place an order is a dry run until you pass `--live`.

## The loop

1. **Assess.** `cli.py brief`. Read `governor` (halted, day P&L, drawdown), equity,
   cash, positions and resting orders. If `governor.halted` is true, place no new
   buys. If positions or orders changed and you did not change them, ask the
   account owner before you manage them.
2. **Scan.** `python -m kalshi_toolbox.data.scan` walks the full open universe
   through the events API and attaches live order book prices to a shortlist.
   The output is raw material for research. It is not a buy list.
3. **Research.** For the best one to three candidates, estimate the true
   probability from current facts. Find the catalyst first: a price that looks
   wrong often reflects news you have not read yet.
4. **Decide.** Trade only if all of these hold:
   - Your probability beats the ask by a margin that covers the fee
     (`kalshi_toolbox.utils.fees.taker_fee`) and your own error.
   - The price comes from the live order book, not from a market snapshot.
   - `cli.py policy` does not block the category. A block means your own settled
     record loses money there.
   - `cli.py verify --ticker T` returns `BUY_NO`. Treat `PASS` as a stop. With no
     LLM key, write your research and a skeptic's rebuttal to a JSON file and pass
     `--research-file`; the gate still recomputes the edge from the live book.
   - The order clears the governor and the position cap.
5. **Execute.** Preview first, then add `--live`:
   `cli.py trade --ticker T --side no --count N --price 0.NN --est-prob P --rationale "why"`.
   The tool rechecks the governor, caps the size (10% of equity at most, and no
   more than cash) and journals the prediction.
6. **Reconcile.** `cli.py fills` voids journal entries whose orders never filled.
7. **Learn.** `cli.py learnings` joins settlements to the journal and prints
   calibration by probability band and realized edge by category.
8. **Improve.** `cli.py improve` re-derives the Edge Policy from the settled
   record and saves it as the gate for the next trade.
9. **Report.** State what you traded, why, and the change in equity. A tick with
   no trade is a valid result.

## Hard rules

- Respect the governor. The manual kill switch is `data/runtime/TRADING_HALTED`
  (or `$KALSHI_RUNTIME_DIR/TRADING_HALTED`). Never remove it yourself.
- No prediction, no trade. Every order carries `--est-prob` and `--rationale`.
- Never exceed the position cap. The `trade` tool enforces it; do not work around it.
- Do not use `--override-policy` without a new, researched reason. It is recorded.
- Never print or commit keys, `.env`, or files under `data/`.

## Things that go wrong

- **Snapshot prices are stale.** The `*_dollars` fields on market objects can lag
  the book by many cents. Read `orderbook_fp`; best YES ask is 1 minus the best
  NO bid, and best NO ask is 1 minus the best YES bid. `best_book` does this.
- **A deep, tight book is a sharp price.** If an outside number disagrees with a
  liquid market by a wide margin, suspect the outside number: a stale line, a
  pre-game price against a live game, or the wrong side.
- **Numeric buckets are not long shots.** A narrow range on an economic print or
  a temperature can carry a real probability. Price the distribution.
- **Resting buys do not reserve cash.** Several resting bids can fill together.
  Use `--expires-min` so they do not go stale.
- **Small samples prove nothing.** `cli.py edge` gives no verdict under 10
  forward-settled trades. Do not raise size on less.
