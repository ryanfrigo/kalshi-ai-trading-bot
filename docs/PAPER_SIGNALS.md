# From a model decision to a paper signal

The standalone runner checks one market at a time. Bring a forecast from your own tool, or explicitly opt in to the configured provider. The runner has no account client. It records one hypothetical contract when the decision clears the filters and two public observations support the price.

## Start without requests

```bash
python -m kalshi_toolbox.paper.runner
python -m kalshi_toolbox.paper.runner --stats
python -m kalshi_toolbox.paper.runner --dashboard
```

The first command prints help without opening a ledger. The other two read a local SQLite file, creating an empty one if necessary. The dashboard has no external resources. For a complete fictional example before using real inputs, try [the five-minute account investigation](INVESTIGATION.md).

## Supply a decision file

Use a private directory outside Git. This is a fictional example of the complete input schema.

```json
{
  "ticker": "DEMO-ABC",
  "action": "BUY",
  "side": "NO",
  "confidence": 0.83,
  "limit_price": 44,
  "reasoning": "Fictional exercise using the harbor clock."
}
```

- Use the exact ticker of an active binary market you are entitled to inspect. The example ticker is fictional. The command and the file must agree.
- The probability is for the **selected side**. A NO confidence of 0.83 means an estimated 83% chance that NO pays out.
- The limit is an integer from 1 to 99 in **cents**. The ledger stores an entry in **dollars**. A maximum of 44¢ can support a $0.44 ask. It cannot support $0.441.
- Only `reasoning` is optional. The input must be a single UTF-8 JSON object of at most 16 KiB. Duplicate keys, unknown fields and links are refused. No scripts from the decision file run.

The following commands read public Kalshi data. Substitute the actual ticker and local file. The local decision path does not call a model or a news service. The exchange receives the market identifier.

```bash
export PAPER_TRADING_DB="$HOME/.local/share/kalshi-toolbox/study.db"
python -m kalshi_toolbox.paper.runner --scan TICKER --decision /private/path/decision.json
python -m kalshi_toolbox.paper.runner --settle
```

For an offline reproduction in a source checkout, run `python -m pytest -q tests/test_paper_scan.py tests/test_paper_public.py`. These tests simulate the exchange and provider while using the real decision job, database and dashboard.

## What becomes a signal

1. The [market response](https://docs.kalshi.com/api-reference/market/get-market) must match the ticker. The runner checks the HTTP response time, contract status, settlement state, close, rules and complementary dollar prices. It shares [quote validation](../kalshi_toolbox/utils/market_quote.py) with the guarded order helpers. Conflicting older price fields and inconsistent size aliases stop the scan. A response clock cannot prove when individual orders entered the book.
2. The existing ingestion job produces a typed market. The directional decision job sees the YES and NO asks. It uses an empty fictional portfolio with $1,000 solely for its sizing and reserve checks. No balances, positions or private records are read from the exchange. The signal quantity is always one even if the draft has a larger size.
3. The normal liquidity, expiry, confidence, edge and analysis cooldown checks still apply. The standalone runner also requires at least 0.55 confidence and a full displayed unit on the chosen side. The YES bid supplies NO ask capacity. See [how the order book works](https://docs.kalshi.com/getting_started/orderbook_responses).
4. A second read must still offer a full unit on that side at the original ask or cheaper under the same terms. Contract subtitles, strikes, rules and deadlines must match. If the first read includes a quote timestamp, the second must carry a timestamp at least as recent. Without an explicit quote timestamp only the order of the HTTP reads is known. A better price gets no retrospective credit. A worse price adds no signal. There is no queue or execution guarantee.
5. Only one scan signal per market is allowed in a ledger, including settled markets. Historical repeated entries remain. The analysis file stores cooldowns even if a decision produces no signal. Separate studies should use separate private ledgers. Never use a new ledger to bypass a spending limit.

A successful pass can add zero signals. Duplicates, cooldowns, low volume, a price above the limit and insufficient depth are possible reasons. A read or provider failure exits nonzero. Review the ledger before retrying. A dashboard write failure can occur after recording a signal.

## Paid provider option

Only use this option when allowed to transmit the market data and pay for model requests. Check the [developer terms](https://kalshi-public-docs.s3.amazonaws.com/Kalshi-Developer-Agreement.pdf), your provider agreement and spending controls first. The option sends public market context including the question, rules, reference prices, volume and time to expiry to the configured model service. It supplies an empty portfolio and skips separate news analysis. Retries and fallbacks can generate multiple charges.

```bash
python -m kalshi_toolbox.paper.runner --scan TICKER --allow-provider
```

**Migration from the earlier runner.** Bare invocation now prints help. Unbounded discovery and implicit paid scans have been removed. An existing `--loop` invocation must explicitly include `--scan TICKER --allow-provider`. It repeats until the market is recorded, a failure occurs or the operator stops it. The default wait is 900 seconds. A local decision file cannot be looped. A scan no longer queries other pending markets. Use `--settle` separately.

Run one worker per study. Concurrent writes cannot duplicate a signal, but competing analyses can still incur separate charges. An application estimate is insufficient as a hard spending cap. Provider and other research costs are excluded from the paper return.

## Inspect and protect the result

Use a different database for each study. Source checkouts default to `data/paper_trades.db`. A fresh package installation uses `~/.local/share/kalshi-toolbox/paper_trades.db`. An existing legacy package ledger takes precedence. Set `PAPER_TRADING_DB` explicitly to keep a stable path across upgrades. Choose a private directory. Keep the database, its `.analysis.db` companion, SQLite side files and generated HTML together and outside sync or publication.

The dashboard sits next to the ledger. Its name is `paper_dashboard.html` for `paper_trades.db` and `<filename>.review.html` for a custom filename. It contains market titles, strategies and reasoning. The terminal stats contain amounts. Keep both private.

A signal stays pending until the [market lifecycle](https://docs.kalshi.com/getting_started/market_lifecycle) reaches a verifiable final payout after the signal. A disputed result can change. Confirmed fractional payouts use the value of the selected side. An explicit void without a payout is modeled as a refund. An interrupted settlement pass preserves rows already settled and allows a later retry. The chart orders realized amounts by settlement time.

The model covers one-dollar contracts. Older responses can omit the notional. When supplied, both the dollar and legacy cent fields must agree with that assumption. Legacy payout cents must also agree exactly with the final value. For example, 33 cents cannot confirm a payout of $0.3333. The runner holds that record for review. A scalar result always needs the [dollar field](https://docs.kalshi.com/api-reference/market/get-market).

The estimated net column subtracts a general single-unit taker fee. Series pricing, fee rounding and actual fills may differ. Compare the [fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf). These records are hypothetical. The ledger excludes rejected decisions, foregone opportunities, execution delay beyond the second quote, model spend and open-position marks. It cannot establish a tradable return. See [strategy review](STRATEGY_REVIEW.md) for separate replay, account and attribution workflows.
