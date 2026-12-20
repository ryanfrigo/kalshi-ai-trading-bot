# Compare two rules on the same books

Start in a clean checkout with Python 3.12 or 3.13. This runner uses only the standard library. It makes no network calls and reads no account settings. All currency values are cents unless the field name ends in `_dollars`.

```sh
python3 -SB -m kalshi_toolbox.paper --demo
```

The [web builder](https://kalshi-community.vercel.app/) and the [standalone example](WORKBENCH.md) use the same fictional markets. The local runner adds cash, order and event caps. It tracks open positions across quotes.

## Run a second rule

Save this object as `forecast.json` outside the repository. A rule is data. The runner rejects extra fields or executable code.

```json
{
  "format": "kalshibot.rule.v1",
  "sample": 1,
  "rule": {"method":"forecast", "limit":60, "size":5, "move":0, "min_edge":2, "cost":1}
}
```

```sh
python3 -SB -m kalshi_toolbox.paper --demo --compare /path/to/forecast.json
```

A is the default price rule. B uses simulated probabilities and charges 1¢ per forecast. Supply `--rule` for a custom A. Use `--sample 2` to force the same sample on both sides. Changing the selected sample cannot establish out-of-sample performance.

The `method` can be `yes`, `no` or `forecast`. Set `limit` from 1 to 99, `size` from 1 to 20, adverse `move` from 0 to 10, required after-fee `min_edge` from 1 to 20 and `cost` from 0 to 100. Price rules ignore the last two fields.

## Capture a public order book

From the repository root, use one public market ticker you choose. This optional command is the only step here that needs network access. It makes anonymous HTTPS GET requests to Kalshi's [market](https://docs.kalshi.com/api-reference/market/get-market) and [order book](https://docs.kalshi.com/getting_started/orderbook_responses) endpoints. There is no API key, account lookup, order route, scheduled polling or model call. Kalshi receives the requested ticker and your connection metadata.

On macOS or Linux, replace `YOUR-TICKER` below with an active binary market ticker and keep the same shell open. The temporary directory is private and may be cleared on reboot. Choose a durable directory outside the repository for a longer study.

```sh
ticker=YOUR-TICKER
study=$(mktemp -d) && python3 -SB -m kalshi_toolbox.paper.capture "$ticker" >> "$study/books.jsonl" &&
  python3 -SB -m kalshi_toolbox.paper --books "$study/books.jsonl"
```

Each successful capture appends one line. It records the top bid on each side, preserves empty ladders and timestamps receipt using the local clock. The market and book are separate reads. This cannot certify quote freshness or guarantee a fill. Keep your clock accurate. Requests can time out or be rate limited. A failed capture writes no row. Log gaps in your study and do not retry in a tight loop.

Once the market is [finalized](https://docs.kalshi.com/getting_started/market_lifecycle), append **one** matching binary settlement. Determination can precede finalization. Missing, non-binary or inconsistent payouts are rejected. An unsupported or unresolved settlement must stay out of the file.

```sh
python3 -SB -m kalshi_toolbox.paper.capture "$ticker" --settlement >> "$study/outcomes.jsonl" &&
  python3 -SB -m kalshi_toolbox.paper --books "$study/books.jsonl" --outcomes "$study/outcomes.jsonl"
```

Choose the rule before collecting test records. To compare the two browser exports, add `--rule /path/to/rule.json --compare /path/to/baseline.json`. For a forecast rule, record the actual response time and collect a fresh book **after** the prediction is available.

## Use a local recording

Keep the three files separate in a private directory. Each line is one JSON object. All timestamps need an explicit UTC offset. Preserve the original observation times. Never backdate a prediction or paste a settlement into a model prompt.

**books.jsonl** must be chronological. Each ticker and capture time pair is unique. The two bid ladders below match the [Kalshi order book format](https://docs.kalshi.com/getting_started/orderbook_responses). Record both sides, even when one is empty.

```json
{"ticker":"SIM-X","event_ticker":"SIM","captured_at":"2031-03-01T01:00:00Z","close_time":"2031-03-01T02:00:00Z","orderbook_fp":{"yes_dollars":[["0.3700","3.05"]],"no_dollars":[["0.6000","5.00"]]}}
```

**forecasts.jsonl** is optional. Supply a human estimate, a deterministic model or an AI response in exactly this format. The only numerical input is a whole YES percentage, so 70 means 70%. A model cannot set the side, size, price or limits.

```json
{"ticker":"SIM-X","as_of":"2031-03-01T00:59:00Z","yes_pct":70}
```

**outcomes.jsonl** is optional. Only final binary results are supported. Leave unresolved markets out. Each settlement must follow the last snapshot of its market.

```json
{"ticker":"SIM-X","settlement_ts":"2031-03-01T02:10:00Z","result":"yes"}
```

Run this from the repository root with paths to the local files.

```sh
python3 -SB -m kalshi_toolbox.paper --rule /path/to/forecast.json \
  --books /path/to/books.jsonl --forecasts /path/to/forecasts.jsonl \
  --outcomes /path/to/outcomes.jsonl --cash-cents 1000 --order-cents 300 --event-cents 400
```

On the example, five YES at 40¢ cost 200¢ plus a 9¢ fee. A 500¢ payout leaves 290¢ after the 1¢ forecast. Without the settlement, 209¢ stays reserved and final net is withheld. Use `--json` for an aggregate report. Add `--decisions` for a local ledger with identifiers, prices and forecasts. Treat both outputs as private.

## What the runner checks

- The best NO bid supplies the YES ask and visible quantity, and vice versa. Round each ask up to whole cents and size down to whole contracts. Count any affected books. An empty side or an ask above 99¢ is unavailable. Do not extrapolate deeper liquidity. A malformed book stops the run.
- Use the most recent forecast at or before each quote. The default maximum age is 300 seconds. Change it with `--max-age`. Charge for each evaluation, even on stale, missing or reused answers. The cost is a simulation input. It does not measure actual model billing.
- Skip repeat entries while holding a contract. Include the fee in order and event caps. Decline fills exceeding cash or either cap. Paper defaults are 100,000¢ cash, 2,500¢ per order and 5,000¢ outstanding per event. These numbers have no authority over real funds.
- Settle positions before quotes at the same timestamp. The drawdown series follows realized gains and forecast costs, grouping simultaneous settlements. It excludes interim marks. Unresolved fills withhold both net and the A minus B comparison.
- Compare the first eligible prediction for each resolved market to the contemporaneous midpoint using Brier scores, including passed trades. Lower scores indicate smaller squared errors. The best-event stress removes the largest positive contribution across correlated contracts without rerunning the book. Count events separately from trades.

The simulator trusts your timestamps. It cannot prove when a model saw a result, guarantee liquidity, detect missing days or infer event relationships absent from the data. Only use records you have permission to process. Do not commit recordings or publish private rules.

## How the portfolio bot records previews

`python3 -SB -m kalshi_toolbox.paper --demo` runs the local, fictional study above. The separate portfolio bot can read account data and call a paid model even in paper mode.

The bot records new directional paper proposals in `entry_previews`, a local SQLite table. One row represents the first saved proposal per ticker in that database. Immediate and allocated candidates share the same table. A preview creates no inventory, incurs no exchange fill and supplies no evidence of performance. Repeated scans never promote the preview or count it twice.

See [directional entry receipts](ENTRY_RECEIPTS.md) for the difference between an order acknowledgement and a confirmed fill.

For a private count, open the relevant local database read-only and run the following query.

```sql
SELECT count(*) AS previews FROM entry_previews;
```

The change adds a table on initialization and leaves prior positions untouched. Older versions could mark simulated entries as live. Existing rows still need independent reconciliation against exchange orders, fills and settlements before any account action. A local flag cannot prove who owns a position. Keep real and paper runs in separate directories and keep all databases private.
