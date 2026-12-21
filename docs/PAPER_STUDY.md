# Compare two rules on the same books

Start in a clean checkout with Python 3.12 or 3.13. This runner uses only the standard library. It makes no network calls and reads no account settings. All currency values are cents unless the field name ends in `_dollars`.

```sh
python3 -SB -m kalshi_toolbox.paper --demo
```

The [web builder](https://kalshi-community.vercel.app/) and the [standalone example](WORKBENCH.md) use the same fictional markets. The local runner adds cash, order and event caps. It tracks open positions across quotes.

To test your own Python decisions on these books, see [Use one function in two replays](STRATEGY_TESTING.md#use-one-function-in-two-replays). The library supports callbacks. The command below loads JSON data only.

## Will this quote clear the hurdle?

Try the [one-quote example](../examples/05_paper_strategy.py) with a probability you choose. No model, key or database is involved.

```sh
python3 -SB -m examples.05_paper_strategy --demo
python3 -SB -m examples.05_paper_strategy --demo --prob .44
python3 -SB -m examples.05_paper_strategy --demo --prob .30 --count 2
```

The first run requests ten YES contracts at 40¢. Only three are visible. The example charges 120¢ plus a 6¢ estimated fee. YES would return 300¢ for a 174¢ gain. NO would lose all 126¢. At 45% the expected payout is 135¢. Subtract the debit and the remaining 9¢ just meets the 3¢ requirement per contract. At 44% the expected gain is 6¢, so the rule skips. The third run tries the other side.

This example accepts whole percentage points as decimals, `--min-edge` from .01 to .20 dollars per contract, `--count` from 1 to 20 and `--max-price` from 1 to 99 cents. It uses the same rule and estimated fee as the paper runner. It assumes free estimates and immediate execution against the displayed top level. Actual fills, fees and payouts can differ. Use the [request log](#pay-once-per-forecast-request) when forecasts cost money or arrive late.

### Keep one decision for later

To use a [public book](#capture-a-public-order-book), replace `YOUR-TICKER` with an open binary market. Only the ticker and ordinary connection metadata go to the public API. The example fixes the probability before requesting the book. With a ticker, `--prob` is required. Keep real inputs out of shared shell history.

```sh
ticker=YOUR-TICKER
study=$(mktemp -d) && python3 -SB -m examples.05_paper_strategy "$ticker" \
  --prob .45 --max-price 50 --freeze "$study/receipt.json"
```

Keep the printed SHA-256 separately. Follow [scoring a private receipt](#use-a-private-receipt) when the market finalizes. Skips also need a settlement. Use a private, durable folder outside the checkout for longer studies. A temporary folder may disappear on reboot.

**Change for existing users.** Example 05 used to append one signal to the SQLite tracker even when it priced a larger quantity. It now previews without writing. The optional `--freeze` file keeps the simulated size and fees for the base and stressed quotes. Existing SQLite rows stay untouched. The [one-contract ledger](#review-a-signal-ledger-offline) remains separate.

## Run a second rule

To compare in a browser, open the [builder](https://kalshi-community.vercel.app/) and choose **Open** under Entry rule. Select the JSON file. To compare two rules, open the baseline first, pin it, then open the challenger. Both use the challenger's sample. Choose **Save** to keep the active rule or **Run locally** to download both. The browser reads the files locally and accepts only a single rule in the format below, up to 16 KiB.

Use the included [forecast example](../examples/forecast.json) or save a modified copy outside the checkout. The runner accepts data only and rejects extra fields or executable code.

```json
{
  "format": "kalshibot.rule.v1",
  "sample": 1,
  "rule": {"method":"forecast", "limit":60, "size":5, "move":0, "min_edge":2, "cost":1}
}
```

```sh
python3 -SB -m kalshi_toolbox.paper --demo --compare examples/forecast.json
```

A is the default price rule. B uses simulated probabilities and charges 1¢ per forecast. Supply `--rule` for a custom A. Use `--sample 2` to force the same sample on both sides. Changing the selected sample cannot establish out-of-sample performance.

The `method` can be `yes`, `no` or `forecast`. Set `limit` from 1 to 99, `size` from 1 to 20, adverse `move` from 0 to 10, required after-fee `min_edge` from 1 to 20 and `cost` from 0 to 100. Price rules ignore the last two fields.

## Compare forecast sources on identical quotes

Try two copies of the same 70% forecast. In this [four-market fictional example](../examples/forecast_pair), B's final estimate arrives one second after the last quote. No external service is involved.

```sh
python3 -SB -m kalshi_toolbox.paper \
  --books examples/forecast_pair/books.jsonl --outcomes examples/forecast_pair/outcomes.jsonl \
  --rule examples/forecast.json \
  --forecasts examples/forecast_pair/a.jsonl --compare-forecasts examples/forecast_pair/b.jsonl
```

| Observation | A | B |
| --- | ---: | ---: |
| Markets scored individually | 4 | 3 |
| Individual Brier score | 0.19 | 0.09 |
| Brier score on the three shared quotes | 0.09 | 0.09 |
| Net after fees and four forecast charges | $6.60 | $8.69 |

Lower Brier scores indicate smaller squared probability errors. B missed a loss. The two estimates agree on every shared quote. Swap the two filenames to check that the $2.09 difference reverses. Change the last time in a private copy of B to match A and rerun. Both ledgers should agree.

For a rule-based model, human estimates or AI, keep one timestamped file per source. Use `--compare-forecasts` to reuse A's forecast rule with B's estimates. Optionally add `--compare` with another forecast rule to change B's cost or entry settings.

- Trading replays use every quote independently, including missing or late responses. With simple forecast files, a missed opportunity still incurs the configured evaluation cost on an eligible book.
- **Matched** counts the first two-sided snapshot for each market with fresh answers from both sources, before cash, size or entry filters. It uses the latest available answer from each source at that instant. Both Brier scores and the midpoint use that same snapshot. Only settled matches enter the scores. Check the event count for correlated markets.
- **A only** and **B only** count markets with a usable answer from just one source. **Different times** means both supplied an eligible answer but never on a common quote. **Neither** includes markets without a usable two-sided book. Small or selective overlap limits what this comparison can establish.
- Try `--holdout-from 2031-03-03T00:59:00Z`. The last two markets have one shared forecast. With `--holdout-pct 50` the cutoff lands on the third quote, one second **after** that market's two forecasts. Neither estimate enters the holdout. The last market has just one timely answer, so the paired scores are withheld. Extra price moves affect trades while the shared accuracy scores stay fixed.

## Pay once per forecast request

A model can have the same accuracy and a different trading result. This [fictional timing exercise](../examples/forecast_pair) has four markets, two books per market, one 70% answer and one 1¢ charge per market. Both sources start at the same time. A replies at the first snapshot. B replies one millisecond later and must wait for the second snapshot.

```sh
python3 -SB -m kalshi_toolbox.paper \
  --books examples/forecast_pair/two_quotes.jsonl --outcomes examples/forecast_pair/outcomes.jsonl \
  --rule examples/forecast.json --requests examples/forecast_pair/early.jsonl \
  --compare-requests examples/forecast_pair/late.jsonl
```

| What changed | A | B |
| --- | ---: | ---: |
| Matched Brier score | 0.19 | 0.19 |
| Trades | 4 | 4 |
| Contracts per trade | 5 at 40¢ | 1 at 59¢ |
| Total request charges | 4¢ | 4¢ |
| Exchange fee estimate | 36¢ | 8¢ |
| Simulated net | $6.60 | $0.52 |

The gap comes from the two available books. It tells you nothing about the value of a millisecond in real markets. Add `--holdout-from 2031-03-03T00:59:00Z` to compare only the last two events. A leads by $1.04 there. Remove its most favorable event relative to B and A trails by $1.48.

### Record an attempt

Use `--requests` in place of `--forecasts` when you have a bill or an explicit cost per attempt. For B, choose either `--compare-requests` or `--compare-forecasts`. Keep each source in its own private JSONL file. The first line below records a failed call and the next one a retry.

```jsonl
{"ticker":"SIM-X","request_id":"TRY-1","requested_at":"2031-03-01T00:59:00Z","available_at":null,"yes_pct":null,"cost_microusd":1800}
{"ticker":"SIM-X","request_id":"TRY-2","requested_at":"2031-03-01T00:59:40Z","available_at":"2031-03-01T00:59:59Z","yes_pct":70,"cost_microusd":6200}
```

- Give each attempt a unique local ID of 1 to 128 letters, digits, underscores or hyphens. Keep provider IDs, prompts and credentials out of this file. Duplicate IDs and two answers for the same ticker and instant are rejected.
- Record the actual times with UTC offsets. An answer can first be used on a book at or after `available_at`. Age is measured from availability. An earlier request never moves into the holdout, even if its response arrives later. Each split includes only calls started within its window for its own markets.
- Set both response fields to null for an unanswered request. Enter an integer cost in millionths of a dollar. One cent is 10,000. Use zero for an unbilled attempt. Omitting failed attempts or other expenses biases results. The runner cannot verify completeness or reconcile a provider invoice.
- Itemized charges **replace** the rule's per-quote cost for that source. A recorded call consumes cash at its start time even if the response is missing, unused or late. Reusing an answer is free. At a shared timestamp the ledger settles positions, reserves request charges, then considers orders. An unaffordable recorded bill stops the study.
- The ledger reserves cumulative charges rounded up to whole cents. `--json` retains exact `forecast_cost_microusd` and, once settled, `net_microusd`. In `--decisions`, each row's cost is the change in the whole account's reserve since the preceding snapshot. Later charges appear in `cost_after_last_quote_cents`. Request IDs never enter either output.

## Test later events and worse prices

Freeze the two rules first. Run a chronological split with the last quarter of new events held out.

```sh
python3 -SB -m kalshi_toolbox.paper --demo --holdout-pct 25 --compare examples/forecast.json
```

On fictional sample 1, A earns 308¢ in the last 12 events and B loses 16¢. A leads by 324¢. Remove the single event that contributes most to that difference and just 1¢ remains. After a 1¢ worse entry price, the same test puts A behind by 13¢. Both examples lose money over the full 48 events. This exercise illustrates how to reject fragile comparisons.

For a recording, fix the timestamp before collecting new observations. Replace the example UTC boundary with yours.

```sh
python3 -SB -m kalshi_toolbox.paper --books ../paper-inputs/books.jsonl \
  --forecasts ../paper-inputs/forecasts.jsonl --outcomes ../paper-inputs/outcomes.jsonl \
  --rule ../paper-inputs/rule.json --compare ../paper-inputs/baseline.json \
  --holdout-from 2030-01-02T13:00:00Z --json
```

- **Earlier** uses only books, predictions and settlements strictly before the cutoff. Unsettled entries stay open. The earlier net can be withheld even when the later net is known.
- **Holdout** starts with fresh paper cash. Only events first observed on or after the cutoff qualify. A new ticker in an older event stays out. Pre-cutoff predictions are excluded. An event's first observation in the file may be later than its first listing on the exchange.
- **Worse fills** replay every decision on those later events with 1¢ and 2¢ added to the configured adverse move. A price limit can now skip a trade, so a worse fill assumption can improve the total. A combined move above 10¢ skips that scenario for both rules.
- **A minus B** subtracts B's net from A's. The adjusted difference removes the largest positive contribution to that difference from any one event, including forecast costs. It holds other trades fixed. The two rules can have different best events. If either has an open position, the difference is withheld.

`--holdout-pct` rounds the number of reserved events up. Events first seen at the same instant stay together, so the actual fraction can be larger. Both sides need at least one new event. Use `--holdout-from` to keep the boundary fixed when appending records. Holdout output is aggregate only. Omit both split flags to inspect a private `--json --decisions` ledger.

Changing rules after seeing these outcomes turns this slice into development data. Reserve new observations before drawing another conclusion. A positive comparison can still be a loss. Inspect absolute net, traded events, costs, missing observations and unresolved positions before interpreting it.

## How long is cash tied up?

Try a $10 paper account. An entry may cost at most $3 including fees. All open fills in one event may cost at most $4 together. The runner skips a fill that does not fit.

```sh
python3 -SB -m kalshi_toolbox.paper --demo --holdout-pct 25 \
  --cash-cents 1000 --order-cents 300 --event-cents 400 \
  --settlement-delay-minutes 1440 --compare examples/forecast.json --explain
```

On sample 1, the price-only rule misses a winning order for five contracts when the previous trades stay open another day. That order would have paid 500¢ on an entry of 230¢. Saving 9¢ in fees leaves a 261¢ drop in net.

| Last 12 fictional events | Contracts | Peak committed | Realized drawdown | Zero-payout drawdown | Net |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Buy YES | 33 | $2.89 | $3.15 | $5.54 | +$3.08 |
| A · settle 24h later | 28 | $9.53 | $3.69 | $9.53 | +$0.47 |
| B · forecast | 15 | $2.04 | $2.10 | $3.06 | −$0.16 |
| B · settle 24h later | 15 | $5.04 | $2.04 | $5.16 | −$0.16 |

- `peak_open_cost_cents` counts the most money committed at once in open fills, including fees. `peak_event_cost_cents` takes the largest simultaneous total for one event.
- `realized_drawdown_cents` measures the largest drop from a realized net high, including forecast expenses. `zero_payout_drawdown_cents` also subtracts all open entry costs at each point before taking the worst drop. It assumes no offsets or proceeds. Simultaneous losses may be impossible for related markets. Both drawdowns round up to cents after measuring exact request costs.
- In JSON, compare `holdout` with `delayed`. The latter shifts known settlement times by a positive whole number of minutes. Quotes, forecast timestamps, recorded bills and frozen signals stay fixed. An outcome at the same instant as a new quote frees capacity first. Unfunded recorded bills stop the study. Open fills still withhold net. Price stresses run separately.

Run `python3 -SB -m examples.10_settlement_delay` to [repeat all six samples](../examples/10_settlement_delay.py). Require B to earn a positive net, beat A and have no greater zero-payout drawdown on both timelines in at least four samples. Only 3 and 6 pass. In sample 5, waiting improves A's net by skipping a loss. With $1,000 in starting cash, moving settlement leaves fills and net unchanged on all six samples. These familiar fixtures test the software. Use unseen events to test a strategy.

## Would switching rules have helped?

Start with fixed rule A and one alternative B. Split the recording into one warmup and three test windows. At each new window, choose B only if its cumulative net in fully observed prior windows exceeds A's. Keep A on a tie or if nothing has finished.

```sh
python3 -SB -m kalshi_toolbox.paper --demo --walk-forward 3 --compare examples/forecast.json
```

On fictional sample 1, the forecast rule leads by $8.14 after the warmup. The next 12 events cost it $6.13 while buying YES earns $2.72. By the second decision the lead has vanished.

| Window | Prior B minus A | Pick | Fixed A | Forecast B | Selected after monitoring |
| --- | ---: | :---: | ---: | ---: | ---: |
| First | +$8.14 | B | +$2.72 | −$6.13 | −$6.13 |
| Second | −$0.71 | A | +$0.47 | +$3.82 | +$0.35 |
| Third | +$2.64 | B | +$3.08 | −$0.16 | −$0.16 |

The second window costs 12¢ to keep observing B even though A was selected. Over all three tests the selector loses $5.94 and fixed A earns $6.27. Counting the 12¢ warmup forecast bill brings the gap to **−$12.33**. The warmup's hypothetical trades never enter the test profit.

### Try the same experiment in Python

```python
from kalshi_toolbox.paper.study import synthetic
from kalshi_toolbox.paper.windows import walk_forward
from kalshi_toolbox.workbench import Rule

for sample in range(1, 7):
    result = walk_forward(
        *synthetic(sample), rule=Rule("yes"), other=Rule("forecast", cost=1), windows=3,
    )
    base = result["summary"]
    stressed = result["stress"][-1]
    print(sample, base["gap_after_setup_cents"],
          base["gap_after_setup_without_best_event_cents"], stressed["gap_after_setup_cents"])
```

Require all three gaps to be positive on four of six samples. Only samples 3 and 6 qualify. Replace the second rule with `Rule("no")` to try two price rules. None qualify. These six familiar fixtures help find mistakes in the evaluation. Reserve new data before making a performance claim.

### How to read the windows

- **Inputs.** Use `--books`, `--outcomes`, `--rule` and `--compare` for recordings. Add one shared `--forecasts` file or [request log](#pay-once-per-forecast-request) when using a forecast. Python also accepts [trusted decision functions](STRATEGY_TESTING.md#write-a-decision-function). The callback sees each eligible quote once, in time order.
- **Timing.** Fix the market list, observation schedule, window count and candidate rules ahead of time. Windows group distinct event debut timestamps as evenly as possible. Ties stay together. A later quote or listing from the same event stays with that event. A prior window becomes eligible only after its last settlement and recorded charge, strictly before the next choice. Overlap can delay a whole window. Missing outcomes, even on skips, withhold combined totals.
- **Costs.** The selector pays once for the shared stream. A forecast rule's standalone net includes that same cost. A standalone price rule needs no forecasts. For this comparison the estimate covers every snapshot, including skipped and unusable books. Recorded attempts replace that estimate and include failed calls. Charges affect available cash at the time incurred. Each window rounds total forecast cost up to whole cents.
- **Interpretation.** Each window gets fresh paper cash. Overlapping windows can commit that budget simultaneously. The sums compare experiments and do not represent one funded account. Removing the strongest relative event subtracts its contribution without reallocating capital. Worse-price checks keep the original selections and proposals. The report omits price moves beyond the 10¢ bound. Use `--json` for the aggregate figures.

## Explain a change in profit

[Open the missed fill](https://kalshi-community.vercel.app/#missed-fill) or replay the same case in Python. This example uses worse prices and produces a higher simulated profit.

```sh
python3 -SB -m kalshi_toolbox.paper --demo --sample 5 --rule examples/forecast.json --holdout-pct 25 --explain
```

In the last 12 fictional events, net rises from $1.86 to $3.46 after a 2¢ adverse move. The difference breaks down as follows.

| Change from the original holdout | Effect on net |
| --- | ---: |
| 15 contracts still fill at 2¢ more each | −30¢ |
| Four losing contracts at 46¢ no longer fill | +184¢ |
| Trading fees fall from 33¢ to 27¢ | +6¢ |
| Forecast charges stay at 12¢ | 0¢ |
| Total change | **+160¢** |

With two rules, `--explain` shows A minus B. With a holdout, it also compares each stressed rule to its own original holdout. The runner pairs the smaller quantity on the same market and side across the two runs. Entry prices account for the difference on this shared quantity. A later fill can still match an earlier one. This count is separate from scoring forecasts at identical timestamps.

An added contract contributes its settlement payout less entry price. A removed contract has the opposite sign. Changing sides counts as removing the old contracts and adding the new ones. Positive fee and forecast effects mean lower charges. The components describe the difference between the two runs. They cannot establish why a market moved or what liquidity would have been available between observations.

With `--json`, look for `gap_breakdown` and `change_from_holdout`. Values ending in `_cents` use each ledger's rounded forecast charges. The fields ending in `_microusd` retain exact request costs. Open risk on either side withholds the affected breakdown. The default output stays aggregate. Keep any experiments using your own data private.

## Capture a public order book

From the repository root, use one public market ticker you choose. Like the optional one-quote example with a ticker, this command requires network access. It makes anonymous HTTPS GET requests to Kalshi's [market](https://docs.kalshi.com/api-reference/market/get-market) and [order book](https://docs.kalshi.com/getting_started/orderbook_responses) endpoints. There is no API key, account lookup, order route, scheduled polling or model call. Kalshi receives the requested ticker and your connection metadata.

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

### Capture several markets together

Fix the tickers **and their order** before collecting a comparison. Replace both placeholders. Reuse the private directory from above or create a new one.

```sh
study=$(mktemp -d) && python3 -SB -m kalshi_toolbox.paper.capture YOUR-FIRST YOUR-SECOND >> "$study/books.jsonl" &&
  python3 -SB -m kalshi_toolbox.paper --books "$study/books.jsonl"
```

For 2 to 20 distinct tickers the tool reads [market metadata](https://docs.kalshi.com/api-reference/market/get-markets) once and [the books](https://docs.kalshi.com/api-reference/market/get-multiple-market-orderbooks) once. It validates every ladder and keeps only the best bids. Each row gets the same local receipt time. This is one HTTP response. Prices may have changed at different times. The replay processes ties in input order, so an earlier fill can consume cash or event capacity.

The tool checks each requested market. It cannot tell whether your list covers an entire event. An empty ladder is evidence of an unavailable quote and stays in the output. A missing market, duplicate, mismatched book, clock reversal, oversized response (over 1 MiB) or invalid last row stops the command before it prints any rows. Check the exit status. Use a single writer and keep incomplete runs separate.

For settlement, pass the same list with `--settlement`. If any payout is still provisional, the group emits no outcomes. For markets closing days apart, request each finalized ticker separately and keep unresolved positions open.

Choose the rule before collecting test records. To compare the two browser exports, add `--rule /path/to/rule.json --compare /path/to/baseline.json`. For a forecast rule, record the actual response time and collect a fresh book **after** the prediction is available.

## Record decisions before settlement

Try the [four-market walkthrough](../examples/09_forward_check.py) from the checkout. It runs without keys, dependencies, a model or a network connection.

```sh
python3 -SB -m examples.09_forward_check
```

A uses forecasts and B uses prices alone. The second order in their first event exceeds the shared example event cap for each rule. In market C the forecast arrives after the only quote. B takes a loss that A skips. The fourth market has no usable book. Leaving its outcome out withholds **all** totals.

| Fictional result at the original prices | Amount |
| --- | ---: |
| A after trading fees and four forecast charges | +$1.71 |
| B after trading fees | +$0.15 |
| A minus B | +$1.56 |
| Same gap after removing the most favorable event | −$0.02 |

Removing C takes out its forecast charge as well as B's loss. The other three requests cost 1.8¢ in total, rounded up to 2¢. The example fails a simple requirement that the advantage survive removal of one event.

### Use a private receipt

Choose the rules, markets, timing and acceptance criteria first. Keep the inputs, source revision and original digest outside Git. Use a private directory for each run. With `study` set to that directory and [books recorded](#capture-several-markets-together), run this **before the first close**.

```sh
python3 -SB -m kalshi_toolbox.paper --books "$study/books.jsonl" \
  --freeze "$study/receipt.json"
```

This uses the default price rule. Add `--rule` and `--compare` for browser exports, plus `--forecasts` or `--requests` for recorded answers and charges. You can also use `freeze` with a trusted Python `Strategy` as in the walkthrough. Freeze takes no outcomes. It checks the local clock before and after the decisions. All observations must be in the past or present and every market must still be open.

Copy the printed SHA-256 into a separate private record now. Keep it with the rejection criteria. Later, set `digest` to that original value. First check progress, then provide the independently recorded [binary outcomes](#use-a-local-recording).

```sh
python3 -SB -m kalshi_toolbox.paper --score "$study/receipt.json" --sha256 "$digest"
python3 -SB -m kalshi_toolbox.paper --score "$study/receipt.json" --sha256 "$digest" \
  --outcomes "$study/outcomes.jsonl" --json
```

Scoring reads only the receipt and outcomes. It never calls the strategy or model again. Use one settlement per recorded ticker, including skips. A valid incomplete file returns `status=pending` with no scenario totals. Extra tickers, duplicates, outcomes before the recorded close and future timestamps stop the run. This protocol excludes early resolutions. Keep those cases separate without changing the original timestamps.

The private receipt contains identifiers, simulated fills, charges by event and checksums of the full decision rows. The base case and up to two adverse moves reuse the original proposals. Moves beyond the 10¢ bound are omitted. The program creates a new file only, with owner-only permissions on POSIX and a 16 MiB limit. Keep the original inputs for a full audit. The digest detects changes relative to the copy you kept. It cannot authenticate timestamps, enforce preregistration or prove that a simulated order could have filled.

## Use a local recording

Keep the three files separate in a private directory. Each line is one JSON object. All timestamps need an explicit UTC offset. Preserve the original observation times. Never backdate a prediction or paste a settlement into a model prompt.

**books.jsonl** must be chronological. Each ticker and capture time pair is unique. The two bid ladders below match the [Kalshi order book format](https://docs.kalshi.com/getting_started/orderbook_responses). Record both sides, even when one is empty.

```json
{"ticker":"SIM-X","event_ticker":"SIM","captured_at":"2031-03-01T01:00:00Z","close_time":"2031-03-01T02:00:00Z","orderbook_fp":{"yes_dollars":[["0.3700","3.05"]],"no_dollars":[["0.6000","5.00"]]}}
```

**Why did a rule skip?** Check `summary.reasons` first. A capture with both ladders present can still have less than one whole contract available at the best ask. For that side the runner reports `empty` if the price passes. It never reaches for a deeper price.

When a book is unavailable, the text summary and `summary.book_issues` also count data problems. These are counts of snapshots, including those that an existing position would already block. They do not add to the number of skipped trades. `--decisions --json` adds a private `book_issue` on each affected row.

| Book issue | What to check |
| --- | --- |
| `empty_book` | Both bid ladders are empty. Verify the ticker and check a later observation. |
| `missing_yes_bids` | No YES bid supplies a NO ask. The study requires both sides even for a YES rule. |
| `missing_no_bids` | No NO bid supplies a YES ask. Keep the missing side empty. |
| `ask_above_99c` | Rounding the ask up would exceed the highest supported whole-cent price. |
| `unspecified` | A Python caller provided no book or reason. Use the recording parser to preserve the cause. |

A malformed or crossed book still stops the replay. No rule can turn it into a trade.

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

## Review a signal ledger offline

Try a one-contract forecast on fictional sample five. This example was chosen to show how entry fees can reverse a gain. It does not test a real strategy. From the checkout on Python 3.12 or newer, run

```sh
python3 -SB -m kalshi_toolbox.paper.dashboard --demo --output data/example-ledger.html
python3 -SB -m kalshi_toolbox.paper.dashboard --demo --stats
python3 -SB -m kalshi_toolbox.paper.dashboard --demo --json
```

Open `data/example-ledger.html`. The [browser builder](https://kalshi-community.vercel.app/) reproduces the same case with Forecast, sample 5, one contract, a 60¢ price limit, a 2¢ minimum edge, zero adverse move and zero forecast cost. The 24 entries earn 37¢ gross. The example charges 45¢ in entry fees and finishes 8¢ down. Look for the first point where the two lines fall on opposite sides of zero.

To inspect only local signals, omit `--demo`. The report reads the SQLite signal ledger configured by `PAPER_TRADING_DB` and defaults to `paper_ledger.html` beside it. The older `paper_dashboard.html` is left alone. Choose an unused `.html` destination for a separate copy. Reusing a file generated by this report replaces it. The page works without scripts, network requests or external fonts. Signal numbers correspond to local row IDs. Market names, tickers, strategies and model notes stay out of the file. Keep local reports private.

The report groups results by posting time and shows settled signals only in the totals. Each simulated entry represents **one contract**. It uses the [same illustrative fee function](../kalshi_toolbox/workbench.py) as the builder. Real prices and fees may differ. A sub-cent entry withholds the fee comparison. Missing or conflicting outcome records withhold the summary. Neither chart includes model charges or capital committed to pending signals. The raw SQLite ledger, dashboard gross column and legacy `--stats` remain before fees.

### Compare gross and estimated net

`--stats` and `--json` print aggregates without generating an HTML file. Omit `--demo` to read the SQLite ledger. Reporting reads one snapshot in read-only mode. It selects amounts, sides, row numbers and dates without fetching titles or notes. Treat aggregate reports as private.

| Fictional example | USD | Meaning |
| --- | ---: | --- |
| `gross_pnl` | +0.37 | Verified settled payouts minus entry costs |
| `estimated_entry_fees` | 0.45 | General taker estimate on one contract per settled signal |
| `estimated_net_pnl` | −0.08 | Gross minus those fees |
| `estimated_drawdown` | 2.64 | Largest cumulative decline from a prior high after estimated fees |

Drawdown groups results recorded at the same time and starts at zero. It excludes unrealized changes. A void assumes a full refund. A gross break-even can still lose the fee. A pending record contributes no payout. A settled sub-cent entry withholds the combined fee estimate, estimated net and estimated drawdown. With no settlements, the four amounts above are unavailable. Inconsistent results stop the numeric report. Costs for forecasts, slippage and missed fills are absent. Use [the recorded study](#use-a-local-recording) to include more of these effects.

**Compatibility.** Stored `signals.pnl` stays gross. The tracker leaves the existing schema and rows intact. `get_stats()` keeps `total_pnl` rounded to cents, gross win and loss counts, win rate, average, best and worst. It also returns the four fields above. The terminal command `python -m kalshi_toolbox.paper.runner --stats` uses the same calculation. New scalar results round to four decimal places, with ties to even, before classifying a win, loss or push. If an old entry fails the consistency check, keep the original ledger for investigation.

## Check the optional AI signal logger

For an offline comparison, stick with `kalshi_toolbox.paper` above. The older `kalshi_toolbox.paper.runner` uses the portfolio bot's ingestion and decision modules. A scan needs the project dependencies and configuration. It reads account data, uses the bot's market and analysis tables and can incur [model charges](AI_USAGE.md). Keep the working directory and all ledgers private. The signal path sends no exchange orders.

To check the full path without keys, run `python -m pytest -q tests/test_paper_scan.py` after installing the project and test dependencies. The test ingests a fictional market, substitutes a fixed model answer and reads the resulting signal from temporary SQLite. The observed midpoint is 60¢. A 59¢ ask after the answer is eligible. A 61¢ ask exceeds that proposal.

For a configured scan, `python -m kalshi_toolbox.paper.runner --ticker TICKER --max-markets 1` limits decisions to a single market. Replace `TICKER` with an eligible ticker. An unbounded scan is still the default. Each decision attempt counts, including failed attempts. A loop resets the count on each scan. A single decision may involve multiple billable calls. The limit cannot cap spending or prevent two workers from paying for the same analysis.

The scanner skips pending markets before analysis and checks again under a write lock before logging. It records a hypothetical single contract at a fresh whole-cent ask no higher than the proposal. A displayed size below one skips the signal. A missing size leaves liquidity unverified. The market can move before any actual fill. This ledger omits passed trades, uses gross returns and cannot measure a full strategy or its forecast cost. Use the timestamped study above to compare two sources on the same opportunities.

`--settle` checks pending signals using matching [finalized markets](https://docs.kalshi.com/getting_started/market_lifecycle) without running the model. `--stats` reads local records. A void without a payout counts as a simulated refund. A scalar market needs a confirmed dollar value for YES.

## How the portfolio bot records previews

`python3 -SB -m kalshi_toolbox.paper --demo` runs the local, fictional study above. The separate portfolio bot can read account data and call a paid model even in paper mode.

The bot records new directional paper proposals in `entry_previews`, a local SQLite table. One row represents the first saved proposal per ticker in that database. Immediate and allocated candidates share the same table. A preview creates no inventory, incurs no exchange fill and supplies no evidence of performance. Repeated scans never promote the preview or count it twice.

See [directional entry receipts](ENTRY_RECEIPTS.md) for the difference between an order acknowledgement and a confirmed fill.

For a private count, open the relevant local database read-only and run the following query.

```sql
SELECT count(*) AS previews FROM entry_previews;
```

The change adds a table on initialization and leaves prior positions untouched. Older versions could mark simulated entries as live. Existing rows still need independent reconciliation against exchange orders, fills and settlements before any account action. A local flag cannot prove who owns a position. Keep real and paper runs in separate directories and keep all databases private.
