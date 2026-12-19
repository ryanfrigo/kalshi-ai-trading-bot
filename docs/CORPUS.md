# Check a price history before testing a strategy

A day with no active markets, a book with no usable ask and a broken price feed are three different observations. Keep them distinct. A missing quote should never become an apparent trading opportunity.

## Try three fictional records

```bash
kalshi-bot corpus-check --demo
```

The first record has a renamed price field. The second has valid quotes but no usable ask. The third passes. The examples run in memory. No account, strategy or data file is involved.

## Inspect existing files offline

```bash
kalshi-bot corpus-check --corpus data/corpus
kalshi-bot corpus-check --corpus data/corpus --start 20300101 --end 20300131 --require-depth --json
```

Replace the fictional dates with the desired inclusive UTC window. Without both boundaries the tool infers any missing endpoint from the first or last usable file. It cannot detect dates outside that range. `markets` counts market observations across usable days. The same market on different dates counts more than once. The command reports aggregate counts and fixed codes only. It reads no strategy, settlement cache, exchange settings or network resource.

| Exit | Meaning |
| --- | --- |
| 0 | Format checks passed. Read any warnings before comparing strategies. |
| 1 | Review required. A missing day, unreadable file or invalid record can bias the sample. |
| 2 | Invalid dates or a combination of fictional and local options. |

The backtester checks each file before passing rows to `decide`. It counts a damaged day as a gap and continues on valid days. The preflight flags a broken window even when part of it is usable. A file must have a canonical name, consistent timezone-aware timestamps, distinct markets and clean prices. Identical copies collapse with a warning. Conflicting duplicates or a known market changing its parent fail validation. A row containing a result, settlement timestamp or other recognized outcome field is rejected. The checks cannot prove that extra inputs were observable at decision time. Retain their provenance separately.

Missing events limit grouped comparisons. Missing size fields are warnings unless `--require-depth` makes them blocking. A displayed zero is a measured size. It does not guarantee a fill. A drop of more than half the market count on consecutive days is a heuristic warning. Seasonal changes can trigger it. Check the upstream source and pagination before concluding the sample changed. No diagnostic sends a notification or starts a process.

## Capture a day locally

```bash
python -m kalshi_toolbox.data.corpus --out-dir data/corpus
```

This command makes a bounded series of unauthenticated GET requests to Kalshi's [public production events endpoint](https://docs.kalshi.com/api-reference/events/get-events). It uses no exchange credentials or AI provider. It requests open events with nested markets and retains active markets still open when the pass finishes. The endpoint excludes multivariate events. An open event can contain inactive markets. The feed is a snapshot of prices and displayed quantities. It cannot prove a fill or show intraday changes.

Each successful pass creates an owner-only `markets_YYYYMMDD.jsonl.gz` under the chosen folder. The date is UTC. The command leaves an existing capture alone. Preserve a copy before deliberately using `--force` to replace today's file. The command does not create a schedule or distribute data. Keep your captures private and check [data permissions](https://kalshi-public-docs.s3.amazonaws.com/Kalshi-Developer-Agreement.pdf) before using any source for a shared or commercial project.

## What changed for earlier users

New captures read [fixed-point fields](https://docs.kalshi.com/getting_started/fixed_point_migration) directly. All four quotes and the last price must be dollar strings with at most four decimal places. Volume and open interest must be contract-count strings with at most two decimals. Unexpected units, missing fields and conflicting quotes stop the pass. Extra response fields are ignored. Explicit zero quotes are retained. Optional displayed sizes stay as fixed-point strings. The capture never derives size from volume.

The normalized format stores numeric dollar prices, contract counts, an aware close time, a market identifier and an optional category, event ID and displayed sizes. Each new row records the page sequence start as `capture_started_at` and the completion time as `ts`. Older files stamped the start and cannot prove when their last page became available. Keep those limitations in any historical comparison. A multi-page capture does not make every observation simultaneous.

## If capture stops

| Message | Check |
| --- | --- |
| `price_schema`, `volume_schema`, `size_schema` | Compare field names, units and precision with the current response contract. Keep the original data. |
| `unquoted` | The structure passed but there was no ask strictly between zero and one. Inspect liquidity and feed health separately. |
| `empty` | No active market remained open after pagination. Verify the event filter and response before drawing conclusions. |
| `conflicting_quotes`, `identity`, `duplicate_market`, `market_status` | Check book consistency, labels and the [market lifecycle](https://docs.kalshi.com/getting_started/market_lifecycle). |
| `timestamp`, `stale` | Check UTC, server response age, close times and a possible UTC date rollover. |
| `cursor`, `payload`, `nested_markets`, `oversize` or incomplete feed | Check the page contract and availability. A repeated cursor, an HTTP failure or exceeding 160 pages also stops capture. |

All of these failures stop before replacing the previous snapshot. Preserve gaps in the time series. Never backfill a missing historical quote from today's market.
