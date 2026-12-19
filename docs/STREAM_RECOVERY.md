# Recover an order book after a feed gap

A subscription has one sequence counter, even if it carries several markets. Each market needs its own replacement book. This client tracks both facts.

## Try it offline

```bash
python -m pytest -q tests/test_book_recovery.py
```

The tests use a fake socket, including 1,500 seeded deliveries with skips, duplicates, reversals and replacements. They need no network or key. Two fictional markets share subscription 7 in the simplest example.

| Sequence | Feed message | Delivered to book consumers | Books in sequence |
| --- | --- | --- | --- |
| 1 | Snapshot A | A | A |
| 2 | Snapshot B | B | A, B |
| 5 | Delta A, with 3 and 4 missing | None | None |
| 6 | Snapshot A | A | A |
| 7 | Delta B | None | A |
| 8 | Delta A | A | A |
| 9 | Snapshot B | B | A, B |

After 5, the client requests snapshots for A and B. The skipped B update still counts in the subscription sequence. Otherwise the valid A update at 8 would look like another gap. A new gap at any point invalidates every covered book on that subscription.

## Using the client

1. Register callbacks before starting the read loop. Subscribe to `orderbook_delta` for the exact tickers you need. An acknowledged subscription alone does not supply a book.
2. Replace the entire local book for a market on every `orderbook_snapshot`, including an empty snapshot. Apply only subsequent deltas to that book. A repeated subscribe can return a sequenced `ok` on the existing subscription. It does not refresh the existing books.
3. Check `ws.book_in_sequence(ticker)` before reading a cached book. Discard the cached copy when false. The client silently withholds unsafe deltas, so receiving no callback is possible.
4. Check that your own consumer processed every callback. Validate prices, sizes, timestamps and market lifecycle separately. After a callback error, require a replacement baseline. A positive sequence check cannot establish liquidity, freshness, valid prices, a running consumer or permission to trade.

On a gap the client sends `update_subscription` with `get_snapshot` and the remaining market tickers. If recovery stalls, it tries to unsubscribe and resubscribe. The old subscription stops delivering while this is in progress. A reconnect clears the previous sequence state. A slow or rejected recovery can leave a market unavailable. Reconcile fills and orders from authoritative account records separately.

Use one `run()` task per client. Cancelling that task closes its socket. An explicit `close()` also invalidates in-progress connections and clears subscription intent. Await the old task, then connect and subscribe again if needed. During automatic recovery the client keeps its requested channels and markets, releases a failed transport and opens a fresh one.

### Changes for existing consumers

Unacknowledged, retired or unrequested book streams, missing tickers, invalid sequence numbers and deltas before a first snapshot are dropped. Provide complete acknowledgments and identified snapshots in your fixtures. Other channels retain their own callback behavior. The client tracks message continuity only. Its local status is independent of any custom order book you build.

See Kalshi's [order book updates](https://docs.kalshi.com/websockets/orderbook-updates) and [connection messages](https://docs.kalshi.com/websockets/websocket-connection) for protocol details.
