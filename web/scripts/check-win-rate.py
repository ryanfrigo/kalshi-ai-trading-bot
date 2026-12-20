"""Compare all fictional win rate lab cases with an installed Python preview, offline."""

import csv
import io
import json
import subprocess
from decimal import Decimal
from pathlib import Path

from kalshi_toolbox.agent.edge import edge_report
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.settle import settlement_pnl
from kalshi_toolbox.utils.depth import review_depth

ROOT = Path(__file__).resolve().parents[1]
EXPORT = """
import { tenTrades, receiptsCsv } from "./lib/quotes.ts";
for(const model of ["taker","maker","none"]) {
  for(const grid of ["cent","direct"]) {
    for(const size of Array.from({ length:50 }, (_,i)=>i+1)) {
      for(const group of [1,3]) {
        const r = tenTrades(size, model, grid, group);
        console.log(JSON.stringify({model,grid,size,group,net:r.net,stress:r.withoutBest,csv:receiptsCsv(r)}));
      }
    }
  }
}
"""


def check(case):
    records = []
    payments = []
    running = Decimal(0)
    rows = list(csv.DictReader(io.StringIO(case["csv"])))
    assert len(rows) == 10
    for i, row in enumerate(rows):
        qty = 1 if i < 9 else case["size"]
        event = 1 + i // case["group"]
        win = i < 9
        assert [int(row[k]) for k in ("trade", "event", "contracts")] == [
            i + 1,
            event,
            qty,
        ]
        # One full fill. Use a quarter of the taker coefficient for the paid maker illustration.
        book = {
            "orderbook_fp": {"yes_dollars": [], "no_dollars": [["0.6000", str(qty)]]}
        }
        precision = "direct" if case["grid"] == "direct" else "non_direct"
        result = review_depth(
            book,
            side="yes",
            contracts=str(qty),
            limit="0.40",
            multiplier={"taker": "1", "maker": "0.25", "none": "0"}[case["model"]],
        )["precision"][precision]
        fee = result["fee_dollars"]
        price = Decimal("0.40")
        cost = qty * price
        net = Decimal(result["win_dollars" if win else "loss_dollars"])
        running += net
        assert [Decimal(value) for value in list(row.values())[3:]] == [
            price,
            cost,
            Decimal(fee),
            int(win),
            net,
            running,
        ]
        ticker = f"SAMPLE-{i}"
        records.append(
            dict(
                ticker=ticker,
                order_id=f"demo-{i}",
                action="buy",
                side="yes",
                count=qty,
                price=0.40,
                ts="2026-01-01T00:00:00Z",
            )
        )
        payments.append(
            settlement_pnl(
                dict(
                    ticker=ticker,
                    event_ticker=f"EVENT-{event}",
                    market_result="yes" if win else "no",
                    yes_count_fp=str(qty),
                    no_count_fp="0",
                    yes_total_cost_dollars=str(cost),
                    no_total_cost_dollars="0",
                    fee_cost=fee,
                    revenue_dollars=str(int(win)),
                    settled_time="2026-01-02T00:00:00Z",
                )
            )
        )

    reconciled, linked = reconcile_outcomes(records, payments)
    assert linked == 10
    data = edge_report(reconciled, "2026-01-03", settlements=payments)
    cash = data["settled_cash"]
    assert data["n_scored"] == 10
    assert cash["events"] == 1 + 9 // case["group"]
    assert Decimal(cash["net_dollars"]) * 10000 == case["net"]
    assert Decimal(cash["net_without_best_event"]) * 10000 == case["stress"]


def main():
    if not __debug__:
        raise SystemExit("Run without -O to keep assertions enabled")
    output = subprocess.check_output(
        ["node", "--input-type=module", "-e", EXPORT], cwd=ROOT
    )
    cases = [json.loads(line) for line in output.splitlines()]
    assert len(cases) == 600
    for case in cases:
        check(case)
    print("600 scenarios and 6,000 fictional receipts matched the Python preview.")


if __name__ == "__main__":
    main()
