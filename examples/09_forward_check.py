"""Record now, score later. A fictional clock, no keys, no model and no network.

From the checkout run python3 -SB -m examples.09_forward_check
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from kalshi_toolbox.paper.books import Top
from kalshi_toolbox.paper.forecasts import Forecast, Request, RequestLog
from kalshi_toolbox.paper.forward import freeze, score
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import Limits, Outcome, Snapshot
from kalshi_toolbox.workbench import Rule


def decide(market):
    """An intentionally simple challenger. Edit this function, then rerun."""
    if market["model_prob"] < 0.60:
        return None
    return {"side": "yes", "est_prob": market["model_prob"], "count": 3, "price": 0.60}


def main():
    quote = datetime(2031, 1, 1, tzinfo=timezone.utc)
    close = quote + timedelta(hours=1)
    books = [
        Snapshot("SIM-A", "ONE", quote, close, Top(4000, 6300, 300, 300)),
        Snapshot("SIM-B", "ONE", quote, close, Top(4900, 5300, 300, 300)),
        Snapshot("SIM-C", "TWO", quote, close, Top(5100, 5100, 300, 300)),
        Snapshot("SIM-D", "THREE", quote, close, None, book_issue="missing_yes_bids"),
    ]
    # Four calls cost 0.6 cents each. C arrives after its quote and D never answers.
    requests = RequestLog(tuple(
        Request(t, t, quote - timedelta(seconds=1), 6000, answer)
        for t, answer in (
            ("SIM-A", Forecast("SIM-A", quote, 70)),
            ("SIM-B", Forecast("SIM-B", quote, 65)),
            ("SIM-C", Forecast("SIM-C", quote + timedelta(seconds=1), 65)),
            ("SIM-D", None),
        )
    ))
    with TemporaryDirectory() as private:
        path = Path(private) / "paper.json"
        frozen = freeze(
            path, books, requests, rule=Strategy(decide, forecasts=True, size=3),
            other=Rule("yes", size=3), limits=Limits(per_event=200),
            simulated_at=quote + timedelta(minutes=1),
        )
        digest = frozen["sha256"]
        print("Fictional · A uses the forecasts. B uses prices only.")
        print("Frozen before close ·", frozen["markets"], "markets in", frozen["events"], "events")

        # From here on the strategy never runs again. All four markets must settle.
        later = close + timedelta(minutes=5)
        results = [Outcome("SIM-" + letter, later, letter == "A") for letter in "ABCD"]
        first = score(path, digest, results[:3], simulated_at=later)
        print(first["missing"], "missing outcome · totals withheld")
        final = score(path, digest, results, simulated_at=later)
        print("Extra price   A net   B net   A - B   Gap without best event (cents)")
        for row in final["scenarios"]:
            print(f"{row['extra_cents']:>10}¢ {row['A']['net_cents']:>7} {row['B']['net_cents']:>7}"
                  f" {row['net_difference_cents']:>7} {row['difference_without_best_event_cents']:>21}")
        print("Inspect C. Its answer came too late. Only the price rule took the loss.")
        print("Remove that event, including its forecast charge, and compare the gap again.")


if __name__ == "__main__":
    main()
