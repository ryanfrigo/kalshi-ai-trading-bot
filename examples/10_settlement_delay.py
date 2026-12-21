"""Can we fund the next entry while the last one is still pending?

From a checkout run python3 -SB -m examples.10_settlement_delay
All books, forecasts, costs and payouts in this example are fictional.
"""

from pathlib import Path

from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.records import load_rule
from kalshi_toolbox.paper.study import Limits, synthetic
from kalshi_toolbox.workbench import RULE


def run(sample, cash):
    forecast, _ = load_rule(Path(__file__).with_name("forecast.json"))
    return check_holdout(
        *synthetic(sample), percent=25, rule=RULE, other=forecast,
        limits=Limits(cash=cash, per_order=300, per_event=400),
        settlement_delay_minutes=24 * 60, explain=True,
    )


def passes(case):
    a, b = case["summary"], case["comparison"]
    if a["net_cents"] is None or b["net_cents"] is None:
        raise ValueError("Cannot score an unsettled comparison")
    return (
        b["net_cents"] > max(0, a["net_cents"])
        and b["zero_payout_drawdown_cents"] <= a["zero_payout_drawdown_cents"]
    )


def check_control(sample):
    # With one market per event and ample cash, later payouts should
    # change the timing of risk but leave every entry and final net intact.
    control = run(sample, cash=100_000)
    for gap in control["delayed"]["change_from_holdout"].values():
        if gap is None or any(gap[key] for key in (
            "added_contracts", "removed_contracts", "retimed_contracts", "net_cents",
        )):
            raise ValueError("Inspect the high-cash control before interpreting the comparison")


def main():
    print("Fictional paper test · $10 · last 12 events · amounts in cents")
    print("A buys YES. B uses the example forecasts at 1¢ each.")
    print("B must beat A and zero, with no larger zero-payout drawdown on either timeline.")
    print("Sample    Timing   A net   B net   A peak   B peak   A draw   B draw   Pass")
    passed = 0
    for sample in range(1, 7):
        check_control(sample)
        result = run(sample, cash=1000)
        checks = []
        for key, label in (("holdout", "normal"), ("delayed", "+24h")):
            case = result[key]
            checks.append(passes(case))
            a, b = case["summary"], case["comparison"]
            print(
                f"{sample:>6} {label:>9} {a['net_cents']:>7} {b['net_cents']:>7} "
                f"{a['peak_open_cost_cents']:>8} {b['peak_open_cost_cents']:>8} "
                f"{a['zero_payout_drawdown_cents']:>8} {b['zero_payout_drawdown_cents']:>8} "
                f"{'yes' if checks[-1] else 'no':>6}"
            )
        passed += all(checks)
    print(f"{passed} of 6 pass both timelines. Target 4 of 6.")
    print("$1,000 control · unchanged fills and net on all six samples.")


if __name__ == "__main__":
    main()
