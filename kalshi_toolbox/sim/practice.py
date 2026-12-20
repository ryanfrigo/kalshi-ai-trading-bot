"""One set of fictional decisions, replayed with and without displayed size."""
import asyncio
import inspect
import json
import os
import random
from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from pathlib import Path

from kalshi_toolbox.sim import commands, starter
from kalshi_toolbox.sim.replay import PRICE_HELP, InvalidReplayLimit, _order_from, replay, summarize
from kalshi_toolbox.sim.review import FIELDS, write_review
from kalshi_toolbox.sim.synthetic import demo_days

ERRORS = {
    "price": PRICE_HELP,
    "seed": "Choose a seed from 0 to 4294967295.",
    "starter": "Choose a new .py file in a writable folder. Existing files are never overwritten.",
    "strategy": "Check the trusted .py file and its decide(market) return value. See docs/PRACTICE.md.",
    "simulation": "Replay stopped. Check local settings and the strategy's input units.",
    "report": "Choose a new .html path or a prior practice report in a writable folder.",
}


def _money(value):
    sign = "+" if value > 0 else "-" if value < 0 else ""
    return f"{sign}${abs(value):.2f}"


def _save_starter(destination: str) -> None:
    path = Path(destination).expanduser()
    if path.suffix != ".py":
        raise ValueError
    source = files("kalshi_toolbox.sim").joinpath("starter.py").read_bytes()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(source)


def _decisions(seed: int, strategy: str | None) -> tuple[list, dict]:
    """No generated signal, future outcome or earlier decision in the callback input."""
    calendar, outcomes = demo_days(seed=seed)
    rng = random.Random(f"fictional sizes {seed}")
    sizes = ("0.00", "1.50", "3.00", "5.75", "8.00", "12.00", "20.00")

    # Keep ordinary prints out of CLI JSON. A Python file can still perform any
    # action allowed to its author. This is explicitly a trusted-code interface.
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        decide = commands.load_decide(strategy) if strategy is not None else starter.decide
        if inspect.iscoroutinefunction(decide):
            raise ValueError
        for _, rows in calendar:
            for row in rows:
                del row["model_prob"]
                row["yes_bid_size_fp"] = rng.choice(sizes)
                row["yes_ask_size_fp"] = rng.choice(sizes)
                decision = decide(dict(row))
                if decision is not None:
                    decision = _order_from(decision)
                    # A rationale is unnecessary for a generated exercise.
                    decision.pop("rationale")
                row["_replay_decision"] = decision
    return calendar, outcomes


async def _compare(calendar: list, outcomes: dict) -> list:
    runs = []
    for limited in (False, True):
        result = await replay(
            calendar, lambda row: row["_replay_decision"], outcomes, require_depth=limited
        )
        runs.append((result, summarize(result)))
    return runs


def run_practice(
    *,
    seed: int = 6,
    strategy: str | None = None,
    starter_path: str | None = None,
    html: str | None = None,
    as_json: bool = False,
    out=print,
) -> int:
    def fail(code):
        data = {"source": "synthetic", "error": code}
        out(json.dumps(data) if as_json else ERRORS[code])
        return 1

    if type(seed) is not int or not 0 <= seed < 2**32:
        return fail("seed")
    if starter_path is not None:
        try:
            if strategy is not None:
                raise ValueError
            _save_starter(starter_path)
        except (OSError, ValueError, RuntimeError):
            return fail("starter")
    try:
        calendar, outcomes = _decisions(seed, strategy)
    except InvalidReplayLimit:
        return fail("price")
    except (Exception, SystemExit):
        return fail("strategy")
    try:
        runs = asyncio.run(_compare(calendar, outcomes))
    except Exception:
        return fail("simulation")
    if html is not None:
        try:
            write_review(html, runs, seed=seed, practice=True)
        except (ValueError, OSError, RuntimeError):
            return fail("report")

    full, displayed = ({k: s.get(k) for k in FIELDS} for _, s in runs)
    change = round(displayed["closed_pnl"] - full["closed_pnl"], 2)
    if as_json:
        out(
            json.dumps(
                {
                    "source": "synthetic",
                    "seed": seed,
                    "unlimited": full,
                    "displayed": displayed,
                    "pnl_change": change,
                },
                allow_nan=False,
            )
        )
    else:
        out(f"Fictional markets · seed {seed} · same strategy decisions in both runs")
        if starter_path:
            out("Saved a starter file. Edit COUNT and rerun with --strategy and that file.")
        out("Fill assumption       Settled contracts     Est. fees    Closed P&L")
        for label, s in (("Ample size", full), ("Displayed size", displayed)):
            fees, pnl = f"${s['fees']:.2f}", _money(s["closed_pnl"])
            out(f"{label:<22}{s['settled_contracts']:>17,}{fees:>14}{pnl:>14}")
        out(
            f"{displayed['depth_limited']} orders limited by size. Closed P&L changed by {_money(change)}."
        )
        if not full["fills"] and not displayed["fills"]:
            out("Neither run filled an order. Check the strategy inputs before interpreting zeros.")
        out(
            "Synthetic sizes are invented. Cash and later fills may differ. No live performance claim."
        )
        if html:
            out("Saved a private offline practice report.")
    return 0
