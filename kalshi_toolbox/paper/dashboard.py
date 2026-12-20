"""Offline paper ledger and printable summary. No scripts or network resources.

Run the stand-alone example with
``python -m kalshi_toolbox.paper.runner --example example.html``.
A private --dashboard includes every title, ID and note in the HTML. Keep
the original file private even if the print view omits the signal list.
"""

from datetime import datetime, timezone
from fractions import Fraction
from html import escape
from itertools import groupby
from pathlib import Path

from kalshi_toolbox.paper import tracker
from kalshi_toolbox.paper.ledger_style import STYLE
from kalshi_toolbox.paper.review import dollars as _money, read_report, review_rows
from kalshi_toolbox.utils.execution_time import execution_time
from kalshi_toolbox.utils.local_html import write_local_html

# Match only the original generated paper dashboard on a first upgrade.
_LEGACY = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kalshi AI Bot — Paper Trading Dashboard</title>""".encode()


def _series(signals: list[dict]) -> list[tuple[float, float]]:
    """Group identical settlement times. Do not invent an intragroup gain or loss."""
    rows = [r for r in signals if r["outcome"] != "pending"]
    if not rows or any(r["estimated_net_pnl"] is None or not r["settled_at"] for r in rows):
        return []

    def at(row):
        # Reports already require precise offset-aware times. Standalone
        # curves may also be keyed by calendar dates.
        return datetime.fromisoformat(row["settled_at"])

    gross = net = 0
    values = [(0.0, 0.0)]
    for _, group in groupby(sorted(rows, key=at), key=at):
        for row in group:
            gross += round(10000 * row["pnl"])
            net += round(10000 * row["estimated_net_pnl"])
        values.append((gross / 10000, net / 10000))
    return values


def _plot(signals: list[dict]) -> str:
    values = _series(signals)
    if not values:
        return '<p class="empty">The chart starts with the first settlement.</p>'
    low = min(min(pair) for pair in values)
    high = max(max(pair) for pair in values)
    if low == high:
        return '<p class="empty">All settlements so far are flat after estimated fees.</p>'

    def y(v):
        return 166 - 152 * (v - low) / (high - low)

    def points(i):
        return " ".join(
            f"{n * 680 / (len(values) - 1):.2f},{y(pair[i]):.2f}" for n, pair in enumerate(values)
        )

    gross, net = points(0), points(1)
    zero = y(0)
    return f"""<div class="chart">
      <svg viewBox="0 0 680 180" preserveAspectRatio="none" role="img"
           aria-label="Cumulative paper results. Before fees {_money(values[-1][0])}.
           After estimated fees {_money(values[-1][1])}.">
        <path class="grid" d="M0 14H680 M0 90H680 M0 166H680"/>
        <path class="zero" d="M0 {zero:.2f} H680"/>
        <polygon points="0,{zero:.2f} {net} 680,{zero:.2f}" fill="#ff5714" fill-opacity=".07"/>
        <polyline points="{gross}" stroke="#686964" stroke-dasharray="6 6"/>
        <polyline points="{net}" stroke="#e84b0c"/>
      </svg>
      <div class="axis"><span>{_money(high)}</span><span>{_money(low)}</span></div>
    </div>
    <div class="axis ends"><span>Start</span><span>Latest settlement</span></div>"""


def _percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2%}".rstrip("%").rstrip("0").rstrip(".") + "%"


def _receipt(s: dict) -> str:
    """Explain one verified signal without treating unbooked payouts as zero."""
    if s["outcome"] == "pending":
        return "<div>No payout booked</div>"
    if s["outcome"] == "void":
        return f'<div>Entry refunded · {_money(s["entry_price"])} · No fee modeled</div>'
    yes = Fraction(str(s["settlement_price"]))
    entry = Fraction(str(s["entry_price"]))
    payout = yes if s["side"] == "YES" else 1 - yes
    label = f'{s["side"]} pays {_money(float(payout))}'
    if s["side"] == "NO":
        label = f'YES payout · {_money(s["settlement_price"])} · {label}'

    if all(round(value, 4) == value for value in (payout, entry)):
        gross = f'{_money(float(payout))} − {_money(s["entry_price"])}'
    else:
        gross = f'Rounded gross {_money(s["pnl"])}'
    fee = _money(s["estimated_fee"])
    net = _money(s["estimated_net_pnl"])
    return (
        f"<div>{label}</div><div>Estimated fee · {fee}</div>"
        f'<div class="receipt">Net estimate · {gross} − {fee} = {net}</div>'
    )


def _row(s: dict) -> str:
    status = s["outcome"]
    title = escape(s["market_title"] or "Untitled signal")
    when = execution_time(s["timestamp"])
    settled = (
        execution_time(s["settled_at"]).strftime("%Y-%m-%d %H:%M UTC")
        if s["settled_at"]
        else "Pending"
    )
    return f"""<tr>
      <td data-label="Entry UTC">{when:%Y-%m-%d %H:%M}</td>
      <td class="market"><details><summary>{title}</summary>
        <div class="note"><b>{escape(s["market_id"])}</b>
        <div>Settlement · {settled}</div>
        {_receipt(s)}
        <div>Method · {escape(s["strategy"] or "—")}</div>
        <p>{escape(s["reasoning"] or "No notes")}</p></div>
      </details></td>
      <td data-label="Side · Entry">{s["side"]} · {_money(s["entry_price"])}</td>
      <td data-label="Confidence">{_percent(s["confidence"])}</td>
      <td data-label="Outcome"><span class="badge {status}">{status.capitalize()}</span></td>
      <td data-label="Gross">{_money(s["pnl"])}</td>
      <td data-label="Est. net">{_money(s["estimated_net_pnl"])}</td>
    </tr>"""


def _pending(stats: dict) -> str:
    if not stats["pending"]:
        return ""
    count = stats["pending"]
    return f"""<section class="pending-card" aria-label="Pending scenarios">
      <div><h2>{count} pending {"signal" if count == 1 else "signals"}</h2>
      <p>Estimated total after fees if each pending unit pays $0 or $1.
      These scenarios make no prediction.</p></div>
      <dl><div><dt>If all lose</dt><dd>{_money(stats["if_pending_lose"])}</dd></div>
          <div><dt>If all win</dt><dd>{_money(stats["if_pending_win"])}</dd></div></dl>
    </section>"""


def _summary(stats: dict) -> str:
    wins, losses, pushes, voids = (stats[key] for key in ("wins", "losses", "pushes", "voids"))
    total = stats["settled"]
    rate = f"{stats['win_rate']:.1f}%" if wins + losses else "—"
    ratio = f'{stats["profitable"]} of {total-voids}' if total > voids else "—"
    counts = [("Wins", wins), ("Losses", losses), ("Pushes", pushes), ("Voids", voids)]
    bar = "".join(f'<span style="flex:{n}"></span>' for _, n in counts)
    labels = "".join(f"<div><dt>{name}</dt><dd>{n}</dd></div>" for name, n in counts)
    return f"""<section class="breakdown card">
      <h2>Settled signals</h2>
      <div class="count">{total} <span>of {stats["total_signals"]} total</span></div>
      <div class="bar" aria-hidden="true">{bar}</div>
      <dl class="counts">{labels}</dl>
      <dl class="metrics">
        <div><dt>Win Rate (before fees)</dt><dd>{rate}</dd></div>
        <div><dt>Profitable after est. fees</dt><dd>{ratio}</dd></div>
        <div><dt>Total P&amp;L (before fees)</dt><dd>{_money(stats["total_pnl"] if total else None)}</dd></div>
      </dl>
    </section>"""


def _render(signals: list[dict], stats: dict, at: datetime, *, example: bool) -> str:
    marker = "fictional-paper-v1" if example else "private-paper-v1"
    mode = "Fictional example" if example else "Private · Paper only"
    context = (
        "Invented markets · No real orders" if example else "One simulated contract per signal"
    )
    total = stats["settled"]
    value = _money(stats["estimated_net_pnl"]) if total else "Waiting for settlement"
    impact = ""
    if total and stats["total_pnl"] >= 0 > stats["estimated_net_pnl"]:
        message = (
            "Estimated fees turn a flat result into a loss."
            if stats["total_pnl"] == 0
            else "Estimated fees exceed the gross gain by "
            + _money(-stats["estimated_net_pnl"])
            + "."
        )
        impact = f'<p class="impact">{message}</p>'
    rows = "".join(map(_row, signals)) or '<tr><td colspan="7">No paper signals yet.</td></tr>'
    return f"""<!doctype html>
<!-- kalshi-toolbox:{marker} -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{mode} · Paper ledger · KalshiBot</title>
<style>{STYLE}</style>
</head>
<body>
<header><div class="wrap">
  <strong class="brand"><svg aria-hidden="true" width="27" height="27" viewBox="0 0 32 32">
    <path fill="#ff5317" d="M2 3.5h7.8v25H2zM11.6 15.9 21.8 3.5h9.4L20.5 15.9l10.9 12.6h-9.9z"/>
  </svg>KalshiBot</strong>
  <span class="mode">{mode}</span>
</div></header>
<main class="wrap">
  <div class="intro">
    <div><h1>Paper ledger<span>.</span></h1><p>{context}</p></div>
    <time datetime="{at.isoformat()}">{at:%Y-%m-%d · %H:%M UTC}</time>
  </div>
  <div class="overview">
    <section class="plot card" aria-label="Cumulative paper performance">
      <div class="top"><h2>P&amp;L after estimated fees</h2><span>Fees {_money(stats["estimated_fees"])}</span></div>
      <div class="value{" waiting" if not total else ""}">{value}</div>
{impact}
      {_plot(signals)}
      <div class="legend"><span>Before fees</span><span>After estimated fees</span></div>
    </section>
    {_summary(stats)}
  </div>
{_pending(stats)}
  <details class="explain"><summary>How the numbers work</summary>
    <p>Gross P&amp;L excludes Kalshi trading fees. Each signal models one contract.
    The net estimate subtracts the selected side’s entry price and an estimated
    general taker fee from its payout. NO pays the complement of the YES payout. A push still costs a fee.
    A void models a refund without a fee. Actual costs and fills may differ.</p>
    <p>The chart groups simultaneous settlements. Win rate uses only gross wins and losses.
    Profitability counts positive net results among non-void settlements. The average includes refunds.
    Pending scenarios assume binary payouts. The individual outcomes may be related.
    Confidence is the recorded input. Entry prices and payouts display up to four decimals.</p>
    <p>These figures exclude rejected decisions, model costs and unrealized changes in open prices.
    A local ledger cannot establish actual fills or completeness.</p>
    <dl class="metrics">
      <div><dt>Avg Return / Trade (before fees)</dt><dd>{_money(stats["avg_return"] if total else None,4)}</dd></div>
      <div><dt>Best trade before fees</dt><dd>{_money(stats["best_trade"] if total else None)}</dd></div>
      <div><dt>Worst trade before fees</dt><dd>{_money(stats["worst_trade"] if total else None)}</dd></div>
    </dl>
  </details>
  <section id="history">
    <h2>Signal history</h2>
    <p>Open a market to inspect the payout and notes. Outcomes are shown before fees.</p>
    <div class="table card" tabindex="0" role="region" aria-label="Paper signals">
      <table>
        <thead><tr><th>Entry UTC</th><th>Market</th><th>Side · Entry</th><th>Confidence</th>
        <th>Outcome</th><th>Gross</th><th>Est. net</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    <p class="privacy">Print view omits signal history. The HTML file contains all details. Check browser headers and footers for file paths.</p>
  </section>
  <footer>Paper simulation · One unit per signal · Estimated fees · Model costs excluded
    <p>Win rate compares gross wins and losses. Profitability counts non-void settlements.
    This ledger cannot verify fills or complete coverage.</p></footer>
</main>
</body>
</html>
"""


def generate_html(output_path: str | None = None) -> str:
    """Render the operator's checked snapshot. Keep the original file private."""
    signals, stats = read_report()
    html = _render(signals, stats, datetime.now(timezone.utc), example=False)
    if output_path:
        write_local_html(output_path, html, legacy_header=_LEGACY)
    return html


def generate_example(output_path: str) -> None:
    """Write an invented example. A distinct marker protects private reports."""
    from kalshi_toolbox.paper import example

    signals, stats = review_rows(example.signals(), example.AS_OF)
    write_local_html(output_path, _render(signals, stats, example.AS_OF, example=True))


def dashboard_path() -> Path:
    db = Path(tracker.DB_PATH)
    return db.with_name(
        "paper_dashboard.html" if db.name == "paper_trades.db" else db.name + ".review.html"
    )


if __name__ == "__main__":
    out = dashboard_path()
    generate_html(str(out))
    print(f"Private paper ledger saved to {out}")
