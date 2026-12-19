"""Private offline ledger for simulated signals. No network resources or JavaScript."""

from datetime import datetime, timezone
from html import escape
from pathlib import Path

from kalshi_toolbox.paper import tracker
from kalshi_toolbox.paper.tracker import get_all_signals, summarize_signals
from kalshi_toolbox.utils.local_html import write_local_html

# Match only the original generated paper dashboard on a first upgrade.
_LEGACY = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kalshi AI Bot — Paper Trading Dashboard</title>""".encode()


def _money(value, digits=2):
    if value is None:
        return "—"
    return ("−" if value < 0 else "") + f"${abs(value):,.{digits}f}"


def _series(signals: list[dict]) -> list[tuple[float, float]]:
    """Cumulative dollars in settlement order. Stop the chart if a row lacks P&L."""
    rows = [row for row in signals if row["outcome"] != "pending"]
    if not rows or any(r["estimated_net_pnl"] is None or not r["settled_at"] for r in rows):
        return []
    values = [(0.0, 0.0)]
    for s in sorted(rows, key=lambda row: (row["settled_at"], row["id"])):
        gross, net = values[-1]
        values.append((gross + s["pnl"], net + s["estimated_net_pnl"]))
    return values


def _plot(signals):
    values = _series(signals)
    if not values:
        return '<p class="empty">The chart needs settled signals with complete timestamps and costs.</p>'
    low = min(min(pair) for pair in values)
    high = max(max(pair) for pair in values)
    span = high - low or 1

    def y(v):
        return 160 - 140 * (v - low) / span

    def points(i):
        return " ".join(f"{n * 800 / (len(values) - 1):.2f},{y(pair[i]):.2f}"
                        for n, pair in enumerate(values))

    return f"""
    <div class="legend"><span>Before fees</span><span>After estimated fees</span></div>
    <div class="chart">
      <svg viewBox="0 0 800 180" preserveAspectRatio="none" role="img"
           aria-label="Cumulative simulated P&amp;L by settlement. Final estimate {_money(values[-1][1])}.">
        <path d="M0 {y(0):.2f} H800" stroke="#71958a" stroke-dasharray="4 6"/>
        <polyline points="{points(0)}" stroke="#bdcfc7" stroke-dasharray="5 5"/>
        <polyline points="{points(1)}" stroke="#9ff7b1"/>
      </svg>
      <span>{_money(high)}</span><span>{_money(low)}</span>
    </div>
    <div class="row"><small>Start</small><small>{len(values)-1} settlements</small></div>"""


def _row(s):
    status = escape(s["outcome"] or "unknown")
    badge = status if status in {"win", "loss"} else "other"
    confidence = f"{s['confidence']:.0%}" if isinstance(s["confidence"], (int, float)) else "—"
    title = escape(s["market_title"])
    return f"""<tr>
      <td data-label="Entry UTC">{escape(s["timestamp"][:16].replace("T", " "))}</td>
      <td><details><summary>{title}</summary><small>{escape(s["market_id"])}</small>
          <p>{escape(s["reasoning"] or "No notes")}</p></details></td>
      <td data-label="Side · Price">{escape(s["side"])} · {s["entry_price"]:.1%}</td>
      <td data-label="Confidence">{confidence}</td><td data-label="Strategy">{escape(s["strategy"] or "—")}</td>
      <td data-label="Outcome"><span class="{badge}">{status.upper()}</span></td>
      <td data-label="Gross">{_money(s["pnl"])}</td><td data-label="Est. net">{_money(s["estimated_net_pnl"])}</td>
    </tr>"""


def generate_html(output_path: str | None = None) -> str:
    """Render from one SQLite read. Signal details belong on the operator's device."""
    signals = get_all_signals()
    stats = summarize_signals(signals)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    metrics = [
        ("Total Signals", stats["total_signals"]),
        ("Settled", stats["settled"]),
        ("Pending", stats["pending"]),
        ("Win Rate (before fees)", f"{stats['win_rate']}%"),
        ("Total P&amp;L (before fees)", _money(stats["total_pnl"])),
        ("Avg Return / Trade (before fees)", _money(stats["avg_return"], 4)),
        ("Best trade", _money(stats["best_trade"])),
        ("Worst trade", _money(stats["worst_trade"])),
    ]
    cells = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in metrics)
    rows = "".join(map(_row, signals)) or '<tr><td colspan="8">No paper signals yet.</td></tr>'
    html = f"""<!doctype html>
<!-- kalshi-toolbox:private-paper-v1 -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Private paper ledger · Kalshi AI Trading Bot</title>
<style>
* {{box-sizing:border-box}}
body {{background:#f4f5ef;color:#17241e;width:min(1160px,92%);margin:auto;padding-bottom:35px;
       font:15px/1.5 'Avenir Next','Segoe UI',sans-serif;font-variant-numeric:tabular-nums}}
header,.row,.legend {{display:flex;align-items:center;justify-content:space-between;gap:14px}}
header {{padding:20px 0;border-bottom:1px solid #17241e}}
strong {{font-size:17px;letter-spacing:-.5px}}
small,dt,.legend,th,td span {{font:600 11px/1.4 ui-monospace,monospace;letter-spacing:.6px;text-transform:uppercase}}
h1 {{font:normal clamp(40px,4vw,58px)/1.1 Georgia,serif;letter-spacing:-2px;margin:28px 0 10px}}
h2 {{font-size:20px;letter-spacing:-.5px;margin:24px 0 12px}}
p,dt,small {{color:#52635a}}
p {{margin:8px 0 20px}}
.panel,dl,.table {{border:1px solid #cfd5ca;border-radius:12px;background:white;overflow:hidden}}
.overview {{display:grid;grid-template-columns:1.4fr 1fr;gap:16px}}
.panel {{padding:24px;color:white;background:#102b25;min-width:0}}
.panel small,.panel p {{color:#c9d9d1}}
.value {{font-size:clamp(30px,4vw,48px);font-weight:600;line-height:1.25;overflow-wrap:anywhere}}
.legend {{justify-content:flex-start;margin-top:16px;color:#bdcfc7;flex-wrap:wrap;gap:8px 20px}}
.legend span:last-child {{color:#9ff7b1}}
.legend span:before {{content:'';display:inline-block;width:19px;vertical-align:middle;border-top:2px dashed;margin-right:8px}}
.legend span:last-child:before {{border-top-style:solid}}
.chart {{height:180px;position:relative;padding-right:82px}}
.chart span {{position:absolute;right:0;font:12px monospace;top:13px}}
.chart span:last-child {{top:auto;bottom:13px}}
svg {{width:100%;height:100%}}
polyline {{fill:none;stroke-width:2.5;vector-effect:non-scaling-stroke}}
dl {{margin:0;display:grid;grid-template-columns:1fr 1fr;padding:8px 22px;gap:0 18px}}
dl div {{display:flex;flex-direction:column;justify-content:center;border-bottom:1px solid #dde2da;padding:14px 0}}
dl div:nth-last-child(-n+2) {{border:0}}
dd {{margin:5px 0 0;font-size:21px;font-weight:600}}
.table {{overflow-x:auto}}
table {{border-collapse:collapse;width:100%;font-size:14px}}
td,th {{text-align:left;padding:15px 13px;white-space:nowrap}}
td {{border-top:1px solid #dde2da;vertical-align:top}}
td:nth-child(2) {{min-width:245px;max-width:420px;white-space:normal;overflow-wrap:anywhere}}
td p {{margin-bottom:0}}
th {{color:#52635a}}
summary {{cursor:pointer;font-weight:600}}
summary:focus-visible {{outline:2px solid #b9620b}}
td span {{padding:5px 8px;background:#eef2eb;border-radius:4px}}
.win {{color:#06533f;background:#dbf6e0}} .loss {{color:#9c311d;background:#fce6df}}
@media(max-width:860px){{.overview{{grid-template-columns:1fr}}.panel{{padding:18px}}.row{{flex-wrap:wrap}}}}
@media(max-width:700px){{
  thead {{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}}
  table,tbody {{display:block}}
  tr {{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:18px;border-top:1px solid #cfd5ca}}
  tr:first-child {{border:0}}
  td,td:nth-child(2) {{display:block;padding:0;min-width:0;max-width:none;white-space:normal;overflow-wrap:anywhere;border:0}}
  td:nth-child(-n+2) {{grid-column:span 2}}
  td:nth-child(2) {{grid-row:1;font-size:16px}}
  td[data-label]:before {{content:attr(data-label);display:block;color:#52635a;font:600 11px/1.6 monospace;text-transform:uppercase}}
}}
@media(max-width:500px){{body{{font-size:14px}}header small{{max-width:96px;text-align:right}}.chart{{height:132px}}}}
</style>
</head>
<body>
<header><strong>Kalshi AI Trading Bot</strong><small>Private · Paper mode</small></header>
<main>
<h1>Paper ledger</h1>
<small>Simulated signals · Updated {now}</small>
<p>One hypothetical contract per signal. Gross P&amp;L excludes Kalshi trading fees.
The estimate subtracts one general taker fee per settled signal, with no charge for voids.
Actual costs and fills may differ.</p>
<div class="overview">
<section class="panel" aria-label="Simulated results">
<div class="row"><small>P&amp;L after estimated fees</small><small>Fees {_money(stats["estimated_fees"])}</small></div>
<div class="value">{_money(stats["estimated_net_pnl"])}</div>
{_plot(signals)}
</section>
<dl>{cells}</dl>
</div>
<h2>Signal history</h2>
<p>Expand a market for private reasoning. Outcomes use returns before fees.</p>
<div class="table" tabindex="0" role="region" aria-label="Paper signals">
<table>
<thead><tr><th>Entry UTC</th><th>Market</th><th>Side · Price</th><th>Confidence</th>
<th>Strategy</th><th>Outcome</th><th>Gross</th><th>Est. net</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</main>
</body>
</html>
"""
    if output_path:
        write_local_html(output_path, html, legacy_header=_LEGACY)
    return html


def dashboard_path() -> Path:
    db = Path(tracker.DB_PATH)
    return db.with_name("paper_dashboard.html" if db.name == "paper_trades.db" else db.name + ".review.html")


if __name__ == "__main__":
    out = dashboard_path()
    generate_html(str(out))
    print(f"Private paper ledger saved to {out}")
