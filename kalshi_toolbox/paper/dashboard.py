"""Render a private, offline paper signal report. No account or provider calls."""

import argparse
import json
from datetime import datetime, timezone
import os
from pathlib import Path
from stat import S_ISREG
import tempfile

from .signal_review import Summary, example, metrics, summarize
from .tracker import DB_PATH, get_stats, review_rows

REPORT = Path(DB_PATH).with_name("paper_ledger.html")
_MARKER = "<!doctype html>\n<!-- KalshiBot local paper ledger v1 -->\n"


def _money(units: int | None, *, detailed=False) -> str:
    if units is None:
        return "—"
    digits = 4 if detailed or units % 100 else 2
    return ("−" if units < 0 else "") + f"${abs(units) / 10000:,.{digits}f}"


def _chart(view: Summary) -> str:
    if len(view.gross) < 2:
        return '<div class="empty">The chart starts with the first verified settlement.</div>'
    series = view.gross + (view.estimate or [])
    # Outward whole-cent ticks keep sub-cent returns visible around zero.
    hi = max(100, -(-max(series) // 100) * 100)
    lo = min(-100, (min(series) // 100) * 100)
    n = len(view.gross) - 1

    def y(value):
        return 8 + 174 * ((hi - value) / (hi - lo))

    def curve(items):
        return " ".join(f"{i * 600 / n:.2f},{y(value):.2f}" for i, value in enumerate(items))

    labels, guides = [], []
    for value in (hi, 0, lo):
        at = y(value)
        guides.append(f'<path class="grid" d="M0 {at:.2f}H600"/>')
        if value == 0 or abs(at - y(0)) >= 21:
            labels.append(f'<span style="top:{at * 100 / 190:.2f}%">{_money(value)}</span>')
    paths = ""
    last = view.gross[-1]
    if view.estimate is not None:
        points = curve(view.estimate)
        last = view.estimate[-1]
        paths += f'<polygon fill="url(#wash)" points="0,{y(0):.2f} {points} 600,{y(0):.2f}"/>'
        paths += f'<polyline class="estimate" data-series="estimate" points="{points}"/>'
    return f"""
    <figure>
      <div class="plot">{"".join(labels)}
        <svg role="img" aria-label="Cumulative result over {n} settlement times"
             viewBox="0 0 600 190" preserveAspectRatio="none">
          <defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1">
            <stop stop-color="#ff581f" stop-opacity=".14"/>
            <stop offset="1" stop-color="#ff581f" stop-opacity=".02"/>
          </linearGradient></defs>
          {"".join(guides)}
          <polyline class="gross" data-series="gross" points="{curve(view.gross)}"/>
          {paths}
          <circle cx="600" cy="{y(last):.2f}" r="4" fill="{"#ed4200" if view.estimate else "#696962"}"/>
        </svg>
      </div>
      <figcaption><span>Start</span><span>{n} settlement {"times" if n != 1 else "time"}</span></figcaption>
    </figure>"""


def _difference(view: Summary, gross: int, estimate: int) -> str:
    if gross > 0 and estimate < 0:
        return "Entry fees turn this gain into a loss."
    if gross > 0 and not estimate:
        return "Entry fees consume the entire gain."
    if estimate <= 0:
        return "No margin remains for model costs or worse prices."
    best = max((r.gross - r.charge for r in view.rows if r.posted), default=0)
    return f"Without the strongest signal, the estimate is {_money(estimate - best)}."


def _metric(label, value) -> str:
    return f'<div><dt>{label}</dt><dd>{value}</dd></div>'


def _performance(view: Summary, pending: int) -> str:
    settled = len(view.rows) - pending
    wins = sum(row.result == "win" for row in view.rows)
    losses = sum(row.result == "loss" for row in view.rows)
    rate = f"{100 * wins / (wins + losses):.1f}%" if wins + losses else "—"
    gross = view.gross[-1] if settled else None
    estimate = view.estimate[-1] if settled and view.estimate else None
    difference = "Pending signals are excluded." if pending else "No settlements yet."
    legend = '<span class="dashed">Before fees</span>'
    if estimate is not None:
        difference = _difference(view, gross, estimate)
        legend = '<span class="solid">After estimated fees</span>' + legend
    elif settled:
        difference = "Fee estimate unavailable when a price uses a fraction of a cent."
    charge = gross - estimate if estimate is not None else None
    average = _money(round(gross / settled), detailed=True) if settled else "—"
    return f"""
    <section class="summary" aria-label="Paper results">
      <div class="trend">
        <p class="label">Settled · {"after estimated fees" if estimate is not None else "before fees"}</p>
        <div class="headline">
          <strong>{_money(estimate if estimate is not None else gross)}</strong>
          <div class="legend">{legend}</div>
        </div>
        {_chart(view)}
      </div>
      <div class="costs">
        <h2>Settlement breakdown</h2>
        <dl>
          {_metric("Total P&amp;L (before fees)", _money(gross))}
          {_metric("Estimated entry fees", _money(-charge if charge else charge))}
          {_metric("After estimated fees", _money(estimate))}
        </dl>
        <p class="finding">{difference}</p>
        <dl>
          {_metric("Win Rate (before fees)", rate)}
          {_metric("Avg Return / Trade (before fees)", average)}
        </dl>
      </div>
    </section>"""


def _table(view: Summary, pending: int) -> str:
    rows = []
    for row in view.rows:
        estimate = None if row.charge is None else row.gross - row.charge
        stamp = row.entered.strftime("%d %b %Y · %H:%M")
        value = _money(estimate)
        tone = "up" if estimate and estimate > 0 else "down" if estimate else ""
        rows.append(f"""
        <tr class="{"posted" if row.posted else "pending"}">
          <th scope="row"><span class="sr">Signal </span>#{row.number:02d}</th>
          <td class="when">{stamp}</td>
          <td>{row.side}</td>
          <td>{_money(row.entry)}</td>
          <td>{row.result.title()}</td>
          <td class="extra">{_money(row.gross)}</td>
          <td class="extra">{_money(row.charge)}</td>
          <td class="{tone}">{value}</td>
        </tr>""")
    if not rows:
        return '<p class="empty">No signals recorded. Open the fictional demo to explore a complete ledger.</p>'
    options = []
    for key, title, count in [("all", "All", len(rows)), ("posted", "Settled", len(rows)-pending),
                              ("pending", "Pending", pending)]:
        options.append(f'<input type="radio" name="show" id="{key}" class="sr"'
                       f'{" checked" if key == "all" else ""}{" disabled" if not count else ""}>'
                       f'<label for="{key}">{title} <span>{count}</span></label>')
    return f"""
    <section class="ledger" aria-labelledby="ledger">
      <h2 id="ledger">Signal log</h2>
      {"".join(options)}
      <div class="scroll" tabindex="0" role="region" aria-label="Signal log in entry order">
        <table><thead><tr>
          <th scope="col">Signal #</th><th scope="col" class="when">Entered · UTC</th>
          <th scope="col">Side</th><th scope="col">Entry</th><th scope="col">Result</th>
          <th scope="col" class="extra">Before fees</th><th scope="col" class="extra">Fee est.</th>
          <th scope="col">Net est.</th>
        </tr></thead><tbody>{"".join(rows)}</tbody></table>
      </div>
    </section>"""


_CSS = """
* { box-sizing:border-box }
:root { color:#1a1b18; background:#fbfbf9; font:15px/1.48 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  font-variant-numeric:tabular-nums; --muted:#63655e; --line:#dedfd9; --accent:#e34408 }
body,h1,h2,p,figure,dl,dd { margin:0 }
header { border-bottom:1px solid var(--line) }
main,header>div { width:min(1090px,93%); margin:auto }
header>div,.headline,dl>div,figcaption,.intro,.legend { display:flex; align-items:center; justify-content:space-between; gap:12px }
header>div { min-height:66px }
.brand { display:flex; align-items:center; font-size:20px; font-weight:710; letter-spacing:-.95px; gap:9px }
.brand svg { width:25px; height:22px; fill:#ff551e }
.meta,.label,.legend,footer,figcaption,.plot span,summary,dt { color:var(--muted); font-size:13px }
h1 { line-height:1.15; font-size:clamp(32px,4vw,44px); font-weight:625; letter-spacing:-.038em }
h2 { font-size:19px; letter-spacing:-.025em; font-weight:630 }
.intro { margin:46px 0 26px; align-items:flex-end }
.intro p { color:#555750; margin-top:8px }
.count { font-size:14px; margin-bottom:1px; white-space:nowrap }
.summary { background:white; border:1px solid var(--line); border-radius:14px; display:grid;
  grid-template-columns:1.83fr minmax(333px,1fr); box-shadow:0 2px 4px #272a2108 }
.trend,.costs { padding:27px 29px 24px; min-width:0 }
.costs { border-left:1px solid var(--line) }
.headline { flex-wrap:wrap; margin-bottom:22px; gap:5px 13px }
.headline strong { font-size:42px; line-height:1.25; font-weight:610; letter-spacing:-.032em }
.legend { font-size:12px; flex-wrap:wrap }
.legend span:before { content:""; display:inline-block; vertical-align:middle; width:15px; margin-right:6px }
.legend .solid:before { border-top:2px solid var(--accent) }
.dashed:before { border-top:2px dashed #898a84 }
figure { margin:0 8px 0 52px }
.plot { height:197px; position:relative }
.plot span { position:absolute; right:calc(100% + 12px); transform:translateY(-50%); white-space:nowrap; font-size:11px }
.plot svg { display:block; width:100%; height:100%; overflow:visible }
polyline,path.grid { vector-effect:non-scaling-stroke; fill:none; stroke-linejoin:round }
.grid { stroke:#e3e4de }
.estimate { stroke:var(--accent); stroke-width:2.3px }
.gross { stroke:#83847d; stroke-width:1.65px; stroke-dasharray:4 4 }
figcaption { margin-top:4px; font-size:12px }
dl { margin-top:16px }
dl>div { padding:8px 0 }
dd { font-weight:580; white-space:nowrap }
dl:first-of-type>div:nth-child(3) { border-top:1px solid var(--line); margin-top:4px; padding-top:12px }
dl:first-of-type>div:nth-child(3) dt { font-weight:600; color:#252622 }
.finding { padding-left:12px; margin:12px 0 20px; font-size:14px; border-left:3px solid #ff6729 }
dl:last-of-type>div { padding:4px 0 }
details { margin:14px 0 34px; color:#50514c; font-size:14px }
summary { cursor:pointer; width:max-content; padding:5px 0; font-weight:550 }
details p { margin:6px 0; max-width:86ch }
.ledger { padding:0 0 20px }
.ledger h2 { display:inline-block; margin-right:18px; font-size:22px; vertical-align:middle }
.sr { position:absolute; clip-path:inset(50%); width:1px; height:1px; overflow:hidden }
.ledger label { display:inline-block; padding:7px 11px; font-size:13px; cursor:pointer; border-radius:7px; color:var(--muted) }
.ledger label span { margin-left:3px }
.ledger input:checked+label { color:#191b16; font-weight:570; background:#eaeae5 }
.ledger input:disabled+label { cursor:default }
.ledger input:not(:disabled)+label:hover { background:#efefeb }
:focus-visible,.ledger input:focus-visible+label { outline:2px solid #a03106; outline-offset:2px }
#posted:checked~.scroll .pending,#pending:checked~.scroll .posted { display:none }
.scroll { overflow-x:auto; margin-top:13px }
table { border-collapse:collapse; width:100%; text-align:right; white-space:nowrap; font-size:14px }
th,td { border-bottom:1px solid #e1e2de; padding:13px 12px }
th { font-weight:530 }
th:first-child,th.when,td.when { text-align:left }
thead { background:#f2f3ef; border-top:1px solid var(--line); font-size:13px; color:#53554e }
tbody tr:hover { background:#f5f5f1 }
.when { font-size:13px; color:#55574f }
.up { color:#11643d }
.down { color:#a02d13 }
td:last-child { font-weight:600 }
.empty { padding:50px 12px; text-align:center; color:var(--muted) }
.hold { padding:24px; border:1px solid var(--line); background:#fff; border-radius:10px }
footer { border-top:1px solid var(--line); padding:18px 0 35px; margin-top:18px }
@media(max-width:920px) {
  .summary { grid-template-columns:1fr }
  .costs { border:none; border-top:1px solid var(--line) }
  .extra { display:none }
  .intro { align-items:flex-start; flex-direction:column; gap:4px }
}
@media(max-width:630px) {
  .meta { font-size:12px }
  header>div { min-height:56px }
  .intro { margin:27px 0 18px }
  .intro p,.count { font-size:14px }
  .trend,.costs { padding:18px }
  .headline strong { font-size:36px }
  .legend { gap:9px; font-size:11.5px }
  .plot { height:160px }
  figure { margin-left:46px }
  .when { display:none }
  .ledger h2 { display:block; margin-bottom:8px }
  .ledger label { padding:8px }
  th,td { padding:12px 4px; font-size:12px }
  .ledger .scroll { margin-top:8px }
}
@media print {
  body { background:white }
  .summary { break-inside:avoid }
  .ledger label { display:none }
  tr { break-inside:avoid }
  #posted:checked~.scroll .pending,#pending:checked~.scroll .posted { display:table-row }
  .scroll { overflow:visible }
}
"""


def _page(signals: list[dict], fictional: bool) -> str:
    caption = "Fictional sample 5" if fictional else "Private · Local only"
    date = datetime.now(timezone.utc).strftime("%d %b %Y at %H:%M UTC")
    context = ("Forecast rule · 1 contract · 48 markets" if fictional
               else "One hypothetical contract per signal. No account balances or live orders.")
    try:
        view = summarize(signals)
    except (ValueError, TypeError, KeyError, OverflowError):
        body = """<section class="hold"><h2>Results withheld</h2>
        <p>A signal and its outcome could not be reconciled. Check the local ledger before
        using these totals. No records were changed.</p></section>"""
        count = ""
    else:
        pending = sum(row.posted is None for row in view.rows)
        count = f"{len(view.rows) - pending} settled · {pending} pending"
        body = _performance(view, pending) + """
        <details><summary>How to read these numbers</summary>
        <p>Gross P&amp;L excludes Kalshi trading fees. The estimate subtracts a sample taker fee
        for one contract at each settled entry, rounded up to a cent. It assumes a full refund for
        a void. Market fees vary. Neither series includes model charges, missed fills or slippage.</p>
        <p>The chart groups settlements by the time they were recorded. Each step has equal width.
        Averages include refunds. Only wins and losses enter the win rate. Pending signals contribute
        no result. Market names, strategies and free text stay out of this file.</p>
        </details>""" + _table(view, pending)
    return _MARKER + f"""<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">
<title>Paper ledger · KalshiBot</title>
<style>{_CSS}</style>
</head><body>
<header><div>
  <span class="brand"><svg aria-hidden="true" viewBox="0 0 28 24">
    <path d="M0 0h6v24H0zM17 0h9L15 12l11 12h-9L6 12z"/></svg>KalshiBot</span>
  <span class="meta">{caption}</span>
</div></header>
<main>
  <div class="intro"><div><h1>Paper ledger</h1><p>{context}</p></div>
  <span class="count">{count}</span></div>
  {body}
  <footer>Simulated results · Generated {date}</footer>
</main></body></html>
"""


def _write(path: Path, page: str) -> None:
    if path.suffix.lower() != ".html" or path.is_symlink():
        raise ValueError("Choose a local HTML report path")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        info = path.lstat()
        if not S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileExistsError("Refusing to replace a linked or special file")
        with path.open("rb") as source:
            if source.read(len(_MARKER)) != _MARKER.encode():
                raise FileExistsError("Choose a new output path to preserve an existing file")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(page.encode("utf-8"))
            temp.flush()
            temp.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def generate_html(output_path: str | Path | None = None, *, fictional: bool = False) -> str:
    """Keep ledger labels, market identifiers and arbitrary strings out of the report."""
    page = _page(example() if fictional else review_rows(), fictional)
    if output_path:
        _write(Path(output_path), page)
    return page


def print_stats(*, fictional=False, as_json=False) -> None:
    """Print aggregate paper figures without creating an HTML report."""
    stats = metrics(summarize(example())) if fictional else get_stats()
    if as_json:
        print(json.dumps({
            "mode": "paper", "source": "fictional" if fictional else "local",
            "contracts_per_signal": 1, "unit": "USD", "scope": "settled",
            "fee_model": "general_taker_whole_cent_estimate",
            "excluded": ["model", "slippage", "missed_fills"],
            **stats,
        }, allow_nan=False, sort_keys=True))
        return

    def amount(key):
        value = stats[key]
        return _money(round(value * 10000)) if value is not None else "—"

    print(("Fictional" if fictional else "Local") + " paper ledger · one contract per signal")
    print(f"{stats['settled']} settled · {stats['pending']} pending · {stats['voids']} void")
    print(f"Total P&L (before fees)   {amount('gross_pnl')}")
    print(f"Estimated entry fees      {amount('estimated_entry_fees')}")
    print(f"After estimated fees      {amount('estimated_net_pnl')}")
    print(f"Estimated drawdown        {amount('estimated_drawdown')}")
    rate = f"{stats['win_rate']:.1f}%" if stats['wins'] + stats['losses'] else "—"
    average = amount('avg_return') if stats['settled'] else "—"
    print(f"Win rate (before fees)    {rate} · {stats['wins']} wins · {stats['losses']} losses")
    print(f"Avg return (before fees)  {average}")
    if stats["settled"]:
        print(f"Best and worst before fees   {amount('best_trade')} / {amount('worst_trade')}")
        if stats["estimated_net_pnl"] is None:
            print("A settled price uses a fraction of a cent. Fee estimates withheld.")
    print("Gross P&L excludes Kalshi trading fees. Estimates omit model costs, missed fills and slippage.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--demo", action="store_true", help="use a fictional ledger without opening SQLite")
    parser.add_argument("--output", type=Path, help="local .html destination")
    parser.add_argument("--stats", action="store_true", help="print settled totals without writing HTML")
    parser.add_argument("--json", action="store_true", help="print aggregate stats as JSON without writing HTML")
    args = parser.parse_args()
    if args.stats or args.json:
        if args.output:
            parser.error("Use --output for HTML only")
        try:
            print_stats(fictional=args.demo, as_json=args.json)
        except ValueError:
            parser.error("Results withheld. Check the local signal ledger.")
        return
    target = args.output or (REPORT.with_name("paper_example.html") if args.demo else REPORT)
    try:
        generate_html(target, fictional=args.demo)
    except (OSError, ValueError):
        parser.error("Cannot generate the report. Check the ledger and choose a writable .html destination.")
    print(f"Paper ledger saved to {target}")


if __name__ == "__main__":
    main()
