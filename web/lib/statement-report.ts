import data from "./quarter.json";
import { PREVIEW, type StatementState } from "./quickstart";

// This page uses the four fixed summaries from the CLI. Never parse account inputs.
const { matched, conflict, missing } = data;
export const periods = [
  { name: "January", row: matched.months["2032-01"],
    note: "A $50 deposit explains most of the increase. Ten open contracts ended the month marked at $6." },
  { name: "February", row: matched.months["2032-02"],
    note: "The contracts settled at zero. The $50 withdrawal reduced the balance again, with no effect on profit." },
  { name: "March", row: matched.months["2032-03"],
    note: "Two contracts sold and three paid out. A $1.50 gain became $1.45 after $0.07 in fees and a $0.02 rebate." },
  { name: "Quarter", row: matched.totals,
    note: "The $50 deposit and withdrawal cancel out. February’s loss exceeded the gains in January and March." },
] as const;

function sign(negative: boolean, positive: boolean) {
  return negative ? "−" : positive ? "+" : "";
}

// Each amount in this reviewed example is an exact cent value in dollar units.
export function displayUsd(value: string, signed = false) {
  if (typeof value !== "string" || !/^-?\d{1,6}\.\d{2}0000$/.test(value)) throw new RangeError("Review amounts");
  const amount = value.replace(/^-/, "").slice(0,-4);
  return sign(Number(value)<0, signed && Number(value)>0) + "$" + amount;
}

export function displayPct(value: string) {
  if (typeof value !== "string" || !/^-?\d{1,6}\.\d{6}$/.test(value)) throw new RangeError("Review percentages");
  return sign(Number(value)<0,false) + Math.abs(Number(value)).toFixed(2) + "%";
}

export function statementReport(state: StatementState) {
  // No filtered statements. This export always contains every month, loss and transfer.
  if (state !== "matched" || matched.source !== "fictional" || matched.status !== "checked" ||
    matched.receipts !== "matched" || matched.coverage_verified !== false ||
    conflict.reason !== "receipt_identity" || conflict.status !== "withheld" ||
    missing.reason !== "receipt_input" || missing.status !== "withheld" ||
    data.revision !== PREVIEW || !/^[0-9a-f]{40}$/.test(PREVIEW) ||
    periods.map(p=>p.row.net_pnl_usd).join() !== "0.900000,-6.000000,1.450000,-3.650000") {
    throw new RangeError("Statement withheld");
  }
  const total = matched.totals;
  const rows = periods.map(({name,row}) => `<tr><th scope="row">${name}</th>
    <td>${displayUsd(row.opening_equity_usd)}</td><td>${displayUsd(row.deposits_usd)}</td>
    <td>${displayUsd(row.withdrawals_usd)}</td><td>${displayUsd(row.closing_equity_usd)}</td>
    <td>${displayUsd(row.net_pnl_usd,true)}</td><td>${displayPct(row.time_weighted_return_pct)}</td>
    <td>${displayPct(row.max_observed_drawdown_pct)}</td></tr>`).join("");
  const notes = periods.slice(0,3).map(({name,note})=>`<li><b>${name}</b> ${note}</li>`).join("");
  const file = "kalshibot-fictional-q1-2032.html";
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Fictional quarterly statement · Q1 2032 · KalshiBot</title>
<style>
*{box-sizing:border-box}
body{max-width:960px;margin:auto;padding:36px 30px;color:#1a1b17;background:#fff;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
header,footer,dl{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{font-weight:600;border-bottom:1px solid #deded9;padding-bottom:16px}
header strong{font-size:21px;letter-spacing:-.05em}
header strong:before{content:"";display:inline-block;width:9px;height:16px;margin-right:7px;background:#f45216;transform:skew(-15deg)}
header span{color:#a43a0b}h1,h2,p,dd{margin:0}
h1{font-size:clamp(28px,4vw,39px);letter-spacing:-.055em;line-height:1.15;margin:24px 0 8px}
h2{font-size:20px;letter-spacing:-.04em;margin:21px 0 6px}
p,li{color:#4a4e46}
dl{border:1px solid #dfdfda;border-radius:14px;margin:19px 0;padding:18px 22px}
dt{color:#54584f;font-size:14px}
dd{font-size:clamp(23px,3.2vw,31px);font-weight:600;letter-spacing:-.045em}
dl div:first-child dd{color:#a23319}
section{overflow:auto}section:focus-visible{outline:2px solid #a03304;outline-offset:3px}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}
th,td{padding:10px 6px;text-align:right;border-bottom:1px solid #e9e9e5}
th:first-child{text-align:left}th{font-weight:580}thead th{font-size:12px;color:#54584f}
tbody tr:last-child{font-weight:650;background:#f5f5f1}
ol{padding:0;list-style:none;margin:0}
li{padding:6px 0}li b{display:inline-block;width:82px;color:#1a1b17}
aside{background:#f5f5f1;border-radius:12px;padding:15px 18px;margin-top:17px;font-size:14px}
aside p+p{margin-top:8px}footer{font-size:12px;color:#555951;margin-top:19px;border-top:1px solid #deded9;padding-top:13px}
code{overflow-wrap:anywhere;font-size:12px}small{display:none}
@media screen and (max-width:790px){body{padding:24px 18px}small{display:block;color:#555951}dl{display:grid;grid-template-columns:1fr 1fr}li b{display:block}
th:first-child{position:sticky;left:0;z-index:1;background:#fff;box-shadow:1px 0 #deded9;padding-right:12px}
tbody tr:last-child th{background:#f5f5f1}}
@media screen and (max-width:430px){dl{grid-template-columns:1fr}footer code{font-size:11px}}
@page{margin:13mm}
@media print{body{font-size:10pt;padding:0}header strong{font-size:15pt}h1{font-size:23pt;margin:12pt 0 5pt}h2{font-size:13pt;margin:13pt 0 3pt}
section{overflow:visible}th,td{padding:6pt 2pt;font-size:9pt}thead th{font-size:8pt}
dl{padding:9pt 11pt;margin:11pt 0}dt{font-size:9pt}dd{font-size:18pt}li{padding:3pt 0}aside{font-size:9pt;padding:9pt;margin-top:9pt}footer,code{font-size:8pt}footer{margin-top:11pt}}
</style>
</head>
<body>
<header><strong>KalshiBot</strong><span>Fictional account · Q1 2032</span></header>
<main>
<h1>Quarterly statement</h1>
<p>January through March 2032 · UTC · USD · ${total.checkpoints} checkpoints · ${total.fills} fills · ${total.settlements} settlements</p>
<dl>
<div><dt>Net profit or loss</dt><dd>${displayUsd(total.net_pnl_usd,true)}</dd></div>
<div><dt>Time-weighted return</dt><dd>${displayPct(total.time_weighted_return_pct)}</dd></div>
<div><dt>Observed drawdown</dt><dd>${displayPct(total.max_observed_drawdown_pct)}</dd></div>
</dl>
<small>Scroll the table sideways to see all columns.</small>
<section tabindex="0" aria-label="Monthly results in dollars and percentages">
<table aria-label="Monthly results">
<thead><tr><th scope="col">Period</th><th scope="col">Open</th><th scope="col">In</th><th scope="col">Out</th>
<th scope="col">Close</th><th scope="col">Net P&amp;L</th><th scope="col">Return</th><th scope="col">Drawdown</th></tr></thead>
<tbody>${rows}</tbody>
</table></section>
<h2>What changed</h2>
<ol>${notes}</ol>
<h2>How to read the numbers</h2>
<p>Open and close include cash and the marked value of open contracts. Subtract deposits (In) and add back withdrawals (Out) when measuring the change. Fees of ${displayUsd(total.fees_usd)} and rebates of ${displayUsd(total.rebates_usd)} are already included.</p>
<aside>
<p>Time-weighted return links returns between cash flows. Drawdown measures the largest observed drop from a previous peak. The quarter carries that peak across months. Both use unrounded values.</p>
<p><b>Fictional exercise.</b> The supplied fill pages match. Source coverage, marks and ownership remain unverified. The statement covers the whole example account. It cannot establish bot performance.</p>
</aside>
</main>
<footer><span>KalshiBot · Fictional statement</span><code>Source ${PREVIEW}</code></footer>
</body></html>`;
  return {file,html};
}
