import { averageLeads, compareReplays } from "./replay";
import { money } from "./quotes";
import { PREVIEW } from "./quickstart";
import runs from "./replays.json";

const names = { signal: "Signal bot", always: "Always YES", tie: "Tie" };
const signed = (value: number) => (value > 0 ? "+" : "") + money(value);
const label = (seed?: number) => seed === undefined ? "All " + runs.length + " seeds" : "Without seed " + seed;

// Only the fixed local fixture and one validated seed number enter this
// document. Never serialize page contents, URLs, user input or account values.
export function comparisonReport(omit?: number) {
  const all = compareReplays(runs);
  const chosen = compareReplays(runs, omit);
  const chart = averageLeads(runs);
  const current = chart.find(row => row.omit === omit);
  // Refresh the explanation if the frozen examples or their conclusion change.
  if (!current || !/^[0-9a-f]{40}$/.test(PREVIEW) || all.count !== 6 ||
    all.signal.higher !== 5 || all.always.higher !== 1 ||
    !all.rows.every((row, index) => row.seed === index + 1) ||
    !chart.every(row => row.leader === (row.omit === 2 ? "signal" : "always")) ||
    !runs.every(run =>
    [run.signal, run.always].every(bot => bot.days === 30 &&
      bot.open.length === bot.balance.length && bot.open.at(-1) === 0 &&
      bot.cash.at(-1) === bot.balance.at(-1))
  )) throw new RangeError("Expected final payouts and a reproducible simulation");
  const file = "kalshibot-simulation-" + (omit === undefined ? "all-" + all.count : "without-" + omit) + ".html";

  const leadRows = chart.map(({ omit: seed, width, gap, leader }) =>
    `<tr${omit === seed ? ' aria-current="true"' : ""}>
      <th scope="row">${label(seed)}</th>
      <td class="track" aria-hidden="true"><span class="${leader}" style="width:${(width*50).toFixed(4)}%"></span></td>
      <td><span class="sr">${names[leader]} </span>${money(Math.abs(gap))}</td>
    </tr>`).join("");
  const netRows = all.rows.map(row =>
    `<tr${row.seed === omit ? ' class="out"' : ""}>
      <th scope="row">${row.seed}${omit === row.seed ? " <small>Out</small>" : ""}</th>
      <td>${signed(row.signal)}</td><td>${signed(row.always)}</td>
    </tr>`).join("");
  const summary = (result: typeof all, title: string) => `<section>
    <h2>${title}</h2>
    <table aria-label="${title}">
      <thead><tr><th scope="col">Per run</th><th scope="col">Signal bot</th><th scope="col">Always YES</th></tr></thead>
      <tbody>
        <tr><th scope="row">Average</th><td>${signed(result.signal.mean)}</td><td>${signed(result.always.mean)}</td></tr>
        <tr><th scope="row">Median</th><td>${signed(result.signal.median)}</td><td>${signed(result.always.median)}</td></tr>
        <tr><th scope="row">Ahead</th><td>${result.signal.higher} of ${result.count}</td><td>${result.always.higher} of ${result.count}</td></tr>
        <tr><th scope="row">Profitable</th><td>${result.signal.positive} of ${result.count}</td><td>${result.always.positive} of ${result.count}</td></tr>
      </tbody>
    </table>
  </section>`;

  const comparison = omit === undefined ? compareReplays(runs, 2) : chosen;
  const finding = current.leader === "tie" ? "The two averages are equal to the cent."
    : names[current.leader] + " leads by " + money(Math.abs(current.gap)) + " per run.";
  const html = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KalshiBot · Fictional simulation · ${label(omit)}</title>
<style>${styles}</style></head>
<body><main>
  <header>
    <div class="brand"><svg width="25" height="25" aria-hidden="true" viewBox="0 0 32 32"><path fill="currentColor" d="M2 3.5h7.8v25H2zM11.6 15.9 21.8 3.5h9.4L20.5 15.9l10.9 12.6h-9.9z"/></svg>KalshiBot</div>
    <div class="tag">Fictional simulation</div>
  </header>
  <h1>One run flips the average<span>.</span></h1>
  <p class="standfirst">Signal bot finishes ahead in ${all.signal.higher} of ${all.count} pairs. A single large win gives Always YES the higher average across all six. Leave out seed 2 and the lead changes hands.</p>
  <div class="topline"><strong>${label(omit)}</strong><span>${finding}</span></div>
  <div class="grid">
    <section><h2>Average lead per run</h2>
      <div class="legend" aria-hidden="true"><span>← Always YES</span><span>Signal bot →</span></div>
      <table aria-label="Average lead per run" class="leads"><tbody>${leadRows}</tbody></table>
    </section>
    <section><h2>Net result by seed</h2>
      <table aria-label="Net result by seed" class="pairs">
        <thead><tr><th scope="col">Seed</th><th scope="col">Signal bot</th><th scope="col">Always YES</th></tr></thead>
        <tbody>${netRows}</tbody>
      </table>
      <p class="note">${omit === undefined ? "All six pairs count toward the headline." : "Seed " + omit + " stays visible but does not count toward the headline."}</p>
    </section>
  </div>
  <div class="grid stats">
    ${summary(all, label())}
    ${summary(comparison, label(omit ?? 2))}
  </div>
  <footer>
    <h2>How to read this</h2>
    <p>Each pair starts with ${money(runs[0].signal.balance[0])} per bot on identical fictional markets. Final values include simulated fees and payouts after 30 days. Leads use the average of paired differences, rounded once. Subtracting two displayed averages can differ by a cent.</p>
    <p><strong>Reproduce</strong> · Run <code>kalshi-bot demo --quiet --seed 1</code> with each seed from 1 to 6.</p>
    <p class="revision">ryanfrigo/kalshi-ai-trading-bot · <code>${PREVIEW}</code></p>
    <p class="disclosure">Simulated examples only. No live trades or accounts. Six pairs cannot predict future returns.</p>
  </footer>
</main></body></html>`;
  return { file, html };
}

const styles = `
*{box-sizing:border-box}
:root{color-scheme:light;--rule:#dedfd8;--orange:#c63c09}
body{margin:0;background:#f6f6f3;color:#1a1a18;font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:866px;margin:28px auto;padding:32px 42px 30px;background:white;border:1px solid var(--rule);border-radius:14px}
header,.brand,.topline,.legend{display:flex;align-items:center}
header{justify-content:space-between;padding-bottom:16px;border-bottom:1px solid var(--rule);flex-wrap:wrap;gap:8px}
.brand{font-size:21px;letter-spacing:-1px;font-weight:700;gap:6px}
.brand svg,h1 span{color:#f75218}
.tag,.disclosure{color:var(--orange);font-size:13px;font-weight:600}
h1,h2,p{margin:0}
h1{margin-top:26px;font-size:clamp(31px,6.6vw,46px);line-height:1.05;font-weight:670;letter-spacing:-.052em}
.standfirst{max-width:690px;font-size:16px;margin-top:12px;color:#4d4e49}
.topline{margin:24px 0 26px;gap:9px 18px;flex-wrap:wrap;padding:14px 16px;border-left:3px solid #fa561a;background:#fff5ee;font-size:17px;letter-spacing:-.025em}
.topline strong{color:var(--orange)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:4.8%}
section{min-width:0}
h2{font-weight:640;line-height:1.28;letter-spacing:-.034em;font-size:19px;margin-bottom:7px}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
th{font-weight:500;color:#51524d}
th:first-child{text-align:left}
thead th,.legend{font-size:12px;color:#55564f;line-height:1.3;font-weight:500}
th,td{padding:6px 4px;border-bottom:1px solid #eaebe6}
.leads th,.leads td{padding-block:7px}
.legend{justify-content:center;gap:20px;min-height:29px;padding-left:36px}
.legend span:last-child,small{color:var(--orange);font-weight:600}
.leads th{width:1%;font-size:13px;padding-right:8px}
.leads td:last-child{width:1%;padding-left:8px}
.track{position:relative;padding:0}
.track:before{content:"";position:absolute;top:0;bottom:0;left:50%;border-left:1px solid #c7c9c3}
.track span{height:0;position:absolute;top:calc(50% - 4px);border-top:8px solid #4c4f4a;right:50%}
.track .signal{left:50%;right:auto;border-color:#f75218}
tr[aria-current]{background:#f3f4ef}
tr[aria-current]>*{font-weight:650;color:#1a1a18;border-block:1px solid #b4b6ac}
.out{background:#fff4eb}
.note,.revision{font-size:12px;color:#5a5c54}
.note{margin-top:12px}
.stats,footer{margin-top:25px;border-top:1px solid var(--rule);padding-top:20px}
footer{font-size:13px;color:#484944}
footer h2{font-size:16px;color:#222}
footer p+p{margin-top:6px}
code{font-size:.96em;overflow-wrap:anywhere}
.disclosure{margin-top:15px}
.sr{position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden;white-space:nowrap}
@media screen and (max-width:760px){
 main{margin:0;border:none;border-radius:0;padding:23px clamp(15px,5vw,32px)}
 .grid{grid-template-columns:1fr;gap:25px}
 .topline{display:block}
 .topline span{display:block;margin-top:4px}
 .brand{font-size:19px}.tag{font-size:12px}
}
@media screen and (max-width:385px){
 td,th{padding-inline:2px}table,.leads th{font-size:12px}
 .standfirst{font-size:15px}.brand svg{width:20px}
}
@page{margin:12mm}
@media print{
 body{background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}
 main{max-width:none;margin:0;padding:0;border:none;border-radius:0}
 header{padding-bottom:12px}
 h1{margin-top:18px;font-size:38px}
 .standfirst{font-size:15px;margin-top:8px}
 .topline{margin:16px 0 18px;padding:10px 13px}
 h2{font-size:17px}table{font-size:13px}
 td,th,.leads td,.leads th{padding-block:5px}
 .stats,footer{margin-top:17px;padding-top:15px}
 .disclosure{margin-top:10px}
}
`;
