import PageHeader from "@/components/PageHeader";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL, PREVIEW } from "@/lib/quickstart";
import { displayPct, displayUsd } from "@/lib/statement-report";
import data from "@/lib/quarter.json";
import files from "@/lib/quarter-files.json";
import Print from "./Print";
import ui from "./revisions.module.css";

export const metadata = pageMetadata({
  canonical: "/reference/revisions",
  title: "Report correction · Compare two drawdowns",
  description: "One January price changed. Trace its effect on drawdown through a fictional quarter and compare both reports in Python.",
});

const { path, correction } = data;
const drawdown = correction.totals.max_observed_drawdown_pct;
const delta = (Number(drawdown.after) - Number(drawdown.before)).toFixed(2);
const periods = [
  ["January", correction.months["2032-01"]],
  ["February", correction.months["2032-02"]],
  ["March", correction.months["2032-03"]],
  ["Quarter", correction.totals],
] as const;

const x = (i: number) => 100 * i / (path.length - 1);
const y = (level: number) => 100 * (105 - level) / 9;

// Every plotted value is derived from the reviewed fictional ledgers. Show
// changes and endpoints at equal spacing so the one-day peak remains legible.
function Trace({ version }: { version: "before" | "after" }) {
  const points = path.map(row => row[version]);
  const peak = points.indexOf(Math.max(...points));
  const trough = points.indexOf(Math.min(...points));
  const line = points.map((value, i) => [x(i), y(value)].join(",")).join(" ");
  return (
    <div className={version === "before" ? ui.original : ui.corrected} data-curve={version}>
      <div className={ui.stat}>
        <div>
          <p>Max drawdown</p>
          <strong>{displayPct(drawdown[version])}</strong>
        </div>
        <div>
          <p>Quarterly net P&amp;L</p>
          <b>{displayUsd(correction.totals.net_pnl_usd[version])}</b>
        </div>
      </div>
      <figure aria-label={`Growth of $100. Peak $${points[peak].toFixed(2)} on January 2. Low $${points[trough].toFixed(2)} on February 3. Ending value $${points.at(-1)!.toFixed(2)}.`}>
        <div className={ui.plot} aria-hidden="true">
          <div className={ui.base} style={{ top: y(100) + "%" }}><span>$100</span></div>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none">
            <defs>
              <linearGradient id={version} x1="0" y1="0" x2="0" y2="1">
                <stop stopColor="currentColor" stopOpacity=".12"/>
                <stop offset="1" stopColor="currentColor" stopOpacity="0"/>
              </linearGradient>
            </defs>
            <polygon points={`0,100 ${line} 100,100`} fill={`url(#${version})`}/>
            <polyline points={line} fill="none" stroke="currentColor" strokeWidth="2.5"
              strokeLinejoin="round" vectorEffect="non-scaling-stroke"/>
          </svg>
          {[peak, trough].map(i => (
            <div key={i} className={ui.point} style={{left:x(i)+"%", top:y(points[i])+"%"}}>
              <span className={i === peak ? ui.peak : ui.low}>
                {i === peak ? "Peak" : "Low"} <b>${points[i].toFixed(2)}</b>
              </span>
            </div>
          ))}
        </div>
        <div className={ui.axis} aria-hidden="true">
          <span>Jan 1</span><span>Feb 3</span><span>Apr 1</span>
        </div>
        <figcaption>Growth of $100 · 10 selected dates, evenly spaced</figcaption>
      </figure>
    </div>
  );
}

export default function Revisions() {
  return (
    <main className={ui.page}>
      <PageHeader icon="steps" label="Report correction · Fictional example"
        title="Why did drawdown change?"
        description="We corrected one price on January 2. Switch between reports to see what moved."/>
      <section className={ui.panel} aria-labelledby="exercise">
        <div className={ui.top}>
          <h2 id="exercise"><Icon name="book" size={20}/> Q1 2032 <span>UTC</span></h2>
          <fieldset className={ui.choice}>
            <legend className="sr-only">Report version</legend>
            <label><input type="radio" name="revision" value="before"/><span>Original</span></label>
            <label><input type="radio" name="revision" value="after" defaultChecked/><span>Corrected</span></label>
          </fieldset>
        </div>
        <div className={ui.story}>
          <div className={ui.chart}>
            <Trace version="before"/>
            <Trace version="after"/>
          </div>
          <div className={ui.backdrop}>
            <article className={ui.ticket}>
              <div className={ui.ticketHead}><span>Price correction</span> <time dateTime="2032-01-02">Jan 2</time></div>
              <h3><span>80¢</span><Icon name="arrow" size={29}/>90¢</h3>
              <p>Ten open contracts gained 10¢ each on paper. That raised the peak by $1.</p>
              <dl>
                <div><dt>Original peak</dt><dd>$102.90</dd></div>
                <div><dt>Corrected peak</dt><dd>$103.90</dd></div>
                <div><dt>February low</dt><dd>$97.20</dd></div>
              </dl>
              <p>The drop to the same low grew by <strong>{delta} percentage points</strong>.</p>
            </article>
          </div>
        </div>
        <div className={ui.foot}>
          <p>Fictional account · 92 checkpoints · Deposits and withdrawals adjusted</p>
          <Print/>
        </div>
      </section>
      <section className={ui.compare} aria-labelledby="results">
        <div>
          <h2 id="results">What stayed the same?</h2>
          <p>The correction changed a valuation between trades. The fills, costs and month-end balances all stayed the same.</p>
          <p>Both versions show a {displayUsd(correction.totals.net_pnl_usd.after).slice(1)} loss and a {displayPct(correction.totals.time_weighted_return_pct.after)} time-weighted return.</p>
        </div>
        <table>
          <caption>Drawdown by period</caption>
          <thead><tr><th scope="col">Period</th><th scope="col">Net P&amp;L</th><th scope="col">Original</th><th scope="col">Corrected</th></tr></thead>
          <tbody>{periods.map(([label, row]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{displayUsd(row.net_pnl_usd.before,true)}</td>
              <td>{displayPct(row.max_observed_drawdown_pct.before)}</td>
              <td data-changed={row.max_observed_drawdown_pct.before !== row.max_observed_drawdown_pct.after}>
                {displayPct(row.max_observed_drawdown_pct.after)}
              </td>
            </tr>
          ))}</tbody>
        </table>
      </section>
      <section className={ui.check} aria-labelledby="check">
        <h2 id="check">Check both versions</h2>
        <p>Drawdown measures the fall from an earlier peak after adjusting for cash flows.
          The calculation uses every checkpoint at full precision. The plot skips unchanged dates.
          The records alone can’t verify the marks, coverage or ownership.</p>
        <details id="reproduce">
          <summary><Icon name="terminal"/> Reproduce in Python <Icon name="down"/></summary>
          <SetupConsole example={{kind:"revisions"}}/>
        </details>
        <div className={ui.links}>
          <a download="kalshibot-fictional-records-q1-2032.zip" href={"data:application/zip;base64," + files.archive}>
            Sample records <Icon name="download" size={16}/>
          </a>
          <a href="/reference/statement">Quarterly statement <Icon name="arrow" size={16}/></a>
          <a href={GITHUB_URL + "/blob/" + PREVIEW + "/kalshi_toolbox/agent/revisions.py"} target="_blank" rel="noopener noreferrer">
            Python source <Icon name="northeast" size={16}/>
          </a>
        </div>
        <p className={ui.source}>KalshiBot · Fictional report correction · Source {PREVIEW}</p>
      </section>
    </main>
  );
}
