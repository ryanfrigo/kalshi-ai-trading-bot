"use client";

import { useLayoutEffect, useState } from "react";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { downloadText } from "@/lib/download";
import { practice, practiceSeed, practiceSeeds, starterCode } from "@/lib/practice";
import { explainFills, fillsCsv } from "@/lib/practice-fills";
import { starterFile } from "@/lib/quickstart";
import { money } from "@/lib/quotes";
import ui from "./starter.module.css";

const signed = (value: number) => (value > 0 ? "+" : "") + money(value);
const tone = (value: number) => value > 0 ? ui.gain : value < 0 ? ui.loss : undefined;

function OrderSize({ count, shown, onChange, disabled }: {
  count: number; shown: Trial["shown"]; onChange: (n: number) => void; disabled: boolean;
}) {
  return <div className={ui.editor}>
    <div className={ui.tab}>
      <Icon name="code" size={17}/><span>{starterFile(count)}</span>
      <span>Python</span>
    </div>
    <div className={ui.source}>
      <div className={ui.line}>
        <code><span>COUNT</span> = <strong>{count}</strong></code>
        <button type="button" disabled={disabled} onClick={() => onChange(count === 1 ? 10 : 1)}>
          {count === 1 ? "Try 10" : "Try 1"} <Icon name="arrow" size={15}/>
        </button>
      </div>
      <div className={ui.adjust}>
        <input id="practice-count" type="range" min="1" max="10" step="1" value={count}
          aria-valuetext={count + (count === 1 ? " contract" : " contracts")} disabled={disabled}
          autoComplete="off" onChange={event => onChange(event.target.valueAsNumber)}/>
        <div><span>1</span><label htmlFor="practice-count">Contracts per order</label><span>10</span></div>
      </div>
      <p className={ui.glance} aria-hidden="true">Displayed size <span>{shown.contracts} settled</span> <strong>{signed(shown.net)}</strong></p>
      <pre aria-label="Decision function excerpt"><code><b>def</b> <em>decide</em>(market):{"\n"}
{"    "}ask = market[<i>"yes_ask"</i>]{"\n"}
{"    "}<b>if not</b> 0 &lt; ask &lt; 1:{"\n"}
{"        "}<b>return</b> None{"\n"}
{"    "}<b>return</b> {"{"}<i>"side"</i>: <i>"yes"</i>,{"\n"}
{"            "}<i>"count"</i>: <span>COUNT</span>,{"\n"}
{"            "}<i>"est_prob"</i>: ask{"}"}</code></pre>
    </div>
  </div>;
}

type Trial = ReturnType<typeof practice>;

function Takeaway({ full, shown }: Trial) {
  const change = shown.net - full.net;
  if (change === 0) return <>Both runs finished with the same net result.</>;
  const amount = money(Math.abs(change));
  if (shown.net < 0 && full.net < 0) {
    return <>Both lost money. With displayed size, the loss {change > 0 ? "fell" : "rose"} by <strong>{amount}</strong>.</>;
  }
  if (shown.net > 0 && full.net > 0) {
    return <>Both finished ahead. With displayed size, profit {change > 0 ? "rose" : "fell"} by <strong>{amount}</strong>.</>;
  }
  return <>The displayed-size run ended <strong>{amount} {change > 0 ? "ahead of" : "behind"}</strong> the ample-size run.</>;
}

function Results({ trial }: { trial: Trial }) {
  const { full, shown, limited } = trial;
  const ceiling = Math.max(full.contracts, shown.contracts);
  return <div className={ui.outcome} role="status" aria-atomic="true">
    <h3>Settled contracts</h3>
    <dl className={ui.bars}>
      {[full, shown].map((run, i) => <div key={i}>
        <dt>{i ? "Displayed size" : "Ample size"}</dt>
        <dd>{run.contracts}</dd>
        <dd aria-hidden="true"><span style={{width: (100 * run.contracts / ceiling) + "%"}}/></dd>
      </div>)}
    </dl>
    <p>{limited} order attempts hit a size limit. {shown.contracts === full.contracts ?
      "Later fills can change the price even when quantities match." : "An order can fill at a later price."}</p>
    <table aria-label="Fictional results after estimated fees">
      <thead><tr><th scope="col">Fill rule</th><th scope="col">Fees</th><th scope="col">Net result</th></tr></thead>
      <tbody>{[full, shown].map((run, i) => <tr key={i}>
        <th scope="row">{i ? "Displayed" : "Ample"}</th>
        <td>{money(run.fees)}</td>
        <td className={tone(run.net)}>{signed(run.net)}</td>
      </tr>)}</tbody>
    </table>
    <p className={ui.lesson}><Takeaway {...trial}/></p>
  </div>;
}

function FillDetail({ trial, ready }: { trial: Trial; ready: boolean }) {
  const { seed, count, full, shown } = trial;
  const effects = explainFills(seed, count);
  const changed = effects.rows.filter(row => row.full.price !== row.shown.price);
  const [cursor, setCursor] = useState(0);
  const index = cursor % changed.length;
  const row = changed[index];
  const move = (by: number) => setCursor((index + by + changed.length) % changed.length);
  const label = "Market " + String(row.market).padStart(2, "0");
  return <div className={ui.breakdown}>
    <div className={ui.walk}>
      <h3>From {signed(full.net)} to {signed(shown.net)}</h3>
      <p>Seed {seed} · {count} per order · {effects.rows.length} fictional markets</p>
      <dl>
        <div>
          <dt>Filled quantity<span>{effects.reduced
            ? `${full.contracts - shown.contracts} fewer contracts, valued at the original prices.`
            : "Both runs filled the same quantities."}</span></dt>
          <dd className={tone(effects.quantity)}>{signed(effects.quantity)}</dd>
        </div>
        <div>
          <dt>Entry prices<span>{effects.later} fills came later, {effects.repriced} at a different price.</span></dt>
          <dd className={tone(effects.price)}>{signed(effects.price)}</dd>
        </div>
        <div>
          <dt>Estimated fees<span>Ample size {money(full.fees)} · Displayed size {money(shown.fees)}</span></dt>
          <dd className={tone(effects.fees)}>{signed(effects.fees)}</dd>
        </div>
        <div>
          <dt>Change in net result</dt>
          <dd className={tone(effects.change)}>{signed(effects.change)}</dd>
        </div>
      </dl>
      <button type="button" disabled={!ready} className={ui.csv} onClick={() =>
        downloadText(`fictional-fills-${seed}-${count}.csv`, fillsCsv(seed, count), "text/csv")}>
        <Icon name="download" size={16}/> All {effects.rows.length} markets · CSV
      </button>
    </div>

    <div className={ui.receipt}>
      <div className={ui.pager}>
        <span>Changed prices · {index + 1} of {changed.length}</span>
        <button type="button" disabled={!ready} onClick={() => move(-1)} aria-label="Previous price change">
          <Icon name="arrow" size={17}/>
        </button>
        <button type="button" disabled={!ready} onClick={() => move(1)} aria-label="Next price change">
          <Icon name="arrow" size={17}/>
        </button>
      </div>
      <div aria-live="polite" aria-atomic="true">
        <h3>{label}</h3>
        <p>YES paid {money(row.payout)} per contract.</p>
        <table aria-label={label + " fills"}>
          <thead><tr><th scope="col">Fill</th><th scope="col">Ample</th><th scope="col">Displayed</th></tr></thead>
          <tbody>
            <tr><th scope="row">Entry day</th><td>{row.full.day}</td><td>{row.shown.day}</td></tr>
            <tr><th scope="row">Contracts</th><td>{row.full.count}</td><td>{row.shown.count}</td></tr>
            <tr><th scope="row">Price each</th><td>{row.full.price}¢</td><td>{row.shown.price}¢</td></tr>
            <tr><th scope="row">Fees</th><td>{money(row.full.fee)}</td><td>{money(row.shown.fee)}</td></tr>
            <tr><th scope="row">Net result</th><td>{signed(row.full.net)}</td><td>{signed(row.shown.net)}</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>;
}

export default function Starter() {
  const [seed, setSeed] = useState(6);
  const [count, setCount] = useState(10);
  const [ready, setReady] = useState(false);
  useLayoutEffect(() => {
    // The home replay passes the fictional sample, never a filename or a strategy.
    const entry = practiceSeed(window.location.hash);
    if (entry) setSeed(entry);
    setReady(true);
  }, []);
  const trial = practice(seed, count);
  const runs = practiceSeeds.map(n => practice(n, count));
  const file = starterFile(count);
  const code = starterCode(count);
  return <>
    <noscript><p>Fixed example. Enable JavaScript to change the order size or sample. You can still read the file and copy it by hand.</p></noscript>
    <section className={ui.panel} aria-label="Practice simulator">
      <div className={ui.board}>
        <OrderSize count={count} shown={trial.shown} onChange={setCount} disabled={!ready}/>
        <div className={ui.right}>
          <div className={ui.heading}>
            <h2>30-day replay</h2>
            <select value={seed} aria-label="Practice sample" disabled={!ready} autoComplete="off"
              onChange={event => setSeed(Number(event.target.value))}>
              {practiceSeeds.map(n => <option value={n} key={n}>Seed {n}</option>)}
            </select>
          </div>
          <Results trial={trial}/>
        </div>
      </div>
      <details className={ui.detail} id="practice-breakdown">
        <summary><Icon name="swap" size={16}/> Why the result changed <Icon name="down" size={16}/></summary>
        <FillDetail key={seed} trial={trial} ready={ready}/>
      </details>
      <details className={ui.detail} id="practice-samples">
        <summary><Icon name="bars" size={16}/> Compare all six seeds <Icon name="down" size={16}/></summary>
        <div className={ui.samples}>
          <p>Each seed generates different fictional markets. These are the recorded Python results for an order size of {count}.
            The browser switches between saved runs. It never executes Python.</p>
          <table aria-label="Net after estimated fees by seed">
            <thead><tr><th scope="col">Seed</th><th scope="col">Ample</th><th scope="col">Displayed</th></tr></thead>
            <tbody>{runs.map(row => <tr key={row.seed} aria-current={row.seed === seed ? "true" : undefined}>
              <th scope="row">{row.seed}{row.seed === seed ? <span className="sr-only"> selected</span> : null}</th>
              <td className={tone(row.full.net)}>{signed(row.full.net)}</td>
              <td className={tone(row.shown.net)}>{signed(row.shown.net)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>
    </section>

    <section id="practice-file" className={ui.run} aria-labelledby="save-title">
      <div className={ui.steps}>
        <h2 id="save-title">Run it in Python</h2>
        <p>Save <code>{file}</code> in an empty folder. Read the file before running it. Python code runs with your permissions.</p>
        <button type="button" className={ui.save} disabled={!ready}
          onClick={() => downloadText(file, code, "text/plain")}><Icon name="download" size={17}/>Save Python file</button>
        <details id="practice-source">
          <summary>Read the full file</summary>
          <pre tabIndex={0} aria-label="Python file contents"><code>{code}</code></pre>
        </details>
        <p>Run the commands in that folder with Python 3.12. On Windows use PowerShell. If you installed this preview here, run only the last line.</p>
        <p>Change the size here and save the new file beside the first. Repeat step 3 to get a second report.
          Changing just the seed uses the same Python file.</p>
      </div>
      <div className={ui.setup}>
        <SetupConsole example={{ kind: "practice", seed, count }}/>
        <p>In the report, select <strong>Displayed size</strong>. Look for {trial.shown.contracts} settled contracts and {signed(trial.shown.net)} after fees.</p>
      </div>
    </section>
  </>;
}
