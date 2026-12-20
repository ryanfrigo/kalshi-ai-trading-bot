"use client";

import { useEffect, useState } from "react";
import { Icon } from "@/components/Icon";
import { downloadText } from "@/lib/download";
import { GITHUB_URL } from "@/lib/quickstart";
import { play, quotes, requestLog } from "@/lib/timing";
import ui from "./timing.module.css";

const example = GITHUB_URL + "/blob/7bb6178eeb468784fd164fe69785701cc3d2608d/docs/PAPER_STUDY.md#pay-once-per-forecast-request";
const command = "python3 -SB -m kalshi_toolbox.paper --books examples/forecast_pair/two_quotes.jsonl " +
  "--outcomes examples/forecast_pair/outcomes.jsonl --rule examples/forecast.json " +
  "--requests ../timing.jsonl --compare-requests examples/forecast_pair/early.jsonl";
const presets = [1000, 1001, 3001, null] as const;
const baseline = play(1000, 1);

function time(ms: number | null) {
  return ms === null ? "No reply" : ms.toLocaleString("en-US") + " ms";
}

function dollars(cents: number) {
  return (cents < 0 ? "−" : cents > 0 ? "+" : "") + "$" + (Math.abs(cents) / 100).toFixed(2);
}

export default function Timing() {
  const [delay, setDelay] = useState<number | null>(1001);
  const [cost, setCost] = useState(1);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const trial = play(delay, cost);
  const {quote, net} = trial;
  const difference = net - baseline.net;
  const rows = [
    ["Contracts", baseline.contracts, trial.contracts],
    ["Brier score", baseline.score, trial.score ?? "Unscored"],
    ["Before costs", dollars(baseline.gross), dollars(trial.gross)],
    ["Trading fees", dollars(-baseline.fees), dollars(-trial.fees)],
    ["4 requests", dollars(-baseline.calls), dollars(-trial.calls)],
    ["Net P&L", dollars(baseline.net), dollars(net)],
  ];
  return <section className={ui.lab} id="timing" aria-labelledby="timing-title">
    <h2 id="timing-title">What did one millisecond cost?</h2>
    <p>Four fictional events, each with the same two quotes. Three settle YES. Each reply predicts
      70% YES. Buy up to five contracts per event at the first quote on or after the reply.</p>
    <div className={ui.panel}>
      <fieldset className={ui.inputs} disabled={!ready}>
        <legend className="sr-only">Simulate a forecast request</legend>
        <label htmlFor="delay">Response time <b aria-hidden="true">{time(delay)}</b></label>
        <div className={ui.presets}>
          {presets.map(ms => <button key={time(ms)} type="button"
            aria-pressed={ms === delay} onClick={() => setDelay(ms)}>{time(ms)}</button>)}
        </div>
        <div className={ui.clock}>
          {quotes.map(q => <div key={q.ms} className={ui.quote} data-active={quote === q}>
            <small>{time(q.ms)}</small>
            <strong>{q.size} at {q.ask}¢</strong>
            <span aria-hidden="true">{Array.from({length:q.size}, (_, i) => <i key={i}/>)}</span>
          </div>)}
        </div>
        <input type="range" id="delay" min={0} max={4001} step={1} value={delay ?? 4001}
          aria-valuetext={time(delay)} data-empty={delay === null}
          style={{backgroundSize:(delay ?? 0)/40+"% 4px,100% 4px"}}
          onChange={e => setDelay(e.currentTarget.valueAsNumber === 4001 ? null : e.currentTarget.valueAsNumber)}/>
        <div className={ui.scale} aria-hidden="true"><span>Request</span><span>2 s</span><span>4 s</span></div>
        <label htmlFor="request-cost">Cost per request <b aria-hidden="true">{cost}¢</b></label>
        <input type="range" id="request-cost" min={0} max={25} step={1} value={cost}
          aria-valuetext={cost + " cents"} style={{backgroundSize:cost*4+"% 4px,100% 4px"}}
          onChange={e => setCost(e.currentTarget.valueAsNumber)}/>
        <noscript><p>Enable JavaScript to change the delay and save the requests.</p></noscript>
      </fieldset>
      <div className={ui.results} aria-live="polite" aria-atomic="true">
        <div className={ui.headline}>
          <p>Change in net P&amp;L</p>
          <strong data-loss={difference < 0}>{dollars(difference)}</strong>
        </div>
        <p className={ui.context}>{delay === null ? "All four requests went unanswered. Any request charges still count." :
          !quote ? "Each reply came after both quotes. No trade or score was possible." :
          quote === quotes[0] ? "Each reply caught the first quote. All five contracts filled at 40¢ per event." :
          "Each reply missed the first quote. Only one contract per event filled at 59¢."}</p>
        <table>
          <caption className="sr-only">Paper results in four events. The baseline pays 1 cent per request.</caption>
          <thead><tr><th scope="col">Four events</th><th scope="col">1,000 ms</th><th scope="col">Your test</th></tr></thead>
          <tbody>{rows.map(([title, a, b]) => <tr key={title}>
            <th scope="row">{title}</th><td>{a}</td><td>{b}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <details className={ui.export}>
        <summary><Icon name="terminal"/>Replay these requests in Python <Icon name="down" size={16}/></summary>
        <div>
          <p>Save the four fictional requests as <code>timing.jsonl</code> beside the repository folder.
            From the repository root, run this command with Python 3.12 or 3.13. No keys or installation needed.</p>
          <button type="button" disabled={!ready} onClick={() =>
            downloadText("timing.jsonl", requestLog(delay, cost), "text/plain")}>
            <Icon name="download" size={16}/>Save timing.jsonl
          </button>
          <pre><code>{command}</code></pre>
          <p>A is your test. B is the 1,000 ms baseline at 1¢ per request.
            Compare A minus B with the change in net P&amp;L above.
            Both runs assume a 60¢ limit and use only the two recorded snapshots per event.
            A real order can miss displayed size. <a href={example} target="_blank" rel="noopener noreferrer">
              Read the assumptions <Icon name="northeast" size={14}/></a></p>
        </div>
      </details>
    </div>
  </section>;
}
