"use client";

import { useEffect, useMemo, useState, type MouseEventHandler } from "react";
import { downloadText } from "@/lib/download";
import { money } from "@/lib/quotes";
import { planName, type ScanExample } from "@/lib/quickstart";
import { costCsv, modelCurve, planJson } from "@/lib/replay-cost";
import { DAILY_BUDGET_MICROS, lastCall, replayBillUrl } from "@/lib/scan-cost";
import { Icon } from "./Icon";
import ReplayPanel from "./ReplayPanel";
import SetupConsole from "./SetupConsole";
import ui from "./replayCost.module.css";

const scanLabel = (n: number) => `${n} ${n === 1 ? "scan" : "scans"}`;
const signed = (cents: number) => (cents > 0 ? "+" : "") + money(cents);
const dollars = (micros: number) => money(micros / 10_000);
const { markets, extraPercent } = lastCall.plan;
const names = { signal: "Signal bot", always: "Always YES" };

type Props = {
  seed: number;
  bot: keyof typeof names;
  scans: number;
  setScans: (value: number) => void;
  onVisit: MouseEventHandler<HTMLAnchorElement>;
};

export default function ReplayCost({ seed, bot, scans, setScans, onVisit }: Props) {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { days, baseCents, rows, coveredScans, budgetScans } =
    useMemo(() => modelCurve(bot, seed), [bot, seed]);
  const plan = rows[scans];
  const over = plan.dailyMicros - DAILY_BUDGET_MICROS;
  const limit = rows.length - 1;
  const top = Math.max(0, baseCents);
  const low = Math.min(0, rows[limit].netCents);
  const y = (cents: number) => 100 * (top - cents) / (top - low);
  const best = Math.min(coveredScans ?? 0, budgetScans);
  const trial = scans === best ? lastCall.plan.scans : best;
  const example: ScanExample = { kind: "plan", bot, seed, scans };
  const scenario = names[bot] + " · Seed " + seed;
  const result = signed(plan.netCents);
  return (
    <ReplayPanel id="ai-costs" label="Add AI costs" icon="calculator" hint="Would this run cover the bill?">
      <div className={ui.grid}>
        <section className={ui.lab} aria-label="Simulated profit after AI costs">
          <div className={ui.head}>
            <h3>After AI costs</h3>
            <span>{scenario}</span>
          </div>
          <div className={ui.net} role="status" aria-atomic="true">
            <strong data-loss={plan.netCents < 0}>{result}</strong>
            <p>{signed(baseCents)} from the replay, less {money(plan.costCents)} for AI.
              <br/>{plan.profitable} of 6 simulated runs show a profit.</p>
          </div>

          <div className={ui.bars}>
            <div aria-hidden="true" className={ui.plot}>
              <span className={ui.zero} style={{ top: y(0) + "%" }}>$0</span>
              {rows.map(({ scans: index, netCents }) => (
                <div key={index} data-active={index === scans} data-loss={netCents < 0}>
                  <i style={{ top: Math.min(y(netCents), y(0)) + "%", height: Math.abs(y(netCents) - y(0)) + "%" }}/>
                </div>
              ))}
            </div>
            <div className={ui.axis} aria-hidden="true">
              <div className={ui.line}><span style={{ left: scans / limit * 100 + "%" }}/></div>
              {[0,6,12,18,24].map(n => <span key={n} style={{ left: n / limit * 100 + "%" }}>{n}</span>)}
            </div>
            <input type="range" id="scan-count" autoComplete="off" value={scans} min="0" max={limit} step="1" disabled={!ready}
              aria-valuetext={scanLabel(scans) + " per day. " + result + " after AI costs."}
              onChange={event => setScans(Number(event.target.value))}/>
          </div>
          <div className={ui.control}>
            <label htmlFor="scan-count">Scans per day</label>
            <div>
              <button type="button" aria-label="One fewer scan" disabled={!ready || !scans}
                onClick={() => setScans(scans - 1)}>−</button>
              <span>{scans}</span>
              <button type="button" aria-label="One more scan" disabled={!ready || scans === limit}
                onClick={() => setScans(scans + 1)}>+</button>
            </div>
          </div>
          <div className={ui.try}>
            <p>{coveredScans === null ? "This run loses money even with no AI bill." :
              coveredScans > budgetScans ? `The bill fits the daily budget up to ${scanLabel(budgetScans)}.` :
              `This run covers up to ${scanLabel(coveredScans)} a day.`}</p>
            <button type="button" disabled={!ready} onClick={() => setScans(trial)}>
              {trial === lastCall.plan.scans ? "Reset example" : trial ? `Try ${scanLabel(trial)}` : "Remove costs"}
              <Icon name="arrow" size={15}/>
            </button>
          </div>
          <noscript>Enable JavaScript to change the scan count or save the table.</noscript>
        </section>
        <div className={ui.paper}>
          <section className={ui.ticket} aria-label="Example AI bill">
            <div className={ui.head}><h3>Model bill</h3><span>Fictional · {days} days</span></div>
            <dl>
              <div><dt>{markets} markets × {scanLabel(scans)}</dt><dd>{markets * scans} calls</dd></div>
              <div><dt>{extraPercent}% extra, rounded up</dt><dd>+{plan.extraCalls} calls</dd></div>
              <div><dt>Daily calls</dt><dd>{plan.calls}</dd></div>
              <div><dt>Price per call</dt><dd>{dollars(lastCall.charge)}</dd></div>
              <div><dt>Daily cost</dt><dd>{dollars(plan.dailyMicros)}</dd></div>
            </dl>
            <p className={ui.budget} data-over={over > 0}>
              {over > 0 ? dollars(over) + " over" : "Within"} the {dollars(DAILY_BUDGET_MICROS)} daily budget
            </p>
            <div className={ui.total}><span>Full bill</span><strong>{money(plan.costCents)}</strong></div>
            <a id="replay-bill-link" href={ready ? replayBillUrl(scans) : "/guide/sample#last-call"}
              onClick={onVisit}>Adjust scan plan <Icon name="arrow" size={15}/></a>
          </section>
        </div>
      </div>
      <div className={ui.notes}>
        <p>Neither bot calls a model. Each replay deducts the full example bill, even over budget.
          Trades and fees stay fixed.</p>
        <button type="button" disabled={!ready} onClick={() =>
          downloadText("kalshibot-simulated-ai-costs.csv", costCsv(bot, seed, scans), "text/csv")}>
          <Icon name="download" size={17}/> Save 300 scenarios <span>CSV</span>
        </button>
      </div>
      <details className={ui.verify} id="check-costs">
        <summary><Icon name="terminal" size={17}/> Check this plan in Python <Icon name="down" size={16}/></summary>
        <div className={ui.steps}>
          <div>
            <h4>{scenario}</h4>
            <p>Save the plan in an empty folder. Run these commands there with Python 3.12.
              On Windows, use PowerShell. If you already installed the replay here, run only the last line.</p>
            <button type="button" disabled={!ready} onClick={() =>
              downloadText(planName(example), planJson(example), "application/json")}>
              <Icon name="download" size={16}/> Save plan <span>JSON</span>
            </button>
            <p>With {scanLabel(scans)} a day, look for <strong>{result}</strong> after AI costs.
              Save a new file when you change the example.</p>
          </div>
          <SetupConsole example={example}/>
        </div>
      </details>
    </ReplayPanel>
  );
}
