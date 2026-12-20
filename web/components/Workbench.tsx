"use client";

import { useState } from "react";
import { defaultRule, ledger, preset, python, orderCap, run, sourceRevision, totals, type Rule } from "@/lib/workbench";
import { downloadText } from "@/lib/download";
import { money } from "@/lib/quotes";
import { GITHUB_URL } from "@/lib/site";
import { Icon } from "./Icon";
import { ProfitChart, SampleComparison } from "./ProfitChart";
import DecisionTable from "./DecisionTable";
import ui from "./workbench.module.css";

const samples = [1, 2, 3, 4, 5, 6];

function Slider({ name, value, min, max, unit = "¢", change }: {
  name: string; value: number; min: number; max: number; unit?: string; change: (n: number) => void;
}) {
  const pct = (value - min) / (max - min) * 100 + "%";
  return <label className={ui.slider}>
    <span>{name}<strong>{value}{unit}</strong></span>
    <input type="range" value={value} min={min} max={max} step={1} aria-label={name}
      aria-valuetext={value + (unit ? " cents" : " contracts")}
      style={{ backgroundImage: "linear-gradient(to right, var(--poppy) " + pct + ", #e8e8e3 " + pct + ")" }}
      onChange={event => change(event.target.valueAsNumber)} />
  </label>;
}

function Controls({ rule, change, reset }: {rule: Rule; change: (patch: Partial<Rule>) => void; reset: () => void}) {
  const forecast = rule.method === "forecast";
  return <section className={ui.controls} aria-label="Entry rule">
    <div className={ui.ruleHeader}>
      <h2>Entry rule</h2>
      <button type="button" className={ui.reset} onClick={reset}><Icon name="replay" size={14}/> Reset</button>
    </div>
    <div role="group" aria-label="Choose a strategy" className={ui.switch}>
      {(["yes", "no", "forecast"] as const).map(method => (
        <button type="button" key={method} aria-pressed={method === rule.method} onClick={() => change({method})}>
          {method === "forecast" ? "Forecast" : "Buy " + method.toUpperCase()}
        </button>
      ))}
    </div>
    <div className={ui.parameters}>
      <Slider name="Max price" min={1} max={99} value={rule.limit} change={limit => change({limit})}/>
      <Slider name="Contracts per order" min={1} max={20} unit="" value={rule.size} change={size => change({size})}/>
      <Slider name="Adverse price move" min={0} max={10} value={rule.move} change={move => change({move})}/>
      {forecast && <>
        <Slider name="Min. edge after fees" min={1} max={20} value={rule.min_edge} change={min_edge => change({min_edge})}/>
        <Slider name="Cost per forecast" min={0} max={100} value={rule.cost} change={cost => change({cost})}/>
      </>}
    </div>
    <div className={ui.cap}><span>Max order incl. fee</span><strong>{money(orderCap(rule))}</strong></div>
    <p className={ui.explain} data-forecast={forecast}>
      {forecast ? "The example uses noisy forecasts. In Python, supply your own YES probability by hand or from a model." :
        <>Buy up to {rule.size} {rule.method.toUpperCase()} {rule.size === 1 ? "contract" : "contracts"} at {rule.limit}¢ or less{rule.move ? <> after a {rule.move}¢ price increase</> : ""}. Hold each fill to settlement.</>}
    </p>
  </section>;
}

function Export({ rule }: {rule: Rule}) {
  const [saved, setSaved] = useState(false);
  const file = "strategy.py";
  return <div className={ui.export}>
    <div className={ui.exportButtons}>
      <a href={GITHUB_URL + "/blob/" + sourceRevision + "/docs/WORKBENCH.md"} target="_blank" rel="noopener noreferrer">How it works <Icon name="northeast" size={14}/></a>
      <button type="button" className={ui.primary} onClick={() => {
        downloadText(file, python(rule), "text/plain");
        setSaved(true);
      }}><Icon name="download" size={17}/> Download Python</button>
    </div>
    {saved && <p role="status">Review the file, then run <code>python3 strategy.py</code> with Python 3.12+.</p>}
  </div>;
}

export default function Workbench() {
  const [rule, setRule] = useState(defaultRule);
  const [compare, setCompare] = useState(false);
  const rows = run(rule);
  const stats = totals(rows);
  const change = (patch: Partial<Rule>) => setRule(current => ({ ...current, ...patch }));

  return <section className={ui.builder} aria-label="Paper trading simulator">
    <div className={ui.title}>
      <div>
        <h1>Kalshi strategy builder</h1>
        <p>Test a rule on 48 fictional markets. Run it in Python with or without AI.</p>
      </div>
      <Export key={preset(rule)} rule={rule}/>
    </div>
    <noscript>Enable JavaScript to edit the rule or <a href={GITHUB_URL + "/blob/" + sourceRevision + "/kalshi_toolbox/workbench.py"}>open the standalone Python file</a>.</noscript>
    <div className={ui.board}>
      <Controls rule={rule} change={change} reset={() => { setRule(defaultRule); setCompare(false); }}/>
      <section className={ui.results} aria-label="Simulation results">
        <div className={ui.toolbar}>
          <div className={ui.views} role="group" aria-label="View results">
            <button type="button" aria-pressed={!compare} onClick={() => setCompare(false)}>Performance</button>
            <button type="button" aria-pressed={compare} onClick={() => setCompare(true)}>Compare samples</button>
          </div>
          <label className={ui.select}>
            <select value={rule.sample} aria-label="Market sample" onChange={e => change({sample: Number(e.target.value)})}>
              {samples.map(i => <option key={i} value={i}>Sample {i}</option>)}
            </select>
            <Icon name="down" size={15}/>
          </label>
        </div>
        {compare ? <SampleComparison rule={rule} select={sample => { change({sample}); setCompare(false); }}/> :
          <ProfitChart rows={rows} stats={stats} rule={rule}/>}
      </section>
    </div>
    <div className={ui.notes}>
      <details>
        <summary>Simulation assumptions <Icon name="down" size={14}/></summary>
        <p>Each fictional market settles before the next one opens. Orders fill once up to the displayed quantity.
          A price move raises the ask before testing the limit. The example assumes sufficient cash.</p>
        <p>The fee is 7% × contracts × price × (1 − price) in dollars, rounded up to cents per fill.
          Forecasts add noise to each midpoint. Requests cost the selected amount even when the rule skips.
          No AI service or trading account is connected.</p>
      </details>
      <details>
        <summary><Icon name="code" size={16}/> Python settings <Icon name="down" size={14}/></summary>
        <pre><code>{preset(rule)}</code></pre>
        <p>The download includes these settings and the whole simulator. With Python 3.12+, run <code>python3 strategy.py --csv</code> to print the ledger.</p>
      </details>
    </div>
    <DecisionTable key={preset(rule)} rows={rows} rule={rule} download={() =>
      downloadText("sample-" + rule.sample + ".csv", ledger(rows), "text/csv")}/>
  </section>;
}
