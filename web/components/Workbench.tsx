"use client";

import { useEffect, useRef, useState } from "react";
import {
  defaultRule, ledger, maxRuleBytes, orderCap, parseRule, preset, python,
  ruleJson, run, sourceRevision, totals, type Rule,
} from "@/lib/workbench";
import { downloadText } from "@/lib/download";
import { money } from "@/lib/quotes";
import { GITHUB_URL } from "@/lib/site";
import { Icon } from "./Icon";
import { ProfitChart, SampleComparison } from "./ProfitChart";
import DecisionTable from "./DecisionTable";
import StressTest from "./StressTest";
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

function RuleHeader({ rule, open, reset }: {rule: Rule; open: (next: Rule) => void; reset: () => void}) {
  const chooser = useRef<HTMLInputElement>(null);
  const request = useRef(0);
  const [notice, setNotice] = useState<{rule: Rule; text: string; error?: boolean} | null>(null);
  // A slow local read must never undo a newer edit, reset or file choice.
  useEffect(() => () => { request.current++; }, [rule]);

  async function read(input: HTMLInputElement) {
    const file = input.files?.[0];
    input.value = "";
    if (!file) return;
    const id = ++request.current;
    let next: Rule | null = null;
    if (file.size <= maxRuleBytes) {
      try {
        const bytes = await file.arrayBuffer();
        next = parseRule(new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes));
      } catch {
        // Keep the current rule. Do not display file names or OS diagnostics.
      }
    }
    if (id !== request.current) return;
    if (!next) {
      setNotice({ rule, text: "Rule unchanged. Open a saved JSON rule up to 16 KB.", error: true });
      return;
    }
    open(next);
    setNotice({ rule: next, text: "Opened rule on sample " + next.sample + "." });
  }

  return <div>
    <div className={ui.ruleHeader}>
      <h2>Entry rule</h2>
      <div className={ui.fileActions}>
        <input hidden ref={chooser} type="file" accept=".json,application/json" aria-label="Rule JSON"
          onChange={event => void read(event.currentTarget)}/>
        <button type="button" className={ui.reset} aria-label="Open rule file" title="Open a local JSON rule"
          onClick={() => chooser.current?.click()}>Open</button>
        <button type="button" className={ui.reset} aria-label="Save rule file" title="Save rule.json"
          onClick={() => downloadText("rule.json", ruleJson(rule), "application/json")}>Save</button>
        <button type="button" className={ui.reset} onClick={reset}><Icon name="replay" size={14}/> Reset</button>
      </div>
    </div>
    <p role="status" className={ui.fileNotice} data-error={notice?.error}>
      {notice?.rule === rule && notice.text}
    </p>
  </div>;
}

function Controls({ rule, pinned, pin, change, open, reset }: {
  rule: Rule; pinned: Rule | null; pin: () => void;
  change: (patch: Partial<Rule>) => void; open: (next: Rule) => void; reset: () => void;
}) {
  const forecast = rule.method === "forecast";
  return <section className={ui.controls} aria-label="Entry rule">
    <RuleHeader rule={rule} open={open} reset={reset}/>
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
    <button type="button" className={ui.pin} aria-pressed={!!pinned} onClick={pin}>
      <Icon name={pinned ? "check" : "layers"} size={16}/> {pinned ? "Clear baseline" : "Pin as baseline"}
    </button>
    {pinned && <p className={ui.pinned} role="status">
      Baseline · {pinned.method === "forecast" ? "Forecast" : pinned.method.toUpperCase()} · {pinned.size} at {pinned.limit}¢ max · {pinned.move}¢ move
      {pinned.method === "forecast" && <> · {pinned.min_edge}¢ min. edge · {pinned.cost}¢ per forecast</>}
    </p>}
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
  const [view, setView] = useState<"performance" | "samples" | "stress">("performance");
  const [jump, setJump] = useState<{market: number; count: number; bar?: HTMLButtonElement}>({market: 0, count: 0});
  const openImpact = useRef(false);
  const [expanded, setExpanded] = useState(0);
  const [pinned, setPinned] = useState<Rule | null>(null);
  useEffect(() => {
    function openExample() {
      if (["#stress-test", "#/#stress-test"].includes(location.hash)) setView("stress");
      if (["#missed-fill", "#/#missed-fill"].includes(location.hash)) {
        openImpact.current = true;
        setRule({...defaultRule, sample: 5, method: "forecast", cost: 1});
        setPinned(null);
        setJump({market: 0, count: 0});
        setView("stress");
        setExpanded(2);
      }
    }
    // Older bookmarks pointed at the replay when it lived on the homepage.
    if (location.protocol !== "file:" && location.pathname === "/" &&
        ["#replay", "#how-it-works", "#compare-seeds", "#ai-costs"].includes(location.hash)) {
      location.replace("/replay" + location.hash);
      return;
    }
    openExample();
    window.addEventListener("hashchange", openExample);
    return () => window.removeEventListener("hashchange", openExample);
  }, []);
  useEffect(() => {
    if (!openImpact.current || view !== "stress" || expanded !== 2) return;
    openImpact.current = false;
    const target = document.getElementById("price-impact");
    if (target) {
      target.focus({preventScroll: true});
      const box = target.getBoundingClientRect();
      // Keep the original sample and its price rows in view when they fit.
      if (box.top < 80) target.scrollIntoView({block: "center", behavior: "instant"});
      else if (box.bottom > window.innerHeight - 48) {
        window.scrollBy({top: box.bottom + 48 - window.innerHeight, behavior: "instant"});
      }
    }
  }, [rule, view, expanded]);
  const rows = run(rule);
  const stats = totals(rows);
  const baseline = pinned ? run({...pinned, sample: rule.sample}) : null;
  const showMarket = (market: number, bar: HTMLButtonElement) => {
    setJump(j => ({market, bar, count: j.count + 1}));
  };
  const change = (patch: Partial<Rule>) => {
    setJump({ market: 0, count: 0 });
    setRule(current => ({ ...current, ...patch }));
  };

  const expand = (extra: number) => {
    setJump({market: 0, count: 0});
    setExpanded(extra);
  };
  const selectView = (next: typeof view) => {
    if (next !== view && jump.bar) setJump({market: jump.market, count: jump.count});
    setView(next);
  };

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
      <Controls rule={rule} pinned={pinned} change={change} pin={() => {
        setJump({market: 0, count: 0});
        setPinned(pinned ? null : rule);
      }}
        open={next => { setRule(next); setJump({market: 0, count: 0}); setExpanded(0); }}
        reset={() => { change(defaultRule); setView("performance"); setPinned(null); setExpanded(0); }}/>
      <section className={ui.results} aria-label="Simulation results">
        <div className={ui.toolbar}>
          <div className={ui.views} role="group" aria-label="View results">
            <button type="button" aria-pressed={view === "performance"} onClick={() => selectView("performance")}>Performance</button>
            <button type="button" aria-pressed={view === "samples"} onClick={() => selectView("samples")}
              aria-label="Compare samples">Compare<span className={ui.longLabel}> samples</span></button>
            <button type="button" aria-pressed={view === "stress"} onClick={() => selectView("stress")}
              aria-label="Stress test">Stress<span className={ui.longLabel}> test</span></button>
          </div>
          <label className={ui.select}>
            <select value={rule.sample} aria-label="Market sample" onChange={e => change({sample: Number(e.target.value)})}>
              {samples.map(i => <option key={i} value={i}>Sample {i}</option>)}
            </select>
            <Icon name="down" size={15}/>
          </label>
        </div>
        {view === "samples" && <SampleComparison rule={rule} pinned={pinned}
          select={sample => { change({sample}); setView("performance"); }}/>}
        {view === "stress" && <StressTest rule={rule} pinned={pinned} expanded={expanded} expand={expand}
          inspect={showMarket}/>}
        {view === "performance" && <ProfitChart baseline={baseline} showMarket={showMarket} rows={rows} stats={stats} rule={rule}/>}
      </section>
    </div>
    <div className={ui.notes}>
      <details>
        <summary>Simulation assumptions <Icon name="down" size={14}/></summary>
        <p>Each fictional market settles before the next one opens. Orders fill once up to the displayed quantity.
          A price move raises the ask before testing the limit. The example assumes sufficient cash.</p>
        <p>Stress test separates the last 12 markets and replays them with worse entry prices. Each market is a separate event.
          If you change a rule after seeing the results, use fresh events for your next test.</p>
        <p>The fee is 7% × contracts × price × (1 − price) in dollars, rounded up to cents per fill.
          Forecasts add noise to each midpoint. Requests cost the selected amount even when the rule skips.
          No AI service or trading account is connected.</p>
      </details>
      <details>
        <summary><Icon name="code" size={16}/> Run locally <Icon name="down" size={14}/></summary>
        <pre><code>{preset(rule)}</code></pre>
        <p>The Python download includes the simulator. Run <code>python3 strategy.py --csv</code> to print your decisions.</p>
        <h3>Use the repository</h3>
        <p>Open a saved JSON file under Entry rule to restore its controls and sample. Pin a baseline first to compare the two. The browser reads the file locally.</p>
        <p>Save the files in a private folder called <code>paper-inputs</code> beside your checkout. From the repository root, run with Python 3.12+.</p>
        <div className={ui.saveRules}>
          <button type="button" onClick={() => downloadText("rule.json", ruleJson(rule), "application/json")}><Icon name="download" size={14}/> rule.json</button>
          {pinned && <button type="button" onClick={() => downloadText("baseline.json", ruleJson({...pinned, sample: rule.sample}), "application/json")}>
            <Icon name="download" size={14}/> baseline.json
          </button>}
        </div>
        <pre><code>python3 -SB -m kalshi_toolbox.paper --demo --rule ../paper-inputs/rule.json{pinned && " --compare ../paper-inputs/baseline.json"}{view === "stress" && " --holdout-pct 25 --explain"}</code></pre>
        <p><a href="/tools/forecast-lab#timing">Test response time <Icon name="arrow" size={13}/></a></p>
        <p><a href={GITHUB_URL + "/blob/e8d2154d801210c0418f5d00cdfe0d2a62e4c908/docs/PAPER_STUDY.md"}
          target="_blank" rel="noopener noreferrer">Test your own books and forecasts <Icon name="northeast" size={13}/></a></p>
      </details>
    </div>
    <DecisionTable key={preset(rule) + "-" + jump.count} rows={rows} rule={rule} initialMarket={jump.market}
      backLabel={view === "stress" ? "Back to stress test" : "Back to chart"}
      returnToTest={jump.bar ? () => {
        jump.bar?.focus({ preventScroll: true });
        jump.bar?.scrollIntoView({ block: "center" });
      } : undefined}
      pinned={pinned} baseline={baseline} download={() =>
      downloadText("sample-" + rule.sample + ".csv", ledger(rows), "text/csv")}/>
  </section>;
}
