"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { DAILY_BUDGET_MICROS, lastCall, planScans, replayBill, replayDays, type ScanPlan } from "@/lib/scan-cost";
import ui from "./planner.module.css";

const initial = { markets: 20, scans: 12, extraPercent: 0 };
const controls = [
  { id: "markets", label: "Markets per scan", min: 1, max: 80 },
  { id: "scans", label: "Scans per day", min: 0, max: 48 },
  { id: "extraPercent", label: "Extra attempts", min: 0, max: 100 },
] as const;

function money(micros: number) {
  // The sample rates have millidollar precision.
  return "$" + (Math.abs(micros) / 1_000_000).toFixed(micros % 10_000 ? 3 : 2);
}

export default function ScanPlanner() {
  const [plan, setPlan] = useState<ScanPlan>(initial);
  const [original, setOriginal] = useState<ScanPlan | null>(null);
  const panel = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    function restoreExample() {
      const hash = window.location.hash;
      const example = replayBill(hash);
      if (example) {
        setPlan(example);
        setOriginal(example);
        return;
      }
      const target = hash.split("#").at(-1);
      if (target === "last-call" || target === "planner") {
        setOriginal(null);
        setPlan(target === "last-call" ? lastCall.plan : initial);
      }
    }
    restoreExample();
    window.addEventListener("hashchange", restoreExample);
    return () => window.removeEventListener("hashchange", restoreExample);
  }, []);
  // Align only after the shorter replay introduction has been rendered.
  useLayoutEffect(() => {
    if (original === null) return;
    panel.current?.focus({ preventScroll: true });
    panel.current?.scrollIntoView({ block: "start", behavior: "instant" });
  }, [original]);
  const result = planScans(plan);
  const base = planScans({ ...plan, extraPercent: 0 });
  const fullBill = result.dailyMicros * replayDays;
  const replayTotal = original ? planScans(original).dailyMicros * replayDays : 0;
  const difference = fullBill - replayTotal;
  const over = result.balanceMicros < 0;
  const ceiling = Math.max(DAILY_BUDGET_MICROS * 1.25, result.dailyMicros * 1.12);
  const percent = (v: number) => (100 * v / ceiling) + "%";
  return (
    <section id="last-call" className={ui.panel} aria-labelledby="plan-title" ref={panel} tabIndex={-1}>
      {original && <div className={ui.source}>Strategy replay · {replayDays} days</div>}
      <div className={ui.head}>
        <h3 id="plan-title">Plan a day of scans</h3>
        <button onClick={() => setPlan(original ?? initial)}>Reset</button>
      </div>
      {original ? (
        <p>The replay used <strong>{original.scans} {original.scans === 1 ? "scan" : "scans"} a day</strong> with {original.extraPercent}% extra attempts.
          At $0.007 per call, that comes to <strong>{money(replayTotal)}</strong> over {replayDays} days.
          Changes here stay in the planner.</p>
      ) : (
        <>
          <p>Use the example rates above. A day has a $2 budget, and each attempt costs $0.007.</p>
          <p>
            Choose <strong>Call {lastCall.attempt}</strong> to reset the example to {lastCall.plan.markets} markets, {lastCall.plan.scans} scans and {lastCall.plan.extraPercent}% extra attempts.
            Reduce the extra attempts by one percentage point and check the difference.
          </p>
        </>
      )}
      <noscript>
        <p>Interactive controls require JavaScript. With 240 planned calls, round 45.6 extra attempts up to 46.
          The total is 286 × $0.007 = $2.002. At 18% extra, 284 attempts cost $1.988.</p>
      </noscript>
      <div className={ui.controls}>
        {controls.map(({ id, label, min, max }) => {
          const suffix = id === "extraPercent" ? "%" : "";
          return (
            <div key={id}>
              <label htmlFor={id}>{label}<span>{plan[id]}{suffix}</span></label>
              <input id={id} min={min} max={max} step="1" type="range" value={plan[id]}
                aria-valuetext={plan[id] + suffix}
                onChange={(event) => setPlan({ ...plan, [id]: event.target.valueAsNumber })} />
            </div>
          );
        })}
      </div>
      <div className={ui.presets} aria-label="Example call volumes" role="group">
        <button
          type="button"
          aria-pressed={plan.markets === lastCall.plan.markets && plan.scans === lastCall.plan.scans &&
            plan.extraPercent === lastCall.plan.extraPercent}
          onClick={() => setPlan(lastCall.plan)}
        >
          Call {lastCall.attempt} · {lastCall.plan.extraPercent}% extra
        </button>
        {[[0, "No repeats"], [25, "25% extra"], [100, "Retry all"]].map(([value, label]) => (
          <button key={label} aria-pressed={plan.extraPercent === value}
            onClick={() => setPlan({ ...plan, extraPercent: Number(value) })}>{label}</button>
        ))}
      </div>
      <div className={ui.results} role="status" aria-atomic="true">
        <div className={ui.figures}>
          <div>Per day <strong id="per-day">{money(result.dailyMicros)}</strong></div>
          {original
            ? <div>{replayDays} days <strong id="per-run">{money(fullBill)}</strong></div>
            : <div>Seven days <strong id="per-week">{money(result.weeklyMicros)}</strong></div>}
        </div>
        {original && <p id="run-change">
          {difference === 0 ? "Same cost as the replay." :
            `${money(difference)} ${difference < 0 ? "less" : "more"} than the replay over ${replayDays} days.`}
        </p>}
        <div className={ui.bar} aria-hidden="true">
          <div style={{ width: percent(base.dailyMicros) }} />
          <div style={{ width: percent(result.dailyMicros - base.dailyMicros) }} />
          <i style={{ left: percent(DAILY_BUDGET_MICROS) }} />
        </div>
        <div className={ui.legend}>
          <span>{result.calls - result.extraCalls} planned</span>
          <span>{result.extraCalls} extra</span>
          <span>$2 budget</span>
        </div>
        <p data-over={over} className={ui.balance} id="plan-balance">
          {money(result.balanceMicros)} {over ? "over budget" : "left in the budget"}
        </p>
        <p>{result.calls} {result.calls === 1 ? "attempt" : "attempts"} per day.
          At this rate, {result.scansWithinBudget} complete {result.scansWithinBudget === 1 ? "scan fits" : "scans fit"} within
          $2, counting only these model charges.</p>
      </div>
      <details>
        <summary>How the estimate works</summary>
        <p>{plan.markets} {plan.markets === 1 ? "market" : "markets"} × {plan.scans} {plan.scans === 1 ? "scan" : "scans"} = {result.calls - result.extraCalls} planned {result.calls - result.extraCalls === 1 ? "call" : "calls"}.
          Round the {plan.extraPercent}% extra attempts up to a whole call count.
          Multiply the total attempts by $0.007. The total assumes {original ? replayDays : "seven"} identical days.</p>
        <p>Prices and token counts are illustrative. This planner sends no model requests and sets no spending limit.</p>
      </details>
    </section>
  );
}
