"use client";

import { useEffect, useState } from "react";
import { Icon } from "@/components/Icon";
import { evaluate, feeModels, money, quote, type FeeModel } from "@/lib/quotes";
import { initial, useAssumptions } from "./Assumptions";
import SplitFills from "./SplitFills";
import FeeCalculator from "./kalshi-fee-calculator/FeeCalculator";
import EdgeCalculator from "./kalshi-edge-calculator/EdgeCalculator";
import ui from "./calculator.module.css";

type Mode = "fees" | "edge";
type Field = "price" | "contracts" | "probability" | "bankroll";
const fields = [
  { key: "price", label: "Price per contract", unit: "¢", min: 1, max: 99 },
  { key: "contracts", label: "Contracts", unit: "qty", min: 1, max: 1_000_000 },
  { key: "probability", label: "Win probability", unit: "%", min: 0, max: 100 },
  { key: "bankroll", label: "Sample bankroll", unit: "USD", min: 0.01, max: 100_000_000 },
] as const;

function readAmount(value: string, field: Field): number {
  const whole = field === "price" || field === "contracts";
  if (!(whole ? /^\d+$/ : /^\d+(?:\.\d{1,2})?$/).test(value)) return NaN;
  return Number(value);
}

export default function Calculator({ mode }: { mode: Mode }) {
  const [values, setValues] = useAssumptions();
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { fees, extra, rounding } = values;
  const edge = mode === "edge";
  const visibleFields = edge ? fields : fields.slice(0, 2);
  const invalid = visibleFields.filter(({ key, min, max }) => {
    const n = readAmount(values[key], key);
    return !(n >= min && n <= max);
  });
  const q = invalid.length ? null : quote(Number(values.price), Number(values.contracts), fees, extra, rounding);
  const estimate = q && edge ? evaluate(q, Number(values.probability), Math.round(Number(values.bankroll) * 100)) : null;

  return (
    <div className={ui.calculator}>
      <fieldset disabled={!ready} className={ui.inputs} aria-label="Order assumptions">
        <div className={ui.summary} aria-hidden="true">
          <span>{edge ? "Expected value" : "Break-even"}</span>
          <strong>{!q ? "Check inputs" : estimate ? money(estimate.ev) : q.breakEven.toFixed(2) + "%"}</strong>
        </div>
        <div className={ui.row}>
          <h2>Order assumptions</h2>
          <button type="button" className={ui.reset} onClick={() => setValues(initial)}>
            <Icon name="replay" size={14} />Reset example
          </button>
        </div>
        <noscript><p className={ui.hint}>This is a fixed example. Enable JavaScript to recalculate it.</p></noscript>
        <div className={ui.fields}>
          {visibleFields.map(({ key, label, unit, min, max }) => {
            const whole = key === "price" || key === "contracts";
            const bad = invalid.some(item => item.key === key);
            return (
              <label key={key}>
                <span>{label}</span>
                <span className={ui.amount}>
                  <input type="text" inputMode={whole ? "numeric" : "decimal"} autoComplete="off"
                    spellCheck={false} value={values[key]} aria-label={label} aria-invalid={bad}
                    aria-describedby={bad ? key + "-error" : undefined}
                    onChange={event => setValues({ ...values, [key]: event.target.value })} />
                  <span>{unit}</span>
                </span>
                {bad ? <small id={key + "-error"} className={ui.error}>
                  {whole ? "Whole numbers" : "Up to two decimals"} · {min} to {max.toLocaleString("en-US")}
                </small> : null}
              </label>
            );
          })}
        </div>
        <fieldset>
          <legend>Fee scenario</legend>
          <div className={ui.segment}>
            {(Object.keys(feeModels) as FeeModel[]).map(model => (
              <button key={model} type="button" aria-pressed={fees === model}
                onClick={() => setValues({ ...values, fees: model })}>
                {feeModels[model].label}
              </button>
            ))}
          </div>
          <p className={ui.hint}>{fees === "none" ? "Assumes a fee-exempt fill. Check your series." :
            "Formula coefficient " + (feeModels[fees].bps / 100) + "%. Check the series multiplier."}</p>
        </fieldset>
        <fieldset>
          <legend>Balance rounding</legend>
          <div className={ui.segment} data-pair>
            <button type="button" aria-pressed={rounding === "cent"}
              onClick={() => setValues({ ...values, rounding: "cent" })}>Whole cent · 1¢</button>
            <button type="button" aria-pressed={rounding === "direct"}
              onClick={() => setValues({ ...values, rounding: "direct" })}>Direct · 0.01¢</button>
          </div>
        </fieldset>
        <div className={ui.row}>
          <label htmlFor="extra">Extra cost per contract</label>
          <output htmlFor="extra">{extra}¢</output>
        </div>
        <input id="extra" type="range" min={0} max={5} step={1} value={extra}
          aria-valuetext={extra + " cents per contract"}
          onChange={e => setValues({ ...values, extra: Number(e.target.value) })} />
        <div className={ui.row}><small>0¢</small><small>5¢</small></div>
      </fieldset>
      <section className={ui.results} aria-label="Hypothetical result" aria-live="polite" aria-atomic="true">
        {q && (!edge || estimate) ? <>
          {estimate ? <EdgeCalculator q={q} estimate={estimate} /> : <FeeCalculator q={q} />}
          {q.profit <= 0 ? <p className={ui.warning}>Even a win cannot produce a profit under these assumptions.</p> : null}
        </> : <p className={ui.warning}>Check the highlighted inputs to see your result.</p>}
      </section>
      <SplitFills ready={ready} quote={q} forecast={estimate?.probability} />
    </div>
  );
}
