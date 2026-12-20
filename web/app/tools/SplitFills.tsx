"use client";

import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { compareFills, evaluate, feeModels, maxFills, money, oppositeValues, type Quote } from "@/lib/quotes";
import { useAssumptions } from "./Assumptions";
import ui from "./splitFills.module.css";

const amount = (micros: number) => "$" + (micros / 1_000_000).toFixed(6);
const format = (n: number) => n.toLocaleString("en-US");
const units = (n: number) => format(n) + (n === 1 ? " contract" : " contracts");

type Props = { ready: boolean; quote: Quote | null; forecast?: number };

export default function SplitFills({ ready, quote, forecast }: Props) {
  const [values, setValues] = useAssumptions();
  if (!quote) {
    return <p id="split-fills" className={ui.hold}>Correct the inputs above to compare fees by fill.</p>;
  }
  const { price, contracts, extra } = quote;
  const { fees, rounding } = values;
  const limit = Math.min(contracts, maxFills);
  const count = Math.min(values.fills, limit);
  const plan = compareFills(price, contracts, fees, extra, rounding, count)!;
  const example = oppositeValues(plan);
  const minSize = Math.floor(contracts / count);
  const larger = contracts % count;
  const extraFee = plan.rebateMicros / 10_000;
  const debit = plan.rows.map(row => row.tradeMicros + row.roundingMicros);
  const net = debit.map((charge, i) => charge - plan.rows[i].rebateMicros);
  const baseline = debit.reduce((sum, charge) => sum + charge, 0);
  const scenarios = [
    { label: "One fill", result: plan.single, parts: [Math.round(plan.single.fee * 10_000)] },
    { label: count + " fills on one order", result: plan.shared, parts: net },
    { label: count + " separate orders", result: plan.separate, parts: debit },
  ].slice(0, count === 1 ? 1 : 3);
  const scenario = rounding === "cent" ? "whole-cent rounding" : "direct rounding";
  return (
    <section className={ui.panel} id="split-fills" aria-labelledby="split-title" tabIndex={-1}>
      <div className={ui.grid}>
        <div className={ui.control}>
          <div className={ui.eyebrow}><Icon name="layers" size={16}/> Fee rounding</div>
          <h2 id="split-title">What if an order fills in parts?</h2>
          <p>{units(contracts)} at {price}¢ each. When a single order fills in parts, excess rounding can come back as a rebate. A new order starts with no credit.</p>
          <div className={ui.controls}>
            <label htmlFor="fill-count">Number of fills <span aria-hidden="true">{count}</span></label>
            <input id="fill-count" type="range" min={1} max={limit} step={1} value={count}
              disabled={!ready || limit === 1} aria-describedby="fill-sizes" autoComplete="off"
              onChange={event => setValues({ ...values, fills: event.target.valueAsNumber })}/>
          </div>
          <p className={ui.sizes} id="fill-sizes">
            {limit === 1 ? "Enter at least two contracts to split this example." :
              larger ? `${larger} × ${units(minSize + 1)}, then ${count - larger} × ${units(minSize)}` :
              `${count} × ${units(minSize)}`}
          </p>
          <noscript><p>Enable JavaScript to change this ten-fill example.</p></noscript>
        </div>
        <div className={ui.figure} role="status" aria-atomic="true">
          <div className={ui.key}>{fees === "none" ? "No fee" : feeModels[fees].label + " fees"} · {scenario}</div>
          <dl>
            {scenarios.map(({ label, result, parts }, i) => (
              <div key={i} className={ui.scenario}>
                <dt>{label}</dt>
                <dd className={ui.fee}><span className="sr-only">Fee </span>{money(result.fee)}</dd>
                <dd className={ui.track} aria-hidden="true">
                  {baseline > 0 && parts.map((part,j) => part > 0 &&
                    <i key={j} style={{ width: 100 * part / baseline + "%" }}/>)}
                </dd>
                <dd className={ui.threshold}>{forecast !== undefined ?
                  money(evaluate(result, forecast, Math.round(Number(values.bankroll) * 100))!.ev) + " expected value" :
                  result.profit < 0 ? "Costs exceed payout" : result.breakEven.toFixed(2) + "% to break even"}</dd>
              </div>
            ))}
          </dl>
          <p className={ui.change}>{count === 1 ? "One fill starts with no rounding credit." :
            !extraFee ? "Separate orders cost the same here." :
            <>Separate orders cost <strong>{money(extraFee)} more</strong> than one order with {count} fills.</>}</p>
        </div>
      </div>
      <details className={ui.detail} id="fill-forecast">
        <summary><Icon name="pie" size={16}/> Can rounding flip expected value? <Icon name="down" size={16}/></summary>
        <div className={ui.method}>
          {example ? <div className={ui.pair}>
            <p>At a hypothetical <strong>{example.probability.toFixed(2)}%</strong> win probability, the two fees give opposite results.
              We picked a rate between the two break-even points to illustrate the difference. Your inputs stay unchanged.</p>
            <dl>
              <div><dt>One order</dt><dd>+{money(example.shared)}</dd></div>
              <div><dt>Separate orders</dt><dd>{money(example.separate)}</dd></div>
            </dl>
          </div> : <p>{!extraFee ? "One order and separate orders have the same fee here. Their expected values are identical at any probability." :
            plan.shared.profit <= 0 ? "Even at a 100% win probability, neither case has a positive expected value." :
            "The fees differ, but no probability in steps of 0.01% gives a gain on one order and a loss on separate orders."}</p>}
        </div>
      </details>
      <details className={ui.detail} id="fill-math">
        <summary><Icon name="calculator" size={16}/> How each fill adds up <Icon name="down" size={16}/></summary>
        <div className={ui.method}>
          <p>One order, {count} {count === 1 ? "fill" : "fills"}. Each trade fee rounds up to a millionth of a dollar.
            The debit then rounds up to {rounding === "cent" ? "$0.01" : "$0.0001"}.
            An entire increment of excess rounding can come back on a later fill. The fee can never fall below zero.</p>
          <ol className={ui.lines}>
            {plan.rows.map((row, i) => (
              <li key={i}>
                <strong>Fill {i+1} <span>· {units(row.units)}</span></strong>
                <dl>
                  <div><dt>Trade fee</dt><dd>{amount(row.tradeMicros)}</dd></div>
                  <div><dt>Rounding</dt><dd>{amount(row.roundingMicros)}</dd></div>
                  <div data-credit={row.rebateMicros > 0}><dt>Rebate</dt><dd>{amount(row.rebateMicros)}</dd></div>
                  <div><dt>Net fee</dt><dd>{amount(net[i])}</dd></div>
                </dl>
              </li>
            ))}
          </ol>
          <p>Unused rounding after the last fill is {amount(plan.rows.at(-1)!.carryMicros)}. It stays with that order.
            We split whole contracts as evenly as possible, largest fills first. Every fill uses the price and fee scenario above. Real fills can differ.
            See <a href="https://docs.kalshi.com/getting_started/fee_rounding" rel="noreferrer">Kalshi’s rounding guide</a>.</p>
        </div>
      </details>
      <details className={ui.detail} id="fill-example">
        <summary><Icon name="terminal" size={16}/> Run the 40¢ example in Python <Icon name="down" size={16}/></summary>
        <div className={ui.steps}>
          <div>
            <h3>Ten fictional fills</h3>
            <p>One contract per fill at 40¢ with taker fees. This command uses the fixed example, even if you change the calculator.</p>
            <p>Use an empty folder with Python 3.12. On Windows, open PowerShell. If you installed this preview here, run only the last line.</p>
          </div>
          <SetupConsole example={{ kind: "fills" }}/>
        </div>
      </details>
    </section>
  );
}
