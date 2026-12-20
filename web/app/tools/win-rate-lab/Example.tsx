"use client";

import { useState } from "react";
import { Icon } from "@/components/Icon";
import { feeModels, money, receiptsCsv, tenTrades, type FeeModel, type Rounding } from "@/lib/quotes";
import ui from "./example.module.css";

type Sample = ReturnType<typeof tenTrades>;
const usd = (value: number) => money(value / 100);
const signed = (value: number) => (value > 0 ? "+" : "") + usd(value);

function Waterfall({ sample }: { sample: Sample }) {
  const { rows, wins, net } = sample;
  const floor = Math.min(0, net) - wins * 0.1;
  const span = wins * 1.1 - floor;
  const level = (v: number) => ((v - floor) / span * 100) + "%";

  return (
    <figure className={ui.chart} aria-label="Cumulative profit and loss">
      <div role="img" aria-label={`Nine gains of ${usd(rows[0].net)} reach ${usd(wins)}. The final trade loses ${usd(-rows[9].net)}, leaving ${signed(net)}.`}>
        <div className={ui.plot}>
          <div className={ui.zero} style={{bottom:level(0)}}><span>$0</span></div>
          {rows.map(row => (
            <div key={row.trade} className={ui.band}>
              <div className={ui.bar} data-loss={row.net < 0}
                style={{ bottom:level(Math.min(row.total, row.total-row.net)), height:Math.abs(row.net)/span*100+"%" }} />
              <span>{row.trade}</span>
            </div>
          ))}
        </div>
      </div>
      <figcaption>
        <span>Nine wins <b>{signed(wins)}</b></span>
        <span>One loss <b>{signed(rows[9].net)}</b></span>
      </figcaption>
    </figure>
  );
}

function Ledger({ sample }: { sample: Sample }) {
  const csv = "data:text/csv;charset=utf-8," + encodeURIComponent(receiptsCsv(sample));
  const sum = (field: "contracts" | "cost" | "payout") =>
    sample.rows.reduce((total, row) => total + row[field], 0);
  return <section aria-label="Fictional receipts" className={ui.ledger}>
    <a className={ui.download} href={csv} download="kalshibot-fictional-trades.csv">
      <Icon name="download" size={17}/> Save CSV
    </a>
    <details>
      <summary aria-controls="receipts"><Icon name="down" size={17}/> View all 10 trades</summary>
      <p>Each trade’s net equals the payout minus purchase cost and fees.</p>
    </details>
    <div id="receipts" role="region" tabIndex={0} aria-label="Trades in dollars" className={ui.table}>
      <table>
        <caption>Fictional receipts · All amounts in USD · Each fill costs 40¢ per contract.</caption>
        <thead><tr>
          {["Trade","Event","Qty","Cost","Fees","Payout","Net","Running net"].map(title =>
            <th key={title} scope="col">{title}</th>)}
        </tr></thead>
        <tbody>
          {sample.rows.map(row => <tr key={row.trade}>
            <th scope="row">{row.trade}</th><td>{row.event}</td><td>{row.contracts}</td>
            <td>{usd(row.cost)}</td><td>{usd(row.fee)}</td><td>{usd(row.payout)}</td>
            <td>{signed(row.net)}</td><td>{signed(row.total)}</td>
          </tr>)}
        </tbody>
        <tfoot><tr><th colSpan={2} scope="row">Total</th>
          <td>{sum("contracts")}</td><td>{usd(sum("cost"))}</td>
          <td>{usd(sample.fees)}</td><td>{usd(sum("payout"))}</td><td>{signed(sample.net)}</td><td /></tr></tfoot>
      </table>
    </div>
  </section>;
}

export default function Example() {
  const [size, setSize] = useState(20);
  const [fees, setFees] = useState<FeeModel>("taker");
  const [grid, setGrid] = useState<Rounding>("cent");
  const [related, setRelated] = useState<1 | 3>(1);
  const sample = tenTrades(size, fees, grid, related);
  const { net, firstLoss } = sample;
  const sizes = [1, firstLoss - 1, firstLoss, 20, 50];

  return <>
    <noscript>
      <style>{"[data-trial-controls]{display:none!important}[data-trial-plot]{grid-column:1/-1}"}</style>
      <p className={ui.fallback}>This example uses a 20-contract loss, taker fees and whole-cent rounding.
        Enable JavaScript to vary the assumptions. The table and CSV are available below.</p>
    </noscript>
    <p className={ui.print} role="note" aria-label="Printed assumptions">
      Last trade · {size} {size === 1 ? "contract" : "contracts"} · {feeModels[fees].label} ·{" "}
      {grid === "cent" ? "Whole cent" : "Direct"} · {sample.events - 1} winning events
    </p>
    <section className={ui.experiment} aria-label="Ten fictional trades">
      <div className={ui.screen} data-trial-plot="">
        <div className={ui.figures}>
          <div aria-live="polite" aria-atomic="true">Net after fees
            <strong data-negative={net < 0}>{signed(net)}</strong>
          </div>
          <div>Win rate<strong>90%</strong></div>
        </div>
        <Waterfall sample={sample}/>
      </div>
      <div className={ui.inputs} data-trial-controls="">
        <div className={ui.label}>
          <label htmlFor="loss-size">Losing trade size</label>
          <output htmlFor="loss-size">{size}×</output>
        </div>
        <input id="loss-size" type="range" min="1" max="50" step="1" value={size}
          aria-valuetext={size + (size === 1 ? " contract" : " contracts")}
          onChange={e => setSize(Number(e.target.value))} />
        <div className={ui.presets} role="group" aria-label="Quick sizes">
          {sizes.map(n => <button key={n} type="button" aria-pressed={n === size}
            onClick={() => setSize(n)}>{n}×</button>)}
        </div>
        <fieldset>
          <legend>Fee scenario</legend>
          <div className={ui.choices}>
            {(Object.keys(feeModels) as FeeModel[]).map(k => <button type="button" key={k}
              onClick={() => setFees(k)} aria-pressed={k === fees}>{feeModels[k].label}</button>)}
          </div>
        </fieldset>
        <fieldset>
          <legend>Balance rounding</legend>
          <div className={ui.choices}>
            <button type="button" aria-pressed={grid === "cent"} onClick={() => setGrid("cent")}>Whole cent</button>
            <button type="button" aria-pressed={grid === "direct"} onClick={() => setGrid("direct")}>Direct</button>
          </div>
        </fieldset>
        <div className={ui.totals}>
          <span>Estimated fees</span><span>{usd(sample.fees)}</span>
        </div>
      </div>
    </section>
    <section className={ui.threshold} aria-label="Where profit turns to loss">
      <Icon name="steps" size={19}/>
      <p>At <strong>{firstLoss} contracts</strong>, the last trade wipes out all nine gains.
        Compare {firstLoss-1}× and {firstLoss}×.</p>
    </section>
    <Ledger sample={sample}/>
    <section className={ui.stress} aria-labelledby="stress-heading">
      <div>
        <h2 id="stress-heading">What if the wins are related?</h2>
        <p>Some events settle several markets. Remove the best event and all its trades.
          See how much depends on one outcome.</p>
        <fieldset data-trial-controls="">
          <legend>Group the nine winners</legend>
          <div className={ui.choices}>
            <button type="button" aria-pressed={related === 1} onClick={() => setRelated(1)}>9 events</button>
            <button type="button" aria-pressed={related === 3} onClick={() => setRelated(3)}>3 events</button>
          </div>
        </fieldset>
      </div>
      <div className={ui.stressResult} aria-live="polite" aria-atomic="true">
        <span>Without the best event</span>
        <strong>{signed(sample.withoutBest)}</strong>
        <p>Removed {related} {related === 1 ? "win" : "wins"} worth {usd(net-sample.withoutBest)}.
          The loss is in a separate event.</p>
      </div>
    </section>
  </>;
}
