"use client";

import { useEffect, useState } from "react";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { downloadText } from "@/lib/download";
import { displayPct, displayUsd, periods, statementReport } from "@/lib/statement-report";
import type { StatementState } from "@/lib/quickstart";
import data from "@/lib/quarter.json";
import ui from "./statement.module.css";

const largest = Math.max(...periods.map(({row}) => Math.abs(Number(row.net_pnl_usd))));
const full = periods.length-1;

function PeriodChart({index, select, ready}: {index:number; select:(n:number)=>void; ready:boolean}) {
  return (
    <fieldset className={ui.chart} disabled={!ready} aria-label="View a period">
      <legend>{ready ? "Choose a period" : "By period"} <span>Net P&amp;L · USD</span></legend>
      {periods.map(({name,row},i)=>{
        const dollars = Number(row.net_pnl_usd);
        return (
          <label key={name} data-loss={dollars<0}>
            <input type="radio" name="period" checked={index===i} onChange={()=>select(i)}/>
            <span className={ui.barRow}>
              <span>{name}</span>
              <span className={ui.plot} aria-hidden="true">
                <span style={{ width:Math.abs(dollars)/largest*47+"%" }}/>
              </span>
              <span className={ui.amount}>{displayUsd(row.net_pnl_usd,true)}</span>
            </span>
          </label>
        );
      })}
    </fieldset>
  );
}

function Breakdown({index}: {index:number}) {
  const {name, row, note} = periods[index];
  return (
    <article className={ui.breakdown} aria-live="polite" aria-atomic="true" aria-label="Selected period">
      <div className={ui.sheet}>
        <h3>{name} breakdown <span>{row.checkpoints} checkpoints</span></h3>
        <dl>
          <div><dt>Closing value</dt><dd>{displayUsd(row.closing_equity_usd)}</dd></div>
          <div><dt>Opening value</dt><dd>− {displayUsd(row.opening_equity_usd)}</dd></div>
          <div><dt>Deposits</dt><dd>{Number(row.deposits_usd)>0 && "− "}{displayUsd(row.deposits_usd)}</dd></div>
          <div><dt>Withdrawals</dt><dd>{Number(row.withdrawals_usd)>0 && "+ "}{displayUsd(row.withdrawals_usd)}</dd></div>
          <div className={ui.net}><dt>Net P&amp;L</dt><dd>{displayUsd(row.net_pnl_usd,true)}</dd></div>
        </dl>
        <p>{note}</p>
      </div>
    </article>
  );
}

function MissingPages() {
  return (
    <div className={ui.held}>
      <div className={ui.warning}>
        <p className={ui.eyebrow}><span aria-hidden="true"/>Missing file</p>
        <h3>Can we count February?</h3>
        <p>February’s ledger lists a settlement and a withdrawal, but no fills.
          Without the separate receipt file, we can’t verify that zero.</p>
        <p>Restore the file to check the full quarter. It contains two replies, one from
          each source. Both lists are empty and neither has another page.</p>
      </div>
      <div className={ui.evidence}>
        <div className={ui.receipts}>
          <table>
            <caption>Monthly files <span>Q1 2032</span></caption>
            <thead><tr><th scope="col">Month</th><th scope="col">Ledger</th><th scope="col">Fill pages</th></tr></thead>
            <tbody>
              <tr><th scope="row">January</th><td>Present</td><td>Present</td></tr>
              <tr><th scope="row">February</th><td>Present</td><td><strong>Missing</strong></td></tr>
              <tr><th scope="row">March</th><td>Present</td><td>Present</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function Conflict() {
  return (
    <div className={ui.held}>
      <div className={ui.warning}>
        <p className={ui.eyebrow}><span aria-hidden="true"/>Receipt conflict</p>
        <h3>One request, two orders.</h3>
        <p>January and March each pass on their own. Check them together and the same request ID
          points to two different orders. The quiet month in between doesn’t reset the record.</p>
        <p>Preserve both copies. Check the original receipts and rerun the entire quarter before using any totals.</p>
      </div>
      <div className={ui.evidence}>
        <div className={ui.receipts}>
          <table>
            <caption>Fill receipts <span>Short labels</span></caption>
            <thead><tr><th scope="col">Month</th><th scope="col">Order</th><th scope="col">Request</th></tr></thead>
            <tbody>
              <tr><th scope="row">January</th><td>O1</td><td><strong>R1</strong></td></tr>
              <tr><th scope="row">February</th><td colSpan={2}>No fills</td></tr>
              <tr><th scope="row">March</th><td>O2</td><td><strong>R1</strong></td></tr>
              <tr><th scope="row">March</th><td>O3</td><td>R3</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function ReportPeriod({ready}: {ready: boolean}) {
  const [planned, setPlanned] = useState(false);
  const {months, totals} = data.matched;
  const selected = planned ? totals : months["2032-03"];
  return (
    <details className={ui.detail} id="report-period">
      <summary><Icon name="layers"/>Can a winning month hide a loss?<Icon name="down"/></summary>
      <div className={ui.period}>
        <div className={ui.scope}>
          <div role="status" aria-atomic="true">
            <span>{planned ? "January – March" : "March only"} · Net P&amp;L</span>
            <strong>{displayUsd(selected.net_pnl_usd, true)}</strong>
            <span>{planned ? "3 months" : "1 month"} · Fill pages match</span>
          </div>
          <ol aria-label="Months included in this example">
            {periods.slice(0,3).map(({name,row},i) => {
              const included = planned || i === 2;
              return (
                <li key={name} data-included={included}>
                  <span>{name.slice(0,3)}</span>
                  <b>{included ? displayUsd(row.net_pnl_usd,true) : "Omitted"}</b>
                </li>
              );
            })}
          </ol>
        </div>
        <div className={ui.prompt}>
          <div className={ui.explanation}>
            <div aria-hidden={planned}>
              <h3>The receipts still match</h3>
              <p>March looks profitable on its own. What happens if you use the account alias and dates saved before the review?</p>
            </div>
            <div aria-hidden={!planned}>
              <h3>February changes the result</h3>
              <p>February’s loss outweighs both gains. The plan requires every month, even one without a single fill.</p>
            </div>
          </div>
          <button type="button" disabled={!ready} onClick={()=>setPlanned(!planned)}>
            {planned ? "Show March only" : "Apply the Q1 plan"}<Icon name={planned ? "replay" : "arrow"} size={16}/>
          </button>
          <noscript><p>The full quarter’s net result was {displayUsd(totals.net_pnl_usd,true)}. See the sample files for both checks.</p></noscript>
        </div>
        <p className={ui.instruction}>Open <code>q1-plan.json</code> in <b>Sample records</b> below.
          The README walks through both reports. A matching alias can’t prove who owns the account.</p>
      </div>
    </details>
  );
}

function Method() {
  return (
    <details className={ui.detail}>
      <summary><Icon name="calculator"/>How the numbers work<Icon name="down"/></summary>
      <div className={ui.explain}>
        <div><h3>Net profit and loss</h3>
          <p>Account value is cash plus the marked value of open contracts. Take the change in value,
            subtract deposits and add back withdrawals. The quarter already includes $0.17 in fees and a $0.02 rebate.</p>
        </div>
        <div><h3>Time-weighted return</h3>
          <p>The account held more money during February’s loss. To separate the effect of transfers,
            calculate a return for each interval between cash flows. Multiply the growth factors and subtract one.</p>
        </div>
        <div><h3>Observed drawdown</h3>
          <p>Find the largest decline from a previous peak in the linked returns.
            The quarter keeps the January peak. A drop between checkpoints can go unseen.</p>
        </div>
      </div>
    </details>
  );
}

export default function Statement() {
  const [state, setState] = useState<StatementState>("matched");
  const [index, select] = useState(full);
  const [ready, setReady] = useState(false);
  useEffect(()=>setReady(true),[]);
  const matched = state==="matched";
  const total = data.matched.totals;
  return (
    <section className={ui.panel} aria-label="Quarterly statement">
      <div className={ui.top}>
        <h2><Icon name="book" size={20}/>Q1 2032<span>UTC</span></h2>
        <div className={ui.actions}>
          <p role="status" className={ui.status} data-warning={!matched}>
            <span aria-hidden="true"/>{matched ? "Fill pages match" : "Totals withheld"}
          </p>
          <div className={ui.cases}>
            {state !== "missing" && (
              <button type="button" disabled={!ready} onClick={()=>setState(matched?"conflict":"matched")}>
                <Icon name={matched?"copy":"replay"} size={15}/>{matched ? "Reuse a request ID" : "Restore matched IDs"}
              </button>
            )}
            {state !== "conflict" && (
              <button type="button" disabled={!ready} onClick={()=>setState(matched?"missing":"matched")}>
                <Icon name={matched?"close":"replay"} size={15}/>{matched ? "Remove February’s file" : "Restore February’s file"}
              </button>
            )}
          </div>
        </div>
      </div>
      {matched ? <>
        <div className={ui.statements}>
          <div className={ui.primary}>
            <div className={ui.result}>
              <div><p>Quarterly net P&amp;L</p><h3>{displayUsd(total.net_pnl_usd,true)}</h3></div>
              <dl>
                <div><dt>Time-weighted return</dt><dd>{displayPct(total.time_weighted_return_pct)}</dd></div>
                <div><dt>Max drawdown</dt><dd>{displayPct(total.max_observed_drawdown_pct)}</dd></div>
              </dl>
            </div>
            <PeriodChart index={index} select={select} ready={ready}/>
          </div>
          <Breakdown index={index}/>
        </div>
        <div className={ui.bottom}>
          <p>Fictional account · All three months · Ownership unverified</p>
          <button type="button" disabled={!ready} onClick={()=>{
            const {file,html} = statementReport(state);
            downloadText(file, html, "text/html");
          }}><Icon name="download" size={16}/>Save statement</button>
        </div>
        <noscript><p>The two gains do not cover February’s loss. A conflicting request ID
          or missing receipt file withholds all results. Enable JavaScript to switch months, test the records or save the statement.</p></noscript>
        <Method/>
        <ReportPeriod ready={ready}/>
      </> : state==="missing" ? <MissingPages/> : <Conflict/>}
      <details className={ui.detail} id="reproduce">
        <summary><Icon name="terminal"/>Reproduce in Python<Icon name="down"/></summary>
        <div className={ui.commands}>
          <p>Use Python 3.12 in an empty folder. If you installed this preview already, run the last command
            in that folder. The checker uses fictional data and makes no account requests.</p>
          <SetupConsole key={state} example={{kind:"statement",state}}/>
          <p>Expected result <code>{matched ? data.matched.status : data[state].reason}</code> · exit {matched ? 0 : 2}</p>
        </div>
      </details>
    </section>
  );
}
