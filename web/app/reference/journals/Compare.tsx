"use client";

import { useState } from "react";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { comparisonCases, type ComparisonCase } from "@/lib/quickstart";
import source from "@/lib/comparisons.json";
import ui from "./journals.module.css";

const cases = {
  rollback: {
    label: "Older backup", title: "One order is missing.",
    why: "The backup and its index stop at R1. Only the reference shows request R2.",
    next: "Try the full backup",
  },
  restored: {
    label: "Full backup", title: "Both orders match.",
    why: "The backup matches the reference. Both could still be out of date.",
    next: "Compare two bots",
  },
  duplicate: {
    label: "Same request", title: "One order appears twice.",
    why: "Both bots recorded request R1 and order #1. Count that order only once.",
    next: "Try different IDs",
  },
  shared: {
    label: "Same market", title: "Two orders, one market.",
    why: "Both orders refer to Market A. Check ownership before splitting the results.",
    next: "Try another market",
  },
  separate: {
    label: "Separate markets", title: "No overlap found.",
    why: "The IDs and markets differ. Manual trades could still affect the account.",
    next: "Try the older backup",
  },
} satisfies Record<ComparisonCase, {label:string;title:string;why:string;next:string}>;

type Row = {request:number; order:number; market:number};

function Ledger({label, rows, check, restore, name}: {
  label:string; rows:Row[]; check:string; restore:boolean; name:ComparisonCase;
}) {
  const ok = check === "matched";
  return (
    <article className={ui.ledger} data-single={!restore} aria-label={label}>
      <div className={ui.top}>
        <h2>{label}</h2>
        <span data-ok={ok}><Icon name={ok ? "check" : "close"} size={14}/>{ok ? "Check passed" : "Review"}</span>
      </div>
      <ol>
        {rows.map(row => (
          <li key={row.request} className={ui.record} data-alert={name==="rollback" && row.request===2}>
            <span data-mark={name==="duplicate"}>Request <b>R{row.request}</b></span>
            <span data-mark={name==="duplicate"}>Order <b>#{row.order}</b></span>
            <span data-mark={name==="shared"}>Market <b>{row.market===1 ? "A" : "B"}</b></span>
          </li>
        ))}
        {restore && rows.length === 1 && <li className={ui.absent}>No second record</li>}
      </ol>
    </article>
  );
}

export default function Compare() {
  const [name, set] = useState<ComparisonCase>("rollback");
  const item = cases[name];
  const index = comparisonCases.indexOf(name);
  const restore = name === "rollback" || name === "restored";
  const {left,right,checks,report} = source.examples[name];
  const review = report.review_required;
  return (
    <section className={ui.panel} aria-label="Journal comparison">
      <fieldset className={ui.switches}>
        <legend className="sr-only">Example</legend>
        {comparisonCases.map(id =>
          <label key={id}>
            <input type="radio" name="comparison" checked={name===id} onChange={()=>set(id)}/>
            <span>{cases[id].label}</span>
          </label>
        )}
      </fieldset>
      <div className={ui.surface}>
        <div className={ui.meta}>
          <span><Icon name={restore ? "replay":"layers"} size={16}/>
            {restore ? "Restore a backup" : "Compare two bots"}
          </span>
          <span>Example {index + 1} of {comparisonCases.length}</span>
        </div>
        <div className={ui.books}>
          <Ledger label={restore ? "Reference" : "Bot one"} rows={left} check={checks[0]} restore={restore} name={name}/>
          <div className={ui.compare} aria-hidden="true"><Icon name="swap" size={20}/></div>
          <Ledger label={restore ? "Backup" : "Bot two"} rows={right} check={checks[1]} restore={restore} name={name}/>
        </div>
      </div>
      <div className={ui.verdict}>
        <div role="status" aria-atomic="true">
          <div className={ui.flag} data-review={review}>
            <span aria-hidden="true"/>{review ? "Review required" : "Comparison passed"}
          </div>
          <h2>{item.title}</h2>
          <p>{item.why}</p>
        </div>
        <button className={ui.next} type="button"
          onClick={()=>set(comparisonCases[(index+1)%comparisonCases.length])}>
          {item.next} <Icon name="arrow" size={17}/>
        </button>
      </div>
      <noscript><p>The reference shows a second order that the backup lacks. A complete copy
        can also be out of date. Enable JavaScript to compare all five examples.</p></noscript>
      <details className={ui.run} id="commands">
        <summary><Icon name="terminal" size={18}/> Reproduce in Python <Icon name="down" size={17}/></summary>
        <div className={ui.inset}>
          <p>Start in an empty folder with Python 3.12. If you installed this preview already,
            run just the last command in that folder. It uses temporary fictional journals.</p>
          <SetupConsole example={{kind:"journal",name}}/>
          <h3>Expected output <code>exit {review ? 1 : 0}</code></h3>
          <code>{report.code}</code>
          <p>{report.message}</p>
          {review && <p>Exit 1 is expected for this example. The checker found a reason to review.</p>}
        </div>
      </details>
    </section>
  );
}
