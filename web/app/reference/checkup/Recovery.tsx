"use client";

import { useState } from "react";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import data from "@/lib/journal-examples.json";
import { journalCases, type JournalCase } from "@/lib/quickstart";
import ui from "./recovery.module.css";

const labels = {
  timeout: "Timeout",
  accepted: "Accepted",
  partial: "Partial fill",
  lost: "Lost journal",
} satisfies Record<JournalCase, string>;

function Trace({ name }: { name: JournalCase }) {
  const { facts } = data.examples[name];
  const steps = [
    ["Request saved", "The index shows a request was prepared.", true],
    [facts.journal ? "Journal present" : "Journal missing",
      facts.journal ? "The terms match the request index." : "Only the index survived.", facts.journal],
    [facts.acknowledged ? "Order identified" : "No order ID",
      facts.acknowledged ? "A response identifies this order." : "Delivery to the exchange is unconfirmed.", facts.acknowledged],
    [facts.remainderCanceled ? "Final receipt" : "No final receipt",
      facts.remainderCanceled ? "The unfilled remainder was canceled." : "Filled quantity is still unknown.", facts.remainderCanceled],
  ] as const;
  return (
    <ol className={ui.trace} aria-label="Evidence in this example">
      {steps.map(([title, detail, known]) => (
        <li key={title} data-known={known}>
          <span aria-hidden="true">{known ? <Icon name="check" size={14}/> : "?"}</span>
          <div><h3>{title}</h3><p>{detail}</p></div>
        </li>
      ))}
    </ol>
  );
}

export default function Recovery() {
  const [name, choose] = useState<JournalCase>("timeout");
  const { facts, report } = data.examples[name];
  const { requested, filled, limitCents, fillCents } = facts;
  const confirmed = filled !== null && requested !== null;
  return (
    <section className={ui.recovery} id="journal" tabIndex={-1} aria-labelledby="recovery-title">
      <div className={ui.kicker}><Icon name="replay" size={17}/> Order recovery <span>Fictional</span></div>
      <div className={ui.intro}>
        <div>
          <h2 id="recovery-title">Did the order fill?</h2>
          <p>Follow one request through four possible outcomes.</p>
        </div>
        <div className={ui.switcher} role="group" aria-label="Order example">
          {journalCases.map(id => <button key={id} type="button" aria-pressed={name === id}
            onClick={() => choose(id)}>{labels[id]}</button>)}
        </div>
      </div>
      <div className={ui.frame}>
        <div className={ui.grid}>
          <Trace name={name}/>
          <div className={ui.ticket} role="status" aria-atomic="true">
            <div className={ui.line}>
              <h3>Confirmed fill</h3>
              <code data-review={report.review_required}>{report.code}</code>
            </div>
            <div className={ui.metric}>{confirmed ? <>{filled}<small> / {requested} contracts</small></> : "Unknown"}</div>
            <div className={ui.bars} data-pending={!confirmed} aria-hidden="true">
              {Array.from({length: requested ?? 1}, (_, i) => <span key={i}>
                {confirmed && <i style={{width: Math.min(1, Math.max(0, filled-i))*100 + "%"}}/>}
              </span>)}
            </div>
            <div className={ui.details}>
              {confirmed ? <><span>Filled at {fillCents}¢</span><span>{requested - filled} canceled</span></> :
                requested !== null ? <><span>{requested} requested at {limitCents}¢</span><span>Awaiting evidence</span></> :
                <span>Missing journal. Size and price unavailable.</span>}
            </div>
            <div className={ui.result}>
              <strong>{report.review_required ? "Review required" : "Partial fill confirmed"}</strong>
              <p>{report.message}</p>
            </div>
          </div>
        </div>
        <details className={ui.run}>
          <summary><Icon name="terminal" size={17}/> Run this example locally <Icon name="down" size={17}/></summary>
          <div className={ui.inset}>
            <p>Start in an empty folder with Python 3.12. If you installed this preview already, run just the last line from that folder.</p>
            <SetupConsole example={{ kind:"journal", name }} />
            <p>Expect <code>{report.code}</code> and exit code {report.review_required ? "1 for review" : "0 for a local match"}. A local match can miss later activity if both files came from an old backup.</p>
          </div>
        </details>
      </div>
      <a className={ui.crash} href="/reference/restart">
        <Icon name="replay" size={18}/> Try the crash test <Icon name="arrow" size={17}/>
      </a>
    </section>
  );
}
