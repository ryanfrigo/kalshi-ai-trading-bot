"use client";

import { useRef, useState } from "react";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { billingLesson } from "@/lib/bill-example";
import example from "@/lib/cost-example.json";
import { lastCall } from "@/lib/scan-cost";
import ui from "./bill.module.css";

const lesson = billingLesson(lastCall.charge);
const { report } = example;
const local = report.amounts;
const extra = report.requests.gateway - report.requests.wrapper;
const difference = extra * lastCall.charge;
const sources = [
  ["Database", "No count", local.database],
  ["Bot wrapper", report.requests.wrapper, local.wrapper],
  ["Model gateway", report.requests.gateway, local.gateway],
] as const;
const titles = ["Local totals", "First statement", "Corrected statement"];
const money = (micros: number) => "$" + (micros / 1_000_000).toFixed(3);

function Evidence({ corrected }: { corrected: boolean }) {
  const lines = corrected ? lesson.statement : lesson.first;
  return (
    <table aria-label="Last six requests on the fictional statement">
      <thead><tr><th scope="col">Request</th><th scope="col">Charges</th><th scope="col">Amount</th></tr></thead>
      <tbody>
        {lesson.gateway.slice(-extra).map(call => {
          const charges = lines.filter(item => item.id === call.id);
          const mismatch = charges.length !== 1;
          return (
            <tr key={call.id} data-issue={mismatch}>
              <th scope="row">
                <code>#{call.id}</code>
                {call.reply === "timeout" && <span>Timeout</span>}
                {mismatch && <span>{charges.length ? "Duplicate" : "Missing"}</span>}
              </th>
              <td>{charges.length}</td>
              <td>{charges.length ? money(charges.reduce((sum, r) => sum + r.micros, 0)) : "No line"}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function BillExample() {
  const [step, setStep] = useState(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const summary = step === 2 ? lesson.corrected : lesson.original;
  function show(target: number) {
    setStep(target);
    heading.current?.focus({ preventScroll: true });
    if ((heading.current?.getBoundingClientRect().top ?? 0) < 96) {
      heading.current?.scrollIntoView({ block: "start" });
    }
  }
  return (
    <section aria-label="Fictional billing exercise" className={ui.panel} data-step={step + 1}>
      <header className={ui.header}>
        <h3 ref={heading} tabIndex={-1}>
          <Icon name="layers" size={19} /> {titles[step]}
        </h3>
        <span>Step {step + 1} of 3</span>
      </header>
      <div className={ui.body}>
        <div className={ui.figure} role="status" aria-atomic="true">
          <div>{step ? "Statement total" : "Gateway total"}
            <strong>{money(step ? summary.billedMicros : summary.expectedMicros)}</strong>
          </div>
          <span data-complete={step === 2}>
            {step === 2 && <Icon name="check" size={17} />}
            {step ? `${summary.matched} of ${summary.expectedCount} matched` : `+${money(difference)} vs wrapper`}
          </span>
        </div>
        {step === 0 ? (
          <>
            <table aria-label="Three local cost meters">
              <thead><tr><th scope="col">Local record</th><th scope="col">Calls</th><th scope="col">Amount</th></tr></thead>
              <tbody>
                {sources.map(([source, calls, cost]) => (
                  <tr key={source}><th scope="row">{source}</th><td>{calls}</td><td>${cost.toFixed(3)}</td></tr>
                ))}
              </tbody>
            </table>
            <p>These records overlap. The gateway counted <strong>{extra} more calls</strong> at {money(lastCall.charge)} each. Can you tell which ones were billed?</p>
          </>
        ) : (
          <>
            <p className={ui.window}>The first 300 calls match. Here are the last six.</p>
            <Evidence corrected={step === 2} />
            {step === 1 ?
              <p><strong>Two IDs need review.</strong> The statement lists #305 twice and skips #306. The caller timed out on #301, yet the statement includes a charge.</p> :
              <p><strong>The bill stayed the same.</strong> The provider’s correction assigns the second #305 line to #306. All 306 calls now match by ID and amount.</p>}
          </>
        )}
        <div className={ui.actions}>
          {step > 0 && <button type="button" className={ui.back} onClick={() => show(step - 1)}>Back</button>}
          <button type="button" className={ui.next} onClick={() => show((step + 1) % 3)}>
            {["Check request IDs", "See correction", "Start over"][step]}
            <Icon name={step === 2 ? "replay" : "arrow"} size={17}/>
          </button>
        </div>
        <p className={ui.fallback}>
          <strong>Worked answer.</strong> The fictional statement bills #301 despite a timeout.
          It lists #305 twice and skips #306. After the provider corrects the second ID,
          all 306 calls match and the bill stays $2.142.
        </p>
      </div>
      <details className={ui.setup}>
        <summary><Icon name="terminal" size={18}/>Reproduce the totals in Python<Icon name="down" size={17}/></summary>
        <p>Run in an empty folder with Python 3.12 and internet for installation. The demo needs no keys.
          It compares the three local records. We invented the itemized statements for this exercise.</p>
        <SetupConsole example={{ kind: "costs" }} />
      </details>
    </section>
  );
}
