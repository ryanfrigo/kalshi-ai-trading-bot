"use client";

import { useState } from "react";
import { Icon } from "@/components/Icon";
import data from "@/lib/restart.json";
import ui from "./restart.module.css";

const labels: Record<string, string> = {
  intent: "Request saved",
  index: "Index saved",
  before_attempt: "Before send",
  after_attempt: "After send",
  before_replace: "Reply arrived",
  after_replace: "Reply saved",
};

const messages: Record<string, string> = {
  intent: "The request is on disk. Its index is missing. The bot stops for review.",
  index: "Both files are on disk. Neither file proves the request was sent.",
  before_attempt: "The bot stopped just before sending. Its journal still says pending.",
  after_attempt: "The request arrived. The bot stopped before it could save a reply.",
  before_replace: "The reply reached the bot, but the journal still has the old entry.",
  after_replace: "The bot saved an order ID. It still needs a receipt to establish a fill.",
};

const before = data.steps.findIndex(s => s.point === "before_attempt");
const after = data.steps.findIndex(s => s.point === "after_attempt");

function Transmission({received}: {received: boolean}) {
  return (
    <svg className={ui.diagram} viewBox="0 0 336 62" fill="none" strokeWidth="1.7"
      strokeLinejoin="round" strokeLinecap="round" aria-hidden="true">
      <g stroke="#e0e4db">
        <rect x="2" y="7" width="48" height="48" rx="11" strokeOpacity=".32"/>
        <path d="M15 24H37V37H15ZM14 41H38"/>
        <rect x="286" y="7" width="48" height="48" rx="11" strokeOpacity=".32"/>
        <path d="M299 28L310 21L321 28ZM302 32V38M307 32V38M313 32V38M318 32V38M299 41H321"/>
      </g>
      <path stroke="#868881" strokeDasharray="2 6" d="M59 31H277"/>
      {received ? (
        <g stroke="#ff8254">
          <path d="M59 31H277M271 25L277 31L271 37"/>
          <rect x="154" y="21" width="28" height="20" rx="3" fill="#252622"/>
          <path d="M155 23L168 33L181 23"/>
        </g>
      ) : (
        <g stroke="#c8c9c2">
          <circle cx="168" cy="31" r="12" fill="#252622"/>
          <path d="M163 31H173"/>
        </g>
      )}
    </svg>
  );
}

export function CrashTest() {
  const [position, move] = useState(after);
  const step = data.steps[position];
  return (
    <section className={ui.lab} aria-label="Simulated order">
      <fieldset className={ui.points}>
        <legend className="sr-only">When the bot stops</legend>
        <div className={ui.head}>
          <span>Crash point</span>
          <span><b>{position + 1} / {data.steps.length}</b> {labels[step.point]}</span>
        </div>
        <div className={ui.track}>
          {data.steps.map(({point}, i) => (
            <label key={point} className={ui.step} data-current={i===position} data-past={i<position}>
              <input type="radio" name="crash-point" aria-label={labels[point]} checked={i===position}
                onChange={() => move(i)}/>
              <span aria-hidden="true">{i + 1}</span>
              <strong>{labels[point]}</strong>
            </label>
          ))}
        </div>
      </fieldset>
      <div className={ui.readout} role="status" aria-atomic="true">
        <div className={ui.journal}>
          <article className={ui.paper}>
            <h2>Bot journal</h2>
            <div className={ui.answer} data-ack={step.acknowledged}>
              {step.acknowledged ? "Accepted" : "Pending"}
            </div>
            <dl>
              <div><dt>Request index</dt><dd>{step.indexed ? "Saved" : "Missing"}</dd></div>
              <div><dt>Order ID</dt><dd>{step.acknowledged ? "Saved" : "Missing"}</dd></div>
              <div><dt>Filled quantity</dt><dd>Unknown</dd></div>
            </dl>
          </article>
        </div>
        <div className={ui.truth}>
          <h2>Test exchange</h2>
          <div className={ui.answer}>{step.received ? "Received once" : "Nothing received"}</div>
          <Transmission received={step.received}/>
          <svg className={ui.mail} viewBox="0 0 36 28" fill="none" aria-hidden="true"
            stroke={step.received ? "#ff8254" : "#bbbcb6"} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <rect x="2" y="3" width="32" height="22" rx="4"/>
            {step.received ? <path d="M3 6l15 10 15-10"/> : <path d="M3 24L33 4"/>}
          </svg>
          <p>{messages[step.point]}</p>
        </div>
      </div>
      <div className={ui.note}>
        <div>
          <h2>Steps 3 and 4 both leave a pending entry.</h2>
          <p>The bot blocks new requests in this journal while an order is pending. Check recent and archived orders and fills before acting.</p>
        </div>
        <button className={ui.compare} type="button" onClick={() => move(position === before ? after : before)}>
          Compare with step {position === before ? after + 1 : before + 1}
          <Icon name="swap" size={17}/>
        </button>
      </div>
      <noscript><p>Steps 3 and 4 both leave a pending request and an index. Only step 4 reaches the test exchange.
        Enable JavaScript to try every stop.</p></noscript>
    </section>
  );
}

export function ReceiptTest() {
  const [pick, choose] = useState<"recent" | "archive" | null>(null);
  return (
    <section className={ui.exercise} aria-labelledby="receipt-title">
      <div>
        <p className={ui.label}><Icon name="layers" size={16}/> Check the receipts</p>
        <h2 id="receipt-title">Which fill is ours?</h2>
        <p>After step 4, two buy orders show up in the same market. Each filled 1.25 of 5 contracts at 50¢. The bot saved request <code>R17</code>.</p>
      </div>
      <div>
        <div className={ui.receipts} role="group" aria-label="Choose a receipt">
          {(["recent","archive"] as const).map(id =>
            <button type="button" key={id} aria-pressed={id===pick} onClick={() => choose(id)}>
              <span>{id==="recent" ? "Recent order" : "Archived order"}</span>
              <strong>{id==="recent" ? "No request ID" : "Request R17"}</strong>
              <Icon name={pick===id ? (id==="archive" ? "check":"close") : "arrow"} size={18}/>
            </button>)}
        </div>
        <p className={ui.feedback} role="status" data-choice={pick}>
          {pick==="archive" ? "Correct. The archived receipt matches the bot’s request. The other order was manual. Keep this mixed market out of bot results."
          : pick==="recent" ? "The terms match, but the request ID is missing. Counting this manual fill too would double the bot’s total. Try the other receipt."
          : "Choose the receipt that can identify the bot’s order."}
        </p>
      </div>
      <noscript>The archived receipt matches R17. The recent order was manual. This market has mixed ownership.</noscript>
    </section>
  );
}
