"use client";

import { useEffect, useRef, useState } from "react";
import { Icon } from "@/components/Icon";
import { cases, type Choice, filename, pythonFile, replyLines } from "@/lib/contribute";
import { downloadText } from "@/lib/download";
import ui from "./workshop.module.css";

export default function Workshop() {
  const [ready, setReady] = useState(false);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<number, Choice>>({});
  const controls = useRef<(HTMLInputElement | null)[]>([]);
  useEffect(() => setReady(true), []);
  const example = cases[index];
  const lines = replyLines(example);
  const answer = answers[index];
  const reviewed = Object.keys(answers).length;
  const next = cases.findIndex((_, i) => !answers[i]);
  function select(i: number) {
    setIndex(i);
    controls.current[i]?.focus();
  }

  return (
    <section className={ui.practice} aria-label="Order book exercise">
      <div className={ui.top}>
        <fieldset className={ui.switch} disabled={!ready}>
          <legend className="sr-only">Choose a fictional reply</legend>
          {cases.map((entry, i) =>
            <label key={entry.id}>
              <input className="sr-only" ref={el => { controls.current[i] = el; }}
                type="radio" name="example" checked={i === index}
                onChange={() => setIndex(i)}/>
              <span>Reply {i + 1}{answers[i] && <><Icon name="check" size={13}/><span className="sr-only"> reviewed</span></>}</span>
            </label>
          )}
        </fieldset>
        <div className={ui.status}>
          <span>{reviewed} of {cases.length} reviewed</span>
          <button type="button" onClick={() => { setAnswers({}); select(0); }} disabled={!reviewed}
            aria-label="Start over" title="Start over"><Icon name="replay" size={15}/></button>
        </div>
      </div>
      <div className={ui.panes}>
        <div className={ui.inspect}>
          <div className={ui.file}><Icon name="code" size={15}/> reply-{index + 1}.json <span>Fictional</span></div>
          <pre aria-label={"Adapter reply " + (index + 1)}><code>{lines.map((line,i) =>
            <span data-key={line.highlight} key={i}><i aria-hidden="true">{i + 1}</i><span>{line.text}{i < lines.length - 1 ? "\n" : ""}</span></span>
          )}</code></pre>
          <p>The adapter can flag a problem in the reply or inside the order book.</p>
        </div>

        <div className={ui.predict}>
          <dl className={ui.bids}>
            <div><dt>YES bid</dt><dd>48¢ <span>× 5</span></dd></div>
            <div><dt>NO bid</dt><dd>50¢ <span>× 3</span></dd></div>
          </dl>
          <h2 id="question">Would you use these bids?</h2>
          <div className={ui.choices} role="group" aria-labelledby="question">
            {(["accept", "reject"] as const).map(choice =>
              <button type="button" key={choice} disabled={!ready} aria-pressed={answer === choice}
                onClick={() => setAnswers(prev => ({...prev, [index]: choice}))}>
                {choice === "accept" ? "Use the bids" : "Reject the reply"}
              </button>
            )}
          </div>
          <div role="status" aria-atomic="true" className={ui.verdict}>
            {!answer ? <p>Check the highlighted line. Choose an answer to see how both versions of the code handled it.</p> :
              <>
                <p><strong data-right={answer === example.expected}>
                  {answer === example.expected ? "Correct. " : example.expected === "accept" ? "These bids pass. " : "Reject this one. "}
                </strong>{example.explanation}</p>
                <div className={ui.result}>
                  <span>Before <b>Accepted</b></span>
                  <Icon name="arrow" size={17}/>
                  <span>After <b>{example.expected === "reject" ? "Rejected" : "Accepted"}</b></span>
                </div>
              </>}
          </div>
          {answer && (next === -1 ?
            <a href="#run" className={ui.link}>Run the tests <Icon name="down" size={15}/></a> :
            <button type="button" onClick={() => select(next)} className={ui.link}>Next reply <Icon name="arrow" size={15}/></button>
          )}
        </div>
      </div>
      <div className={ui.bottom}>
        <div>
          <p><Icon name="terminal" size={18}/><code>{filename}</code></p>
          <span>All four cases in one file. The browser shows recorded outcomes.</span>
        </div>
        <button type="button" className={ui.save} disabled={!ready}
          onClick={() => downloadText(filename, pythonFile, "text/plain")}>
          <svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
            <path d="M10 1v11M5 8l5 5 5-5M2 12v5h16v-5" strokeLinejoin="round" />
          </svg>
          Save Python test
        </button>
      </div>
      <noscript>Enable JavaScript for the exercise, or copy the Python file below.</noscript>
    </section>
  );
}
