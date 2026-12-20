"use client";

import { useEffect, useRef, useState } from "react";
import { useReferenceSelection } from "@/components/ReferenceSelection";
import { cases, explanations, sampleCommand, supportNote, type Example, type Warning } from "@/lib/checkup";
import data from "@/lib/checkup-samples.json";
import { Icon } from "@/components/Icon";
import ui from "./guide.module.css";

const messages = { ...data.issues, ...data.reasons };
const sections = [
  { name: "Account checks", codes: Object.keys(data.issues).sort() },
  { name: "Local receipt details", codes: Object.keys(data.reasons).sort() },
];

function CopyText({value, label}: {value:string; label:string}) {
  const [notice, setNotice] = useState("");
  const text = useRef<HTMLElement>(null);
  async function copy() {
    try {
      await navigator.clipboard.writeText(value);
      setNotice("Copied");
    } catch {
      if (text.current) window.getSelection()?.selectAllChildren(text.current);
      setNotice("Copy the selected text manually.");
    }
  }
  return <div className={ui.clip}>
    <code ref={text}>{value}</code>
    <button type="button" onClick={copy}><Icon name={notice==="Copied"?"check":"copy"} size={15}/>{label}</button>
    <span role="status">{notice}</span>
  </div>;
}

function Question({exercise}: {exercise:typeof cases[number]}) {
  const [answer, setAnswer] = useState<number>();
  const pick = answer === undefined ? undefined : exercise.options[answer];
  return <div className={ui.quiz}>
    <h3>{exercise.question}</h3>
    <p>{exercise.clue}</p>
    <div className={ui.options} role="group" aria-label="Possible answers">
      {exercise.options.map((choice,i) =>
        <button type="button" key={i} aria-pressed={answer===i} data-correct={answer===i && choice.correct}
          onClick={()=>setAnswer(i)}>
          <span aria-hidden="true">{answer===i && choice.correct
            ? <Icon name="check" size={15}/> : "ABC"[i]}</span>{choice.label}
        </button>
      )}
    </div>
    <p className={ui.feedback} role="status" data-answered={!!pick} data-correct={!!pick?.correct}>
      {pick ? <><strong>{pick.correct ? "Correct." : "Try again."}</strong> {pick.feedback}</>
        : "Choose an answer to check your reasoning."}
    </p>
  </div>;
}

function Reference() {
  const [code, choose] = useState<Warning>("entry_fee");
  const [entry, select] = useReferenceSelection();
  useEffect(() => {
    if (entry?.kind !== "Warning") return;
    if (Object.hasOwn(explanations, entry.title)) choose(entry.title as Warning);
    select(null);
    const section = document.getElementById("codes");
    section?.focus({ preventScroll: true });
    section?.scrollIntoView({ block: "start" });
  }, [entry, select]);

  return <section id="codes" tabIndex={-1} className={ui.index} aria-label="Warning reference">
    <div>
      <h2>Find a warning</h2>
      <p>Choose a code from the toolkit. No logs needed.</p>
      <label className={ui.pick}>
        <select aria-label="Warning code" value={code} onChange={e=>choose(e.target.value as Warning)}>
          {sections.map(({name,codes})=><optgroup key={name} label={name}>
            {codes.map(id=><option key={id} value={id}>{id}</option>)}
          </optgroup>)}
        </select>
        <Icon name="down" size={16}/>
      </label>
    </div>
    <div className={ui.meaning} role="status" aria-atomic="true">
      <h3><code>{code}</code><span>{Object.hasOwn(data.issues,code) ? "Checkup" : "Receipt detail"}</span></h3>
      <p>{explanations[code]}</p>
      <p><b>Toolkit message</b> {messages[code]}
        {(code === "pending" || code === "journal") &&
          <a className={ui.tryRecovery} href="#journal">Try the order recovery examples <Icon name="down" size={15}/></a>}
      </p>
    </div>
    <noscript>
      <div className={ui.seeAll}>
        {Object.entries(explanations).map(([id,text])=>
          <details key={id}><summary><code>{id}</code></summary><p>{text}</p><p>{messages[id as Warning]}</p></details>
        )}
      </div>
    </noscript>
  </section>;
}

export default function Guide() {
  const [id, choose] = useState<Example>("fee");
  const exercise = cases.find(item => item.id === id)!;
  const sample = data.examples[id];
  const header = sample.report.review_required ? "Review required" : "No local issues found";
  return <>
    <section className={ui.practice} aria-labelledby="practice-title">
      <div className={ui.head}>
        <h2 id="practice-title"><Icon name="layers" size={19}/>Receipt review <span>Fictional</span></h2>
        <div className={ui.tabs} role="group" aria-label="Fictional database">
          {cases.map(item=><button type="button" key={item.id} aria-pressed={item.id===id}
            onClick={()=>choose(item.id)}>{item.name}</button>)}
        </div>
      </div>
      <div className={ui.sides}>
        <div className={ui.terminal}>
          <div><span>{sample.file}</span><span>Local only</span></div>
          <h3 data-flag={sample.report.review_required}>{header}</h3>
          <pre aria-label="Captured checkup output">{sample.text}</pre>
        </div>
        <Question key={id+"-quiz"} exercise={exercise}/>
        <noscript><p className={ui.hint}>The original fill receipt is needed to verify the fee. A missing fee cannot be treated as zero. Enable JavaScript to try the other examples.</p></noscript>
        <div className={ui.exercise} key={id}>
          <div className={ui.file}>
            <a href={"data:application/vnd.sqlite3;base64," + sample.sqlite} download={sample.file}>
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinejoin="round" strokeLinecap="round" aria-hidden="true">
                <path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>
              </svg>
              Get sample database
            </a>
            <span>SQLite · 5 KB</span>
          </div>
          <details className={ui.instructions}>
            <summary>Run this check locally <Icon name="down" size={16}/></summary>
            <p>Install the <a href="/replay#how-it-works">Python preview</a>. With its environment active, save the example in a new folder and run this command there. Keep the original filename.</p>
            <CopyText label="Copy command" value={sampleCommand(id)}/>
            <p>The database stays unchanged. Exit code {sample.report.review_required ? "1 means the sample needs review." : "0 means this copy passed the local checks."}</p>
          </details>
          <details className={ui.instructions}>
            <summary>Prepare a sample bug report <Icon name="down" size={16}/></summary>
            <p>This note contains only the fictional example. Add the actual behavior you saw with the same sample. Nothing is sent.</p>
            <CopyText label="Copy sample note" value={supportNote(id)}/>
          </details>
        </div>
      </div>
    </section>
    <Reference/>
  </>;
}
