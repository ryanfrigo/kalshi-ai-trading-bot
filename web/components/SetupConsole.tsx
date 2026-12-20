"use client";

import { useEffect, useRef, useState } from "react";
import { reportFile, setupCommands, type Example, type Platform } from "@/lib/quickstart";
import { Icon } from "./Icon";
import ui from "./setupConsole.module.css";

type Target = number | "all";
type Feedback = { target: Target; manual: boolean };

function Hint({ example, feedback }: { example: Example; feedback: Feedback | null }) {
  if (feedback?.manual) {
    return feedback.target === "all"
      ? "Copy the selected commands manually."
      : `Copy the selected step ${feedback.target + 1} manually.`;
  }
  if (feedback?.target === 0) {
    return <><span className={ui.done}>Copied step 1.</span> Create the environment before installing.</>;
  }
  if (feedback?.target === 1) {
    return <><span className={ui.done}>Copied step 2.</span> Wait for the install to finish before step 3.</>;
  }
  return <>
    {feedback?.target === 2 && <span className={ui.done}>Copied step 3. </span>}
    {example.kind === "lab" ? <>Look for <code>{'"ok": true'}</code> and four passing checks.</> :
      example.kind === "practice" ? <>Open <code>{reportFile(example.seed, example.count)}</code> to compare both fill assumptions.</> :
      example.kind === "fills" ? <>Look for 41.70% and 42.00% in the whole-cent example.</> :
      example.kind === "plan" ? <>Check <code>adjusted_net_usd</code>. Exit 1 means the plan exceeds the daily budget.</> :
      example.kind === "revisions" ? <>Expect exit 1 with <code>"status": "changed"</code>. Compare the two drawdown figures.</> :
      example.kind === "statement" ? example.state === "matched"
        ? <>Look for <code>"status": "checked"</code> and <code>"coverage_verified": false</code>.</>
        : <>Expect exit 2 with <code>{example.state === "missing" ? "receipt_input" : "receipt_identity"}</code>. The checker withheld the totals.</> :
      example.kind === "paper" ? <>Open <code>paper-ledger.html</code> and look for “Fictional example”.</> :
      example.kind === "costs" ? <>Look for <code>"status": "different"</code> and <code>"invoice_verified": false</code>.</> :
      example.kind === "journal" ? <>Expect <code>fictional_example</code>. The checker uses temporary files.</> :
      <>Open <code>data/reports/demo.html</code> to see seed {example.seed}.</>}
  </>;
}

export default function SetupConsole({ example }: { example: Example }) {
  const [platform, setPlatform] = useState<Platform>("unix");
  const [ready, setReady] = useState(false);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const list = useRef<HTMLPreElement>(null);
  const attempt = useRef(0);
  const selected = useRef<Element | null>(null);
  const steps = setupCommands(platform, example);
  const text = steps.join("\n");
  const labels = [
    "Create the virtual environment",
    example.kind === "lab" ? "Install the toolkit with MCP" : "Install the toolkit",
    example.kind === "lab" ? "Check the offline lab" :
      example.kind === "practice" ? "Run the practice file" :
      example.kind === "fills" ? "Compare one order with ten orders" :
      example.kind === "plan" ? "Check the selected plan" :
      example.kind === "revisions" ? "Compare the two reports" :
      example.kind === "statement" ? "Check the fictional quarter" :
      example.kind === "paper" ? "Generate the fictional ledger" :
      example.kind === "costs" ? "Compare fictional charges" :
      example.kind === "journal" ? "Check the fictional journal" : `Replay seed ${example.seed}`,
  ];

  function clearFallback() {
    const selection = window.getSelection();
    const field = selected.current;
    if (field && selection?.anchorNode === field && selection.focusNode === field) {
      selection.removeAllRanges();
    }
    selected.current = null;
  }

  useEffect(() => setReady(true), []);
  useEffect(() => {
    attempt.current++;
    clearFallback();
    setFeedback(null);
  }, [text]);

  async function copy(target: Target) {
    clearFallback();
    const request = ++attempt.current;
    const field = target === "all" ? list.current : list.current?.querySelectorAll("[data-command]")[target];
    const value = target === "all" ? text : steps[target];
    if (!field || field.textContent !== value) return;
    // A permissions dialog can finish after another click or a change of example.
    const current = () => request === attempt.current && list.current?.textContent === text;
    try {
      await navigator.clipboard.writeText(value);
      if (current()) setFeedback({ target, manual: false });
    } catch {
      if (!current()) return;
      window.getSelection()?.selectAllChildren(field);
      selected.current = field;
      setFeedback({ target, manual: true });
    }
  }

  const copied = (target: Target) => feedback?.target === target && !feedback.manual;

  return (
    <div className={ui.console} data-os={platform}>
      <div className={ui.titlebar}>
        <div role="group" aria-label="Operating system">
          {(["unix", "windows"] as const).map(os =>
            <button key={os} type="button" disabled={!ready}
              aria-pressed={os === platform} onClick={() => setPlatform(os)}>
              {os === "windows" ? "Windows" : "macOS / Linux"}
            </button>
          )}
        </div>
        <button className={ui.copy} type="button" disabled={!ready} onClick={() => copy("all")} aria-label="Copy all setup commands">
          <Icon name={copied("all") ? "check" : "copy"} size={16}/>
          <span aria-live="polite">{copied("all") ? "Copied" : "Copy all"}</span>
        </button>
      </div>
      <pre className={ui.commands} role="region" ref={list} tabIndex={0} aria-label={example.kind === "plan" ? "Scan plan commands" : "Setup commands"}><code>{steps.map((command, i) => {
        const label = `Copy step ${i + 1} · ${labels[i]}`;
        return (
          <span className={ui.row} key={i}>
            <span data-command>{command.split(/(--[a-z-]+)/g).map((part, j) =>
              j % 2 ? <span key={j} className={ui.flag}>{part}</span> : part
            )}</span>
            <button type="button" className={ui.one} aria-label={label} title={label}
              disabled={!ready} data-copied={copied(i)} onClick={() => copy(i)}>
              <Icon name={copied(i) ? "check" : "copy"} size={15}/>
            </button>
            {i < steps.length - 1 ? "\n" : ""}
          </span>
        );
      })}</code></pre>
      <noscript>
        <details>
          <summary>Windows commands</summary>
          <pre><code>{setupCommands("windows", example).join("\n\n")}</code></pre>
        </details>
      </noscript>
      <p role="status"><Hint example={example} feedback={feedback}/></p>
    </div>
  );
}
