"use client";

import { useRef, useState } from "react";
import { Icon } from "@/components/Icon";
import calls from "@/lib/lab-cases.json";
import ui from "./lab.module.css";

const exercises = {
  book_demo: {
    name: "Order book", question: "Can all ten fill?",
    prompt: "Set a price limit per YES contract.",
    control: "Price limit", options: ["40¢", "43¢", "45¢"], start: 1,
  },
  ownership_demo: {
    name: "Ownership", question: "Which trades belong in the journal?",
    prompt: "A manual trade shares a market with a bot. Match a missing receipt or add 2¢ of cost per linked contract.",
    control: "Receipt and cost", options: ["Missing", "Matched", "Matched + 2¢"], start: 0,
  },
  statement_demo: {
    name: "Cash flows", question: "Did the account make money?",
    prompt: "Separate transfers from trading gains. Can you spot a receipt problem even when cash and holdings match?",
    control: "Statement", options: ["Balanced", "Wrong fee", "Wrong holding", "Swapped fees", "Missing page"], start: 0,
  },
  payoff_demo: {
    name: "Payoff", question: "What probability breaks even?",
    prompt: "Buy ten contracts at 40¢. Keep the estimated fee and vary the extra cost paid per contract.",
    control: "Extra cost per contract", options: ["0¢", "1¢", "5¢"], start: 1,
  },
};

type Tool = keyof typeof exercises;
const order = Object.keys(exercises) as Tool[];
const tabIcon = {
  book_demo: "layers", ownership_demo: "book", statement_demo: "swap", payoff_demo: "pie",
} as const;

function dollars(cents: number, digits = 2) {
  const sign = cents < 0 ? "−" : cents > 0 ? "+" : "";
  return sign + "$" + (Math.abs(cents) / 100).toFixed(digits);
}

function JsonBlock({ label, value }: { label: string; value: object }) {
  const [message, setMessage] = useState("");
  const output = useRef<HTMLPreElement>(null);
  const content = JSON.stringify(value, null, 2);

  async function copy() {
    try {
      await navigator.clipboard.writeText(content);
      setMessage("Copied");
    } catch {
      const selection = window.getSelection();
      if (output.current && selection) selection.selectAllChildren(output.current);
      setMessage("Copy the text manually");
    }
  }

  return (
    <div className={ui.block}>
      <div className={ui.row}>
        <span className={ui.overline}>{label}</span>
        <button type="button" onClick={copy} aria-label={"Copy " + label}><Icon name="copy" size={15}/>Copy</button>
      </div>
      <pre role="region" ref={output} tabIndex={0} aria-label={label}>{content}</pre>
      <span className={ui.feedback} role="status">{message}</span>
    </div>
  );
}

function Facts({ items }: { items: [string, string][] }) {
  return (
    <dl className={ui.facts}>
      {items.map(([name, amount]) => (
        <div key={name}><dt>{name}</dt><dd>{amount}</dd></div>
      ))}
    </dl>
  );
}

function VisibleAsks({ index }: { index: number }) {
  const levels = calls.book_demo[index].response.result.levels.slice(0, 4);
  return (
    <div className={ui.depth}>
      <span className={ui.overline}>First four asks · price × size</span>
      <ol>
        {levels.map(level => (
          <li key={level.ask_dollars} data-inside={!level.above_limit}>
            <b>{(100 * Number(level.ask_dollars)).toFixed(2).replace(/\.00$/, "")}¢</b>
            <span>× {level.visible}</span>
            <span className="sr-only">{level.above_limit ? "Above limit" : "Within limit"}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

function OrderDepth({ index }: { index: number }) {
  const result = calls.book_demo[index].response.result;
  const debit = result.precision.direct;
  const filled = Number(result.filled);
  return (
    <>
      <span className={ui.overline}>Contracts within the limit</span>
      <h3>{result.filled}<small> of {Number(result.contracts)}</small></h3>
      <div className={ui.meter} aria-hidden="true">
        {Array.from({ length: 10 }, (_, n) => (
          <i key={n}><b style={{ width: Math.min(100, Math.max(0, (filled - n) * 100)) + "%" }} /></i>
        ))}
      </div>
      <p>{filled === 0 ? "The best ask is 40.15¢. At 40¢, the entire order stays unfilled."
        : Number(result.remaining) > 0 ? "Three prices fit. Another 3.50 contracts would need a 45¢ limit at this depth."
        : "The fourth price supplies the last 3.50 contracts at 45¢. Filling more raises the average cost."}</p>
      <Facts items={[
        ["Modeled debit", "$" + Number(debit.cash_dollars).toFixed(4)],
        ["Break-even", debit.break_even_pct ? debit.break_even_pct + "%" : "No fill"],
      ]} />
      <p className={ui.caveat}>One taker fill per price level. Uses a $0.0001 balance grid. Visible size can change.</p>
    </>
  );
}

function Ownership({ index }: { index: number }) {
  const sample = calls.ownership_demo[index].response.result;
  return (
    <>
      <span className={ui.overline}>{sample.extra_cents_per_contract ? "Journal after extra costs" : "Journal sample"}</span>
      <h3>{dollars(sample.stressed_journal_cents)}</h3>
      <p>{sample.receipt === "missing"
        ? "Only one market has enough evidence. Another trade has no matched receipt."
        : sample.extra_cents_per_contract
        ? "The extra 2¢ on each of 11 contracts adds 22¢ to the sample’s loss. The account total stays as recorded."
        : "The recovered receipt adds a $3.82 loss. The journal sample changes sign even though the full account gained money."}</p>
      <Facts items={[
        ["Whole account", dollars(sample.account_cents)],
        ["Linked contracts", String(sample.linked_contracts)],
      ]} />
      <p className={ui.caveat}>Review required. A market with both manual and bot orders stays outside the journal sample.</p>
    </>
  );
}

function Statement({ index }: { index: number }) {
  const ledger = calls.statement_demo[index].response.result;
  if (ledger.issue === "fee" || ledger.issue === "cursor") {
    const swap = ledger.issue === "fee";
    return (
      <>
        <span className={ui.overline}>Fill receipts</span>
        <h3 className={ui.held}>Withheld</h3>
        <p>{swap
          ? "Two fills traded at the same time. Their fees were swapped. Total fees stayed the same, so the cash check passed."
          : "An archive page points to another page that’s missing. Cash and holdings still match, but the fill history has a gap."}</p>
        <Facts items={[["Checkpoints", "Balanced"], ["Fill check", swap ? "Fee mismatch" : "Page gap"]]} />
        <p className={ui.caveat}>{swap
          ? "Compare each fee by fill ID before assigning costs to a trade."
          : "Follow every page cursor to the end before counting any fills."}</p>
      </>
    );
  }
  if (!ledger.metrics) {
    return (
      <>
        <span className={ui.overline}>Reconciliation stopped</span>
        <h3 className={ui.held}>Withheld</h3>
        <p>{ledger.issue === "cash"
          ? "A changed fee breaks the cash reconciliation. Verify it against the original receipt."
          : "The cash matches, but one holding refers to a different market. A matching total can hide the wrong position."}</p>
        <Facts items={[["First mismatch", "Row " + ledger.row], ["Check", ledger.issue === "cash" ? "Cash" : "Inventory"]]} />
        <p className={ui.caveat}>Withhold performance figures until the statement reconciles.</p>
      </>
    );
  }
  return (
    <>
      <span className={ui.overline}>After external transfers</span>
      <h3>{dollars(Number(ledger.metrics.net_pnl_usd) * 100, 3)}</h3>
      <p>Cash went up by $4.915. Net deposits added $5.00. The difference was an 8.5-cent loss.</p>
      <Facts items={[["Opening cash", "$" + ledger.opening_usd], ["Closing cash", "$" + ledger.closing_usd]]} />
      <p className={ui.caveat}>All four checkpoints balance. The account held no contracts at either end.</p>
    </>
  );
}

function Payoff({ index }: { index: number }) {
  const example = calls.payoff_demo[index].response.result;
  const stress = example.stressed;
  return (
    <>
      <span className={ui.overline}>Break-even probability</span>
      <h3>{stress.break_even_pct.toFixed(2)}%</h3>
      <p>At 40¢, the estimated {example.estimated_fee_cents}¢ fee brings the threshold to {example.base.break_even_pct.toFixed(2)}%.
        {" "}{index ? "Each extra cent per contract adds one percentage point." : "That is 1.70 points above the 40% implied by price."}</p>
      <Facts items={[["If correct", dollars(stress.win_pnl_cents)], ["If wrong", dollars(stress.loss_pnl_cents)]]} />
      <p className={ui.caveat}>One hypothetical fill held to a binary payout. This calculation supplies no forecast.</p>
    </>
  );
}

const views = { book_demo: OrderDepth, ownership_demo: Ownership, statement_demo: Statement, payoff_demo: Payoff };

export default function Lab() {
  const [tool, setTool] = useState<Tool>("book_demo");
  const [index, setIndex] = useState(exercises.book_demo.start);
  const example = exercises[tool];
  const { request, response } = calls[tool][index];
  const View = views[tool];

  return (
    <section aria-label="AI tool examples" className={ui.lab}>
      <div className={ui.tabs} role="group" aria-label="Exercise">
        {order.map(id => (
          <button type="button" key={id} aria-pressed={id === tool} onClick={() => {
            if (id === tool) return;
            setTool(id);
            setIndex(exercises[id].start);
          }}>
            <Icon name={tabIcon[id]} size={18}/>{exercises[id].name}
          </button>
        ))}
      </div>
      <div className={ui.console}>
        <section className={ui.input} aria-label="Select an example">
          <h2>{example.question}</h2>
          <p>{example.prompt}</p>
          {tool === "book_demo" && <VisibleAsks index={index} />}
          <div className={ui.choices} data-statement={tool === "statement_demo"} role="group" aria-label={example.control}>
            <span className={ui.overline}>{example.control}</span>
            <div>
              {example.options.map((label, k) => (
                <button key={label} type="button" aria-pressed={k === index} onClick={() => setIndex(k)}>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <div className={ui.called}><Icon name="code" size={17} /> <code>{tool}</code> <span>Saved example</span></div>
        </section>
        <section className={ui.answer} data-hold={tool === "statement_demo" && index !== 0}
          aria-live="polite" aria-atomic="true" aria-label="Fictional answer">
          <View index={index} />
        </section>
      </div>

      <details className={ui.payload}>
        <summary>
          <Icon name="down" size={18} /><span>Inspect the tool call</span>
          <code>JSON</code>
        </summary>
        <p>These saved requests and responses came from the Python lab. Changing an example sends no request to a model or exchange.</p>
        <div className={ui.codePair} key={tool + index}>
          <JsonBlock label="Request" value={request} />
          <JsonBlock label="Response" value={response} />
        </div>
      </details>
    </section>
  );
}
