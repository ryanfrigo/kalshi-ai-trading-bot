import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL, GUIDE_URL } from "@/lib/site";
import { DAILY_BUDGET_MICROS, lastCall } from "@/lib/scan-cost";
import { bookMetadata, chapters, workbook } from "@/lib/workbook";
import { ProjectNumbers } from "@/components/GitHubStats";
import { Icon } from "@/components/Icon";
import InvestigationPreview from "@/components/InvestigationPreview";
import ui from "./workbook.module.css";

export const metadata = pageMetadata({
  canonical: "/guide",
  title: workbook.title + " · Operator workbook",
  description: workbook.description,
});

const faqs = [
  {
    q: "Can I use the free tools without the workbook?",
    a: "Yes. Every chapter link on this page opens a free exercise or reference. The code, troubleshooting steps and checks remain available to everyone.",
  },
  {
    q: "What does the full workbook add?",
    a: "A 28-page sequence of fictional incidents, 12 checks, worked answers and two appendices. The review edition includes a PDF, a text edition and browser exercises you can use offline.",
  },
  {
    q: "Do I need an account or a paid model?",
    a: "No. Use paper and a calculator, or try the examples in a browser. The optional software walkthrough uses Python 3.12. Keep credentials and account records private.",
  },
  {
    q: "Does the workbook recommend trades?",
    a: "No. It teaches you to audit your own software and evaluate a paper record. It includes no signals, account management, hosting or performance guarantees.",
  },
  {
    q: "Will the examples work with my fork?",
    a: "Compare the documented commands and fields with your installed revision. The exercises use fixed examples so you can check the arithmetic even if your fork has changed.",
  },
];

const faqLd = {
  "@context": "https://schema.org",
  "@type": "FAQPage",
  mainEntity: faqs.map(({ q, a }) => ({
    "@type": "Question",
    name: q,
    acceptedAnswer: { "@type": "Answer", text: a },
  })),
};

function exact(micros: number) {
  return "$" + (micros / 1_000_000).toFixed(3);
}

function Receipt() {
  const n = lastCall.attempt;
  return (
    <section className={ui.sheet} aria-labelledby="receipt-heading">
      <div className={ui.head}>
        <span>Fictional usage</span>
        <span>Bonus case</span>
      </div>
      <h2 id="receipt-heading">Allow call {n}?</h2>
      <p>The dashboard rounds to cents. Your budget check uses the exact bill.</p>
      <dl>
        <div><dt>Daily cap</dt><dd>${(DAILY_BUDGET_MICROS / 1_000_000).toFixed(2)}</dd></div>
        <div><dt>Calls so far</dt><dd>{n - 1}</dd></div>
        <div><dt>Cost per call</dt><dd>{exact(lastCall.charge)}</dd></div>
        <div className={ui.total}><dt>Dashboard total</dt><dd>{lastCall.roundedBefore}</dd></div>
      </dl>
      <div className={ui.choices} role="group" aria-label="Choose an answer to see the calculation">
        <details name="call">
          <summary>Allow it</summary>
          <p><strong>That would exceed the cap.</strong> Call {n} brings the bill to {exact(lastCall.after)}.
          The dashboard still shows {lastCall.roundedAfter}.</p>
        </details>
        <details name="call">
          <summary>Hold it</summary>
          <p><strong>Correct.</strong> The first {n - 1} calls cost {exact(lastCall.before)}. Only {exact(DAILY_BUDGET_MICROS - lastCall.before)} remains.
          Another call would put you {exact(lastCall.after - DAILY_BUDGET_MICROS)} over.</p>
        </details>
      </div>
      <a className={ui.recreate} href="/guide/sample#last-call">Recreate it in the planner <Icon name="arrow" size={16} /></a>
    </section>
  );
}

function WorkbookStatus() {
  if (!GUIDE_URL) {
    return <p className={ui.status}>The workbook is in review. All linked exercises are free.</p>;
  }
  return <a className={ui.buy} href={GUIDE_URL} target="_blank" rel="noopener noreferrer">
    Get the workbook · ${workbook.price}
  </a>;
}

export default function GuidePage() {
  return (
    <main className={ui.page}>
      <script type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(bookMetadata(GUIDE_URL)).replaceAll("<", "\\u003c") }} />
      <script type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(faqLd) }} />
      <div className={ui.hero}>
        <div>
          <p className={ui.kicker}><Icon name="book" size={17} /> Operator workbook <span aria-hidden="true">/</span> {GUIDE_URL ? "Digital edition" : "Free preview"}</p>
          <h1>Build &amp; Run<br />an AI Kalshi Bot<span>.</span></h1>
          <p className={ui.lead}>
            Trace a model bill to the last call. Find a missing receipt. Explain why a paper gain disappeared.
            Every case uses fictional data.
          </p>
          <div className={ui.actions}>
            <a className={ui.primary} href="/guide/sample">Read Chapter 1 free <Icon name="arrow" /></a>
            <a className={ui.secondary} href="#chapters">Browse exercises <Icon name="down" size={17} /></a>
          </div>
          <WorkbookStatus />
        </div>
        <div className={ui.example}><Receipt /></div>
      </div>

      <section id="chapters" className={ui.contents} aria-labelledby="chapters-heading">
        <div className={ui.sectionHead}>
          <div>
            <p className={ui.kicker}>Six chapters &amp; two appendices</p>
            <h2 id="chapters-heading">Pick a problem to solve.</h2>
          </div>
          <p>Each link opens a free tool or reference. Expand a row to see what the workbook covers.</p>
        </div>
        <ol className={ui.lessons}>
          {chapters.map((c) => (
            <li key={c.n}>
              <div className={ui.number}>{c.n}</div>
              <details>
                <summary>{c.title}<span aria-hidden="true">+</span></summary>
                <ul>{c.points.map(p => <li key={p}>{p}</li>)}</ul>
                <p className={ui.pageNumber}>Workbook · page {c.page}</p>
              </details>
              <a href={c.tool}>{c.exercise} <Icon name="arrow" size={16} /></a>
            </li>
          ))}
        </ol>
      </section>

      <InvestigationPreview wide />

      <section className={ui.questions} aria-labelledby="questions-heading">
        <div>
          <p className={ui.kicker}>About the edition</p>
          <h2 id="questions-heading">Before you start.</h2>
          <p>{workbook.pages} pages · {workbook.checks} checks · Worked answers</p>
          <p>PDF, plain text and offline browser exercises.</p>
        </div>
        <div>
          {faqs.map(f => (
            <details key={f.q}>
              <summary>{f.q}<span aria-hidden="true">+</span></summary>
              <p>{f.a}</p>
            </details>
          ))}
        </div>
      </section>

      <section className={ui.more} aria-labelledby="more-heading">
        <div>
          <h2 id="more-heading">Start with the bill.</h2>
          <p>Try the free chapter or <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer">explore the open-source toolkit</a>.</p>
          <ProjectNumbers />
        </div>
        <div>
          <a className={ui.primary} href="/guide/sample">Read Chapter 1 free <Icon name="arrow" /></a>
          {GUIDE_URL && <WorkbookStatus />}
        </div>
      </section>
    </main>
  );
}
