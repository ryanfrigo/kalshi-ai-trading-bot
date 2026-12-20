import { pageMetadata } from "@/lib/metadata";
import Link from "next/link";
import InvestigationPreview from "@/components/InvestigationPreview";
import { Icon } from "@/components/Icon";
import ui from "./chapter.module.css";
import ScanPlanner from "./ScanPlanner";
import BillExample from "./BillExample";
import { DEPTH_URL, GITHUB_URL, PREVIEW } from "@/lib/site";

export const metadata = pageMetadata({
  canonical: "/guide/sample",
  title: "Build & Run an AI Kalshi Bot — Chapter 1 (free)",
  description: "Estimate the cost of a scan, set a local model budget and reconcile provider charges.",
});

export default function SamplePage() {
  return (
    <main className={ui.page}>
      <nav aria-label="Chapter sections" className={ui.contents}>
        <Link prefetch={false} href="/guide"><Icon name="book" size={17}/>Guide contents</Link>
        <a href="#estimate">Price a scan</a>
        <a href="#planner">Try the planner</a>
        <a href="#budget">Set a budget</a>
        <a href="#bill">Match a bill</a>
        <a href="#evaluation">Evaluate the model</a>
      </nav>
      <article className={ui.chapter}>
        <p className={ui.label}>Chapter 1 · Free sample</p>
        <h1>Controlling AI spend<span>.</span></h1>
        <div className={ui.prose}>
          <p>
            A bot can finish the day without placing an order and still leave you with a bill.
            Count how many markets reach your model on each scan and how often the scan runs.
            Include retries, fallback requests and any independent checks.
          </p>
          <h2 id="estimate">Price one day of calls</h2>
          <p>
            Suppose you evaluate 20 markets per scan, 12 times a day. Each request uses 1,500
            input tokens and 500 output tokens. For this exercise, assume illustrative prices
            of $2 per million input tokens and $8 per million output tokens.
          </p>
          <p>
            Each request costs $0.003 for input and $0.004 for output. Try adding 25% more
            attempts below. How many scans still fit within $2?
          </p>
          <div className={ui.equation} role="group" aria-label="Daily cost without extra attempts">
            <span>20<small>markets</small></span> × <span>12<small>scans</small></span> ×
            <span>$0.007<small>per call</small></span> = <span>$1.68<small>per day</small></span>
          </div>
          <div id="planner"><ScanPlanner /></div>
          <p>
            Replace those figures with your provider’s rates and measured usage.
            Check for reasoning, caching and tool charges. One retry on every call could
            double the estimate.
          </p>
          <h2 id="budget">Set a local budget</h2>
          <p>
            The <a href={`${GITHUB_URL}/blob/${PREVIEW}/kalshi_toolbox/config/settings.py`}>preview settings</a>{" "}
            read a daily estimate from the environment. In an isolated paper checkout,
            the following line in a private <code>.env</code> file sets the $2 example at startup.
          </p>
          <pre><code>DAILY_AI_COST_LIMIT=2.00</code></pre>
          <p>
            The <a href={`${GITHUB_URL}/blob/${PREVIEW}/kalshi_toolbox/clients/budget.py`}>local tracker</a> estimates spend before allowing more calls. The next request
            can cross the threshold. Other processes or clients may track usage separately.
            Use provider-side limits when available and check the invoice against your logs.
            Keep the file, key material and prompts private.
          </p>
          <h2 id="bill">Why the extra 4.2¢?</h2>
          <p>
            With 25% extra attempts, the bot counts 300 calls.
            The gateway that forwards them counts 306.
            Match this fictional day to a sample bill.
          </p>
          <BillExample />
          <p>
            In a real review, align the billing dates, time zones and applications first.
            Keep request IDs private. If you only have totals, leave the difference unresolved.
            A missing line alone can’t tell you whether a call was free.
          </p>
          <h2 id="evaluation">Check whether the model earns its cost</h2>
          <p>
            Save a fixed set of synthetic examples and compare a model with a simple baseline.
            Change one setting at a time. Track total spend, invalid replies, timeouts and
            forecast error. A shorter output cap can reduce cost while increasing failed
            responses. Check both before accepting the change.
            Try the <Link prefetch={false} href="/tools/forecast-lab">forecast lab</Link> to see how a single event
            with repeated fills can change which forecast looks better.
          </p>
          <p>
            To see how a per-contract cost affects a hypothetical trade, try the{" "}
            <Link prefetch={false} href="/tools/kalshi-edge-calculator">edge calculator</Link>.
            Then open the{" "}
            <a href={DEPTH_URL} target="_blank" rel="noopener noreferrer">fictional order book ↗<span className="sr-only"> (opens in a new tab)</span></a>{" "}
            and compare the cost of a partial fill with a full one. Count research spend
            even when nothing fills.
          </p>
        </div>
        <InvestigationPreview />
        <section className={ui.next}>
          <h2>Try another exercise.</h2>
          <p>Trace a missing receipt, review a paper trial or check an AI answer.</p>
          <a href="/guide#chapters">Browse free exercises <Icon name="arrow" size={17} /></a>
        </section>
      </article>
    </main>
  );
}
