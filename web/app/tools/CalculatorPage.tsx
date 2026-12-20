import Link from "next/link";
import { DEPTH_URL, ORDER_EFFECT_URL } from "@/lib/site";
import PageHeader from "@/components/PageHeader";
import Calculator from "./Calculator";
import ui from "./calculator.module.css";

export default function CalculatorPage({ mode }: { mode: "fees" | "edge" }) {
  const edge = mode === "edge";
  return (
    <main className={ui.shell}>
      <div className={ui.wrap}>
        <PageHeader
          icon={edge ? "pie" : "calculator"}
          label="Binary contracts"
          title={edge ? "Edge calculator" : "Fee calculator"}
          description={edge
            ? "See how fees and forecast errors change the value of a hypothetical trade."
            : "Estimate the full cost of a fill and the win rate you’d need to break even."}
        >
          <nav className={ui.tabs} aria-label="Calculator">
            <Link prefetch={false} href="/tools/kalshi-fee-calculator" aria-current={edge ? undefined : "page"}>Fees</Link>
            <Link prefetch={false} href="/tools/kalshi-edge-calculator" aria-current={edge ? "page" : undefined}>Edge</Link>
          </nav>
        </PageHeader>
        <Calculator mode={mode} />
        <section className={ui.depth} aria-labelledby="depth-heading">
          <div>
            <div className={ui.kicker}>Fictional order book <span>/</span> 10 YES</div>
            <h2 id="depth-heading">What if the first price runs out?</h2>
            <p>Now try different prices. In this example a higher limit
              fills more contracts and raises the break-even probability.</p>
            <div className={ui.links}>
              <a href={DEPTH_URL} target="_blank" rel="noopener noreferrer">Try the order book ↗<span className="sr-only"> (opens in a new tab)</span></a>
              <a href={DEPTH_URL} download>Save offline</a>
            </div>
          </div>
          <table>
            <caption>With taker fees · Direct rounding</caption>
            <thead><tr><th scope="col">Limit</th><th scope="col">Filled</th><th scope="col">Break-even</th></tr></thead>
            <tbody>
              <tr><th scope="row">43¢</th><td><i aria-hidden="true" /><span>6.50</span></td><td>43.73%</td></tr>
              <tr><th scope="row">45¢</th><td><i aria-hidden="true" /><span>10.00</span></td><td>44.78%</td></tr>
            </tbody>
          </table>
        </section>
        <div className={ui.notes}>
          <section>
            <h2>How the estimate works</h2>
            <p>The main estimate assumes one fill at a whole-cent price, held to a $1 or $0 payout. Use the price of the
              side you intend to buy. Extra cost models slippage or other expenses.</p>
            <details>
              <summary>Formula and limits</summary>
              <p>We multiply the coefficient by quantity × price × (1 − price), with price in
                dollars. We assume a multiplier of 1 and round the trade fee up to $0.000001.
                The debit rounds up to your selected balance precision. Break-even is total cost
                divided by the maximum payout, rounded up to 0.01 percentage points.</p>
              <p>Choose Direct for $0.0001 precision or Whole cent for the non-direct $0.01 grid and
                the Python planning estimate. The <a href="https://docs.kalshi.com/getting_started/fee_rounding"
                rel="noreferrer">exchange rounding guide</a> explains rebates across multiple fills.
                The top result assumes one fill. Fee rounding compares the same quantity across fills.</p>
              {edge ? <p>Expected value uses your probability and the unrounded break-even.
                The quarter-Kelly illustration divides expected profit by profit on a win, floors it
                at zero and scales it by one quarter of the sample bankroll. It assumes the same
                costs per unit at other sizes and ignores correlated positions.</p> : null}
              <p>Actual rounding, fill prices and fee multipliers can differ. See the{" "}
                <a href="https://kalshi.com/docs/kalshi-fee-schedule.pdf" rel="noreferrer">Kalshi fee schedule</a>.</p>
            </details>
            <p><Link prefetch={false} href="/tools/win-rate-lab">Can nine wins lose money?</Link> Change the size of one loss.</p>
            <p>Already holding the other side? <a href={ORDER_EFFECT_URL}>See how a buy can close a position.</a></p>
            <p className={ui.hint}>Your example stays in memory as you switch between Fees and Edge.
              Refresh to reset it. No account or prediction service is connected.</p>
          </section>
          <section className={ui.guide}>
            <div className={ui.kicker}>Operator guide</div>
            <h2>Test the rest of your process</h2>
            <p>Learn how to cap AI spending, check API data and keep a paper record before risking capital.</p>
            <div className={ui.links}>
              <Link prefetch={false} href="/guide/sample">Read a free chapter →</Link>
              <Link prefetch={false} href="/guide">Browse free exercises</Link>
            </div>
          </section>
        </div>
      </div>
    </main>
  );
}
