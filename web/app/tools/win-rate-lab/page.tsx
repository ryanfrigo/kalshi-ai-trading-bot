import Link from "next/link";
import { Icon } from "@/components/Icon";
import SetupConsole from "@/components/SetupConsole";
import { paperDownload } from "@/lib/paper-download";
import { pageMetadata } from "@/lib/metadata";
import PageHeader from "@/components/PageHeader";
import Example from "./Example";
import ui from "./example.module.css";

export const metadata = pageMetadata({
  canonical: "/tools/win-rate-lab",
  title: "Win rate lab · Can nine wins lose money?",
  description: "Change the size of one loss in ten fictional Kalshi trades. See the effect of fees, trade size and related markets, then check the CSV.",
});

export default function Page() {
  return <main className={ui.wrap}>
    <PageHeader icon="bars" label="Win rate lab · Fictional trades" title="Can nine wins lose money?"
      description="The first nine trades win, one contract each. The tenth loses. Every contract costs 40¢. Change the size of that last trade."/>
    <Example/>
    <section className={ui.paper} id="paper-ledger" tabIndex={-1} aria-labelledby="ledger-title">
      <div className={ui.prompt}>
        <div>
          <p className={ui.kicker}><Icon name="book" size={16}/> Fictional paper ledger</p>
          <h2 id="ledger-title">Four wins. Two losses.<br/>Did the bot make money?</h2>
          <p>Try a different run with one contract per signal. Find the trade that broke even before fees. Did it cost anything?</p>
          <div className={ui.links}>
            <a href="/paper-ledger.html">Open the ledger <Icon name="arrow" size={17}/></a>
            {paperDownload && <a href={paperDownload} download="paper-ledger.html">
              <Icon name="download" size={16}/> Save HTML
            </a>}
          </div>
        </div>
        <div className={ui.receipt}>
          <div className={ui.ticket}><span>Paper run</span><span>10 signals</span></div>
          <dl>
            <div><dt>Wins / losses</dt><dd>4 / 2</dd></div>
            <div><dt>Push / void</dt><dd>1 / 1</dd></div>
            <div><dt>Pending</dt><dd>2</dd></div>
            <div><dt>Before fees</dt><dd>+$0.06</dd></div>
          </dl>
          <details className={ui.solution}>
            <summary>Check the answer <Icon name="down" size={16}/></summary>
            <p>Estimated fees of 14¢ turn a 6¢ gain into an 8¢ loss.
              The seats market broke even on price and cost 2¢ in fees.
              The void cost nothing. The two pending signals stay out of the total.</p>
          </details>
        </div>
      </div>
      <details className={ui.rebuild}>
        <summary><Icon name="terminal" size={18}/> Recreate the ledger in Python <Icon name="down" size={16}/></summary>
        <p>Use Python 3.12 in an empty folder. Run each line in order.
          Only the install needs internet. The example uses invented entries and works without keys.</p>
        <SetupConsole example={{ kind: "paper" }} />
      </details>
    </section>
    <div className={ui.notes}>
      <details>
        <summary>How the numbers work</summary>
        <p>Each trade fills once at 40¢. A win pays $1 per contract and a loss pays $0.
          Each bar adds the payout minus entry cost and estimated fees to the running total.</p>
        <p>The examples assume a fee multiplier of 1 and separate orders with no rebate carry.
          Whole cent aligns each debit to 1¢. Direct uses 0.01¢. See the{" "}
          <a href="https://docs.kalshi.com/getting_started/fee_rounding">rounding rules</a>{" "}
          and <a href="https://kalshi.com/docs/kalshi-fee-schedule.pdf">fee schedule</a>.</p>
        <p>The win rate counts orders. The cash result counts every contract. Grouping markets
          changes the event comparison only. These amounts are hypothetical and exclude exits,
          transfers and other activity.</p>
      </details>
      <Link prefetch={false} href="/tools/kalshi-edge-calculator">Check a forecast →</Link>
      <Link prefetch={false} href="/guide">More exercises →</Link>
    </div>
  </main>;
}
