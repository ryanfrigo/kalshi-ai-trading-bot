import { lastCall } from "../../lib/scan-cost.ts";
import { billingLesson } from "../../lib/bill-example.ts";
import { money, tenTrades } from "../../lib/quotes.ts";

// A file previewer may disable JavaScript. Give it a real exercise that
// uses the same fee model and synthetic receipts as the interactive site.
export function reading() {
  const { original, corrected } = billingLesson(lastCall.charge);
  const sample = tenTrades(13, "taker", "cent", 1);
  const smaller = tenTrades(12, "taker", "cent", 1);
  const signed = value => (value > 0 ? "+" : "") + money(value / 100);
  return `<main class="reading">
    <header>
      <svg width="27" height="27" viewBox="0 0 32 32" aria-hidden="true">
        <path fill="#fb551c" d="M2 3.5h7.8v25H2zM11.6 15.9 21.8 3.5h9.4L20.5 15.9l10.9 12.6h-9.9z"/>
      </svg>
      KalshiBot <span>Offline edition</span>
    </header>
    <p>Fictional trades · 1 minute</p>
    <h1>Nine wins. One loss.<br>Did the bot make money<span>?</span></h1>
    <p>Each contract costs 40¢. The bot wins nine times with one contract each, then loses on 13 contracts. Winners pay $1. Each order pays an estimated taker fee rounded up to a whole cent.</p>
    <details>
      <summary>See the math</summary>
      <dl>
        <div><dt>Nine wins</dt><dd>${signed(sample.wins)}</dd></div>
        <div><dt>One loss</dt><dd>${signed(sample.rows[9].net)}</dd></div>
        <div><dt>Net after fees</dt><dd>${signed(sample.net)}</dd></div>
      </dl>
      <p>Size changes the answer. With 12 contracts on the last trade, the same 90% win rate yields ${signed(smaller.net)}.</p>
    </details>
    <details>
      <summary>Can the bot pay for AI?</summary>
      <p>The simulated Signal bot earns $53.41 on seed 6 after trading fees. It uses no model.
        Suppose it checked 20 markets 12 times a day at $0.007 per call, with 19% extra calls rounded up.
        That’s 286 calls a day for 30 days. The $60.06 bill turns the gain into a $6.65 loss.</p>
      <p>Try ten scans a day. With the same fictional fills, 238 daily calls would cost $49.98 over
        the run and leave a $3.43 profit. A real change in frequency could also change the fills.</p>
    </details>
    <details>
      <summary>Can a bill match and still be wrong?</summary>
      <p>In this fictional example, the gateway and statement each show ${original.billedCount} charges totaling ${(original.billedMicros / 1e6).toFixed(3)}. Only ${original.matched} calls match by ID. A timeout on #301 still has a charge. The statement lists #305 twice and omits #306.</p>
      <p>The provider corrects one ID. All ${corrected.matched} calls now match and the total stays the same.</p>
    </details>
    <p>What if every trade was the same size? In this <a href="./lessons/paper-ledger.html">fictional paper ledger</a>, check what a push costs after fees.</p>
    <details>
      <summary>Did the order get through?</summary>
      <p>In a crash test, one bot stops just before sending an order. A second stops just after the test exchange receives it. Both journal entries say pending. A retry could duplicate the second order.</p>
      <p>Compare the saved request ID with recent and archived orders. A manual order could have the same market, size and price. Review the final receipt to see how much actually filled.</p>
    </details>
    <details>
      <summary>Why compare two journals?</summary>
      <p>A backup with one request and its own index can pass a local check. A separate reference from the time of the backup shows there should be two. Keep both copies and review the missing request.</p>
      <p>Two bots can also record the same order. Check order IDs against order IDs and request IDs against request IDs before combining any history. A shared market alone tells you very little about who traded.</p>
    </details>
    <details>
      <summary>Did the model beat the price?</summary>
      <p>A model assigns a 70% chance of arriving on time to both the ferry and the train.
        The entry price implies 50% for each. The ferry arrives on time. The train is late.</p>
      <p>With five ferry fills and one train fill, the model’s mean squared error is 0.15667.
        Count each event once and the model’s error rises to 0.29. The price scores 0.25 either way.
        Lower is better. Six fills gave us only two outcomes.</p>
    </details>
    <details>
      <summary>What did the account earn?</summary>
      <p>In a fictional quarter, a $50 deposit lifts January’s closing value to $150.90 from $100.
        Take out the deposit and the gain is $0.90. February loses $6, separate from a $50 withdrawal.
        March gains $1.45. The quarter ends with a $3.65 loss including fees and a rebate.</p>
      <p>These invented account totals cannot tell you who traded.
        When one request ID points to different orders across months, withhold all results until the records agree.</p>
    </details>
    <details>
      <summary>Why did drawdown change?</summary>
      <p>On January 2, a fictional price moves from 80¢ to 90¢ after a correction.
        With ten open contracts, the peak value of an initial $100 rises by $1, from $102.90 to $103.90.
        The February low stays at $97.20 after adjusting for transfers.</p>
      <p>The largest drop grows from 5.54% to 6.44%. Subtract the unrounded figures and the difference
        is 0.91 percentage points. The closing value and the $3.65 loss stay the same.</p>
    </details>
    <a href="./lessons/playbook.html">Read the playbook <span aria-hidden="true">→</span></a>
    <p>Turn on JavaScript in a browser to run the interactive site or <a href="./lessons/start.html">try the fictional tour</a>.</p>
  </main>`;
}
