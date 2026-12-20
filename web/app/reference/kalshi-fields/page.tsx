import { pageMetadata } from "@/lib/metadata";
import Link from "next/link";
import { Icon } from "@/components/Icon";
import PageHeader from "@/components/PageHeader";
import { ORDER_EFFECT_URL, PLAYBOOK_URL } from "@/lib/site";
import FieldIndex from "./FieldIndex";
import ui from "./fields.module.css";

export const metadata = pageMetadata({
  canonical: "/reference/kalshi-fields",
  title: "Kalshi API field map · Prices, quantities, positions and fills",
  description: "Look up selected v2 field names by unit and endpoint. Compare contract counts, order direction, price steps and dollar amounts.",
});

export default function FieldsPage() {
  return (
    <main className={ui.page}>
      <PageHeader
        icon="code"
        label="Developer reference"
        title="Kalshi API field map"
        description="Look up prices, quantities and fees in the v2 binary market API."
      >
        <a className={ui.docs} href="https://docs.kalshi.com/getting_started/fixed_point_migration">
          Fixed-point guide <Icon name="northeast" size={16} />
        </a>
      </PageHeader>

      <FieldIndex />

      <section className={ui.notes} id="ticks">
        <div>
          <h2>Price steps vary by market.</h2>
          <p>Read the <code>start</code>, <code>end</code> and <code>step</code> values in <code>price_ranges</code>.
            The label <code>price_level_structure</code> is a shortcut for people. New structures can appear.</p>
          <p>For example, <code>linear_cent</code> has 1¢ steps. With <code>tapered_deci_cent</code>,
            the step is 0.1¢ below $0.10 and above $0.90, and 1¢ in the middle.</p>
          <p>Keep the original precision. The <Link prefetch={false} href="/tools/kalshi-fee-calculator">fee calculator</Link>{" "}
            and <Link prefetch={false} href="/tools/kalshi-edge-calculator">edge calculator</Link> use whole cents and whole contracts.</p>
        </div>
        <div>
          <h2>Three checks for a parser.</h2>
          <ol>
            <li>Keep a missing price separate from zero. Check the available size and how recently the book changed.</li>
            <li>Compare <code>outcome_side</code> and <code>book_side</code> with the{" "}
              <a href="https://docs.kalshi.com/getting_started/order_direction">order direction guide</a>.
              Try a fictional <a href={ORDER_EFFECT_URL}>fill that crosses zero</a>.</li>
            <li>Check the <a href="https://docs.kalshi.com/api-reference/historical/get-historical-cutoff-timestamps">historical cutoff</a>{" "}
              and reconcile <a href="https://docs.kalshi.com/api-reference/historical/get-historical-fills">archived fills</a> before reporting a result.</li>
          </ol>
        </div>
      </section>
      <section className={ui.next}>
        <h2>Practice with fictional data.</h2>
        <div>
          <a href={PLAYBOOK_URL}>Read the free playbook <Icon name="arrow" size={16} /></a>
          <a href="/guide#chapters">Browse free exercises <Icon name="arrow" size={16} /></a>
        </div>
      </section>
    </main>
  );
}
