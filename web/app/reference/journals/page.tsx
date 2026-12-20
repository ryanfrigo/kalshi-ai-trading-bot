import PageHeader from "@/components/PageHeader";
import { Icon } from "@/components/Icon";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL } from "@/lib/site";
import data from "@/lib/comparisons.json";
import Compare from "./Compare";
import ui from "./journals.module.css";

export const metadata = pageMetadata({
  canonical: "/reference/journals",
  title: "Compare journals · Check an order history",
  description: "Compare fictional journals with the Python checker. Find missing orders, duplicate requests and markets shared by two bots.",
});

export default function JournalsPage() {
  return (
    <main className={ui.page}>
      <PageHeader icon="copy" label="Order history · Fictional examples"
        title="Compare two journals."
        description="Both journals pass on their own. Compare the pair to find missing or duplicate orders."/>
      <Compare />
      <section className={ui.notes} aria-labelledby="source-title">
        <div>
          <h2 id="source-title">Where the records come from</h2>
          <p>We ran the Python checker on five pairs of invented journals and their indexes.
            The example uses short labels for the requests, orders and markets.
            The checker uses the full IDs.</p>
          <p>It can’t tell which copy is newer or who owns a position. A missing record is
            a reason to check the exchange, never a reason to resend an order.</p>
        </div>
        <div className={ui.links}>
          <a href={GITHUB_URL + "/blob/" + data.revision + "/kalshi_toolbox/agent/journal_check.py"}
            target="_blank" rel="noopener noreferrer">
            Read the checker <code>{data.revision.slice(0,8)}</code><Icon name="northeast" size={16}/>
          </a>
          <a href="/reference/statement">Check a quarterly statement <Icon name="arrow" size={17}/></a>
          <a href="/reference/restart">Try the crash test <Icon name="arrow" size={17}/></a>
          <a href="/investigation.html">Trace a manual fill <Icon name="arrow" size={17}/></a>
        </div>
      </section>
    </main>
  );
}
