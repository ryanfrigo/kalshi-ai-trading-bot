import { Icon } from "@/components/Icon";
import PageHeader from "@/components/PageHeader";
import { pageMetadata } from "@/lib/metadata";
import data from "@/lib/restart.json";
import { GITHUB_URL } from "@/lib/site";
import { CrashTest, ReceiptTest } from "./CrashTest";
import ui from "./restart.module.css";

export const metadata = pageMetadata({
  canonical: "/reference/restart",
  title: "Crash test · Did the order get through?",
  description: "Move the stopping point in a simulated order. See what survives a restart and why two identical journal states can mean different things.",
});

export default function RestartPage() {
  return (
    <main className={ui.page}>
      <PageHeader icon="replay" label="Crash test · Fictional order"
        title="Did the order get through?"
        description="The bot stopped. Move the crash point to compare what it saved with what the test exchange received."/>
      <CrashTest />
      <ReceiptTest />
      <section className={ui.source}>
        <div>
          <h2>How we checked</h2>
          <p>For each of the six steps, we interrupted a Python process twice, once for a buy
            and once for a sell. The simulated exchange recorded deliveries in its own file.
            That’s how we can tell which requests arrived.</p>
          <p>The test covers one journal on one machine. It can’t establish what happens after a
            power failure or when another bot uses a different journal.</p>
        </div>
        <div className={ui.links}>
          <a href={GITHUB_URL + "/blob/" + data.revision + "/tests/test_journal_restart.py"}
            target="_blank" rel="noopener noreferrer">
            Read the Python test <code>{data.revision.slice(0,8)}</code><Icon name="northeast" size={16}/>
          </a>
          <a href="/reference/journals">Compare two journals <Icon name="arrow" size={18}/></a>
          <a href="/reference/checkup#journal">Explore four order receipts <Icon name="arrow" size={18}/></a>
          <a href="/investigation.html">Separate manual trades <Icon name="arrow" size={18}/></a>
        </div>
      </section>
    </main>
  );
}
