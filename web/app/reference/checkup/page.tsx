import PageHeader from "@/components/PageHeader";
import { Icon } from "@/components/Icon";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL } from "@/lib/site";
import data from "@/lib/checkup-samples.json";
import Guide from "./Guide";
import Recovery from "./Recovery";
import ui from "./guide.module.css";

export const metadata = pageMetadata({
  canonical: "/reference/checkup",
  title: "Checkup guide · Read a KalshiBot warning",
  description: "Read a receipt warning or follow a fictional order from timeout to partial fill. Reproduce each case locally without account access.",
});

export default function CheckupGuide() {
  return (
    <main className={ui.page}>
      <PageHeader icon="terminal" label="Troubleshooting" title="Checkup guide"
        description="Look up a warning or follow a fictional order. Keep your own files, credentials and logs private.">
        <nav className={ui.jumps} aria-label="Checkup guide">
          <a className={ui.browse} href="#codes">Browse {Object.keys(data.issues).length + Object.keys(data.reasons).length} codes <Icon name="down" size={16} /></a>
          <a className={ui.browse} href="#journal">Order recovery <Icon name="down" size={16} /></a>
        </nav>
      </PageHeader>
      <Guide />
      <Recovery />
      <section className={ui.notes}>
        <div>
          <h2>What a receipt check covers</h2>
          <p>The examples use <code>--database</code> to read an inactive local copy. The tool shows the first failed check per section. A clean copy cannot establish ownership or complete account history.</p>
          <p>Keep that option in the command. Omitting it requests an account check. Nothing on this page connects to an exchange or runs a command for you.</p>
        </div>
        <div>
          <h2>Help someone reproduce it</h2>
          <p>Use a fictional sample and the version of the toolkit you tested. Leave out balances, file paths, identifiers, strategy notes and screenshots of private output.</p>
          <p>Reference revision <a href={GITHUB_URL + "/tree/" + data.revision + "/kalshi_toolbox/agent"}><code>{data.revision.slice(0,8)}</code> <Icon name="northeast" size={14}/></a>. Older releases may show fewer codes.</p>
          <a href="/setup.html">Setup help <Icon name="arrow" size={16}/></a>
        </div>
      </section>
    </main>
  );
}
