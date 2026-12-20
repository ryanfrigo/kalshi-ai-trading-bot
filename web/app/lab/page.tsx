import { pageMetadata } from "@/lib/metadata";
import Link from "next/link";
import PageHeader from "@/components/PageHeader";
import SetupConsole from "@/components/SetupConsole";
import { Icon } from "@/components/Icon";
import { GITHUB_URL, ORDER_EFFECT_URL, PREVIEW } from "@/lib/site";
import Lab from "./Lab";
import Access from "./Access";
import ui from "./lab.module.css";

export const metadata = pageMetadata({
  title: "AI lab · Four fictional Kalshi exercises",
  description: "Check an AI assistant's math on order depth, fees, a shared account and a cash statement. Explore 14 recorded tool calls with no account.",
  canonical: "/lab",
});

export default function LabPage() {
  return (
    <main className={ui.page}>
      <div className={ui.frame}>
        <PageHeader
          icon="lab"
          label="AI lab · MCP tools"
          title="Check the AI’s math."
          description="Replay 14 fictional tool calls. No account or model required."
        >
          <a href="/start.html" download className={ui.download}>
            <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
              <path d="M10 1v11M5 8l5 5 5-5M2 12v5h16v-5" strokeLinejoin="round" />
            </svg>
            Save offline tour
          </a>
        </PageHeader>

        <Lab />

        <section className={ui.learn} id="install" aria-labelledby="run-title">
          <div>
            <span className={ui.label}><Icon name="terminal" size={17} />Python quickstart</span>
            <h2 id="run-title">Run all four checks.</h2>
            <p>Start in an empty folder with Python 3.12. The install downloads the toolkit and its optional MCP tools. The checks run offline and exit.</p>
            <p>No model, API keys or exchange account required. Check <a className={ui.jump} href="#access">server permissions</a> before connecting an AI client.</p>
            <a className={ui.setupLink} href={`${GITHUB_URL}/blob/${PREVIEW}/docs/AI_LAB.md`} target="_blank" rel="noopener noreferrer">
              Connect the lab to your AI <Icon name="northeast" size={15} />
            </a>
          </div>
          <SetupConsole example={{ kind: "lab" }} />
        </section>
        <Access />
        <nav className={ui.links} aria-label="Continue learning">
          <a href="/setup.html">Setup help <Icon name="arrow" size={16} /></a>
          <Link prefetch={false} href="/guide/sample">Estimate AI costs <Icon name="arrow" size={16} /></Link>
          <a href={ORDER_EFFECT_URL}>Try the order lab <Icon name="arrow" size={16} /></a>
        </nav>
      </div>
    </main>
  );
}
