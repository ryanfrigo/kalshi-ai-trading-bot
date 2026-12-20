import { Icon } from "@/components/Icon";
import PageHeader from "@/components/PageHeader";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL, PREVIEW } from "@/lib/quickstart";
import files from "@/lib/quarter-files.json";
import Statement from "./Statement";
import ui from "./statement.module.css";

export const metadata = pageMetadata({
  canonical: "/reference/statement",
  title: "Quarterly statement · Follow cash and returns",
  description: "Separate transfers from profit in a fictional quarter. Try missing and conflicting records, then reproduce all three checks in Python.",
});

export default function StatementPage() {
  return (
    <main className={ui.page}>
      <PageHeader icon="bars" label="Account review · Fictional example"
        title="What did the account earn?"
        description="Trace three months of cash flows. Then see what one missing file changes."/>
      <Statement />
      <section className={ui.notes} aria-labelledby="limits">
        <div>
          <h2 id="limits">What the receipts prove</h2>
          <p>The supplied fill pages agree with the activity in the matched example.
            They can’t establish that every page was supplied, that the marks were executable
            or that a bot owned any position.</p>
          <p>The sample ZIP includes both ledger versions and three sets of receipts. Compare the
            February files, then check which request changed in March. The page never reads your files.</p>
        </div>
        <div className={ui.links}>
          <a download="kalshibot-fictional-records-q1-2032.zip" href={"data:application/zip;base64," + files.archive}>
            Sample records <code>ZIP</code><Icon name="download"/>
          </a>
          <a href="/reference/revisions">See a price correction <Icon name="arrow"/></a>
          <a href="/reference/journals">Compare two journals <Icon name="arrow"/></a>
          <a href="/investigation.html">Trace a manual fill <Icon name="arrow"/></a>
          <a href={GITHUB_URL + "/blob/" + PREVIEW + "/kalshi_toolbox/agent/months.py"}
            target="_blank" rel="noopener noreferrer">Python source <code>{PREVIEW.slice(0,8)}</code><Icon name="northeast"/></a>
        </div>
      </section>
    </main>
  );
}
