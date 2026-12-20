import PageHeader from "@/components/PageHeader";
import { Icon } from "@/components/Icon";
import { filename, pythonFile, revisions } from "@/lib/contribute";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL } from "@/lib/site";
import Workshop from "./Workshop";
import ui from "./workshop.module.css";

export const metadata = pageMetadata({
  canonical: "/contribute",
  title: "Catch a bad quote · KalshiBot contributor exercise",
  description: "Review four fictional replies and reproduce an order book bug with Python and two copies of the open-source toolkit.",
});

export default function Contribute() {
  return (
    <main className={ui.page}>
      <PageHeader icon="code" label="Contributor workshop" title="Catch a bad quote."
        description="Four replies show the same bids. Which one can your bot use?">
        <a className={ui.link} href={GITHUB_URL + "/commit/" + revisions.after} target="_blank" rel="noopener noreferrer">
          Review the fix <Icon name="northeast" size={15}/>
        </a>
      </PageHeader>

      <Workshop />

      <section className={ui.local} id="run" aria-labelledby="local-title">
        <div className={ui.help}>
          <p className={ui.label}><Icon name="terminal" size={16}/> Python 3.12 or 3.13</p>
          <h2 id="local-title">Run it locally.</h2>
          <p>Use two clean source folders. These historical snapshots are for the exercise only. You can run the checks offline once you have the files.</p>
          <p>Open and review the code first. No package install, keys, exchange connection or real account data required.</p>
          <details className={ui.source}>
            <summary>Inspect the Python file <Icon name="down" size={16}/></summary>
            <pre role="region" tabIndex={0} aria-label={filename}><code>{pythonFile}</code></pre>
          </details>
        </div>
        <ol className={ui.steps}>
          <li>
            <h3>Get the source from GitHub</h3>
            <p>Unzip each archive separately.</p>
            <div className={ui.archives}>
              {(["before","after"] as const).map(key => (
                <a href={GITHUB_URL + "/archive/" + revisions[key] + ".zip"} key={key}
                   target="_blank" rel="noopener noreferrer">
                  {key === "before" ? "Before" : "After"} <code>{revisions[key].slice(0,8)}</code>
                  <Icon name="northeast" size={14}/>
                </a>
              ))}
            </div>
          </li>
          <li>
            <h3>Copy the test into each folder</h3>
            <p>Put <code>{filename}</code> beside <code>pyproject.toml</code> in both copies.</p>
          </li>
          <li>
            <h3>Run once in each folder</h3>
            <div className={ui.commands}>
              <span>macOS / Linux</span><code>python3.12 -E -s -S -B {filename}</code>
              <span>Windows</span><code>py -3.12 -E -s -S -B {filename}</code>
            </div>
            <p>Use 3.13 in place of 3.12 if needed. Expect three failures before the fix and four passes after it.</p>
          </li>
        </ol>
      </section>

      <aside className={ui.next} aria-labelledby="next-title">
        <div>
          <h2 id="next-title">Try a fifth case.</h2>
          <p>Move the failed reply’s <code>success</code> flag up one level. Keep the original tests. Can you catch the same problem on the outer response?</p>
          <p>This bug already has a fix. For new issues, start with fictional data and a test that fails. Keep logs, account details and credentials private.</p>
        </div>
        <a className={ui.link} href={GITHUB_URL + "/blob/" + revisions.after + "/CONTRIBUTING.md"}
           target="_blank" rel="noopener noreferrer">Contributor guide <Icon name="northeast" size={15}/></a>
      </aside>
    </main>
  );
}
