import { DEPTH_URL, GITHUB_URL, DISCUSSIONS_URL, ORDER_EFFECT_URL, DOCS_URL } from "@/lib/site";
import { Icon, Mark } from "./Icon";
import ui from "./chrome.module.css";

export default function Footer() {
  return (
    <footer className={ui.footer}>
      <div className={ui.footerWrap}>
        <div className={ui.groups}>
          <div className={ui.about}>
            <a className={ui.wordmark} href="/"><Mark />KalshiBot</a>
            <p>Open-source tools for testing prediction market strategies.</p>
          </div>
          <div>
            <h2>Tools</h2>
            <a href="/tools/bot-starter">Bot starter</a>
            <a href="/tools/kalshi-fee-calculator">Fee calculator</a>
            <a href="/tools/kalshi-edge-calculator">Edge calculator</a>
            <a href="/tools/forecast-lab">Forecast lab</a>
            <a href="/tools/win-rate-lab">Win rate lab</a>
            <a href={DEPTH_URL}>Order book</a>
            <a href={ORDER_EFFECT_URL}>Order lab</a>
            <a href="/lab">AI lab</a>
          </div>
          <div>
            <h2>Learn</h2>
            <a href="/start.html">Offline tour</a>
            <a href="/guide">Operator workbook</a>
            <a href="/guide/sample">Free Chapter 1</a>
            <a href="/guide/sample#bill">AI cost check</a>
            <a href="/playbook.html">Operator&apos;s Playbook</a>
            <a href="/reference/statement">Quarterly statement</a>
            <a href="/reference/kalshi-fields">Kalshi API field map</a>
            <a href="/lab#access">AI permissions</a>
          </div>
          <div>
            <h2>Project</h2>
            <a href="/replay#how-it-works">Get started</a>
            <a href="/setup.html">Setup help</a>
            <a href="/reference/checkup">Checkup guide</a>
            <a href="/reference/restart">Crash test</a>
            <a href="/reference/journals">Compare journals</a>
            <a href={DOCS_URL}>Docs <Icon name="northeast" size={13}/></a>
            <a href={GITHUB_URL}>GitHub <Icon name="northeast" size={13}/></a>
            <a href={DISCUSSIONS_URL}>Discussions <Icon name="northeast" size={13}/></a>
          </div>
        </div>
        <div className={ui.legal}>
          <p>This independent project is unaffiliated with Kalshi. The examples are educational.
            Trading involves risk of loss. Simulations cannot guarantee future returns.</p>
          <a href={GITHUB_URL + "/blob/main/LICENSE"}>MIT license <Icon name="northeast" size={14}/></a>
        </div>
      </div>
    </footer>
  );
}
