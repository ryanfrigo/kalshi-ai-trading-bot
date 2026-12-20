import PageHeader from "@/components/PageHeader";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL, PREVIEW } from "@/lib/quickstart";
import Starter from "./Starter";
import ui from "./starter.module.css";

export const metadata = pageMetadata({
  canonical: "/tools/bot-starter",
  title: "Build your first bot · A Python practice file",
  description: "Change the order size in a working Python example. Compare two fill assumptions on fictional markets, then save the code and reproduce the results offline.",
});

export default function StarterPage() {
  return <main className={ui.page}>
    <PageHeader icon="code" label="Python starter · Fictional markets"
      title="Build your first bot"
      description="Change one line of Python to test a month of fictional orders. Compare two fill assumptions and run the file without API keys."/>
    <Starter/>
    <section className={ui.notes} aria-labelledby="limits">
      <div>
        <h2 id="limits">What the bot sees</h2>
        <p>It asks to buy YES at the current asking price. It uses that same price as its probability estimate.
          If the ask is 40¢, the forecast is 40%. This gives the bot no forecasting advantage over the ask.</p>
        <p>The simulator generates 30 days of quotes and outcomes. Both runs start with $1,000 of fictional cash.
          Each uses the same decisions and risk limits. Fees are estimates.</p>
      </div>
      <div>
        <h2>Why results differ</h2>
        <p>Ample size assumes there are enough contracts at the asking price. Displayed size caps fills at the whole
          contracts shown there. Missing an order can leave cash available for a later trade at another price.</p>
        <p>Sizes are invented. Neither run models a queue, delays or competing orders. These examples teach mechanics
          and provide no evidence of live returns.</p>
        <a href={GITHUB_URL + "/blob/" + PREVIEW + "/docs/PRACTICE.md"} rel="noreferrer">Read the practice guide ↗</a>
      </div>
    </section>
  </main>;
}
