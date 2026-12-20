import { Icon } from "@/components/Icon";
import PageHeader from "@/components/PageHeader";
import { pageMetadata } from "@/lib/metadata";
import { GITHUB_URL, PREVIEW } from "@/lib/quickstart";
import Forecast from "./Forecast";
import Timing from "./Timing";
import ui from "./forecast.module.css";

export const metadata = pageMetadata({
  canonical: "/tools/forecast-lab",
  title: "Forecast lab · Compare Brier scores by fill and event",
  description: "Score a model by fill and by event. Change the delay of a forecast, inspect what could fill and replay the fictional requests in Python.",
});

export default function ForecastPage() {
  return <main className={ui.page}>
    <PageHeader icon="bars" label="Forecast lab · Fictional markets"
      title="Did the model beat the price?"
      description="The ferry was on time. The train was late. Every YES fill cost 50¢. See what changes when each event counts once."/>
    <Forecast/>
    <section className={ui.notes} aria-labelledby="meaning">
      <div>
        <h2 id="meaning">What counts as one prediction?</h2>
        <p>Count fills to describe the records in this sample. To give each event equal weight,
          average the errors within each event first. Buying the ferry five times still tells you about one arrival.</p>
        <p>These two outcomes are too few to establish a reliable advantage. Changing the forecast after
          seeing the results is a demonstration. Test a fixed model on later events and track fees, execution
          and profit separately.</p>
      </div>
      <div className={ui.links}>
        <a href="#timing">Test response time <Icon name="down"/></a>
        <a href="/tools/win-rate-lab">Test a 90% win rate <Icon name="arrow"/></a>
        <a href="/guide/sample#evaluation">Check what AI costs <Icon name="arrow"/></a>
        <a href={GITHUB_URL + "/blob/" + PREVIEW + "/tests/test_strategy_review.py#L74-L81"}
          target="_blank" rel="noopener noreferrer">Original Python example <Icon name="northeast"/></a>
      </div>
    </section>
    <Timing/>
  </main>;
}
