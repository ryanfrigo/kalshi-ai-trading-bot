import { money, points, type Estimate, type Quote } from "@/lib/quotes";
import ui from "../calculator.module.css";

export default function EdgeCalculator({ q, estimate: r }: { q: Quote; estimate: Estimate }) {
  const scale = Math.max(...r.scenarios.map(s => Math.abs(s.ev)), 0.001);
  return (
    <>
      <div className={ui.kicker}>Expected value after costs</div>
      <div className={ui.hero}>{money(r.ev)}</div>
      <p>{points(r.netPoints)}¢ per contract · {q.breakEven.toFixed(2)}% to break even</p>
      <dl className={ui.stats}>
        <div><dt>Estimated fee</dt><dd>{money(q.fee)}</dd></div>
        <div><dt>Total at risk</dt><dd>{money(q.total)}</dd></div>
        <div><dt>Gross difference</dt><dd>{r.grossPoints.toFixed(2)} pts</dd></div>
        <div><dt>Net difference</dt><dd>{points(r.netPoints)} pts</dd></div>
      </dl>
      <h3>What if the estimate is high?</h3>
      {r.scenarios.map((s, i) => (
        <div key={i} className={ui.case}>
          <span>{Number(s.probability.toFixed(2))}%</span>
          <div aria-hidden="true">
            <i data-loss={s.ev < 0} style={{ width: Math.abs(s.ev) / scale * 50 + "%" }} />
          </div>
          <strong>{money(s.ev)}</strong>
        </div>
      ))}
      <p className={ui.size}>Quarter-Kelly example · {r.quarter > 0 && r.quarter * 100 < 0.01 ? "<0.01" : (r.quarter * 100).toFixed(2)}% of sample bankroll
        {" "}({money(r.stake)}). This assumes your forecast is accurate.</p>
      {r.overBudget ? <p className={ui.warning}>The total cost exceeds the sample bankroll.</p> : null}
    </>
  );
}
