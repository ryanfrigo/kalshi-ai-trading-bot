import { evaluate, money, quote } from "@/lib/quotes";
import { Icon } from "./Icon";
import ui from "./home.module.css";

const order = quote(40, 10, "taker", 0)!;
const forecast = 48;
const base = evaluate(order, forecast, 100_000)!;
const stress = evaluate(order, forecast - 10, 100_000)!;
const y = (cents: number) => 92 - cents;
const left = 15;
const right = 365;
const zeroX = left + (right - left) * base.ev / (base.ev - stress.ev);

export default function ForecastExample({ drop, onChange }: { drop: number; onChange: (value: number) => void }) {
  const result = evaluate(order, forecast - drop, 100_000)!;
  const x = left + (right - left) * drop / 10;

  return (
    <section className={ui.panel} aria-label="Hypothetical forecast">
      <div className={ui.top}>
        <h2>How much room for error?</h2>
      </div>
      <p>10 contracts at 40¢ · 17¢ estimated fee</p>
      <div className={ui.figures} aria-live="polite">
        <div>Forecast<strong>{result.probability}%</strong></div>
        <div>Expected value<strong data-loss={result.ev < 0}>{money(result.ev)}</strong></div>
      </div>
      <svg aria-hidden="true" viewBox="0 0 380 161" fill="none" className={ui.chart}>
        <path d={`M${left} ${y(base.ev)}L${zeroX} 92H${left}Z`} fill="#d8f4e9" />
        <path d={`M${zeroX} 92L${right} ${y(stress.ev)}V92Z`} fill="#ffdbce" />
        <path d="M15 92H365" stroke="#757970" strokeDasharray="3 4" />
        <path d={`M${left} ${y(base.ev)}L${zeroX} 92`} stroke="#087550" strokeWidth="3" />
        <path d={`M${zeroX} 92L${right} ${y(stress.ev)}`} stroke="#e04912" strokeWidth="3" />
        <path d={`M${x} ${y(result.ev)}V135`} stroke="#2e302a" strokeDasharray="3 3" />
        <circle cx={x} cy={y(result.ev)} r="6" fill="#222422" stroke="white" strokeWidth="2" />
        <g fontSize="12" fontFamily="Geist Mono,monospace" fill="#4a4a42">
          <text x="15" y="16">{money(base.ev)}</text>
          <text x="365" y="84" textAnchor="end">Break-even</text>
          <text x="15" y="155">48% forecast</text>
          <text x="365" y="155" textAnchor="end">38% forecast</text>
        </g>
      </svg>
      <div className={ui.control}>
        <label htmlFor="forecast-error">Forecast error</label>
        <output htmlFor="forecast-error">{drop} {drop === 1 ? "point" : "points"}</output>
      </div>
      <input id="forecast-error" type="range" min="0" max="10" step="1" value={drop}
        aria-valuetext={drop + " percentage points"} onChange={event => onChange(Number(event.target.value))} />
      <p className={ui.foot}>Break-even is {order.breakEven.toFixed(2)}%. A losing trade costs {money(order.total)}.</p>
      <a className={ui.score} href="/tools/forecast-lab">Score a forecast <Icon name="arrow" size={16}/></a>
    </section>
  );
}
