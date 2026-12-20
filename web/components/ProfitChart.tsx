import { useId, useState } from "react";
import { money } from "@/lib/quotes";
import { run, totals, type Rule, type Row } from "@/lib/workbench";
import { Icon } from "./Icon";
import ui from "./workbench.module.css";

const signed = (n: number) => (n > 0 ? "+" : "") + money(n);

function curves(rows: Row[]) {
  const net = [0], gross = [0];
  let costs = 0;
  for (const row of rows) {
    costs += row.cost + row.fee;
    net.push(row.total);
    gross.push(row.total + costs);
  }
  const low = Math.min(...net), high = Math.max(...gross);
  const base = 10 ** Math.floor(Math.log10(Math.max(1, (high - low) / 4)));
  const steps = [1, 2, 2.5, 5, 10, 20, 25, 50].map(i => Math.ceil(i * base));
  const step = steps.find(n => Math.ceil(high / n) - Math.floor(low / n) <= 4) ?? steps.at(-1)!;
  const min = high === low ? -2 : Math.floor(low / step);
  const pad = 4 - (Math.ceil(high / step) - min);
  const bottom = high === low ? -2 * step : (min - Math.floor(pad / 2)) * step;
  const ticks = Array.from({ length: 5 }, (_, i) => bottom + step * i);
  const y = (v: number) => 100 - (v - bottom) / (4 * step) * 100;
  const x = (i: number) => 100 * i / rows.length;
  const line = (values: number[]) => "M" + values.map((v,i) => x(i).toFixed(3) + " " + y(v).toFixed(3)).join("L");
  return { net, gross, x, y, ticks, line };
}

export function ProfitChart({rows, stats, rule}: {rows: Row[]; stats: ReturnType<typeof totals>; rule: Rule}) {
  const id = useId();
  const [index, inspect] = useState<number | null>(null);
  const {net, gross, x, y, ticks, line} = curves(rows);
  const i = index ?? rows.length;
  const label = i === 0 ? "Start" : "Market " + i;
  const selected = index === null || i === 0 ? null : rows[i - 1];
  const costs = stats.fees + stats.cost;
  return <div className={ui.performance}>
    <div className={ui.summary} role="status" aria-atomic="true">
      <div>
        <p>Net P&amp;L {index !== null && <span>· {label}</span>}</p>
        <strong>{signed(net[i])}</strong>
      </div>
      <div className={ui.legend}>
        <span>After costs</span><span>Before costs</span>
      </div>
    </div>
    <div className={ui.chart}>
      <div className={ui.plot}>
        {ticks.map(value => <div key={value} style={{top: y(value)+"%"}} className={ui.grid} data-zero={value===0}>
          <span>{money(value).replace(".00", "")}</span>
        </div>)}
        <svg viewBox="0 0 100 100" aria-hidden="true" preserveAspectRatio="none">
          <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#ff6722" stopOpacity=".17"/>
            <stop offset="100%" stopColor="#ff6722" stopOpacity=".008"/>
          </linearGradient></defs>
          <path d={line(net) + " V100 H0 Z"} fill={"url(#"+id+")"}/>
          <path d={line(gross)} stroke="#93948d" strokeDasharray="4 4" strokeWidth="1.5" strokeLinejoin="round" vectorEffect="non-scaling-stroke" fill="none"/>
          <path d={line(net)} stroke="var(--poppy)" strokeWidth="2.35" strokeLinejoin="round" vectorEffect="non-scaling-stroke" fill="none"/>
        </svg>
        {[0,12,24,36,48].map(n => <span className={ui.tick} key={n} style={{left:x(n)+"%"}}>{n || "Start"}</span>)}
        <i className={ui.dot} style={{left:x(i)+"%",top:y(net[i])+"%"}}/>
        {index !== null && <div className={ui.line} style={{left:x(i)+"%"}}>
          <div className={ui.tooltip} style={{transform:"translateX(-"+x(i)+"%)"}}>
            <b>{label}</b>
            {selected && <span>{selected.filled ? selected.filled + " " + selected.side.toUpperCase() + " at " + selected.price + "¢" : "Skipped"} · {signed(selected.net)}</span>}
            <span>Before costs {signed(gross[i])}</span>
          </div>
        </div>}
        <input type="range" min="0" max={rows.length} value={i}
          aria-label="Inspect cumulative profit by market" aria-valuetext={label + ", " + signed(net[i]) + " after costs"}
          onChange={event => inspect(event.target.valueAsNumber)} onBlur={() => inspect(null)}
          onKeyDown={e => { if (e.key === "Escape") inspect(null); }}
          onPointerLeave={e => { if (e.pointerType === "mouse") inspect(null); }}
          onPointerMove={event => {
            if (event.pointerType !== "mouse") return;
            const rect = event.currentTarget.getBoundingClientRect();
            inspect(Math.round(rows.length * Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width))));
          }}/>
      </div>
    </div>
    <dl className={ui.metrics}>
      <div><dt>Before costs</dt><dd>{signed(stats.gross)}</dd></div>
      <div><dt>{rule.method === "forecast" ? "Fees + forecasts" : "Trading fees"}</dt><dd>{money(costs)}</dd></div>
      <div><dt>Markets traded</dt><dd>{stats.fills} <small>/ {rows.length}</small></dd></div>
      <div><dt>Max drawdown</dt><dd>{money(stats.drawdown)}</dd></div>
    </dl>
    {rule.method === "forecast" && <p className={ui.breakdown}>{money(stats.fees)} in trading fees + {money(stats.cost)} for {rows.length} simulated forecast requests.</p>}
  </div>;
}

export function SampleComparison({rule, select}: {rule: Rule; select: (n: number) => void}) {
  const all = [1,2,3,4,5,6].map(sample => ({sample, ...totals(run({...rule,sample}))}));
  const max = Math.max(1, ...all.map(item => Math.abs(item.net)));
  return <div className={ui.comparison}>
    <p>Same rule, six sets of 48 fictional markets. Select a sample to inspect its trades.</p>
    <div className={ui.sampleLabels}><span>Sample</span><span>Traded</span><span>Net P&amp;L</span></div>
    {all.map(r => <button key={r.sample} type="button" onClick={() => select(r.sample)} aria-current={r.sample === rule.sample}>
      <span>Sample {r.sample}</span><span>{r.fills} / 48</span>
      <span className={ui.bars} aria-hidden="true"><i data-loss={r.net < 0} style={{width: Math.abs(r.net)/max*50+"%"}}/></span>
      <span>{signed(r.net)}</span><Icon name="arrow" size={15}/>
    </button>)}
  </div>;
}
