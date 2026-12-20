import { useState } from "react";
import { money } from "@/lib/quotes";
import { stressTest, type PriceImpact, type Rule } from "@/lib/workbench";
import { Icon } from "./Icon";
import ui from "./stress.module.css";

const signed = (n: number) => (n > 0 ? "+" : "") + money(n);

type Inspect = (market: number, source: HTMLButtonElement) => void;

function Change({ extra, rule, baseline, inspect, id }: {
  extra: number; rule: PriceImpact; baseline: PriceImpact | null; inspect: Inspect; id: string;
}) {
  const entries = baseline ? [rule, baseline] : [rule];
  const markets = [...new Set(entries.flatMap(s => s.missed.map(fill => fill.market)))].sort((a, b) => a - b);
  const change = rule.net - (baseline?.net ?? 0);
  return <section className={ui.change} id={id} tabIndex={-1} aria-labelledby={id + "-heading"}>
    <h3 id={id + "-heading"}>
      <span>{baseline ? "Gap" : "Net"} change at +{extra}¢</span>
      <strong>{signed(change)}</strong>
    </h3>
    <table aria-label="Compared with no extra move">
      <thead><tr>
        <th scope="col">vs. no extra move</th><th scope="col">Rule</th>
        {baseline && <th scope="col">Baseline</th>}
      </tr></thead>
      <tbody>
        <tr><th scope="row">Contracts</th>
          {entries.map((s, i) => <td key={i}>{s.kept + s.removed} → {s.kept}</td>)}</tr>
        <tr><th scope="row">Higher prices</th>
          {entries.map((s, i) => <td key={i}>{signed(s.price)}</td>)}</tr>
        <tr><th scope="row">Skipped fills</th>
          {entries.map((s, i) => <td key={i}>{signed(s.skipped)}</td>)}</tr>
        <tr><th scope="row">Trading fees</th>
          {entries.map((s, i) => <td key={i}>{signed(s.fees)}</td>)}</tr>
        {baseline && <tr><th scope="row">Net change</th>
          {entries.map((s, i) => <td key={i}>{signed(s.net)}</td>)}</tr>}
      </tbody>
    </table>
    {markets.length > 0 && <div className={ui.fills}>
      {markets.map(market => <div key={market} className={ui.missed}>
        <button type="button" onClick={e => inspect(market, e.currentTarget)}
          aria-label={`Open original decision for market ${market}`}>
          Market {market} <Icon name="arrow" size={14}/>
        </button>
        {entries.map((s, i) => {
          const fill = s.missed.find(item => item.market === market);
          if (!fill) return null;
          return <p key={i}>{baseline && (i ? "Baseline · " : "Rule · ")}
            {fill.count} {fill.side.toUpperCase()} at {fill.original}¢ {fill.won ? "won" : "lost"}. At {fill.revised}¢,{" "}
            {fill.reason === "limit" ? "the price exceeded the limit." : "the edge fell below the minimum."}</p>;
        })}
      </div>)}
    </div>}
  </section>;
}

export default function StressTest({ rule, pinned, inspect, expanded, expand }: {
  rule: Rule; pinned: Rule | null; inspect: Inspect;
  expanded: number; expand: (extra: number) => void;
}) {
  const { earlier, later, scenarios, skipped } = stressTest(rule, pinned);
  const detailsId = "price-impact";
  const impact = scenarios.find(row => row.extra === expanded)?.impact;
  const [hover, setHover] = useState<number | null>(null);
  const best = pinned ? later.bestDeltaMarket : later.bestMarket;
  const values = later.contributions.map(r => r.delta ?? r.net);
  const max = Math.max(1, ...values.map(Math.abs));
  const highlighted = hover ?? best;
  const selected = later.contributions.find(row => row.market === highlighted);

  return <div className={ui.panel}>
    <div className={ui.summary} role="status" aria-atomic="true">
      <div>
        <p>Last 12 · {pinned ? "rule minus baseline" : "net P&L"}</p>
        <strong>{signed(later.delta ?? later.net)}</strong>
      </div>
      <div className={ui.prior}>
        <p>First 36{pinned && " · gap"}</p>
        <span>{signed(earlier.delta ?? earlier.net)}</span>
      </div>
    </div>
    <div className={ui.plot} role="group" aria-label="Open a market in the decision log"
      onMouseLeave={() => setHover(null)}>
      {later.contributions.map(({market}, i) => {
        const amount = values[i];
        return <button type="button" key={market}
          aria-label={`Market ${market}, ${signed(amount)}${pinned ? " versus baseline" : ""}. Open decision`}
          onFocus={() => setHover(market)} onBlur={() => setHover(null)}
          onMouseEnter={() => setHover(market)} onClick={e => inspect(market, e.currentTarget)}
          onKeyDown={e => {
            const next = e.key === "ArrowRight" ? e.currentTarget.nextElementSibling :
              e.key === "ArrowLeft" ? e.currentTarget.previousElementSibling : null;
            if (next instanceof HTMLButtonElement) { e.preventDefault(); next.focus(); }
          }}
          data-best={market === best} data-active={market === highlighted}>
          <span>
            <i data-sign={Math.sign(amount)} style={{ height: Math.abs(amount) / max * 47 + "%" }}/>
          </span>
          {market}
        </button>;
      })}
    </div>
    <p className={ui.caption}>
      {selected ? <>Market {selected.market} <b>{signed(selected.delta ?? selected.net)}</b>
        {highlighted === best && (pinned ? " · Largest advantage" : " · Best market")}</> :
        <>No positive {pinned ? "gap" : "gain"} to remove</>}
      <span>Select a bar to see the decision.</span>
    </p>
    <table className={ui.table} aria-label="Worse entry prices on the final 12 markets">
      <thead><tr>
        <th scope="col">Extra move</th>
        {pinned ? <><th className={ui.wide} scope="col">Rule</th><th className={ui.wide} scope="col">Baseline</th></> :
          <th scope="col">Trades</th>}
        <th scope="col">{pinned ? "Gap" : "Net P&L"}</th>
        <th scope="col">Excl. best</th>
      </tr></thead>
      <tbody>{scenarios.map(row => <tr key={row.extra}>
        <th scope="row">{row.extra ?
          <button type="button" className={ui.move} aria-expanded={expanded === row.extra}
            aria-label={`Explain +${row.extra}¢ move`}
            aria-controls={expanded === row.extra ? detailsId : undefined}
            onClick={() => expand(row.extra === expanded ? 0 : row.extra)}>
            +{row.extra}¢ <Icon name="down" size={14}/>
          </button> : "None"}</th>
        {row.reference !== null ? <>
          <td className={ui.wide}>{signed(row.net)}</td><td className={ui.wide}>{signed(row.reference)}</td>
        </> : <td>{row.fills}</td>}
        <td>{signed(row.delta ?? row.net)}</td>
        <td>{signed(row.deltaWithoutBest ?? row.withoutBest)}</td>
      </tr>)}</tbody>
    </table>
    {impact && <Change id={detailsId} extra={expanded} rule={impact.rule}
      baseline={impact.baseline} inspect={inspect}/>}
    {skipped.length > 0 && <p className={ui.note}>Skipped {skipped.map(n => "+" + n + "¢").join(" and ")}.
      The total move would exceed 10¢.</p>}
    <p className={ui.note}>
      {later.reference !== null && <span className={ui.compact}>Last 12 · rule {signed(later.net)}, baseline {signed(later.reference)}. </span>}
      Each row replays the last 12 fictional markets. “Excl. best” removes the {pinned ? "largest positive gap" : "largest gain"} in that row.
    </p>
  </div>;
}
