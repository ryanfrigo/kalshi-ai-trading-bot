import { useState } from "react";
import { money } from "@/lib/quotes";
import { stressTest, type Rule } from "@/lib/workbench";
import ui from "./stress.module.css";

const signed = (n: number) => (n > 0 ? "+" : "") + money(n);

export default function StressTest({ rule, pinned, inspect }: {
  rule: Rule; pinned: Rule | null; inspect: (market: number, bar: HTMLButtonElement) => void;
}) {
  const { earlier, later, scenarios, skipped } = stressTest(rule, pinned);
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
        <th scope="row">{row.extra ? "+" + row.extra + "¢" : "None"}</th>
        {row.reference !== null ? <>
          <td className={ui.wide}>{signed(row.net)}</td><td className={ui.wide}>{signed(row.reference)}</td>
        </> : <td>{row.fills}</td>}
        <td>{signed(row.delta ?? row.net)}</td>
        <td>{signed(row.deltaWithoutBest ?? row.withoutBest)}</td>
      </tr>)}</tbody>
    </table>
    {skipped.length > 0 && <p className={ui.note}>Skipped {skipped.map(n => "+" + n + "¢").join(" and ")}.
      The total move would exceed 10¢.</p>}
    <p className={ui.note}>
      {later.reference !== null && <span className={ui.compact}>Last 12 · rule {signed(later.net)}, baseline {signed(later.reference)}. </span>}
      Each row replays the last 12 markets. “Excl. best” removes the {pinned ? "largest positive gap" : "largest gain"} in that row.
    </p>
  </div>;
}
