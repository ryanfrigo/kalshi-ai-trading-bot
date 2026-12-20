import { useEffect, useRef, useState } from "react";
import { money } from "@/lib/quotes";
import type { Rule, Row } from "@/lib/workbench";
import { Icon } from "./Icon";
import ui from "./workbench.module.css";

const reasons = { limit: "Over limit", empty: "No depth", partial: "Partial", filled: "Filled", edge: "Below edge" };
const perPage = 6;

function why(r: Row, rule: Rule) {
  const side = r.side.toUpperCase();
  const picked = r.forecast === null ? "" : "Forecast " + r.forecast + "% YES. ";
  const moved = rule.move ? "The " + r.ask + "¢ ask rose to " + r.price + "¢. " : "";
  const charge = r.cost ? " The forecast cost " + r.cost + "¢." : "";
  if (r.reason === "limit") return picked + moved + side + " at " + r.price + "¢ exceeds the " + rule.limit + "¢ limit." + charge;
  if (r.reason === "empty") return picked + "No whole " + side + " contracts were available at this ask." + charge;
  if (r.reason === "edge") return picked + moved + "Expected gain on " + side + " at " + r.price + "¢ fell below " + rule.min_edge + "¢ per contract after fees." + charge;
  const payout = (r.side === "yes") === r.yes ? 100 * r.filled : 0;
  const cap = r.reason === "partial" ? "Only " + r.depth + " of " + rule.size + " contracts were available. " : "";
  return picked + moved + cap + money(payout) + " payout − " + money(r.filled*r.price) + " entry − " + money(r.fee) +
    " fee" + (r.cost ? " − " + money(r.cost) + " forecast" : "") + " = " + money(r.net) + ".";
}

function Comparison({current, rule, other, pinned}: {current: Row; rule: Rule; other: Row; pinned: Rule}) {
  const gap = current.net - other.net;
  return <>
    <div className={ui.gap}>
      <span>Market {current.market} · Settled {current.yes ? "YES" : "NO"}</span>
      <strong>Net difference {gap > 0 ? "+" : ""}{money(gap)}</strong>
    </div>
    <dl className={ui.pair}>
      {([["Current", current, rule], ["Baseline", other, pinned]] as const).map(([label, row, plan]) =>
        <div key={label}>
          <dt>{label} · {row.filled ? row.filled + " " + row.side.toUpperCase() + " at " + row.price + "¢" : "Skipped"}</dt>
          <dd>{why(row, plan)}</dd>
        </div>
      )}
    </dl>
  </>;
}

export default function DecisionTable({rows, rule, pinned, baseline, initialMarket, backLabel, returnToTest, download}: {
  rows: Row[]; rule: Rule; pinned: Rule | null; baseline: Row[] | null; backLabel: string; initialMarket: number; returnToTest?: () => void; download: () => void;
}) {
  const [filter, setFilter] = useState("All");
  const [page, setPage] = useState(initialMarket ? Math.floor((initialMarket-1) / perPage) : 0);
  const [expanded, setExpanded] = useState<number | null>(initialMarket || null);
  const target = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (initialMarket && target.current) {
      target.current.focus({ preventScroll: true });
      target.current.scrollIntoView({ block: "center" });
    }
  }, [initialMarket]);
  const list = rows.filter(row => filter === "All" || (filter === "Trades") === (row.filled > 0));
  const first = page * perPage;
  const visible = list.slice(first,first+perPage);
  const forecast = rule.method === "forecast";
  return <section className={ui.ledger} aria-label="Decision log">
    <div className={ui.ledgerTitle}>
      <h2>Decision log</h2>
      <div className={ui.filters} role="group" aria-label="Filter decisions">
        {["All","Trades","Skipped"].map(name => <button type="button" key={name}
          onClick={() => { setPage(0); setFilter(name); setExpanded(null); }}
          aria-pressed={name === filter}>{name}</button>)}
      </div>
      <button type="button" className={ui.csv} onClick={download}><Icon name="download" size={16}/> Full CSV</button>
    </div>
    <table>
      <thead><tr>
        <th>Market</th><th>Side</th>{forecast && <th className={ui.more}>P(YES)</th>}
        <th>Ask</th><th className={ui.more}>Filled</th><th>Decision</th>
        <th className={ui.more}>Costs</th><th className={ui.more}>Settled</th><th>Net P&amp;L</th><th><span className="sr-only">Details</span></th>
      </tr></thead>
      {visible.map(r => <tbody key={r.market} data-open={expanded === r.market}>
        <tr onClick={() => setExpanded(old => old === r.market ? null : r.market)}>
          <th scope="row"><button type="button" aria-expanded={expanded === r.market}
            ref={r.market === initialMarket ? target : null} aria-label={"Explain market " + r.market}>
            <span className={ui.more}>SIM-</span>{String(r.market).padStart(2,"0")}
          </button></th>
          <td>{r.side.toUpperCase()}</td>{forecast && <td className={ui.more}>{r.forecast}%</td>}
          <td>{r.ask}¢</td><td className={ui.more}>{r.filled} / {rule.size}</td>
          <td><span className={ui.reason} data-filled={!!r.filled}>{reasons[r.reason]}</span></td>
          <td className={ui.more}>{money(r.fee+r.cost)}</td><td className={ui.more}>{r.yes ? "YES" : "NO"}</td>
          <td className={ui.net} data-sign={Math.sign(r.net)}>{r.net > 0 ? "+" : ""}{money(r.net)}</td>
          <td><Icon name="down" size={14}/></td>
        </tr>
        {expanded === r.market && <tr className={ui.detail}>
          <td colSpan={forecast ? 10 : 9}>
            {baseline && pinned
              ? <Comparison current={r} rule={rule} other={baseline[r.market - 1]} pinned={pinned}/>
              : <><span className={ui.mobileOnly}>{r.filled} / {rule.size} filled · Settled {r.yes ? "YES" : "NO"}. </span>
                {why(r, rule)}</>}
            {returnToTest && r.market === initialMarket &&
              <button type="button" className={ui.backToTest} onClick={returnToTest}>{backLabel}</button>}
          </td>
        </tr>}
      </tbody>)}
    </table>
    {!visible.length && <p className={ui.empty}>{filter === "Trades" ? "No fills. Try a higher limit or a smaller price move." : "No markets were skipped."}</p>}
    <div className={ui.pagination}>
      <span role="status">{visible.length ? (first + 1) + "–" + (first + visible.length) + " of " + list.length : "0 decisions"}</span>
      <button type="button" disabled={page===0} onClick={() => setPage(page-1)}>Previous</button>
      <button type="button" disabled={first+perPage>=list.length} onClick={() => setPage(page+1)}>Next</button>
    </div>
  </section>;
}
