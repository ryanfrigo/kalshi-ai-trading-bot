import { money, type Quote } from "@/lib/quotes";
import ui from "../calculator.module.css";

export default function FeeCalculator({ q }: { q: Quote }) {
  const added = q.extra * q.contracts;
  return (
    <>
      <div className={ui.kicker}>Break-even probability</div>
      <div className={ui.hero}>{q.breakEven.toFixed(2)}%</div>
      <div className={ui.scale} aria-hidden="true">
        <i style={{ width: q.price + "%" }} />
        <b style={{ width: Math.min(100 - q.price, q.breakEven - q.price) + "%" }} />
      </div>
      <div className={ui.row}>
        <span>{q.price}¢ entry</span>
        <span>+{(q.breakEven - q.price).toFixed(2)} pts in costs</span>
      </div>
      <dl className={ui.stats}>
        <div><dt>Contract cost</dt><dd>{money(q.principal)}</dd></div>
        <div><dt>Estimated fee</dt><dd>{money(q.fee)}</dd></div>
        <div><dt>Extra cost</dt><dd>{money(added)}</dd></div>
        <div><dt>Total at risk</dt><dd>{money(q.total)}</dd></div>
        <div><dt>Profit if right</dt><dd>{money(q.profit)}</dd></div>
        <div><dt>Loss if wrong</dt><dd>{money(-q.total)}</dd></div>
      </dl>
    </>
  );
}
