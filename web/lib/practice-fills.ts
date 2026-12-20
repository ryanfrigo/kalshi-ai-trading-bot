import book from "./practice-fills.json" with { type: "json" };
import { practice } from "./practice";
import { quote } from "./quotes";

function fill(day: number, count: number, price: number, payout: number) {
  const order = quote(price, count, "taker", 0);
  if (!order || !Number.isInteger(order.fee)) throw new Error("Invalid fictional fee");
  return { day, count, price, fee: order.fee, net: count * (payout - price) - order.fee };
}

export function explainFills(seed: number, count: number) {
  const totals = practice(seed, count);
  const run = book.runs.find(row => row.seed === seed && row.count === 10);
  if (!run) throw new RangeError("Choose a built-in practice month");
  const effects = { quantity: 0, price: 0, fees: 0, change: 0, later: 0, repriced: 0, reduced: 0 };
  const rows = run.pairs.map((p, i) => {
    // In these fixed books a smaller request can use the same entry up to
    // the filled size. Check this against all 60 runs when refreshing the site.
    const full = fill(p.day, count, p.price, p.payout);
    const shown = fill(p.shownDay, Math.min(count, p.size), p.shownPrice, p.payout);
    const quantity = shown.count === count ? 0 : (shown.count - count) * (p.payout - full.price);
    const price = shown.count * (full.price - shown.price);
    const fees = full.fee - shown.fee;
    const change = shown.net - full.net;
    effects.quantity += quantity;
    effects.price += price;
    effects.fees += fees;
    effects.change += change;
    if (shown.day > full.day) effects.later++;
    if (shown.price !== full.price) effects.repriced++;
    if (shown.count < count) effects.reduced++;
    return { market: i + 1, payout: p.payout, full, shown, quantity, price, fees, change };
  });
  if (effects.change !== totals.shown.net - totals.full.net ||
      effects.change !== effects.quantity + effects.price + effects.fees) {
    throw new Error("Practice examples disagree");
  }
  return { ...effects, rows };
}

export function fillsCsv(seed: number, count: number) {
  const { rows } = explainFills(seed, count);
  return [
    "source,seed,order_size,market_number,settlement_cents_per_contract," +
    "ample_day,ample_contracts,ample_price_cents,ample_fee_cents,ample_net_cents," +
    "displayed_day,displayed_contracts,displayed_price_cents,displayed_fee_cents,displayed_net_cents," +
    "quantity_effect_cents,price_effect_cents,fee_effect_cents,net_change_cents",
    ...rows.map(({ market, payout, full: a, shown: b, quantity, price, fees, change }) =>
      ["fictional", seed, count, market, payout, a.day, a.count, a.price, a.fee, a.net,
        b.day, b.count, b.price, b.fee, b.net, quantity, price, fees, change].join(",")),
  ].join("\r\n") + "\r\n";
}
