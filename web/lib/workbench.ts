import bundle from "./workbench-source.json" with { type: "json" };

const bounds = { limit: [1,99], size: [1,20], min_edge: [1,20], cost: [0,100], move: [0,10], sample: [1,6] } as const;
export type Rule = Record<keyof typeof bounds, number> & { method: "yes" | "no" | "forecast" };
export const defaultRule: Rule = { method: "yes", limit: 60, size: 5, min_edge: 2, cost: 0, move: 0, sample: 1 };
export const sourceRevision = bundle.revision;

function check(rule: Rule) {
  if (!["yes", "no", "forecast"].includes(rule.method)) throw new TypeError("Unknown method");
  for (const key of Object.keys(bounds) as (keyof typeof bounds)[]) {
    const value = rule[key];
    const [min, max] = bounds[key];
    if (!Number.isInteger(value) || value < min || value > max) throw new RangeError(key);
  }
}

export function preset(rule: Rule) {
  check(rule);
  return 'RULE = Rule("' + rule.method + '", limit=' + rule.limit + ', size=' + rule.size +
    ', min_edge=' + rule.min_edge + ', cost=' + rule.cost + ', move=' + rule.move + ')\nSAMPLE = ' + rule.sample;
}

export function ruleJson(rule: Rule) {
  check(rule);
  const { method, limit, size, min_edge, cost, move, sample } = rule;
  return JSON.stringify({
    format: "kalshibot.rule.v1", sample, rule: { method, limit, size, min_edge, cost, move },
  }, null, 2) + "\n";
}

export const maxRuleBytes = 16_384;

// Only the fixed rule schema is accepted. Never retain the input text or
// interpolate it into the downloaded Python, the DOM or an error message.
export function parseRule(text: string): Rule | null {
  if (text.length > maxRuleBytes) return null;
  try {
    const data = JSON.parse(text);
    if (data?.format !== "kalshibot.rule.v1" || Object.keys(data).length !== 3 ||
        !data.rule || Object.keys(data.rule).length !== 6) return null;
    // JSON.parse silently keeps the last duplicate key and rounds some
    // fractions to integers. Python rejects both. All valid keys and strings
    // are colon-free, with three fields at the root and six inside "rule".
    if (text.split(":").length - 1 !== 9 || /:\s*-?[0-9]+[.eE]/.test(text)) return null;
    const { method, limit, size, min_edge, cost, move } = data.rule;
    const rule: Rule = { method, limit, size, min_edge, cost, move, sample: data.sample };
    check(rule);
    return rule;
  } catch {
    return null;
  }
}

export function comparison(current: Rule, pinned: Rule | null) {
  return Array.from({ length: 6 }, (_, n) => {
    const sample = n + 1;
    const result = totals(run({ ...current, sample }));
    const reference = pinned ? totals(run({ ...pinned, sample })).net : null;
    return { sample, ...result, reference, delta: reference === null ? null : result.net - reference };
  });
}

export function python(rule: Rule) {
  return bundle.source.replace(preset(defaultRule), preset(rule));
}

export type Row = {
  market: number; forecast: number | null; side: "yes" | "no"; ask: number; depth: number; price: number;
  filled: number; fee: number; cost: number; reason: "limit" | "edge" | "empty" | "partial" | "filled";
  yes: boolean; net: number; total: number; drawdown: number;
};

// Keep this small integer model in sync with the standalone Python file.
// The test suite executes the downloaded file and compares every CSV column.
const feeCents = (size: number, price: number) => Math.ceil(7 * size * price * (100 - price) / 10000);

export function orderCap(rule: Rule) {
  check(rule);
  return rule.size * rule.limit + feeCents(rule.size, rule.limit);
}

export function run(rule: Rule): Row[] {
  check(rule);
  let state = rule.sample;
  function draw(n: number) {
    state = state * 48271 % 2147483647;
    return state % n;
  }
  let total = 0, peak = 0;
  const rows: Row[] = [];
  for (let market = 1; market <= 48; market++) {
    const mid = 15 + draw(71), half = 1 + draw(3);
    const yesDepth = draw(11), noDepth = draw(11);
    const prediction = mid + draw(29) - 14;
    const forecast = rule.method === "forecast" ? prediction : null;
    const side = rule.method === "forecast" ? (prediction >= mid ? "yes" : "no") : rule.method;
    const ask = (side === "yes" ? mid : 100 - mid) + half;
    const depth = side === "yes" ? yesDepth : noDepth;
    const win = side === "yes" ? prediction : 100 - prediction;
    const price = ask + rule.move, size = Math.min(rule.size, depth);
    const charge = feeCents(size, price);
    const reason = price > rule.limit ? "limit" : !size ? "empty" :
      forecast !== null && (win - price - rule.min_edge) * size < charge ? "edge" :
      size < rule.size ? "partial" : "filled";
    const filled = reason === "filled" || reason === "partial" ? size : 0;
    const fee = filled ? charge : 0, cost = forecast === null ? 0 : rule.cost;
    const yes = draw(100) < mid;
    const payout = (side === "yes") === yes ? 100 : 0;
    const net = (payout - price) * filled - fee - cost || 0;
    total += net;
    peak = Math.max(peak, total);
    rows.push({ market, forecast, side, ask, depth, price, filled, fee, cost, reason, yes, net, total, drawdown: peak - total });
  }
  return rows;
}

// The lines accumulate P&L. A market's contribution is the change in their gap,
// so its result must be compared before accumulating either rule.
export function chartSeries(rows: Row[], baseline: Row[] | null) {
  const net = [0], reference = [0];
  type Move = { market: number; gap: number };
  let gain: Move | undefined, loss: Move | undefined;
  let costs = 0;
  if (baseline && baseline.length !== rows.length) throw new RangeError("Unequal market counts");
  for (const [i, row] of rows.entries()) {
    net.push(row.total);
    if (!baseline) {
      costs += row.cost + row.fee;
      reference.push(row.total + costs);
      continue;
    }
    const other = baseline[i];
    if (other.market !== row.market || other.yes !== row.yes) throw new RangeError("Unequal markets");
    reference.push(other.total);
    const gap = row.net - other.net;
    if (gap > (gain?.gap ?? 0)) gain = {market: row.market, gap};
    if (gap < (loss?.gap ?? 0)) loss = {market: row.market, gap};
  }
  const moves = [gain, loss].filter((move): move is Move => !!move);
  return {net, reference, moves};
}

export function totals(rows: Row[]) {
  let fills = 0, partial = 0, fees = 0, cost = 0, net = 0, drawdown = 0;
  for (const row of rows) {
    if (row.filled > 0) fills++;
    if (row.reason === "partial") partial++;
    fees += row.fee;
    cost += row.cost;
    net += row.net;
    drawdown = Math.max(drawdown, row.drawdown);
  }
  return { fills, partial, fees, cost, net, drawdown, gross: net + fees + cost };
}

// Only execution price changes. A higher ask can keep a decision or remove
// it. Forecast costs accrue on the same 12 requests in either run.
export type PriceImpact = {
  kept: number; removed: number; price: number; skipped: number; fees: number; net: number;
  missed: { market: number; side: Row["side"]; count: number; original: number;
    revised: number; reason: Row["reason"]; won: boolean }[];
};

function priceImpact(before: Row[], after: Row[]): PriceImpact {
  const missed: PriceImpact["missed"] = [];
  let kept = 0, removed = 0, price = 0, skipped = 0, fees = 0;
  for (const [i, original] of before.entries()) {
    const next = after[i];
    kept += next.filled;
    price += next.filled * (original.price - next.price);
    fees += original.fee - next.fee;
    const count = original.filled - next.filled;
    if (count) {
      const won = (original.side === "yes") === original.yes;
      removed += count;
      skipped += count * (original.price - (won ? 100 : 0));
      missed.push({market: next.market, side: next.side, count, original: original.price,
        revised: next.price, reason: next.reason, won});
    }
  }
  return {kept, removed, price, skipped, fees, net: price + skipped + fees, missed};
}

// Each of the 48 fictional markets is a distinct event. Local multi-market
// events are grouped by the Python runner before taking their contribution.
function segment(
  current: Row[], baseline: Row[] | null, extra: number,
  impact: {rule: PriceImpact; baseline: PriceImpact | null} | null = null,
) {
  const { net, fills } = totals(current);
  const reference = baseline ? totals(baseline).net : null;
  const delta = reference === null ? null : net - reference;
  const contributions = current.map((row, i) => ({
    market: row.market, net: row.net, delta: baseline ? row.net - baseline[i].net : null,
  }));
  const best = Math.max(0, ...contributions.map(row => row.net));
  const bestDelta = Math.max(0, ...contributions.map(row => row.delta ?? 0));
  return {
    extra, net, fills, reference, delta, contributions, impact,
    withoutBest: net - best,
    bestMarket: best > 0 ? contributions.find(row => row.net === best)!.market : null,
    deltaWithoutBest: delta === null ? null : delta - bestDelta,
    bestDeltaMarket: bestDelta > 0 ? contributions.find(row => row.delta === bestDelta)!.market : null,
  };
}

export function stressTest(rule: Rule, pinned: Rule | null) {
  const current = run(rule);
  const baseline = pinned ? run({...pinned, sample: rule.sample}) : null;
  const earlier = segment(current.slice(0, 36), baseline?.slice(0, 36) ?? null, 0);
  const original = current.slice(36);
  const reference = baseline?.slice(36) ?? null;
  const later = segment(original, reference, 0);
  const scenarios = [later], skipped: number[] = [];
  for (const extra of [1, 2]) {
    if (Math.max(rule.move, pinned?.move ?? 0) + extra > bounds.move[1]) {
      skipped.push(extra);
      continue;
    }
    const moved = (r: Rule) => run({...r, sample: rule.sample, move: r.move + extra}).slice(36);
    const a = moved(rule), b = pinned ? moved(pinned) : null;
    scenarios.push(segment(a, b, extra, {
      rule: priceImpact(original, a),
      baseline: b && reference ? priceImpact(reference, b) : null,
    }));
  }
  return { earlier, later, scenarios, skipped };
}

export function ledger(rows: Row[]) {
  const header = "market,forecast,side,ask,depth,price,filled,fee,cost,reason,yes,net,total,drawdown";
  return [header, ...rows.map(r => [
    r.market, r.forecast, r.side, r.ask, r.depth, r.price, r.filled, r.fee, r.cost, r.reason,
    r.yes ? "True" : "False", r.net, r.total, r.drawdown,
  ].join(","))].join("\n") + "\n";
}
