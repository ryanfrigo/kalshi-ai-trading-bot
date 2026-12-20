// The two snapshots and four settlements in examples/forecast_pair.
// No assumption about the order book between observations.
export const quotes = [
  { ms: 1000, ask: 40, size: 5 },
  { ms: 3000, ask: 59, size: 1 },
] as const;
const outcomes = [1, 1, 1, 0] as const;
const yesPct = 70;

function check(delay: number | null, cost: number) {
  if (delay !== null && (!Number.isInteger(delay) || delay < 0 || delay > 4000)) {
    throw new RangeError("Expected 0 to 4000 ms or no response");
  }
  if (!Number.isInteger(cost) || cost < 0 || cost > 25) throw new RangeError("Expected 0 to 25 cents");
}

export function play(delay: number | null, cost: number) {
  check(delay, cost);
  const quote = delay === null ? undefined : quotes.find(q => q.ms >= delay);
  // Both asks clear the example's 60¢ limit and minimum edge after fees.
  const size = quote?.size ?? 0, ask = quote?.ask ?? 0;
  const contracts = size * outcomes.length;
  const gross = outcomes.reduce<number>((sum, yes) => sum + (100 * yes - ask) * size, 0);
  const fees = outcomes.length * Math.ceil(7 * size * ask * (100 - ask) / 10000);
  const calls = cost * outcomes.length;
  const score = quote ? outcomes.reduce<number>((sum, yes) =>
    sum + (100 * yes - yesPct) ** 2, 0) / (10000 * outcomes.length) : null;
  return {quote, contracts, gross, fees, calls, net: gross - fees - calls, score};
}

export function requestLog(delay: number | null, cost: number) {
  check(delay, cost);
  function utc(ms: number) {
    return new Date(ms).toISOString().replace(".000Z", "Z");
  }
  return outcomes.map((_, i) => {
    const start = Date.UTC(2031, 2, i + 1, 0, 59, 59);
    return JSON.stringify({
      ticker: "SIM-" + (i + 1), request_id: "DEMO-SIM-" + (i + 1),
      requested_at: utc(start), available_at: delay === null ? null : utc(start + delay),
      yes_pct: delay === null ? null : yesPct, cost_microusd: cost * 10000,
    });
  }).join("\n") + "\n";
}
