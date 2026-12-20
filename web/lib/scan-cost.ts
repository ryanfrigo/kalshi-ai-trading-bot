// These are the guide's fictional rates. One dollar per million tokens
// is one microdollar per token. Keep sub-cent overruns visible.
const inputMicros = 1_500 * 2;
const outputMicros = 500 * 8;
const attemptMicros = inputMicros + outputMicros;
export const DAILY_BUDGET_MICROS = 2_000_000;

export type ScanPlan = { markets: number; scans: number; extraPercent: number };

export function planScans({ markets, scans, extraPercent }: ScanPlan) {
  if (
    !Number.isInteger(markets) || markets < 1 || markets > 80 ||
    !Number.isInteger(scans) || scans < 0 || scans > 48 ||
    !Number.isInteger(extraPercent) || extraPercent < 0 || extraPercent > 100
  ) {
    throw new RangeError("Use whole, in-range values for the example.");
  }
  const baseCalls = markets * scans;
  const extraCalls = Math.ceil(baseCalls * extraPercent / 100);
  const calls = baseCalls + extraCalls;
  const dailyMicros = calls * attemptMicros;
  const maxCalls = Math.floor(DAILY_BUDGET_MICROS / attemptMicros);
  // The right side is an integer, so ceil(n) <= maxCalls iff n <= maxCalls.
  const scansWithinBudget = Math.floor((100 * maxCalls) / (markets * (100 + extraPercent)));
  return {
    calls,
    extraCalls,
    dailyMicros,
    weeklyMicros: dailyMicros * 7,
    balanceMicros: DAILY_BUDGET_MICROS - dailyMicros,
    scansWithinBudget,
  };
}

// The preview and the planner use the same fictional rates and integer units.
// Round a display in cents only after the sub-cent budget comparison.
const examplePlan = { markets: 20, scans: 12, extraPercent: 19 } as const;
const projected = planScans(examplePlan);
const before = projected.dailyMicros - attemptMicros;
function asCents(micros: number) {
  const cents = Math.floor((micros + 5_000) / 10_000);
  return "$" + (cents / 100).toFixed(2);
}

export const lastCall = {
  plan: examplePlan,
  attempt: projected.calls,
  charge: attemptMicros,
  before,
  after: projected.dailyMicros,
  roundedBefore: asCents(before),
  roundedAfter: asCents(projected.dailyMicros),
} as const;

// Map only the 25 fictional examples. No free text or visitor input enters
// the destination. Hash links also work in a completely local file viewer.
export const replayDays = 30;
export const replayCounts = Array.from({ length: 25 }, (_, n) => n);
const replayFragments = replayCounts.map(n => "#replay-bill-" + n);

export function replayBillUrl(scans: number) {
  if (!Number.isInteger(scans) || !replayFragments[scans]) {
    throw new RangeError("Unknown replay scan count");
  }
  return "/guide/sample" + replayFragments[scans];
}

export function replayBill(hash: string): ScanPlan | null {
  const suffix = hash.startsWith("#/guide/sample#") ? hash.slice("#/guide/sample".length) : hash;
  const scans = replayFragments.indexOf(suffix);
  return scans < 0 ? null : { ...lastCall.plan, scans };
}
