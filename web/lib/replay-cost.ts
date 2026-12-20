import { compareReplays } from "./replay";
import { DAILY_BUDGET_MICROS, lastCall, planScans, replayCounts, replayDays as days } from "./scan-cost";
import { PREVIEW, planName, type ScanExample } from "./quickstart";
import runs from "./replays.json";

type Bot = "signal" | "always";
const { rows: settled } = compareReplays(runs);
const { markets, extraPercent } = lastCall.plan;

for (const run of runs) {
  for (const path of [run.signal,run.always]) {
    if (path.days !== days || path.open.at(-1) !== 0 || path.cash.at(-1) !== path.balance.at(-1)) {
      throw new RangeError("Use settled replays of the same duration");
    }
  }
}

// No charge for the settlement-only observations after the last simulated day.
// Apply the chapter's daily rounding once per day, even on days with no fills.
const schedules = replayCounts.map(scans => {
  const { calls, extraCalls, dailyMicros } = planScans({ markets, scans, extraPercent });
  const costCents = dailyMicros * days / 10_000;
  if (!Number.isSafeInteger(costCents)) throw new RangeError("Run costs must resolve to whole cents");
  return { scans, calls, extraCalls, dailyMicros, costCents };
});

export function modelCurve(bot: Bot, seed: number) {
  const match = settled.find(row => row.seed === seed);
  if (!match || (bot !== "signal" && bot !== "always")) throw new RangeError("Unknown replay");
  const baseCents = match[bot];
  const rows = schedules.map(plan => ({
    ...plan,
    netCents: baseCents - plan.costCents,
    profitable: settled.filter(row => row[bot] > plan.costCents).length,
  }));
  return {
    days, baseCents, rows,
    coveredScans: rows.findLast(row => row.netCents >= 0)?.scans ?? null,
    budgetScans: rows.findLast(row => row.dailyMicros <= DAILY_BUDGET_MICROS)!.scans,
  };
}

// The plan describes only the chosen fictional replay. The calculator
// accepts integer counts and exact USD strings, with no account fields.
export function planJson(example: ScanExample) {
  planName(example);
  const { baseCents } = modelCurve(example.bot, example.seed);
  return JSON.stringify({
    days, markets_per_scan: markets, scans_per_day: example.scans, extra_percent: extraPercent,
    call_price_usd: (lastCall.charge / 1e6).toFixed(6),
    daily_budget_usd: (DAILY_BUDGET_MICROS / 1e6).toFixed(6),
    simulated_net_usd: (baseCents / 100).toFixed(2),
  }, null, 2) + "\n";
}

// Export both complete sets. The controls can mark only one existing row.
export function costCsv(bot: Bot, seed: number, scans: number) {
  if (!Number.isInteger(scans) || !modelCurve(bot, seed).rows[scans]) {
    throw new RangeError("Unknown scan plan");
  }
  const lines = [
    "source,bot,seed,selected,days,scans_per_day,markets_per_scan,extra_percent," +
    "calls_per_day,extra_calls_per_day,price_microusd,daily_microusd,budget_microusd," +
    "over_budget,replay_net_cents,model_cost_cents,adjusted_net_cents,revision",
  ];
  for (const id of ["signal","always"] as const) for (const run of settled) {
    const { baseCents, rows } = modelCurve(id, run.seed);
    for (const plan of rows) {
      const selected = bot === id && seed === run.seed && scans === plan.scans;
      lines.push(["simulation", id, run.seed, selected, days, plan.scans, markets, extraPercent,
        plan.calls, plan.extraCalls, lastCall.charge, plan.dailyMicros, DAILY_BUDGET_MICROS,
        plan.dailyMicros > DAILY_BUDGET_MICROS, baseCents, plan.costCents, plan.netCents, PREVIEW].join(","));
    }
  }
  return lines.join("\r\n") + "\r\n";
}
