// Each captured value is an integer number of cents. The final observations
// come from settlements and are not additional days on the time axis.
export function series(balance: readonly number[]) {
  let peak = balance[0];
  let worst = 0;
  return balance.map((value, index) => {
    peak = Math.max(peak, value);
    const drawdown = (peak - value) / peak;
    worst = Math.max(worst, drawdown);
    const pnl = value - balance[0];
    return { index, value, pnl, pct: pnl / balance[0] * 100, drawdown, worst };
  });
}

export function observation(index: number, days: number, length: number) {
  if (index <= 0) return "Start";
  if (index === length - 1) return "Final";
  if (index <= days) return "Day " + index;
  return "Payout " + (index - days);
}

export function scale(values: readonly number[]) {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const rawStep = Math.max(1, high - low) / 3;
  const power = 10 ** Math.floor(Math.log10(rawStep));
  const step = ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(s => s * power >= rawStep) ?? 10) * power;
  const origin = Math.floor(low / step) * step;
  const cap = origin + 4 * step;
  return {
    labels: Array.from({length:5}, (_,i) => cap - i*step),
    top: (v: number) => 1 - (v-origin)/(4*step),
  };
}

type ReplayRun = {
  seed: number;
  signal: { balance: readonly number[] };
  always: { balance: readonly number[] };
};

// Round once at display precision. Round an exact half cent away from zero,
// including when the two middle values in a median straddle zero.
function average(values: number[]) {
  const sum = values.reduce((total, value) => {
    const next = total + value;
    if (!Number.isSafeInteger(next)) throw new RangeError("Replay sum exceeds cent precision");
    return next;
  }, 0);
  return Math.sign(sum) * Math.round(Math.abs(sum) / values.length) || 0;
}

/** Equal starting cash and equal weight for every pair of fictional runs. */
export function compareReplays(runs: readonly ReplayRun[], excluded?: number) {
  const seen = new Set<number>();
  const start = runs[0]?.signal.balance[0];
  function net(path: readonly number[]) {
    if (path.length < 2 || path[0] !== start || !start ||
        path.some(cents => !Number.isSafeInteger(cents) || cents < 0)) {
      throw new RangeError("Expected complete paths with the same starting balance");
    }
    // The final cash balance already includes fees and all settlements.
    return path[path.length - 1] - start;
  }
  const rows = runs.map(({ seed, signal, always }) => {
    if (!Number.isSafeInteger(seed) || seen.has(seed)) throw new RangeError("Expected unique seeds");
    seen.add(seed);
    return { seed, signal: net(signal.balance), always: net(always.balance) };
  }).sort((a, b) => a.seed - b.seed);
  const kept = rows.filter(row => row.seed !== excluded);
  if (!kept.length || (excluded !== undefined && !seen.has(excluded))) {
    throw new RangeError("Select a valid set of seed pairs");
  }

  function stats(bot: "signal" | "always") {
    const other = bot === "signal" ? "always" : "signal";
    const values = kept.map(row => row[bot]).sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return {
      higher: kept.filter(row => row[bot] > row[other]).length,
      positive: values.filter(v => v > 0).length,
      mean: average(values),
      median: values.length % 2 ? values[mid] : average([values[mid - 1], values[mid]]),
    };
  }

  return { rows, count: kept.length, signal: stats("signal"), always: stats("always") };
}

type Lead = {
  omit: number | undefined;
  count: number;
  gap: number;
  width: number;
  leader: "signal" | "always" | "tie";
};

/** Positive means Signal bot is ahead. Round the paired gap only once. */
export function averageLeads(runs: readonly ReplayRun[]): Lead[] {
  const { rows } = compareReplays(runs);
  if (rows.length < 2 || rows.some(row => row.seed < 1)) {
    throw new RangeError("Expected at least two numbered seed pairs");
  }
  const gaps = [undefined, ...rows.map(row => row.seed)].map(omit => {
    const pairs = rows.filter(row => row.seed !== omit);
    const gap = average(pairs.map(row => row.signal - row.always));
    return { omit, count: pairs.length, gap };
  });
  const scale = Math.max(1, ...gaps.map(row => Math.abs(row.gap)));
  return gaps.map(row => ({
    ...row,
    width: Math.abs(row.gap) / scale,
    leader: row.gap > 0 ? "signal" : row.gap < 0 ? "always" : "tie",
  }));
}

type AccountPath = {
  days: number;
  balance: readonly number[];
  cash: readonly number[];
  open: readonly number[];
  fillsToDate: readonly number[];
  feesPaid: readonly number[];
};

export function lowestCash(report: AccountPath) {
  return report.cash.indexOf(Math.min(...report.cash));
}

export function replayCsv(
  run: { seed: number; signal: AccountPath; always: AccountPath },
  bot: "signal" | "always",
) {
  if (!Number.isSafeInteger(run.seed) || run.seed < 1 || (bot !== "signal" && bot !== "always")) {
    throw new RangeError("Unknown simulation");
  }
  const { days, balance, cash, open, fillsToDate, feesPaid } = run[bot];
  const columns = [balance, cash, open, fillsToDate, feesPaid];
  if (!Number.isSafeInteger(days) || days < 1 || days + 2 > balance.length ||
      columns.some(col => col.length !== balance.length)) {
    throw new RangeError("Incomplete simulation");
  }

  const rows = ["source,seed,bot,checkpoint,cash_cents,open_value_cents,portfolio_cents,net_pnl_cents,fees_paid_cents,fills,open_positions"];
  for (let i = 0; i < balance.length; i++) {
    if (columns.some(col => !Number.isSafeInteger(col[i]) || col[i] < 0) ||
        cash[i] > balance[i] || (!open[i] && cash[i] !== balance[i])) {
      throw new RangeError("Invalid account checkpoint");
    }
    rows.push([
      "simulation", run.seed, bot, observation(i, days, balance.length),
      cash[i], balance[i] - cash[i], balance[i], balance[i] - balance[0],
      feesPaid[i], fillsToDate[i], open[i],
    ].join(","));
  }
  return rows.join("\r\n") + "\r\n";
}
