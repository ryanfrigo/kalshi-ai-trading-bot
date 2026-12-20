import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { averageLeads, compareReplays, lowestCash, observation, replayCsv, scale, series } from "../lib/replay.ts";

const read = key => readFileSync(new URL("../" + key, import.meta.url), "utf8");
const runs = JSON.parse(read("lib/replays.json"));

test("the home replay includes six complete runs with only fictional aggregate data", () => {
  assert.deepEqual(runs.map(r => r.seed), [6,1,2,3,4,5]);
  for (const run of runs) {
    assert.deepEqual(Object.keys(run).sort(), ["always","seed","signal"]);
    for (const bot of [run.signal,run.always]) {
      assert.deepEqual(Object.keys(bot).sort(),["balance","cash","days","fees","feesPaid","fills","fillsToDate","finalChecks","open"]);
      assert.equal(bot.days,30);
      assert.equal(bot.balance[0],100000);
      assert.equal(bot.balance.length,bot.days+bot.finalChecks+1);
      assert.ok(bot.balance.every(Number.isSafeInteger));
      assert.ok(bot.balance.every(b => b>=0));
      assert.ok(Number.isSafeInteger(bot.fees)&&bot.fees>=0);
      assert.ok(Number.isSafeInteger(bot.fills)&&bot.fills>0);
    }
  }
});

test("the chart retains cash, open holdings and cumulative fills and fees at each check", () => {
  for (const run of runs) for (const bot of [run.signal,run.always]) {
    const { balance, cash, feesPaid, fillsToDate, open } = bot;
    for (const a of [cash, feesPaid, fillsToDate, open]) {
      assert.equal(a.length, balance.length);
      assert.ok(a.every(n=>Number.isSafeInteger(n) && n>=0));
    }
    assert.equal(cash[0], balance[0]);
    assert.equal(cash.at(-1), balance.at(-1));
    assert.equal(feesPaid[0] + fillsToDate[0] + open[0] + open.at(-1), 0);
    assert.equal(feesPaid.at(-1), bot.fees);
    assert.equal(fillsToDate.at(-1), bot.fills);
    for (let i = 1; i < balance.length; i++) {
      assert.ok(cash[i] <= balance[i]);
      if (!open[i]) assert.equal(cash[i], balance[i]);
      assert.ok(open[i] <= fillsToDate[i]);
      assert.ok(feesPaid[i] >= feesPaid[i-1] && fillsToDate[i] >= fillsToDate[i-1]);
      if (fillsToDate[i] === fillsToDate[i-1]) assert.equal(feesPaid[i],feesPaid[i-1]);
      if (i > bot.days) {
        assert.equal(feesPaid[i],bot.fees);
        assert.equal(fillsToDate[i],bot.fills);
        assert.ok(cash[i]>=cash[i-1] && open[i]<=open[i-1]);
      }
    }
  }
  const { signal, always } = runs[0];
  assert.deepEqual([signal.cash[1],signal.balance[1],signal.feesPaid[1],signal.fillsToDate[1],signal.open[1]],
    [99788,99968,12,1,1]);
  assert.deepEqual([always.cash[10],always.balance[10],always.open[10]],[6,97136,15]);
});

test("the default run is reproducible, with the bad and good results both retained", () => {
  const run = runs[0];
  assert.deepEqual([run.signal.balance.at(-1),run.signal.fees,run.signal.fills],[105341,559,39]);
  assert.deepEqual([run.always.balance.at(-1),run.always.fees,run.always.fills],[46233,7297,34]);
  const other = runs.find(r => r.seed===2);
  assert.ok(other.always.balance.at(-1)>other.signal.balance.at(-1));
});

test("each chart step agrees with the cash and peak to date, including payouts", () => {
  for (const { signal, always } of runs) for (const bot of [signal, always]) {
    const path = series(bot.balance);
    const axis = scale(bot.balance);
    let worst = 0;
    for (const { value, index, pnl, drawdown } of path) {
      const high = Math.max(...bot.balance.slice(0,index+1));
      assert.equal(pnl, value - 100000);
      assert.equal(drawdown, (high-value)/high);
      worst = Math.max(worst,drawdown);
      assert.equal(path[index].worst,worst);
      assert.ok(0 <= axis.top(value) && axis.top(value) <= 1);
      const label = observation(index,bot.days,path.length);
      if (index > bot.days) assert.match(label,/Payout|Final/);
    }
    assert.equal(axis.top(axis.labels[0]),0);
    assert.equal(axis.top(axis.labels.at(-1)),1);
  }
});

test("net results pair the same markets and keep both gains and losses", () => {
  const copy = structuredClone(runs);
  const { rows, signal, always, count } = compareReplays(runs);
  assert.deepEqual(rows, [
    { seed: 1, signal: 4750, always: -45999 },
    { seed: 2, signal: 5548, always: 475401 },
    { seed: 3, signal: 1308, always: -3997 },
    { seed: 4, signal: -1503, always: -71499 },
    { seed: 5, signal: -80, always: -16084 },
    { seed: 6, signal: 5341, always: -53767 },
  ]);
  assert.equal(count, 6);
  assert.deepEqual(signal, { higher: 5, positive: 4, mean: 2561, median: 3029 });
  assert.deepEqual(always, { higher: 1, positive: 1, mean: 47343, median: -31042 });
  assert.deepEqual(runs, copy);
});

test("leave one out removes the same pair from both summaries and preserves the table", () => {
  const all = compareReplays(runs);
  for (const { seed } of runs) {
    const { count, rows, signal, always } = compareReplays(runs, seed);
    assert.equal(count, 5);
    assert.deepEqual(rows, all.rows);
    assert.equal(signal.mean > always.mean, seed === 2);
    assert.equal(signal.higher, seed === 2 ? 5 : 4);
    assert.deepEqual(compareReplays(runs.filter(r => r.seed !== seed)).signal, signal);
    assert.deepEqual(compareReplays(runs.filter(r => r.seed !== seed)).always, always);
  }
  const swing = compareReplays(runs, 2);
  assert.deepEqual(swing.signal, { higher: 5, positive: 3, mean: 1963, median: 1308 });
  assert.deepEqual(swing.always, { higher: 0, positive: 0, mean: -38269, median: -45999 });
  assert.deepEqual(compareReplays([...runs].reverse()), all);
});

test("compares unrounded cents, counts ties for neither bot and rounds half away from zero", () => {
  const sample = (seed, a, b) => ({
    seed,
    signal: { balance: [1000, 0, 1000+a] },
    always: { balance: [1000, 2700, 1000+b] },
  });
  const { signal, always } = compareReplays([sample(4, 0, 0), sample(3, -1, 1)]);
  assert.deepEqual(signal, { higher: 0, positive: 0, mean: -1, median: -1 });
  assert.deepEqual(always, { higher: 1, positive: 1, mean: 1, median: 1 });
  const small = compareReplays([sample(9, 0, 0), sample(3, -1, 0), sample(4, 0, 0)]);
  assert.equal(small.signal.mean, 0);
});

test("invalid and incomparable runs fail instead of becoming zeroes or partial summaries", () => {
  assert.throws(() => compareReplays([]));
  assert.throws(() => compareReplays(runs, 404));
  assert.throws(() => compareReplays([runs[0]], 6));
  assert.throws(() => compareReplays([...runs, runs[0]]));
  for (const balance of [[], [100000], [100000, 1.2], [100000, NaN], [100000, -1], [100001, 0]]) {
    assert.throws(() => compareReplays([{ ...runs[0], signal: { balance } }]));
  }
  assert.throws(() => compareReplays([runs[0], {
    seed: 90, signal: { balance: [99999, 10] }, always: { balance: [99999, 10] },
  }]));
});

test("the cash shortcut goes to the first minimum even if it happens twice", () => {
  for (const {signal,always} of runs) for (const report of [signal,always]) {
    const i = lowestCash(report);
    assert.equal(i,report.cash.indexOf(Math.min(...report.cash)));
  }
  assert.equal(lowestCash(runs[0].always),5);
  assert.equal(lowestCash(runs[0].signal),25);
});

test("CSV reconciles each checkpoint and identifies every row as a simulation", () => {
  for (const run of runs) for (const bot of ["signal","always"]) {
    const report = run[bot];
    const [header,...lines] = replayCsv(run,bot).trim().split("\r\n");
    assert.equal(header,"source,seed,bot,checkpoint,cash_cents,open_value_cents,portfolio_cents,net_pnl_cents,fees_paid_cents,fills,open_positions");
    assert.equal(lines.length,report.balance.length);
    lines.forEach((line,i) => {
      const [kind,seed,name,checkpoint,...numbers] = line.split(",");
      assert.deepEqual([kind,seed,name,checkpoint],["simulation",String(run.seed),bot,observation(i,report.days,lines.length)]);
      assert.ok(numbers.every(cell=>/^-?[0-9]+$/.test(cell)));
      const [cash,mark,total,pnl,fees,fills,open] = numbers.map(Number);
      assert.equal(numbers.length,7);
      assert.equal(cash+mark,total);
      assert.equal(total,report.balance[i]);
      assert.equal(pnl,total-report.balance[0]);
      assert.equal(cash,report.cash[i]);
      assert.equal(fees,report.feesPaid[i]);
      assert.equal(fills,report.fillsToDate[i]);
      assert.equal(open,report.open[i]);
    });
  }
});

test("CSV refuses altered labels, invalid amounts and incomplete checkpoints", () => {
  const run = runs[0];
  assert.throws(()=>replayCsv(run,"=unknown"));
  assert.throws(()=>replayCsv({...run,seed:"=2"},"signal"));
  for (const key of ["cash","open","feesPaid","fillsToDate","balance"]) {
    for (const value of [NaN,undefined,false,"=2",1.2,-1]) {
      const copy = structuredClone(run);
      copy.signal[key][2] = value;
      assert.throws(()=>replayCsv(copy,"signal"));
    }
    const copy = structuredClone(run);
    copy.signal[key].pop();
    assert.throws(()=>replayCsv(copy,"signal"));
  }
  const copy = structuredClone(run);
  copy.signal.cash[2] = copy.signal.balance[2]+1;
  assert.throws(()=>replayCsv(copy,"signal"));
});

test("compare every exclusion on the same horizontal scale with a single change of leader", () => {
  const before = structuredClone(runs);
  const chart = averageLeads(runs);
  assert.deepEqual(chart.map(row => row.omit), [undefined,1,2,3,4,5,6]);
  assert.deepEqual(chart.map(row => row.count), [6,5,5,5,5,5,5]);
  // The mean gap is rounded once, not the difference of two rounded means.
  assert.deepEqual(chart.map(row => row.gap), [-44782,-63888,40232,-54799,-67737,-56939,-65560]);
  for (const entry of chart) {
    const kept = runs.filter(run => run.seed !== entry.omit);
    const exact = kept.reduce((total,{signal,always}) =>
      total + signal.cash.at(-1) - always.cash.at(-1), 0);
    assert.equal(entry.gap, Math.sign(exact)*Math.round(Math.abs(exact)/entry.count));
    assert.equal(entry.leader, entry.omit === 2 ? "signal" : "always");
    assert.equal(entry.width, Math.abs(entry.gap)/67737);
  }
  assert.deepEqual(averageLeads([...runs].reverse()),chart);
  assert.deepEqual(runs,before);
});

test("ties have no bar or leader and paired half cents round away from zero", () => {
  const r = (seed, signal, always) => ({
    seed, signal: {balance: [100,signal]}, always: {balance: [100,always]},
  });
  const even = averageLeads([r(1,100,100),r(2,98,98)]);
  assert.ok(even.every(row => row.leader === "tie" && row.width === 0 && row.gap === 0));
  assert.equal(averageLeads([r(1,99,100),r(2,90,90)])[0].gap,-1);
  assert.equal(averageLeads([r(1,100,99),r(2,90,90)])[0].gap,1);
  // A sub-cent advantage displayed as zero should not award a winner.
  const tiny = averageLeads([r(1,100,99),r(2,90,90),r(3,88,88)]);
  assert.deepEqual(tiny[0], {omit:undefined,count:3,gap:0,width:0,leader:"tie"});
  for (const rows of [[],[r(1,100,0)],[r(0,10,100),r(1,100,50)],[r(2,90,40),r(2,100,50)]]) {
    assert.throws(()=>averageLeads(rows),RangeError);
  }
});
