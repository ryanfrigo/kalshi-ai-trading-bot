import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { modelCurve, costCsv, planJson } from "./cost-exports.mjs";
import { PREVIEW, planName, setupCommands } from "../lib/quickstart.ts";

const runs = JSON.parse(readFileSync(new URL("../lib/replays.json", import.meta.url), "utf8"));

test("charge a hypothetical model after settlement, even on a day without fills", () => {
  const example = modelCurve("signal", 6);
  assert.equal(example.days, 30);
  assert.equal(example.baseCents, 5341);
  assert.deepEqual(example.rows[12], {
    scans: 12, calls: 286, extraCalls: 46, dailyMicros: 2_002_000, costCents: 6006,
    netCents: -665, profitable: 0,
  });
  assert.equal(example.rows[11].netCents, -161);
  assert.equal(example.rows[10].netCents, 343);
  assert.equal(example.rows[10].profitable, 2);
  assert.equal(example.rows[0].netCents, 5341);
  assert.equal(example.rows[0].profitable, 4);
  assert.equal(example.coveredScans, 10);
  assert.equal(example.budgetScans, 11);
  // An existing loss cannot cover even a free plan. The high outlier
  // covers all 24 examples, though the budget still binds at 11.
  assert.equal(modelCurve("signal", 4).coveredScans, null);
  assert.equal(modelCurve("always", 2).coveredScans, 24);
});

test("independent integer arithmetic matches every run, including retries and the daily cap", () => {
  for (const bot of ["signal","always"]) for (const {seed} of runs) {
    const run = runs.find(r => r.seed === seed)[bot];
    const curve = modelCurve(bot, seed);
    const start = run.cash[0];
    const result = run.cash.at(-1) - start;
    assert.equal(curve.baseCents, result);
    assert.equal(curve.rows.length, 25);
    for (const [index, r] of curve.rows.entries()) {
      const calls = Math.floor((20 * index * 119 + 99) / 100);
      assert.equal(r.scans, index);
      assert.equal(r.calls, calls);
      assert.equal(r.extraCalls, calls - 20 * index);
      assert.equal(r.dailyMicros, calls * 7000);
      // $0.007 per call x 30 days = 21 cents per daily call.
      assert.equal(r.costCents, calls * 21);
      assert.equal(r.netCents, result - calls * 21);
      assert.equal(r.profitable, runs.filter(x => x[bot].cash.at(-1) > start + calls * 21).length);
      assert.equal(index <= curve.budgetScans, r.dailyMicros <= 2_000_000);
      assert.equal(curve.coveredScans !== null && index <= curve.coveredScans, r.netCents >= 0);
    }
  }
});

test("download retains all 300 scenarios, exact amounts and one selected case", () => {
  for (const [id, number, scans] of [["signal", 6, 12], ["always", 2, 0], ["signal", 4, 24]]) {
    const csv = costCsv(id, number, scans);
    assert.equal(csv, costCsv(id, number, scans));
    assert.ok(csv.endsWith("\r\n"));
    const [header, ...rows] = csv.trimEnd().split("\r\n");
    assert.equal(header, "source,bot,seed,selected,days,scans_per_day,markets_per_scan,extra_percent,calls_per_day,extra_calls_per_day,price_microusd,daily_microusd,budget_microusd,over_budget,replay_net_cents,model_cost_cents,adjusted_net_cents,revision");
    assert.equal(rows.length, 300);
    const seen = new Set();
    let hits = 0;
    for (const row of rows) {
      const [,bot,seed,flag,,index] = row.split(",");
      const c = modelCurve(bot, Number(seed));
      const r = c.rows[Number(index)];
      const selected = bot === id && Number(seed) === number && r.scans === scans;
      if (flag === "true") hits++;
      seen.add([bot,seed,index].join("-"));
      assert.equal(row, ["simulation",bot,seed,selected,30,r.scans,20,19,r.calls,r.extraCalls,
        7000,r.dailyMicros,2_000_000,r.dailyMicros > 2_000_000,c.baseCents,r.costCents,r.netCents,PREVIEW].join(","));
    }
    assert.equal(hits, 1);
    assert.equal(seen.size, 300);
    assert.doesNotMatch(csv, /(?:https?:|file:|@|[=+])/);
  }
});

test("only bundled examples and integer slider positions may enter the spreadsheet", () => {
  for (const bad of [null, "2", true, -1, 1.2, NaN, Infinity, {}, [6], "=bad"]) {
    assert.throws(() => modelCurve(bad, 6));
    assert.throws(() => modelCurve("signal", bad));
    assert.throws(() => costCsv("signal", 6, bad));
  }
  assert.throws(() => costCsv("signal", 0, 0));
  assert.throws(() => costCsv("always", 7, 12));
  assert.throws(() => costCsv("always", 6, 25));
  assert.throws(() => costCsv("other", 6, 2));
});

test("the one-plan download reproduces the exact displayed case with offline Python", () => {
  const snapshot = planJson({kind:"plan", bot:"signal", seed:6, scans:12});
  assert.deepEqual(JSON.parse(snapshot), {
    days: 30, markets_per_scan: 20, scans_per_day: 12, extra_percent: 19,
    call_price_usd: "0.007000", daily_budget_usd: "2.000000", simulated_net_usd: "53.41",
  });
  for (const bot of ["signal", "always"]) for (const run of runs) for (let scans = 0; scans <= 24; scans++) {
    const selected = {kind:"plan", bot, seed:run.seed, scans};
    const json = JSON.parse(planJson(selected));
    assert.equal(json.scans_per_day, scans);
    assert.equal(json.simulated_net_usd, ((run[bot].cash.at(-1) - run[bot].cash[0]) / 100).toFixed(2));
    const file = `kalshibot-plan-${bot}-${run.seed}-${scans}.json`;
    assert.equal(planName(selected), file);
    const tool = "python -B -m kalshi_toolbox.agent.scan_plan --stdin --json";
    assert.equal(setupCommands("unix", selected)[2], ".venv/bin/" + tool + " < " + file);
    assert.equal(setupCommands("windows", selected)[2],
      "Get-Content -Raw -LiteralPath .\\" + file + " | .\\.venv\\Scripts\\" + tool);
  }
});

test("filenames and setup commands cannot include arbitrary arguments or paths", () => {
  const base = {kind:"plan", bot:"signal", seed:6, scans:12};
  for (const [key,values] of Object.entries({
    bot:["", "all", "../x", "signal\nsecond", {toString: () => "signal"}],
    seed:["4", 7, 1.2, 0, null, true, "6|next"],
    scans:[-1, 25, 1.2, "0", "1;next", false, NaN, Infinity],
  })) for (const val of values) {
    const bad = {...base, [key]:val};
    assert.throws(() => planName(bad));
    assert.throws(() => setupCommands("unix", bad));
    assert.throws(() => setupCommands("windows", bad));
    assert.throws(() => planJson(bad));
  }
});
