import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import bundle from "../lib/workbench-source.json" with { type: "json" };
import { chartSeries, defaultRule, run, comparison, stressTest, ruleJson, parseRule, ledger, python, orderCap, totals } from "../lib/workbench.ts";

test("default display explains a gross win that became a loss", () => {
  const rows = run(defaultRule);
  assert.equal(rows.length, 48);
  const stats = totals(rows);
  assert.equal(stats.fills, 29);
  assert.equal(stats.fees, 195);
  assert.equal(stats.net, -111);
  assert.equal(stats.gross, 84);
  assert.equal(stats.drawdown, 1085);
  assert.equal(orderCap(defaultRule), 309);
  assert.equal(rows.every(r => r.filled * r.price + r.fee <= orderCap(defaultRule)), true);
  assert.equal(rows.some(r => Object.is(r.net, -0)), false);
  assert.equal(python(defaultRule), bundle.source);
});

test("skipped forecasts still cost money, a price rule never pays for one", () => {
  const common = { ...defaultRule, limit: 1, cost: 5 };
  assert.equal(totals(run(common)).net, 0);
  const paid = totals(run({ ...common, method: "forecast" }));
  assert.deepEqual([paid.fills, paid.net, paid.drawdown, paid.cost], [0, -240, 240, 240]);
});

test("restore every control, sample and generated file from a saved rule", () => {
  for (const method of ["yes", "no", "forecast"]) {
    for (let sample = 1; sample <= 6; sample++) {
      for (const choices of [
        defaultRule, { limit: 99, size: 20, min_edge: 20, cost: 100, move: 10 },
        { limit: 1, size: 1, min_edge: 1, cost: 0, move: 0 },
      ]) {
        const rule = { ...choices, method, sample };
        const saved = ruleJson(rule);
        const restored = parseRule(saved);
        assert.deepEqual(restored, rule);
        assert.equal(python(restored), python(rule));
        assert.equal(ruleJson(restored), saved);
      }
    }
  }
  const reordered = '{"sample":4,"rule":{"cost":0,"move":2,"min_edge":1,"size":1,"limit":33,"method":"no"},"format":"kalshibot.rule.v1"}';
  assert.equal(parseRule(reordered.padEnd(16_384)).sample, 4);
  assert.equal(parseRule(reordered.padEnd(16_385)), null);
});

test("reject ambiguous or unsupported JSON before it can reach generated Python", () => {
  const saved = ruleJson(defaultRule);
  for (const raw of [
    "", "{}", "null", "[]", "1", "true", "print('not a rule')", saved + saved,
    saved.replace(".v1", ".v2"),
    saved.replace('"rule": {', '"extra": true, "rule": {'),
    saved.replace('"rule": {', '"rule": {"note": 0,'),
    saved.replace('"rule": {', '"rule": {"__proto__": {},'),
    saved.replace('"rule": {', '"rule": {"limit": 99,'),
    saved.replace('"rule": {', '"rule": {"\\u006cimit": 99,'),
    saved.replace('"rule": {', '"sample": 2, "rule": {'),
    saved.replace('"limit": 60,', ''),
    saved.replace('"limit": 60', '"size": 2'),
    saved.replace('"size": 5', '"size": 5e0'),
    saved.replace('"size": 5', '"size": 5.0'),
    saved.replace('"cost": 0', '"cost": 0.00000000000000000000000001'),
    saved.replace('"sample": 1', '"sample": 6.000000000000000000000001'),
    saved.replace('"yes"', '"yes\\nprint(12)"'),
    saved.replace('"yes"', '["yes"]'),
    saved.replace('"move": 0', '"move": false'),
    saved.replace('"limit": 60', '"limit": "60"'),
  ]) assert.equal(parseRule(raw), null);
  for (const key of Object.keys(defaultRule)) {
    for (const value of [-1, null, 999, false, {}, "bad"]) {
      const input = JSON.parse(saved);
      (key === "sample" ? input : input.rule)[key] = value;
      assert.equal(parseRule(JSON.stringify(input)), null);
    }
  }
});

test("out of range or untrusted controls never enter generated Python", () => {
  for (const field of ["limit", "size", "cost", "sample", "move", "min_edge", "method"]) {
    for (const value of [-1, null, 999, NaN, 2.5, false, 'yes"); print(1) #']) {
      const rule = { ...defaultRule, [field]: value };
      assert.throws(() => python(rule));
      assert.throws(() => run(rule));
    }
  }
});

test("downloaded Python and browser agree on every decision, including skips", () => {
  assert.equal(createHash("sha256").update(bundle.source).digest("hex"), "672bc436169080c026a61d6ad19d233dc47a1efe2da641db57f737393d59d299");
  const cases = [
    {}, { method: "no", limit: 99, size: 20, move: 2 },
    { method: "forecast", min_edge: 1, size: 1, limit: 48, cost: 3 },
    { method: "forecast", min_edge: 3, size: 8, move: 2, cost: 1, limit: 89 },
    { method: "forecast", min_edge: 20, size: 20, move: 10, cost: 100 },
    { limit: 1, size: 2 },
  ];
  for (let sample = 1; sample <= 6; sample++) {
    for (const settings of cases) {
      const rule = { ...defaultRule, ...settings, sample };
      const script = spawnSync("python3", ["-ISB", "-", "--csv"], {
        input: python(rule), encoding: "utf8", timeout: 5000, env: { PATH: process.env.PATH },
      });
      assert.equal(script.status, 0, script.stderr);
      assert.equal(script.stdout.replaceAll("\r\n", "\n"), ledger(run(rule)));
    }
  }
});

test("a pinned baseline follows each sample and never switches the current rule", () => {
  const a = { ...defaultRule, method: "forecast", cost: 1 };
  const b = { ...defaultRule, sample: 4 };
  const paired = comparison(a, b);
  assert.equal(paired.length, 6);
  assert.deepEqual(paired.map(row => row.delta), paired.map(({sample}) =>
    totals(run({...a,sample})).net - totals(run({...b,sample})).net));
  assert.equal(paired[0].delta, -60);
  assert.equal(paired[0].reference, -111);
  assert.equal(paired[0].net, -171);
  assert.equal(b.sample, 4);
  assert.equal(comparison(a, null)[0].delta, null);
});

test("only the public rule fields enter a data-only export", () => {
  const saved = JSON.parse(ruleJson({ ...defaultRule, secret: "ignored" }));
  assert.deepEqual(saved, {
    format: "kalshibot.rule.v1",
    sample: 1,
    rule: { method: "yes", limit: 60, size: 5, min_edge: 2, cost: 0, move: 0 },
  });
  assert.throws(() => ruleJson({ ...defaultRule, method: "call" }));
});

test("the final 12 markets can depend on a single positive contribution", () => {
  const { earlier, later, scenarios, skipped } = stressTest(defaultRule, null);
  assert.deepEqual([earlier.net, later.net, later.withoutBest], [-419, 308, -75]);
  assert.equal(later.bestMarket, 42);
  assert.equal(later.reference, null);
  assert.equal(later.delta, null);
  assert.equal(later.deltaWithoutBest, null);
  assert.deepEqual(later.contributions.map(r => r.market), Array.from({length:12}, (_, i) => 37+i));
  assert.deepEqual(scenarios.map(r => [r.extra, r.net, r.withoutBest]), [
    [0, 308, -75], [1, 273, -105], [2, 239, -134],
  ]);
  assert.deepEqual(skipped, []);
});

test("paired results remove the same event from both rules and include forecast charges", () => {
  const other = {...defaultRule, method: "forecast", cost: 1, sample: 6};
  const { later, scenarios } = stressTest(defaultRule, other);
  assert.deepEqual([later.reference, later.delta, later.deltaWithoutBest, later.bestDeltaMarket],
    [-16, 324, 1, 37]);
  assert.deepEqual(scenarios.map(r => [r.delta, r.deltaWithoutBest]), [[324,1],[305,-13],[286,-26]]);
  assert.equal(other.sample, 6);
  for (let sample=1; sample<=6; sample++) {
    const a = {...defaultRule, sample};
    const b = {...other, sample};
    const forward = stressTest(a,b), inverse = stressTest(b,a);
    for (const [i, row] of forward.scenarios.entries()) {
      assert.equal(row.delta, -inverse.scenarios[i].delta);
      assert.equal(row.delta, row.net - row.reference);
      assert.ok(row.deltaWithoutBest <= row.delta);
    }
  }
});

test("price stress reruns fills, leaves zero gains alone and flags unsupported moves", () => {
  const skippedAll = stressTest({...defaultRule, method: "forecast", limit: 1, cost: 1}, null);
  assert.equal(skippedAll.later.fills, 0);
  assert.equal(skippedAll.later.withoutBest, -12);
  assert.equal(skippedAll.later.bestMarket, null);
  const frozen = stressTest(defaultRule, {...defaultRule, move: 10});
  assert.deepEqual(frozen.skipped, [1, 2]);
  assert.equal(frozen.scenarios.length, 1);
  assert.deepEqual(stressTest({...defaultRule, move:9}, null).skipped, [2]);
  const limit = stressTest({...defaultRule, limit: 22}, null);
  assert.ok(limit.scenarios[2].fills < limit.later.fills);
  assert.throws(() => stressTest(defaultRule, {...defaultRule, limit:NaN}));
});


test("the 2¢ move on sample 5 gains by skipping a losing entry", () => {
  const rule = {...defaultRule, sample: 5, method: "forecast", cost: 1};
  const { later, scenarios } = stressTest(rule, null);
  const { impact, net } = scenarios[2];
  assert.equal(later.impact, null);
  assert.equal(impact.baseline, null);
  assert.deepEqual([later.net, net], [186, 346]);
  assert.deepEqual(impact.rule, {
    kept: 15, removed: 4, price: -30, skipped: 184, fees: 6, net: 160,
    missed: [{market: 40, count: 4, side: "yes", original: 46, revised: 48,
              reason: "edge", won: false}],
  });
});

test("every stressed rule and pinned comparison reconciles to the last 12 markets", () => {
  for (const sample of [1,2,3,4,5,6]) {
    for (const method of ["yes", "no", "forecast"]) {
      for (const limit of [1,23,42,50,60,71,91,99]) {
        for (const size of [1,5,20]) {
          const rule = {...defaultRule, sample, method, limit, size, move: sample, cost: 7};
          const pinned = {...defaultRule, method: "forecast", cost: 45, min_edge: sample};
          const {later, scenarios} = stressTest(rule, pinned);
          for (const row of scenarios.slice(1)) {
            const {rule:a, baseline:b} = row.impact;
            for (const m of [a,b]) {
              assert.equal(m.price + m.skipped + m.fees, m.net);
              assert.equal(m.removed, m.missed.reduce((n,r) => n + r.count, 0));
              assert.equal(m.skipped, m.missed.reduce((n,r) => n + r.count * (r.original - (r.won ? 100 : 0)), 0));
              assert.equal(m.price, -m.kept * row.extra || 0);
              assert.ok(m.missed.every(r => r.market >= 37 && r.revised === r.original + row.extra));
            }
            assert.equal(a.net, row.net - later.net);
            assert.equal(b.net, row.reference - later.reference);
            assert.equal(a.net - b.net, row.delta - later.delta);
          }
        }
      }
    }
  }
});


test("compare both rules net of costs by market, including a paid skip", () => {
  const before = run(defaultRule);
  const after = run({ ...defaultRule, method: "forecast", cost: 1 });
  const single = chartSeries(after, null);
  assert.deepEqual(single.moves, []);
  assert.equal(single.reference.at(-1), totals(after).gross);
  const pair = chartSeries(after, before);
  assert.deepEqual(pair.moves, [{ market: 8, gap: 491 }, { market: 19, gap: -411 }]);
  assert.deepEqual([pair.net[1], pair.reference[1]], [-1, 0]);
  assert.deepEqual([pair.net.at(-1), pair.reference.at(-1)], [-171, -111]);
  assert.equal(pair.net.length, 49);
  assert.equal(pair.reference.length, 49);
  assert.equal(pair.net[0], 0);
  assert.equal(pair.reference[0], 0);
});

test("show only real differences, break ties at the earliest market and reject mixed samples", () => {
  const none = run({...defaultRule, limit: 1});
  const cost = run({...defaultRule, limit: 1, method: "forecast", cost: 8});
  assert.deepEqual(chartSeries(none, none).moves, []);
  assert.deepEqual(chartSeries(none, cost).moves, [{market: 1, gap: 8}]);
  assert.deepEqual(chartSeries(cost, none).moves, [{market: 1, gap: -8}]);
  assert.throws(() => chartSeries(none, run({...defaultRule, sample: 2})));
  assert.throws(() => chartSeries(none, none.slice(1)));
  assert.throws(() => chartSeries(none, none.toReversed()));
});

test("all sample comparisons explain the exact gap including fees and forecast costs", () => {
  for (let sample = 1; sample <= 6; sample++) {
    for (const method of ["yes", "no", "forecast"]) {
      for (const cost of [0,1,100]) {
        const rule = {...defaultRule, sample, method, cost};
        const rows = run(rule);
        const other = run({...rule, method: "forecast", limit: 98, size: 20, move: 9});
        const {net, reference, moves} = chartSeries(rows, other);
        const gaps = rows.map((r, i) => r.net - other[i].net);
        let total = 0;
        for (const [i, gap] of gaps.entries()) {
          total += gap;
          assert.equal(net[i+1] - reference[i+1], total);
        }
        assert.deepEqual(moves.map(m => m.gap), [
          Math.max(...gaps, 0), Math.min(...gaps, 0),
        ].filter(Boolean));
        assert.equal(total, totals(rows).net - totals(other).net);
      }
    }
  }
});
