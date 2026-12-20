import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import bundle from "../lib/workbench-source.json" with { type: "json" };
import { defaultRule, run, ledger, python, orderCap, totals } from "../lib/workbench.ts";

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
