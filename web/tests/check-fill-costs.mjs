// Optional integration check against the installed Python preview. Uses
// synthetic whole contracts at a single price and no other execution costs.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { compareFills } from "../lib/quotes.ts";

const python = process.argv[2] ?? "python";
const script = [
  "import json, sys",
  "from kalshi_toolbox.agent.fill_costs import compare",
  "for line in sys.stdin:",
  "    print(json.dumps(compare(json.loads(line))['precision']))",
].join("\n");

function run(args, input = "") {
  const result = spawnSync(python, ["-I", "-B", ...args], {
    input, encoding: "utf8", timeout: 20_000, maxBuffer: 8_000_000,
  });
  if (result.error) throw result.error;
  assert.equal(result.status, 0, "Check the installed Python preview.");
  assert.equal(result.stderr, "");
  return result.stdout.trim();
}

const usd = micros => (micros / 1e6).toFixed(6);
function expected(price, quantity, model, grid, fills) {
  const plan = compareFills(price, quantity, model, 0, grid, fills);
  const sum = field => usd(plan.rows.reduce((s, row) => s + row[field], 0));
  function charges(q, shared) {
    return {
      trade_fee_dollars: sum("tradeMicros"),
      rounding_dollars: sum("roundingMicros"),
      rebate_dollars: usd(shared ? plan.rebateMicros : 0),
      ...(shared ? { carry_dollars: usd(plan.rows.at(-1).carryMicros) } : {}),
      fee_dollars: (q.fee / 100).toFixed(6),
      cash_dollars: (q.total / 100).toFixed(6),
      win_dollars: (q.profit / 100).toFixed(6),
      loss_dollars: (-q.total / 100).toFixed(6),
      break_even_pct: q.breakEven.toFixed(2),
    };
  }
  return {
    one_order: charges(plan.shared, true),
    separate_orders: charges(plan.separate, false),
    extra_cost_dollars: usd(plan.rebateMicros),
  };
}

const cases = [];
for (let price = 1; price <= 99; price++) {
  for (const model of ["taker", "maker", "none"]) {
    for (const [count, fills] of [[1, 1], [3, 3], [10, 3], [10, 10], [131, 7], [1_000_000, 9]]) {
      cases.push([price, count, model, fills]);
    }
  }
}
const rows = cases.map(([price, count, model, fills]) => JSON.stringify({
  fills: Array.from({ length: fills }, (_, i) => ({
    contracts: String(Math.floor(count / fills) + Number(i < count % fills)),
    price_usd: (price / 100).toFixed(2),
    role: model === "none" ? "maker" : model,
    multiplier: model === "none" ? "0" : "1",
  })),
}));
const results = run(["-c", script], rows.join("\n") + "\n").split("\n");
assert.equal(results.length, cases.length);
for (const [i, [price, count, model, fills]] of cases.entries()) {
  const pair = JSON.parse(results[i]);
  assert.deepEqual(pair, {
    direct: expected(price, count, model, "direct", fills),
    non_direct: expected(price, count, model, "cent", fills),
  }, cases[i].join(" / "));
}

const moduleName = "kalshi_toolbox.agent.fill_costs";
const demo = JSON.parse(run(["-m", moduleName, "--demo", "--json"]));
assert.equal(demo.source, "fictional");
assert.deepEqual(demo.precision.non_direct, expected(40, 10, "taker", "cent", 10));
assert.deepEqual(demo.precision.direct, expected(40, 10, "taker", "direct", 10));
assert.match(run(["-m", moduleName, "--demo"]), /41\.70%[\s\S]*42\.00%/);
console.log("Matched both precision settings for " + cases.length + " fill plans and the Python demo.");
