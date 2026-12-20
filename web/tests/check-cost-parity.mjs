// Optional integration check. Run from the site root with the pinned Python
// preview installed. No shell, account, provider or live market data required.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmdirSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { costCsv, modelCurve, planJson } from "./cost-exports.mjs";

const python = process.argv[2] ?? "python";
function invoke(args, input, code) {
  const run = spawnSync(python, ["-I", "-B", ...args], {
    input, encoding: "utf8", timeout: 10_000,
  });
  if (run.error) throw run.error;
  assert.equal(run.status, code, "Unexpected exit. Check the installed preview and Python version.");
  assert.equal(run.stderr, "");
  return run.stdout.trim();
}

const tool = ["-m", "kalshi_toolbox.agent.scan_plan", "--stdin", "--json"];
const usd = cents => (cents / 100).toFixed(6);
let count = 0;
for (const bot of ["signal", "always"]) {
  for (let seed = 1; seed <= 6; seed++) {
    const curve = modelCurve(bot, seed);
    for (const row of curve.rows) {
      const input = planJson({ kind: "plan", bot, seed, scans: row.scans });
      const over = row.scans > curve.budgetScans;
      const receipt = JSON.parse(invoke(tool, input, Number(over)));
      assert.equal(receipt.source, "scenario");
      assert.equal(receipt.status, over ? "over_budget" : "within_budget");
      assert.equal(receipt.calls_per_day, row.calls);
      assert.equal(receipt.total_calls, row.calls * curve.days);
      assert.equal(receipt.daily_cost_usd, (row.dailyMicros / 1e6).toFixed(6));
      assert.equal(receipt.run_cost_usd, usd(row.costCents));
      assert.equal(receipt.adjusted_net_usd, usd(row.netCents));
      assert.equal(receipt.budget_scans_per_day, curve.budgetScans);
      const limit = receipt.covered_scans_per_day;
      assert.equal(limit === null ? null : Math.min(limit, 24), curve.coveredScans);
      count++;
    }
  }
}
assert.equal(count, 300);
assert.equal(JSON.parse(invoke(tool, "{}", 2)).status, "withheld");

const folder = mkdtempSync(join(tmpdir(), "cost-parity-"));
const sheet = join(folder, "examples.csv");
const plan = join(folder, "example.json");
const csv = costCsv("signal", 6, 10);
const json = planJson({ kind: "plan", bot: "signal", seed: 6, scans: 10 });
const [header, ...lines] = csv.trimEnd().split("\r\n");
const check = ["scripts/check-model-costs.py", sheet];
const fail = "Check failed. Use the original fictional export and the matching plan.";
try {
  writeFileSync(sheet, csv);
  writeFileSync(plan, json);
  assert.match(invoke(check, "", 0), /All 300 simulated costs match/);
  assert.match(invoke([...check, plan], "", 0), /selected plan also matches/);
  for (const changed of [
    header + "\r\n" + lines.slice(1).join("\r\n"),
    csv + lines[0] + "\r\n",
    csv.replace(lines[0], lines[1]),
    csv.replace("source,", "account,"),
    csv.replace("simulation,", "=1+1,"),
    csv.replace(",false,30,", ",true,30,"),
    csv.replace(",true,30,", ",false,30,"),
    csv.replace(",7000,", ",7001,"),
    csv.replace(",343,", ",344,"),
    csv + " ".repeat(120_000),
  ]) {
    assert.notEqual(changed, csv);
    writeFileSync(sheet, changed);
    assert.equal(invoke(check, "", 1), fail);
  }
  writeFileSync(sheet, csv);
  for (const changed of [
    planJson({ kind: "plan", bot: "always", seed: 6, scans: 10 }),
    json.replace('"scans_per_day": 10', '"scans_per_day": 11'),
    json.replace('"days": 30', '"days": 30.0'),
    json.replace("{", '{"days":30,'),
    json.replace("{", '{"unexpected":"private",'),
    json + " ".repeat(4096),
    "{}",
  ]) {
    assert.notEqual(changed, json);
    writeFileSync(plan, changed);
    assert.equal(invoke([...check, plan], "", 1), fail);
  }
} finally {
  for (const file of [sheet, plan]) {
    try { unlinkSync(file); } catch (error) { if (error.code !== "ENOENT") throw error; }
  }
  rmdirSync(folder);
}
console.log("300 browser plans match Python. Altered exports and invalid input were rejected.");
