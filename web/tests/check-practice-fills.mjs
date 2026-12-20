// Run with the Python interpreter from a clean Quickstart install.
import { spawnSync } from "node:child_process";
import assert from "node:assert/strict";
import { explainFills, fillsCsv } from "./practice-exports.mjs";
import { PREVIEW } from "../lib/quickstart.ts";

const python = process.argv[2] ?? "python";
const check = spawnSync(python, ["-I", "-B", "scripts/export-practice-fills.py", "--all"], {
  encoding: "utf8", timeout: 180_000, maxBuffer: 2_000_000,
});
if (check.error) throw check.error;
assert.equal(check.status, 0, "Check the installed preview and Python starter.");
assert.equal(check.stderr, "");
const data = JSON.parse(check.stdout);
assert.equal(data.source, "fictional");
assert.equal(data.revision, PREVIEW);
assert.equal(data.runs.length, 60);

for (const [index, { seed, count, pairs }] of data.runs.entries()) {
  assert.equal(index, (count - 1) * 6 + seed - 1);
  const { rows } = explainFills(seed, count);
  const [, ...csv] = fillsCsv(seed, count).trim().split("\r\n");
  for (const set of [pairs, rows, csv]) assert.equal(set.length, 80);
  for (const [i, pair] of pairs.entries()) {
    const { full: a, shown: b, payout } = rows[i];
    assert.equal(a.count, count);
    assert.deepEqual([a.day, a.price, b.day, b.price, b.count, payout, a.fee, b.fee, a.net, b.net],
      pair, "Mismatch at seed " + seed + ", count " + count + ", market " + (i + 1));
    const [day, price, later, shownPrice, qty, paid, fee, shownFee, net, shownNet] = pair;
    const afterSize = qty * (paid - price) - fee;
    const afterPrice = qty * (paid - shownPrice) - fee;
    assert.equal(csv[i], ["fictional", seed, count, i + 1, paid, day, count, price, fee, net,
      later, qty, shownPrice, shownFee, shownNet, afterSize - net, afterPrice - afterSize,
      shownNet - afterPrice, shownNet - net].join(","));
  }
}
console.log("9,600 fictional fills and 4,800 CSV comparisons matched the installed Python replay.");
