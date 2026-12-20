import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { defaultRule, stressTest } from "../lib/workbench.ts";

const root = fileURLToPath(new URL("../../", import.meta.url));
const hasPython = existsSync(root + "kalshi_toolbox/paper/holdout.py");

test("the stress view matches the offline paper study across six samples", {
  skip: hasPython ? false : "Requires the Python package alongside web/",
}, () => {
  const forecast = {...defaultRule, method: "forecast", cost: 1};
  const rules = [
    [defaultRule, null],
    [defaultRule, forecast],
    [forecast, defaultRule],
    [{...forecast, size:20, limit:99, cost:100, min_edge:1}, {...defaultRule, method:"no"}],
    [{...defaultRule, size:1, limit:1}, {...forecast, move:9}],
    [{...defaultRule, method:"no", move:10}, {...forecast, move:1, size:3}],
  ];
  const inputs = [1,2,3,4,5,6].flatMap(sample =>
    rules.map(([a,b]) => [{...a, sample}, b]));
  const script = `
import json, sys
sys.path.insert(0, ".")
from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.study import synthetic
from kalshi_toolbox.workbench import Rule
def rule(data):
    return Rule(**{k:v for k,v in data.items() if k != "sample"}) if data else None
def effect(d):
    if not d:
        return None
    assert d["added_contracts"] == d["forecast_effect_cents"] == d["switched_markets"] == 0
    return [d["common_contracts"], d["removed_contracts"], d["price_cents"],
            d["removed_gross_cents"], d["fee_effect_cents"], d["net_cents"]]
def compact(r):
    left, right = r["summary"], r.get("comparison", {})
    return [left["trades"], left["net_cents"], left["without_best_event_cents"],
            right.get("net_cents"), r.get("net_difference_cents"),
            r.get("difference_without_best_event_cents"),
            effect(r.get("change_from_holdout", {}).get("A")),
            effect(r.get("change_from_holdout", {}).get("B"))]
out = []
for a,b in json.load(sys.stdin):
    result = check_holdout(*synthetic(a["sample"]), rule=rule(a), other=rule(b), percent=25, explain=True)
    out.append([compact(s) for s in [result["earlier"], result["holdout"], *result["stress"]]])
print(json.dumps(out))
`;
  const py = spawnSync("python3", ["-ISB", "-c", script], {
    cwd:root, input:JSON.stringify(inputs), env:{PATH:process.env.PATH}, timeout:10000, encoding:"utf8",
  });
  assert.equal(py.status, 0, py.stderr);
  const effect = d => d ? [d.kept, d.removed, d.price, d.skipped, d.fees, d.net] : null;
  const actual = inputs.map(([a,b]) => {
    const { earlier, scenarios } = stressTest(a,b);
    return [earlier, ...scenarios].map(r =>
      [r.fills, r.net, r.withoutBest, r.reference, r.delta, r.deltaWithoutBest,
       effect(r.impact?.rule), effect(r.impact?.baseline)]);
  });
  assert.deepEqual(actual, JSON.parse(py.stdout));
});
