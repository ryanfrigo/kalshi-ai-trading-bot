import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import { PREVIEW, setupCommands } from "../lib/quickstart.ts";
import { searchSite } from "../lib/find.ts";

const data = JSON.parse(readFileSync(new URL("../lib/quarter.json",import.meta.url), "utf8"));
const {correction, path, matched} = data;

test("the corrected statement changes exactly one peak and keeps every losing month", () => {
  assert.equal(data.revision, PREVIEW);
  assert.equal(correction.source, "fictional");
  assert.equal(correction.status, "changed");
  assert.equal(correction.coverage_verified, false);
  assert.deepEqual(correction.inputs_changed, {ledgers:["2032-01"], receipts:[]});
  assert.deepEqual(Object.keys(correction.months),Object.keys(matched.months));
  const changed = [];
  for (const [period,measures] of Object.entries({...correction.months, quarter:correction.totals})) {
    const initial = period === "quarter" ? matched.totals : matched.months[period];
    for (const [key,pair] of Object.entries(measures)) {
      assert.equal(pair.before,initial[key]);
      if (pair.after !== pair.before) changed.push([period,key]);
    }
  }
  assert.deepEqual(changed, [["2032-01","max_observed_drawdown_pct"],["quarter","max_observed_drawdown_pct"]]);
  assert.deepEqual(correction.months["2032-02"].net_pnl_usd, {before:"-6.000000",after:"-6.000000"});
  assert.equal(correction.totals.max_observed_drawdown_pct.after, "6.444516");
});

test("the ten plotted levels agree with cash and transfers in both versions", () => {
  assert.deepEqual(path.map(x=>x.date),
    ["2032-01-01","2032-01-02","2032-01-03","2032-01-04","2032-02-02",
     "2032-02-03","2032-03-02","2032-03-03","2032-03-04","2032-04-01"]);
  for (const v of ["before","after"]) {
    const values = path.map(row=>row[v]);
    // Cash and marks in cents. A deposit follows January 3 and a withdrawal follows February 3.
    const peak = 9490 + 10 * (v === "before" ? 80 : 90);
    const unadjusted = [10000,peak,10190,15090,14790,14490,9535,9558,9635,9635];
    let index = 100;
    unadjusted.forEach((amount,i) => {
      if (i) index *= amount / (unadjusted[i-1] + (i === 3 ? 5000 : i === 6 ? -5000 : 0));
      assert.ok(Math.abs(values[i] - index) < 1e-8);
    });
    assert.equal(values.indexOf(Math.max(...values)),1);
    assert.equal(values.indexOf(Math.min(...values)),5);
    assert.equal((100*(1-values[5]/values[1])).toFixed(6),correction.totals.max_observed_drawdown_pct[v]);
    assert.equal((values.at(-1)-100).toFixed(6),correction.totals.time_weighted_return_pct[v]);
  }
});

test("revisions are searchable and reproducible without an account", () => {
  for (const query of ["report correction","peak drawdown","revised mark"]) {
    assert.equal(searchSite(query,[],{})[0]?.href,"/reference/revisions");
  }
  for (const platform of ["unix","windows"]) {
    const commands = setupCommands(platform,{kind:"revisions"});
    assert.deepEqual(commands.slice(0,2),setupCommands(platform,{kind:"demo",seed:1}).slice(0,2));
    assert.ok(commands.at(-1).endsWith("python -B -m kalshi_toolbox.agent.revisions --demo --json"));
  }
});
