import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { PREVIEW, setupCommands } from "../lib/quickstart.ts";
import { searchSite } from "../lib/find.ts";
import { localHref } from "../scripts/offline/links.ts";

const read = path => readFileSync(new URL("../" + path, import.meta.url),"utf8");
const a = {request:1,order:1,market:1};
const b = {request:2,order:2,market:1};
const cases = {
  rollback: ["restore_short", true, [a,b], [a]],
  restored: ["restore_matched", false, [a,b], [a,b]],
  duplicate: ["shared_ids", true, [a], [a]],
  shared: ["shared_market", true, [a], [b]],
  separate: ["no_overlap", false, [a], [{...b,market:2}]],
};

test("both journals pass alone, but their records can tell a different story together", () => {
  const source = read("lib/comparisons.json");
  assert.doesNotMatch(source, /sample-order|second-order|sample-request|second-request|client_order_id|rationale|\.jsonl|\/Users\//);
  const data = JSON.parse(source);
  assert.deepEqual(Object.keys(data).sort(), ["examples", "revision"]);
  assert.equal(data.revision, PREVIEW);
  assert.deepEqual(Object.keys(data.examples), Object.keys(cases));
  for (const [name,[code,review,left,right]] of Object.entries(cases)) {
    const actual = data.examples[name];
    assert.ok(actual.report.message.length > 15);
    assert.deepEqual(actual, {
      report:{scope:"fictional_example",example:name,code,message:actual.report.message,review_required:review},
      left,right,checks:["matched","matched"],
    });
  }
});

test("only the five fixed comparison choices add commands for both systems", () => {
  for (const platform of ["unix","windows"]) {
    const [init,install] = setupCommands(platform,{kind:"demo",seed:6});
    const bin = platform === "unix" ? ".venv/bin/" : ".\\.venv\\Scripts\\";
    for (const name of Object.keys(cases)) {
      assert.deepEqual(setupCommands(platform,{kind:"journal",name}), [
        init,install,bin+"python -B -m kalshi_toolbox.agent.journal_check --example "+name,
      ]);
    }
    for (const name of ["--restore", "separate ", "separate\n", "shared&", ["shared"], "duplicate;echo"]) {
      assert.throws(() => setupCommands(platform,{kind:"journal",name}));
    }
  }
});

test("the comparison is reachable from the crash test and the offline index",()=>{
  const path="/reference/journals";
  for (const phrase of ["journal comparison","old backup","compare journals","restore","overlap"]) {
    assert.equal(searchSite(phrase, [], {})[0]?.href, path, phrase);
  }
  assert.equal(localHref(path,"#/reference/restart"),"#"+path);
  for (const file of ["app/reference/restart/page.tsx","app/sitemap.ts","scripts/offline/index.tsx"]) {
    assert.ok(read(file).includes(path), file);
  }
  assert.ok(read("app/reference/journals/page.tsx").includes('canonical: "'+path+'"'));
});
