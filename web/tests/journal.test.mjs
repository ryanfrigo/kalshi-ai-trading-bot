import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { PREVIEW, setupCommands } from "../lib/quickstart.ts";

const read = path => readFileSync(new URL("../" + path, import.meta.url),"utf8");
const results = { timeout: "pending", accepted: "no_receipt", partial: "matched", lost: "conflict" };
const names = Object.keys(results);

for (const os of ["unix","windows"]) {
  const python = os === "unix" ? ".venv/bin/python" : ".\\.venv\\Scripts\\python";
  test(os + " can only run named, isolated recovery examples", () => {
    for (const name of names) {
      const [first,install] = setupCommands(os,{kind:"demo",seed:1});
      assert.deepEqual(setupCommands(os,{kind:"journal",name}),[
        first,install,python+" -B -m kalshi_toolbox.agent.journal_check --example "+name,
      ]);
    }
    for (const name of ["", "PATH", "../sample", "timeout; whoami", "partial\n", "toString", ["timeout"], 2, null, undefined]) {
      assert.throws(()=>setupCommands(os,{kind:"journal",name}));
    }
  });
}

test("the guide uses the installed check for every fictional copy",()=>{
  const data = JSON.parse(read("lib/journal-examples.json"));
  assert.equal(data.revision,PREVIEW);
  assert.deepEqual(Object.keys(data.examples),names);
  assert.deepEqual(Object.keys(data).sort(),["examples","revision"]);
  for (const [id,record] of Object.entries(data.examples)) {
    const {report,facts}=record;
    assert.deepEqual(Object.keys(record).sort(),["facts","report"]);
    assert.deepEqual(Object.keys(report).sort(),["code","example","message","review_required","scope"]);
    assert.equal(report.example,id);
    assert.equal(report.code,results[id]);
    assert.equal(report.review_required,id!=="partial");
    assert.equal(report.scope,"fictional_example");
    assert.ok(report.message.length>15);
    assert.equal(facts.index,true);
    assert.equal(facts.journal,id!=="lost");
    assert.equal(facts.acknowledged,id==="accepted" || id==="partial");
    assert.equal(facts.requested,id==="lost"?null:5);
    assert.equal(facts.limitCents,id==="lost"?null:60);
    assert.equal(facts.filled,id==="partial"?1.25:null);
    assert.equal(facts.fillCents,id==="partial"?50:null);
    assert.equal(facts.remainderCanceled,id==="partial");
    assert.deepEqual(Object.keys(facts).sort(),["acknowledged","fillCents","filled","index","journal","limitCents","remainderCanceled","requested"]);
  }
  assert.doesNotMatch(JSON.stringify(data),/client_order_id|sample-request|ticker|order_id|rationale|[A-Za-z]:\\\\|\/Users\//);
});

test("recovery runs in place and accepts no private evidence",()=>{
  const page=read("app/reference/checkup/page.tsx");
  const guide=read("app/reference/checkup/Guide.tsx");
  const example=read("app/reference/checkup/Recovery.tsx");
  assert.match(page,/href="#journal"/);
  assert.match(guide,/href="#journal"/);
  assert.match(example,/id="journal"/);
  assert.match(example,/SetupConsole/);
  assert.match(example,/journal-examples\.json/);
  assert.match(example,/aria-pressed=/);
  assert.doesNotMatch(example,/<input|<textarea|<form|fetch\(|\.readText\(|localStorage|indexedDB|sessionStorage|\.innerHTML|dangerouslySetInnerHTML/i);
});
