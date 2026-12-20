import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { cases, revisions, replyLines, pythonFile, filename } from "../lib/contribute.ts";

test("only the highlighted field changes and both levels are practiced", () => {
  assert.equal(cases.length,4);
  assert.deepEqual(cases.map(c => c.expected), ["reject","accept","reject","reject"]);
  const constant = {
    yes_dollars: [["0.4800","5.00"]],
    no_dollars: [["0.5000","3.00"]],
  };
  const metadata = [
    ["status_code",206,false],["status_code",200,false],
    ["success",false,true],["empty_body",true,false],
  ];
  for (const [i,entry] of cases.entries()){
    const lines = replyLines(entry);
    const [key,value,nested] = metadata[i];
    const flag = {[key]:value};
    const marked = lines.filter(line=>line.highlight);
    assert.equal(marked.length,1);
    assert.match(marked[0].text,new RegExp('"'+ key +'": '+value));
    assert.deepEqual(JSON.parse(lines.map(line=>line.text).join("\n")),
      nested ? {orderbook_fp:{...constant,...flag}} : {orderbook_fp:constant,...flag});
  }
});

test("the download is one fixed, readable, standard library regression example", () => {
  assert.equal(filename,"test_book_reply.py");
  assert.match(pythonFile,/^"""[\s\S]*import unittest/m);
  assert.match(pythonFile,/from kalshi_toolbox.utils.orderbook import read_book/);
  assert.doesNotMatch(pythonFile,/subprocess|import os|\bsocket\b|https?:|\b(?:eval|exec|open)\(|api_key/i);
  assert.equal(pythonFile.match(/def test_/g).length,4);
  for (const c of cases) assert.ok(pythonFile.includes("def test_"+c.id+"("));
  const guide = readFileSync(new URL("../README.md",import.meta.url),"utf8");
  const exercise = guide.split("## Try a first contribution")[1].split("## Local development")[0];
  const commits = [...exercise.matchAll(/\/commit\/([0-9a-f]{40})/g)].map(hit => hit[1]);
  assert.deepEqual(commits, [revisions.before,revisions.after]);
  assert.equal(revisions.before,"a14f50be00baae92bac6a61447821e1b1a857f26");
  assert.equal(revisions.after,"d1f2dc9333e5559024647481d8d61c4e7dc6a17f");
});

test("the case is discoverable in both the site and self-contained edition", () => {
  for (const path of ["components/Community.tsx","lib/find.ts","app/sitemap.ts","scripts/offline/index.tsx"]) {
    const body = readFileSync(new URL("../"+path,import.meta.url),"utf8");
    assert.match(body,/\/contribute\b/,path);
  }
});
