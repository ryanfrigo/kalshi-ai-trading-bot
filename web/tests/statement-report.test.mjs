import assert from "node:assert/strict";
import test from "node:test";
import { buildSync } from "esbuild";
import { PREVIEW } from "../lib/quickstart.ts";

const { outputFiles:[asset] } = buildSync({
  entryPoints:["lib/statement-report.ts"], bundle:true, write:false,
  platform:"node", format:"esm", logLevel:"silent",
});
const { statementReport, periods, displayUsd, displayPct } = await import(
  "data:text/javascript;base64," + Buffer.from(asset.contents).toString("base64"));

test("the statement is a deterministic, script-free full quarter including the losing month",()=>{
  const result = statementReport("matched");
  const {file, html} = result;
  assert.deepEqual(statementReport("matched"),result);
  assert.equal(file,"kalshibot-fictional-q1-2032.html");
  for (const text of ["Fictional","January","February","March","Quarter",PREVIEW,
                       "−$3.65","−$6.00","+$0.90","+$1.45","−1.31%","5.54%","$50.00",
                       "92","$0.17","$0.02","$96.35","$100.00"]) assert.ok(html.includes(text),text);
  assert.match(html,/default-src 'none'/);
  assert.match(html,/coverage|completeness/i);
  assert.match(html,/ownership/i);
  assert.doesNotMatch(html,/<script|<form|<input|<iframe|<link|href=|src=|url\(|http:|https:|file:|ALPHA|BETA|client_order_id|<button/i);
  assert.equal(periods.length,4);
});

test("partial reports, private inputs and the withheld state cannot generate a statement",()=>{
  for (const state of ["conflict","missing","matched ",undefined,"jan","Q1",[],["matched"],"<b>",{state:"matched"}]) {
    assert.throws(()=>statementReport(state),RangeError);
  }
});

test("dollar and return formatting never silently drops the sign or a fraction of a cent",()=>{
  assert.equal(displayUsd("-3.650000"),"−$3.65");
  assert.equal(displayUsd("0.000000",true),"$0.00");
  assert.equal(displayUsd("1.450000",true),"+$1.45");
  assert.equal(displayPct("-1.310647"),"−1.31%");
  assert.equal(displayPct("5.535328"),"5.54%");
  for (const invalid of [0,undefined,"-0","0","0.015000","0.010000\n","1e-2","NaN",[]]) {
    assert.throws(()=>displayUsd(invalid),RangeError);
  }
});
