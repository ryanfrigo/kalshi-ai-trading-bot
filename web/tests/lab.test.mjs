import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = path => readFileSync(new URL("../" + path, import.meta.url), "utf8");
const examples = JSON.parse(source("lib/lab-cases.json"));
const result = call => call.response.result;

test("the AI lab replays only fictional, closed examples without sensitive fields", () => {
  assert.deepEqual(Object.keys(examples).sort(),
    ["book_demo", "ownership_demo", "payoff_demo", "statement_demo"]);
  for (const [name, calls] of Object.entries(examples)) {
    assert.equal(calls.length, name === "statement_demo" ? 5 : 3);
    for (const call of calls) {
      assert.equal(call.request.name, name);
      assert.equal(call.response.fictional, true);
      assert.doesNotMatch(JSON.stringify(call), /https?:|[\\/]|ticker|api_key|password|credential|confirm"|order_id|client_order_id|database/i);
    }
  }
});

test("the three order limits show no fill, a partial fill and a complete fill", () => {
  const books = examples.book_demo;
  assert.deepEqual(books.map(item => item.request.arguments.limit_cents), [40,43,45]);
  assert.deepEqual(books.map(item => result(item).filled), ["0.00","6.50","10.00"]);
  assert.deepEqual(books.map(item => result(item).remaining), ["10.00","3.50","0.00"]);
  assert.deepEqual(books.map(item => result(item).precision.direct.break_even_pct),
    [null, "43.73", "44.78"]);
});

test("the same account can have a negative journal sample after matching the receipt", () => {
  const states = examples.ownership_demo.map(result);
  assert.deepEqual(states.map(s => s.account_cents), [1028,1028,1028]);
  assert.deepEqual(states.map(s => s.stressed_journal_cents), [142,-240,-262]);
  for (const state of states) {
    assert.ok(state.review_required && state.issues.includes("mixed"));
    assert.equal(state.journal_cents + state.excluded_cents, state.account_cents);
  }
});

test("cash and inventory mismatches withhold all amounts, including the prior valid answer", () => {
  const [valid, cash, inventory] = examples.statement_demo.map(result);
  assert.equal(valid.metrics.net_pnl_usd, "-0.085000");
  assert.deepEqual(cash, {status:"withheld",issue:"cash",row:5});
  assert.deepEqual(inventory, {status:"withheld",issue:"inventory",row:5});
});

test("a balanced ledger still needs a matched fee on each fill and complete pages", () => {
  const calls = examples.statement_demo.slice(3);
  assert.deepEqual(calls.map(c => c.request.arguments.mismatch), ["swapped_fees", "missing_page"]);
  assert.deepEqual(calls.map(result), ["fee", "cursor"].map(issue => ({
    status: "withheld", issue, checkpoints: "balanced", evidence: "fills",
  })));
  const ui = source("app/lab/Lab.tsx");
  assert.match(ui, /Swapped fees/);
  assert.match(ui, /Missing page/);
  assert.match(source("app/lab/page.tsx"), /14 fictional tool calls/);
});

test("extra cents per contract move break-even by the same number of points", () => {
  assert.deepEqual(examples.payoff_demo.map(c => result(c).stressed.break_even_pct),
    [41.7,42.7,46.7]);
});

test("the local tour is the reviewed portable download and the lab accepts no personal data", () => {
  const tour = source("public/start.html");
  assert.equal(createHash("sha256").update(tour).digest("hex"),
    "107215638eb1677c3c5fd7f516a816152f4e528943c6e3b3ed21c443de601bbc");
  assert.match(tour, /kalshi-toolbox:fictional-tour-v1/);
  const page = source("app/lab/page.tsx");
  assert.match(page, /href="\/start\.html" download/);
  assert.match(page, /\/docs\/AI_LAB\.md/);
  assert.doesNotMatch(source("app/lab/Lab.tsx"),
    /fetch\(|sendBeacon|<form|<input|dangerouslySetInnerHTML|localStorage|\blocation\.\w|NEXT_PUBLIC/);
});
