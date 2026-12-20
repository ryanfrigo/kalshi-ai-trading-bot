import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { endpoints, fieldCount, searchFields } from "../lib/fields.ts";

test("each entry has its own official schema and one unit per field", () => {
  assert.equal(endpoints.length, 6);
  assert.equal(new Set(endpoints.map(e => e.path)).size, endpoints.length);
  for (const endpoint of endpoints) {
    assert.match(endpoint.path, /^\/(markets|portfolio)\//);
    assert.match(endpoint.schema, /^https:\/\/docs\.kalshi\.com\/api-reference\//);
    assert.equal(new Set(endpoint.rows.flatMap(row => row.names)).size, fieldCount([endpoint]));
    for (const row of endpoint.rows) {
      assert.ok(row.unit && row.names.length);
      for (const key of row.names) {
        assert.match(key, /^[a-z0-9_.]+$/);
        if (key.endsWith("_dollars") && !key.includes(".")) assert.equal(row.unit, "USD");
        if (key.endsWith("_fp")) assert.equal(row.unit, "Contracts");
      }
    }
  }
  assert.ok(fieldCount(endpoints) > 65);
});

test("fee_cost, direction, legacy units and price-size pairs remain distinct", () => {
  function units(scope, name) {
    return searchFields(name,scope).flatMap(e=>e.rows.filter(row=>row.names.includes(name)).map(row=>row.unit));
  }
  assert.deepEqual(units("Fills","fee_cost"),["USD"]);
  assert.deepEqual(units("Balance","balance"),["Cents"]);
  assert.deepEqual(units("Balance","portfolio_value_dollars"),["USD"]);
  assert.deepEqual(units("Positions","position_fp"),["Contracts"]);
  assert.deepEqual(units("Order book","orderbook_fp.yes_dollars"),["(USD, size)"]);
  for (const route of ["Fills","Orders"]) {
    for (const key of ["book_side","outcome_side"]) assert.deepEqual(units(route,key),["Direction"]);
    for (const key of ["action","side"]) assert.deepEqual(units(route,key),["Legacy"]);
  }
});

test("matches all terms in any order, case and common API spelling", () => {
  function matches(q,scope) {
    return searchFields(q,scope).flatMap(e=>e.rows.flatMap(r=>r.names));
  }
  const before = JSON.stringify(endpoints);
  assert.deepEqual(matches("  USD     Fee_cOsT   "),["fee_cost"]);
  assert.deepEqual(matches("executed nothing"),[]);
  assert.deepEqual(matches("orders remaining count"),["remaining_count_fp"]);
  assert.deepEqual(matches("positions","Fills"),[]);
  assert.deepEqual(matches("order id","Fills"),["order_id"]);
  assert.deepEqual(matches("order_id"),["order_id","order_id","client_order_id"]);
  assert.deepEqual(matches("order id"),["order_id","order_id","client_order_id"]);
  assert.deepEqual(matches("ticker","Orders"),["ticker"]);
  assert.deepEqual(matches("yes-ask-size"),["yes_ask_size_fp"]);
  assert.deepEqual(matches("*.fp","Orders"),["initial_count_fp","fill_count_fp","remaining_count_fp"]);
  assert.equal(matches("").length,fieldCount(endpoints));
  assert.deepEqual(matches("unrecognizedfield"),[]);
  assert.deepEqual(matches("","Unrecognized"),[]);
  assert.equal(JSON.stringify(endpoints),before);
});

test("the browser search is local and never uses its text in links", () => {
  const src=readFileSync("app/reference/kalshi-fields/FieldIndex.tsx","utf8");
  assert.doesNotMatch(src,/fetch\(|sendBeacon|<form|localStorage|sessionStorage|location\.|dangerouslySetInnerHTML|href=\{[^}]*query/);
  assert.match(src,/autoComplete="off"/);
});
