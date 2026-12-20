import assert from "node:assert/strict";
import test from "node:test";
import { forecastTrial, forecastJson } from "../lib/forecast.ts";
import { searchSite } from "../lib/find.ts";
import { localHref } from "../scripts/offline/links.ts";

test("five ferry fills and one train fill reproduce the public Python reversal", () => {
  const result = forecastTrial(5, 70, false);
  assert.equal(result.ferryError, 0.09);
  assert.equal(result.trainError, 0.49);
  assert.equal(result.fill.error.toFixed(5), "0.15667");
  assert.equal(result.fill.gain.toFixed(5), "0.09333");
  assert.equal(result.event.error, 0.29);
  assert.equal(result.event.gain, -0.04);
  assert.deepEqual(forecastTrial(1, 70, false).fill, result.event);
});

test("all slider positions use paired outcomes, including ties and reversals", () => {
  for (let n = 1; n <= 9; n++) {
    for (let p = 5; p <= 95; p++) {
      const result = forecastTrial(n, p, false);
      const outcomes = [...Array(n).fill(1), 0];
      const average = rows => rows.reduce((total, y) => total + (p/100 - y)**2, 0)/rows.length;
      for (const [rows, metric] of [[outcomes, result.fill], [[1,0], result.event]]) {
        assert.ok(Math.abs(metric.error - average(rows)) < 1e-14);
        assert.ok(Math.abs(metric.gain - (0.25 - average(rows))) < 1e-14);
        assert.equal(metric.gain === 0, p === 50);
      }
      assert.ok(result.event.gain <= 0);
      const gap = forecastTrial(n, p, true);
      assert.deepEqual(gap.fill, result.fill);
      assert.equal(gap.event, null);
    }
  }
});

test("the paired input is deterministic fictional JSON with one record per fill", () => {
  for (const missing of [false,true]) {
    const json = forecastJson(5,70,missing);
    assert.equal(json,forecastJson(5,70,missing));
    const {source,rows} = JSON.parse(json);
    assert.equal(source,"fictional");
    assert.equal(rows.length,6);
    assert.deepEqual(rows.map(t=>t.won),[true,true,true,true,true,false]);
    assert.deepEqual(rows.slice(0,5).map(t=>t.event_ticker),Array(5).fill("FERRY"));
    assert.equal(rows[5].event_ticker,missing ? undefined : "TRAIN");
    for (const row of rows) {
      assert.equal(row.how, "settled");
      assert.equal(row.est_prob,0.70);
      assert.equal(row.price,0.50);
      assert.ok(Date.parse(row.closed) > Date.parse(row.opened));
    }
    assert.doesNotMatch(json, /order_id|subaccount|client_id|balance|http:|https:|<|file:|token/i);
  }
});

test("the sample builder accepts only fixed, bounded settings", () => {
  for (const args of [[0,70,false],[10,70,false],[4.5,70,false],["1",70,false],[1,4,false],
    [2,96,false],[4,NaN,true],[5,60.5,true],[8,"55",false],[1,50,0],[7,70,{}]]) {
    assert.throws(()=>forecastTrial(...args),RangeError);
    assert.throws(()=>forecastJson(...args),RangeError);
  }
});

test("forecast scoring has a distinct result on the site and in the ZIP", () => {
  for (const phrase of ["Brier","ferry fills","event weight","forecast lab","forecast error"]) {
    const found = searchSite(phrase,[],[]);
    assert.equal(found[0]?.href, "/tools/forecast-lab",phrase);
    assert.equal(localHref(found[0].href,""),"#/tools/forecast-lab");
  }
});
