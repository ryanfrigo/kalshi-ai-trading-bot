import assert from "node:assert/strict";
import test from "node:test";
import { compareFills, quote, evaluate, oppositeValues } from "../lib/quotes.ts";

test("the same ten fills compare one order with ten independent orders", () => {
  const result = compareFills(40, 10, "taker", 0, "cent", 10);
  assert.deepEqual(result.single, quote(40, 10, "taker", 0));
  assert.deepEqual(result.shared, result.single);
  assert.equal(result.separate.fee, 20);
  assert.equal(result.separate.total, 420);
  assert.equal(result.separate.breakEven, 42);
  assert.deepEqual(result.rows.map(r => r.units), Array(10).fill(1));
  assert.deepEqual(result.rows.map(r => r.rebateMicros), [0,0,0,10000,0,0,10000,0,0,10000]);
  assert.equal(result.rows.at(-1).carryMicros, 2000);
  assert.equal(evaluate(result.shared, 41.8, 1000).ev, 1);
  assert.equal(evaluate(result.separate, 41.8, 1000).ev, -2);
  const exact = compareFills(40, 10, "taker", 0, "direct", 10);
  assert.equal(exact.shared.fee, 16.8);
  assert.equal(exact.separate.fee, 16.8);
});

test("round the model fee before applying each balance adjustment", () => {
  const r = compareFills(9, 3, "maker", 0, "direct", 3);
  // Each paid maker fill costs $0.00143325 before its first rounding.
  assert.equal(r.rows[0].tradeMicros, 1434);
  assert.deepEqual(r.rows.map(row => row.carryMicros), [66,32,98]);
  assert.equal(r.single.fee, 0.43);
  assert.equal(r.shared.fee, 0.44);
  assert.equal(r.separate.fee, 0.45);
});

test("distribute whole contracts, assigning one extra to the earliest fills", () => {
  const r = compareFills(40, 10, "taker", 2, "cent", 3);
  assert.deepEqual(r.rows.map(row => row.units), [4,3,3]);
  assert.equal(r.shared.total, 437);
  assert.equal(r.separate.total, 439);
  assert.equal(r.separate.breakEven, 43.9);
  assert.deepEqual(compareFills(70, 1, "none", 1, "cent", 1).separate, quote(70, 1, "none", 1));
});

test("never show costs for invalid inputs or an impossible split", () => {
  for (const n of [0, -1, 11, 0.5, "1", true, NaN, Infinity, null]) {
    assert.equal(compareFills(50, 20, "taker", 1, "direct", n), null);
  }
  assert.equal(compareFills(40, 3, "taker", 0, "direct", 4), null);
  for (const [k,v] of [[0,0], [1,1.5], [2,"other"], [3,6], [4,"other"]]) {
    const a = [40,10,"maker",1,"cent",3];
    a[k] = v;
    assert.equal(compareFills(...a), null);
  }
});

test("show a hypothetical forecast only when fees can flip the sign at one-basis-point precision", () => {
  const plan = (price, count, role, extra, grid, fills) =>
    oppositeValues(compareFills(price, count, role, extra, grid, fills));
  assert.deepEqual(plan(40, 10, "taker", 0, "cent", 10), {
    probability: 41.85, shared: 1.5, separate: -1.5,
  });
  assert.equal(plan(40, 10, "taker", 1, "cent", 10).probability, 42.85);
  // Equal fees or a difference too small to change the sign. Exact zero is not a gain.
  assert.equal(plan(40, 10, "none", 0, "cent", 10), null);
  assert.equal(plan(9, 3, "maker", 0, "direct", 3), null);
  assert.equal(plan(99, 10, "taker", 5, "cent", 10), null);
  assert.equal(plan(40, 10, "taker", 0, "cent", 1), null);
});

test("full price range matches an independent integer calculation on both grids", () => {
  const ceil = (n,d) => (n+d-1n)/d;
  for (const [model,bps] of [["maker",175n],["taker",700n],["none",0n]]) {
    for (let price=1; price<100; price++) {
      for (const [rounding,grid] of [["cent",10000n],["direct",100n]]) {
        for (const [n,pieces] of [[1,1],[9,5],[12,10],[50,8],[313,7],[999999,10],[1000000,9]]) {
          const extra = price%6;
          const result = compareFills(price,n,model,extra,rounding,pieces);
          const {single,shared,separate,rows} = result;
          const example = oppositeValues(result);
          // The next point above the cheaper cost must be strictly below
          // the more expensive cost. Include 100%, exclude both exact ties.
          const units = BigInt(n);
          const first = BigInt(shared.costHundredths) / units + 1n;
          assert.equal(Boolean(example), first <= 10_000n && first * units < BigInt(separate.costHundredths));
          if (example) {
            const { probability } = example;
            assert.ok(example.shared > 0 && example.separate < 0);
            assert.equal(example.shared, evaluate(shared,probability,100).ev);
            assert.equal(example.separate, evaluate(separate,probability,100).ev);
          }
          assert.deepEqual(single,quote(price,n,model,extra,rounding));
          assert.equal(rows.length,pieces);
          assert.equal(rows.reduce((sum,row)=>sum+row.units,0),n);
          const rate = bps*BigInt(price*(100-price));
          let raw=0n, gross=0n, refunds=0n;
          for (const row of rows) {
            const trade=ceil(rate*BigInt(row.units),100n);
            const charge=ceil(trade,grid)*grid;
            assert.equal(row.tradeMicros,Number(trade));
            assert.equal(row.roundingMicros,Number(charge-trade));
            assert.ok(row.rebateMicros>=0 && row.rebateMicros<=Number(charge));
            raw+=trade;
            gross+=charge;
            refunds+=BigInt(row.rebateMicros);
            // Whole-cent principal, uniform rate and a strictly positive
            // fee or no excess imply less than one grid of carry.
            const net=ceil(raw,grid)*grid;
            assert.equal(row.carryMicros,Number(net-raw));
            assert.equal(gross-refunds,net);
          }
          for (const [scenario,fee] of [[shared,ceil(raw,grid)*grid],[separate,gross]]) {
            const cost=BigInt((price+extra)*n)*10000n+fee;
            assert.equal(scenario.fee,Number(fee)/10000);
            assert.equal(scenario.costHundredths,Number(cost/100n));
            assert.equal(scenario.breakEven,Number(ceil(cost,100n*BigInt(n)))/100);
          }
        }
      }
    }
  }
});
