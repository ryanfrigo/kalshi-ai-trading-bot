import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { DAILY_BUDGET_MICROS, planScans, lastCall } from "../lib/scan-cost.ts";
import { chapters, workbook, bookMetadata } from "../lib/workbook.ts";
import { checkoutUrl } from "../lib/checkout.ts";

test("the two identical displayed totals fall on opposite sides of the cap", () => {
  const ex = lastCall;
  assert.deepEqual(ex.plan, { markets: 20, scans: 12, extraPercent: 19 });
  const cost = planScans(ex.plan);
  assert.equal(cost.extraCalls, 46);
  assert.equal(ex.attempt, 286);
  assert.equal(ex.attempt, cost.calls);
  assert.equal(ex.before, 1_995_000);
  assert.equal(ex.before + ex.charge, ex.after);
  assert.equal(ex.after, cost.dailyMicros);
  assert.equal(ex.after - DAILY_BUDGET_MICROS, 2_000);
  assert.ok(ex.before < DAILY_BUDGET_MICROS);
  assert.equal(ex.roundedBefore, "$2.00");
  assert.equal(ex.roundedAfter, ex.roundedBefore);
  assert.equal(cost.scansWithinBudget, 11);
});

test("the preview has a real workbook and no placeholder offer or price", () => {
  for (const candidate of [undefined, "", "/guide", "http://example.invalid", "javascript:alert(1)"]) {
    const doc = bookMetadata(checkoutUrl(candidate));
    assert.equal(doc["@type"], "Book");
    assert.equal(doc.name, "Build & Run an AI Kalshi Bot");
    assert.equal(doc.numberOfPages, 28);
    assert.equal(doc.numberOfPages, workbook.pages);
    assert.equal(workbook.checks, 12);
    assert.ok(!("offers" in doc));
    assert.doesNotMatch(JSON.stringify(doc), /InStock|OutOfStock|price|Offer|49\.00/);
  }
});

test("only an explicitly configured example has a purchase destination", () => {
  const target = "https://example.invalid/edition?id=1";
  const offer = bookMetadata(checkoutUrl(target)).offers;
  assert.equal(offer["@type"], "Offer");
  assert.equal(offer.url, target);
  assert.equal(offer.price, "49.00");
  assert.equal(offer.priceCurrency, "USD");
  assert.equal(offer.price, workbook.price.toFixed(2));
});

test("each chapter and appendix has its correct page and a working free tool", () => {
  assert.deepEqual(chapters.map((c) => c.n), ["01","02","03","04","05","06","A","B"]);
  assert.deepEqual(chapters.map((c) => c.page), [4,7,10,13,16,19,22,24]);
  assert.equal(new Set(chapters.map(c => c.tool)).size, chapters.length);
  for (const c of chapters) {
    assert.match(c.tool, /^\/[a-z0-9/.-]+$/);
    assert.ok(!c.tool.includes("..") && !c.tool.includes("//"));
    const target = c.tool.endsWith(".html") ? "public" + c.tool : "app" + c.tool + "/page.tsx";
    assert.equal(existsSync(target), true, target);
    assert.ok(c.exercise.length > 10 && c.points.length > 0);
  }
});

test("the first exercise has a keyboard and no-script path into the planner", () => {
  const page = readFileSync("app/guide/page.tsx", "utf8");
  assert.match(page, /<details/);
  assert.match(page, /<summary/);
  assert.match(page, /\/guide\/sample#last-call/);
  assert.doesNotMatch(page, /use client|localStorage|OutOfStock|\/subscription/);
  const planner = readFileSync("app/guide/sample/ScanPlanner.tsx", "utf8");
  assert.match(planner, /id="last-call"/);
  assert.match(planner, /setPlan\(lastCall\.plan\)/);
});

test("the free learning paths lead to the workbook before any external checkout", () => {
  for (const path of ["app/guide/sample/page.tsx", "app/reference/kalshi-fields/page.tsx",
    "components/Community.tsx", "components/Footer.tsx", "app/tools/CalculatorPage.tsx"]) {
    const text = readFileSync(path, "utf8");
    assert.match(text, /href="\/guide(?:#chapters)?"/, path);
    assert.doesNotMatch(text, /GUIDE_CTA|GUIDE_URL|GET THE FULL GUIDE|The full guide|\$49|WATCH_URL/, path);
  }
  assert.doesNotMatch(readFileSync("lib/site.ts", "utf8"), /\/subscription|WATCH_URL/);
});
