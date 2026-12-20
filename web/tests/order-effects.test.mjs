import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const html = readFileSync(new URL("../public/order-effects.html", import.meta.url), "utf8");
const inline = (tag) => html.split("<" + tag + ">")[1].split("</" + tag + ">")[0];
const run = vm.runInNewContext(inline("script") + "\nprojectFill", Object.create(null), { timeout: 500 });

test("the lab is reachable from account, calculator and AI learning pages", () => {
  const source = (path) => readFileSync(new URL("../" + path, import.meta.url), "utf8");
  assert.ok(source("lib/site.ts").includes('ORDER_EFFECT_URL = "/order-effects.html"'));
  for (const path of ["components/Footer.tsx", "app/tools/CalculatorPage.tsx", "app/lab/page.tsx", "app/reference/kalshi-fields/page.tsx"]) {
    assert.ok(source(path).includes("href={ORDER_EFFECT_URL}"), path);
  }
  assert.ok(source("app/sitemap.ts").includes("/order-effects.html"));
});

test("the page is standalone and locks its scripts and styles to the shipped bytes", () => {
  assert.ok(html.includes("default-src 'none'"));
  assert.ok(html.includes("connect-src 'none'"));
  for (const tag of ["script", "style"]) {
    const hash = createHash("sha256").update(inline(tag)).digest("base64");
    assert.ok(html.includes(tag + "-src 'sha256-" + hash + "'"));
  }
  assert.doesNotMatch(html, /unsafe-inline|<iframe|<form|<script\s+src|\son\w+\s*=|\.innerHTML/iu);
  assert.doesNotMatch(inline("script"), /\b(fetch|XMLHttpRequest|sendBeacon|WebSocket|localStorage|sessionStorage|cookie|eval)\b/u);
  assert.match(html, /<noscript>/u);
});

test("the six YES example is flat at six, and opens only the excess on the NO side", () => {
  const value = run("flip");
  assert.equal(value.source, "fictional");
  assert.equal(value.position_before, "6.00");
  assert.equal(value.position_after, "-2.00");
  assert.equal(value.yes_price_cents, 63);
  assert.equal(value.closed, "6.00");
  assert.equal(value.opened, "2.00");
  assert.equal(value.book_side, "ask");
  assert.equal(run("flip", 599).effect, "reduced");
  assert.equal(run("flip", 600).effect, "closed");
  assert.equal(run("flip", 601).effect, "flipped");
  assert.equal(run("flip", 0).effect, "unfilled");
});

test("each hundredth conserves contracts and changing the wording keeps the same position", () => {
  for (const [name, before, size, sign] of [
    ["flip", 600, 900, -1], ["trim", -750, 400, 1],
    ["add", 300, 500, 1], ["open", 0, 500, -1],
  ]) {
    for (let n = 0; n <= size; n++) {
      const result = run(name, n, false);
      const other = run(name, n, true);
      assert.equal(result.position_after, ((before + sign * n) / 100).toFixed(2));
      assert.equal(Math.round(Number(result.closed) * 100) + Math.round(Number(result.opened) * 100), n);
      assert.equal(result.price_cents + other.price_cents, 100);
      assert.equal(result.action, "buy");
      assert.equal(other.action, "sell");
      assert.equal(other.side, result.equivalent.side);
      for (const key of ["book_side", "yes_price_cents", "position_after", "opened", "closed", "max_close", "effect", "opposes_position"]) {
        assert.equal(result[key], other[key]);
      }
    }
  }
});

test("unknown cases and fills outside the grid cannot produce a projection", () => {
  for (const n of [true, null, 0.1, "4", NaN, Infinity, -1, 901]) {
    assert.throws(() => run("flip", n));
  }
  assert.throws(() => run("__proto__", 0));
  assert.throws(() => run("flip", 800, "false"));
  assert.throws(() => run("trim", 401));
});
