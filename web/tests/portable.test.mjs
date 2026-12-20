import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { localHref, locationParts, lessons } from "../scripts/offline/links.ts";
import { buildIndex } from "../scripts/offline/build.mjs";

const hash = text => createHash("sha256").update(text).digest("base64");

test("offline navigation keeps tool routes, deep links and section targets separate", () => {
  for (const [href, output] of [
    ["/", "#/"],
    ["/#tools", "#/#tools"],
    ["/guide/sample#last-call", "#/guide/sample#last-call"],
    ["/guide/sample#bill", "#/guide/sample#bill"],
    ["#content", "#/lab#content"],
    ["/tools/win-rate-lab", "#/tools/win-rate-lab"],
    ["/book-lab.html", "./lessons/book-lab.html"],
    ["/setup.html#answer", "./lessons/setup.html#answer"],
    ["https://example.org/#a", "https://example.org/#a"],
    ["data:text/csv,test", "data:text/csv,test"],
    ["//example.org/x", undefined],
    ["/other.html", undefined],
    ["/../other.html", undefined],
    ["/%2e%2e/local", undefined],
    ["javascript:alert(1)", undefined]
  ]) {
    assert.equal(localHref(href, "#/lab#calls"), output, href);
  }
  assert.deepEqual(locationParts("#/guide/sample#last-call"), ["/guide/sample", "last-call"]);
  assert.deepEqual(locationParts("#/lab"), ["/lab", ""]);
  assert.deepEqual(locationParts("#section"), ["/", "section"]);
  assert.deepEqual(locationParts(""), ["/", ""]);
});

test("the portable edition lists only the seven reviewed standalone exercises", () => {
  assert.deepEqual(lessons, [
    "book-lab.html", "investigation.html", "order-effects.html",
    "paper-ledger.html", "playbook.html", "setup.html", "start.html",
  ]);
  for (const lesson of lessons) {
    assert.equal(localHref("/" + lesson, ""), "./lessons/" + lesson);
    assert.match(readFileSync(new URL("../public/" + lesson, import.meta.url), "utf8"),
      /connect-src 'none'/);
  }
});

test("the static entry file embeds its assets and excludes analytics, counters and checkout", async () => {
  const original = process.env.NEXT_PUBLIC_GUIDE_URL;
  process.env.NEXT_PUBLIC_GUIDE_URL = "https://example.org/canary-unexpected";
  try {
    const html = await buildIndex();
    assert.equal(html, await buildIndex());
    assert.match(html, /<html lang="en">/);
    assert.match(html, /<noscript>[\s\S]*href="\.\/lessons\/start\.html"/);
    const reading = html.match(/<noscript>([\s\S]*?)<\/noscript>/)[1];
    assert.match(reading, /<summary>See the math/);
    assert.match(reading, /Only 304 calls match/);
    assert.match(reading, /All 306 calls now match/);
    for (const number of ["+$5.22", "-$5.42", "-$0.20", "+$0.21"]) assert.ok(reading.includes(number));
    assert.match(html, /connect-src 'none'/);
    assert.match(html, /form-action 'none'/);
    assert.match(html, /base-uri 'none'/);
    assert.doesNotMatch(html, /<script[^>]+src|<link[^>]+(?:stylesheet|preload)|@import\b/);
    assert.doesNotMatch(html, /(?:_vercel\/|api\.github\.com|canary-unexpected|NEXT_PUBLIC_|file:\/\/\/|\/Users\/|\/private\/tmp\/)/);
    const scripts = Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g));
    assert.equal(scripts.length, 1);
    assert.ok(html.includes("script-src 'sha256-" + hash(scripts[0][1]) + "'"));
    const css = html.match(/<style>([\s\S]*?)<\/style>/)[1];
    assert.match(css, /font\/woff2/);
    assert.match(css, /image\/svg\+xml/);
    assert.match(css, /\.sr-only\b/);
    assert.doesNotMatch(css, /url\((?!["']?data:)/);
    assert.ok(Buffer.byteLength(html) < 1_000_000);
  } finally {
    if (original === undefined) delete process.env.NEXT_PUBLIC_GUIDE_URL;
    else process.env.NEXT_PUBLIC_GUIDE_URL = original;
  }
});
