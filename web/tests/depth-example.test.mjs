import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = path => readFileSync(new URL("../" + path, import.meta.url), "utf8");
const digest = (text, format) => createHash("sha256").update(text).digest(format);
const html = source("public/book-lab.html");
const script = html.split("<script>")[1].split("</script>")[0];

test("only the reviewed standalone fictional order book is served", () => {
  assert.equal(digest(html, "hex"),
    "553d1735c5701726bf5ba927db348e8a3e5e6963bcc205113e1db0802228bfa6");
  assert.match(html, /kalshi-toolbox:fictional-book-v1/);
  assert.match(html, /connect-src 'none'/);
  assert.ok(html.includes("script-src 'sha256-" + digest(script, "base64") + "'"));
  assert.doesNotMatch(html, /https?:|fetch\(|localStorage|sendBeacon|NEXT_PUBLIC/);
});

test("both calculator previews match the direct scenario at the chosen cap", () => {
  const rows = JSON.parse(script.split("const cases = ")[1].split(";\n")[0]);
  assert.equal(rows.length, 66);
  const page = source("app/tools/CalculatorPage.tsx");
  const yes = rows.filter(row => row.side === "yes" && row.contracts === "10.00");
  for (const [limit, filled, direct, other] of [
    [43, "6.50", "43.73", "43.85"], [45, "10.00", "44.78", "44.80"],
  ]) {
    // The slider maps every cap to the last eligible ask.
    const sample = yes.filter(row => Number(row.limit_dollars) <= limit / 100).at(-1);
    assert.equal(sample.filled, filled);
    assert.equal(sample.precision.direct.break_even_pct, direct);
    assert.equal(sample.precision.non_direct.break_even_pct, other);
    assert.ok(page.includes(limit + '¢</th><td><i aria-hidden="true" /><span>' + filled + "</span></td><td>" + direct + "%"));
  }
});

test("calculators and sample open a separate tab without forwarding inputs", () => {
  assert.match(source("lib/site.ts"), /DEPTH_URL = "\/book-lab\.html"/);
  for (const file of ["app/tools/CalculatorPage.tsx", "app/guide/sample/page.tsx"]) {
    assert.match(source(file), /href=\{DEPTH_URL\}[^>]*target="_blank" rel="noopener noreferrer"/);
  }
  assert.match(source("app/tools/CalculatorPage.tsx"), /href=\{DEPTH_URL\} download/);
});
