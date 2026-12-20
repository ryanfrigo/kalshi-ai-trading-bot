import assert from "node:assert/strict";
import test from "node:test";
import { buildSync } from "esbuild";
import { PREVIEW } from "../lib/quickstart.ts";

// Bundle the same local fixture, imports and TypeScript as the offline edition.
const { outputFiles: [source] } = buildSync({
  entryPoints: ["lib/comparison-report.ts"], bundle: true, write: false,
  platform: "node", format: "esm", logLevel: "silent",
});
const { comparisonReport } = await import("data:text/javascript;base64," +
  Buffer.from(source.contents).toString("base64"));

test("every comparison saves the full set and explicitly identifies the selected sample", () => {
  const amounts = ["447.82", "638.88", "402.32", "547.99", "677.37", "569.39", "655.60"];
  for (const [index, amount] of amounts.entries()) {
    const omit = index || undefined;
    const { html, file } = comparisonReport(omit);
    const label = omit ? "Without seed " + omit : "All 6 seeds";
    const name = omit ? "without-" + omit : "all-6";
    const leader = omit === 2 ? "Signal bot" : "Always YES";
    assert.equal(file, "kalshibot-simulation-" + name + ".html");
    assert.equal(comparisonReport(omit).html, html);
    assert.ok(html.includes('<strong>' + label + '</strong><span>' + leader + ' leads by $' + amount));
    assert.equal(html.match(/aria-current="true"/g)?.length, 1);
    assert.ok(html.includes('aria-current="true">\n      <th scope="row">' + label + "</th>"));
    assert.equal((html.match(/class="out"/g) ?? []).length, omit ? 1 : 0);
    if (omit) assert.ok(html.includes('scope="row">' + omit + " <small>Out</small>"));
    for (const value of [...amounts, "+$4,754.01", "-$714.99", "-$0.80", "+$473.43", "-$310.42", PREVIEW]) {
      assert.ok(html.includes(value), value);
    }
    assert.ok(html.includes('Fictional simulation'));
    assert.ok(html.includes("default-src 'none'"));
    assert.doesNotMatch(html, /<(?:script|link|a\b|form|iframe|img)|\son\w+\s*=|url\(|https?:|file:|javascript:/i);
  }
});

test("report names and text reject unknown seeds, external data and markup", () => {
  for (const value of [null, "", 0, -1, 7, 3.5, false, "1", [2], NaN, Infinity, "</title>", {seed: 1}]) {
    assert.throws(() => comparisonReport(value), RangeError);
  }
});
