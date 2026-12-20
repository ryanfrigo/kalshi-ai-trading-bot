import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = (path) => readFileSync(new URL("../" + path, import.meta.url), "utf8");

test("the free investigation is the reviewed, standalone fictional export", () => {
  const html = source("public/investigation.html");
  // Updating this pin requires reviewing a fresh --demo export, including every input.
  assert.equal(createHash("sha256").update(html).digest("hex"),
    "d8f6f9c4e966ca5e04fb4cc0d9dfa6aadb0cd109a07ff1ed9c9faa0f18b1d1d5");
  assert.match(html, /kalshi-toolbox:fictional-investigation-v1/);
  assert.match(html, /connect-src 'none'/);
  assert.doesNotMatch(html, /https?:|fetch\(|localStorage|sendBeacon|NEXT_PUBLIC/);
  const script = html.split("<script>")[1].split("</script>")[0];
  const hash = createHash("sha256").update(script).digest("base64");
  assert.ok(html.includes("script-src 'sha256-" + hash + "'"));
  const example = JSON.parse(script.split("const example = ")[1].split(";\n")[0]);
  assert.equal(example.account_cents, 1028);
  assert.equal(example.before.linked_cents, 142);
  assert.equal(example.after.linked_cents, -240);
  assert.equal(example.after.excluded_cents, 1268);
  assert.deepEqual(example.after.sources.issues, ["mixed"]);
});

test("the case is available on the homepage and in both guide previews without checkout", () => {
  assert.match(source("lib/site.ts"), /INVESTIGATION_URL = "\/investigation\.html"/);
  assert.match(source("app/page.tsx"), /<Features/);
  assert.match(source("components/Features.tsx"), /"\/investigation\.html"/);
  assert.doesNotMatch(source("components/Features.tsx"), /GUIDE_CTA|checkout|process\.env/);
  for (const page of ["app/guide/page.tsx", "app/guide/sample/page.tsx"]) {
    assert.match(source(page), /<InvestigationPreview/);
  }
  const preview = source("components/InvestigationPreview.tsx");
  assert.match(preview, /href=\{INVESTIGATION_URL\}/);
  assert.doesNotMatch(preview, /GUIDE_CTA|checkout|process\.env/);
});
