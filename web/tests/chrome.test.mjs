import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";

const read = path => readFileSync(path, "utf8");

test("every UI class referenced from a CSS module has a selector", () => {
  const missing = [];
  for (const dir of ["components", "app"]) {
    for (const name of readdirSync(dir, { recursive: true })) {
      if (!name.endsWith(".tsx")) continue;
      const file = join(dir, name);
      const source = read(file);
      for (const [, binding, path] of source.matchAll(/import (\w+) from "([.][^"]+\.module\.css)"/g)) {
        const styles = read(join(dirname(file), path));
        for (const [, token] of source.matchAll(new RegExp("\\b" + binding + "\\.(\\w+)", "g"))) {
          if (!new RegExp("\\." + token + "\\b").test(styles)) missing.push(file + " → " + token);
        }
      }
    }
  }
  assert.deepEqual(missing, []);
});

test("the social preview uses local artwork, a 1200 by 630 capture and the project mark", () => {
  const html = read("scripts/share-card.html");
  assert.match(html, /Kalshi strategy<br>builder/);
  assert.match(html, /Run it in Python/);
  assert.match(html, /terrain\.svg/);
  assert.doesNotMatch(html, /https?:|<script|[0-9]% profit/i);
  const png = readFileSync("public/og-image.png");
  assert.equal(png.toString("ascii",1,4), "PNG");
  assert.equal(png.readUInt32BE(16), 1200);
  assert.equal(png.readUInt32BE(20), 630);
  for (const font of ["geist-latin", "geist-mono-latin"]) {
    assert.equal(readFileSync("public/fonts/" + font + ".woff2").toString("ascii",0,4), "wOF2");
  }
  assert.match(read("public/fonts/OFL.txt"), /SIL OPEN FONT LICENSE/);
});

test("link previews point to the page a visitor shared", async () => {
  const { pageMetadata } = await import("../lib/metadata.ts");
  for (const canonical of ["/","/replay","/lab","/guide","/guide/sample","/reference/kalshi-fields","/reference/checkup",
    "/tools/bot-starter","/tools/kalshi-edge-calculator","/tools/kalshi-fee-calculator","/tools/win-rate-lab"]) {
    const data = pageMetadata({ title:"Example", description:"A short example", canonical });
    assert.equal(data.alternates.canonical, canonical);
    assert.equal(data.openGraph.url, canonical);
    assert.equal(data.openGraph.title, data.twitter.title);
    assert.equal(data.description, data.openGraph.description);
    assert.equal(data.twitter.images[0].url, "/og-image.png");
    assert.equal(read("app" + (canonical === "/" ? "" : canonical) + "/page.tsx").includes("pageMetadata("),true);
  }
});

test("the static playbook uses the same pinned demo with no embedded scripts or remote assets", () => {
  const html = read("public/playbook.html");
  const pin = read("lib/quickstart.ts").match(/PREVIEW = "([0-9a-f]{40})"/)[1];
  assert.ok(html.includes("/archive/" + pin + ".zip"));
  assert.ok(html.includes("demo --quiet --seed 6 --html"));
  assert.ok(html.includes("demo --quiet --seed 2"));
  assert.doesNotMatch(html, /<(?:script|iframe|form|img)\b|\ssrc=|unsafe-inline|@import|url\(/i);
  const css = html.split("<style>")[1].split("</style>")[0];
  const hash = createHash("sha256").update(css).digest("base64");
  assert.ok(html.includes("style-src 'sha256-" + hash + "'"));
  assert.ok(html.includes("default-src 'none'") && html.includes("connect-src 'none'"));
});

test("tool and guide links fetch pages only after a visitor chooses them", () => {
  for (const dir of ["components", "app"]) {
    for (const name of readdirSync(dir, { recursive: true })) {
      if (!name.endsWith(".tsx")) continue;
      const file = join(dir, name);
      for (const [tag] of read(file).matchAll(/<Link\b[^>]+/g)) {
        assert.match(tag, /\bprefetch=\{false\}/, file);
      }
    }
  }
});
