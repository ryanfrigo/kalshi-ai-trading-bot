import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import examples from "../lib/practice.json" with { type: "json" };
import { practice, starterCode, practiceSeed } from "../lib/practice.ts";
import { PREVIEW, setupCommands, starterFile, reportFile } from "../lib/quickstart.ts";
import { searchSite } from "../lib/find.ts";
import { localHref } from "../scripts/offline/links.ts";

test("one honest change to a fictional starter, with both losses intact", () => {
  assert.deepEqual(practice(6, 10), {
    seed: 6, count: 10, full: { contracts: 800, orders: 80, fees: 1102, net: -4432 },
    shown: { contracts: 503, orders: 80, fees: 713, net: -468 }, limited: 66,
  });
  // Later opportunities mean the same quantity can still have different costs.
  assert.deepEqual(practice(6, 1), {
    seed: 6, count: 1, full: { contracts: 80, orders: 80, fees: 142, net: -475 },
    shown: { contracts: 80, orders: 80, fees: 143, net: -477 }, limited: 15,
  });
});

test("all 60 runs keep both fill assumptions and integer cents", () => {
  assert.equal(examples.revision, PREVIEW);
  assert.equal(examples.source, "fictional");
  assert.equal(examples.runs.length, 60);
  const keys = new Set();
  for (const row of examples.runs) {
    const { seed, count, full, shown, limited } = row;
    keys.add(seed + "/" + count);
    assert.equal(practice(seed, count), row);
    for (const run of [full, shown]) {
      assert.deepEqual(Object.keys(run), ["contracts", "orders", "fees", "net"]);
      assert.ok(Object.values(run).every(Number.isSafeInteger));
      assert.ok(run.orders > 0 && run.fees >= 0);
      assert.ok(run.orders <= run.contracts && run.contracts <= run.orders * count);
    }
    assert.ok(Number.isInteger(limited) && limited >= 0);
  }
  assert.equal(keys.size, 60);
});

test("only the requested count changes in the installed starter", () => {
  const file = starterCode(10);
  assert.equal(createHash("sha256").update(file).digest("hex"),
    "31ff9bed0e9abb88f862f5506efa8eec74186f9c3bad15b777e7e7f2d4f3eae3");
  assert.equal(file.match(/^COUNT = 10$/gm).length, 1);
  for (let n = 1; n <= 10; n++) {
    assert.equal(starterCode(n), file.replace(/^COUNT = 10$/m, "COUNT = " + n));
    assert.equal(starterFile(n), "kalshibot_practice_" + n + ".py");
  }
});

test("installation, seed, report and reviewed Python file agree on both platforms", () => {
  for (const { seed, count } of examples.runs) {
    for (const os of ["unix", "windows"]) {
      const commands = setupCommands(os, { kind: "practice", seed, count });
      const bin = os === "unix" ? ".venv/bin/" : ".\\.venv\\Scripts\\";
      assert.equal(commands.length, 3);
      assert.ok(commands[1].endsWith("/archive/" + PREVIEW + '.zip"'));
      assert.equal(reportFile(seed, count), "practice-" + seed + "-" + count + ".html");
      assert.equal(commands[2], bin + "python -I -B -m kalshi_toolbox.cli practice --strategy " +
        starterFile(count) + " --seed " + seed + " --html " + reportFile(seed, count));
    }
  }
});

test("invalid values never reach a Python file or command", () => {
  for (const value of [-1, 0, 1.5, "1", "1\\nprint(1)", "6 && other", NaN, true, null, Infinity, {}, [1]]) {
    assert.throws(() => starterCode(value));
    assert.throws(() => starterFile(value));
    for (const [seed, count] of [[value, 3], [1, value], [7, 5], [6, 11]]) {
      assert.throws(() => practice(seed, count));
      assert.throws(() => reportFile(seed, count));
      assert.throws(() => setupCommands("unix", { kind: "practice", seed, count }));
    }
  }
});

test("only six exact starter links carry a seed, including in the file viewer", () => {
  for (let n = 1; n <= 6; n++) {
    const suffix = "#seed-" + n;
    assert.equal(practiceSeed(suffix), n);
    assert.equal(practiceSeed(localHref("/tools/bot-starter" + suffix, "")), n);
  }
  for (const invalid of ["", "#seed-06", "#seed-1 ", "#seed-6\\n", "#seed-2#seed-3", "#seed-0",
    "#seed-7", "#seed-2.5", "#seed-%36", "#practice-file", "#/other#seed-1", "#seed-6?value=secret"]) {
    assert.equal(practiceSeed(invalid), null);
  }
});

test("the starter is discoverable from setup, search and both builds", () => {
  const link = "/tools/bot-starter";
  for (const query of ["first bot", "starter", "practice", "build my own bot", "edit count"]) {
    assert.equal(searchSite(query, [], {})[0]?.href, link, query);
  }
  assert.equal(localHref(link,""), "#" + link);
  for (const file of ["components/HowItWorks.tsx", "components/Footer.tsx", "scripts/offline/index.tsx", "app/sitemap.ts"]) {
    assert.ok(readFileSync(file,"utf8").includes(link), file);
  }
});
