import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { GITHUB_URL, PREVIEW, setupCommands } from "../lib/quickstart.ts";

const source = path => readFileSync(new URL("../" + path, import.meta.url), "utf8");
const archive = GITHUB_URL + "/archive/" + PREVIEW + ".zip";

test("the regular setup commands, source links and sample data identify one public revision", () => {
  assert.equal(GITHUB_URL, "https://github.com/ryanfrigo/kalshi-ai-trading-bot");
  assert.match(PREVIEW, /^[a-f0-9]{40}$/);
  assert.equal(JSON.parse(source("lib/checkup-samples.json")).revision, PREVIEW);
  assert.ok(source("scripts/export-checkup.py").includes('REVISION = "' + PREVIEW + '"'));
  assert.ok(source("public/playbook.html").includes(archive));
  assert.ok(source("public/setup.html").includes(PREVIEW));
  const revision = JSON.parse(source("lib/restart.json")).revision;
  assert.equal(revision, PREVIEW);
  assert.ok(source("scripts/export-restart.py").includes('REVISION = "' + revision + '"'));
  const testLink = GITHUB_URL + "/blob/" + revision + "/tests/test_journal_restart.py";
  const readme = source("README.md");
  assert.equal(readme.split(testLink).length, 2);
  const refs = Array.from(readme.matchAll(/\/(?:tree|blob)\/([0-9a-f]{40})/g), m => m[1]);
  assert.ok(refs.length >= 4);
  assert.deepEqual([...new Set(refs)], [PREVIEW]);
});

for (const os of ["unix", "windows"]) {
  const path = os === "unix" ? ".venv/bin/" : ".\\.venv\\Scripts\\";
  const first = (os === "unix" ? "python3.12" : "py -3.12") + " -m venv .venv";
  test(os + " uses a virtual environment and keeps the simulation install small", () => {
    for (let seed = 1; seed <= 6; seed++) {
      assert.deepEqual(setupCommands(os, {kind:"demo", seed}), [
        first,
        path + 'python -m pip install "' + archive + '"',
        path + "kalshi-bot demo --quiet --seed " + seed + " --html",
      ]);
    }
  });

  test(os + " checks a fixed fill example without passing through calculator values", () => {
    assert.deepEqual(setupCommands(os, {kind:"fills", price:"untrusted", contracts:1}), [
      first,
      path + 'python -m pip install "' + archive + '"',
      path + "python -B -m kalshi_toolbox.agent.fill_costs --demo",
    ]);
  });

  test(os + " installs the MCP extra before requesting the four offline lab checks", () => {
    assert.deepEqual(setupCommands(os, {kind:"lab"}), [
      first,
      path + 'python -m pip install "kalshi-ai-trading-bot[mcp] @ ' + archive + '"',
      path + "kalshi-lab-mcp --check",
    ]);
  });
}

test("the command builder rejects unknown targets and arbitrary command fragments", () => {
  for (const seed of [-1, 0, 1.5, 7, NaN, Infinity, true, "2", "2\nother", {toString:()=>"6"}]) {
    assert.throws(() => setupCommands("unix", {kind:"demo", seed}));
  }
  assert.throws(() => setupCommands("unix", {kind:"account"}));
  assert.throws(() => setupCommands("linux", {kind:"lab"}));
});
