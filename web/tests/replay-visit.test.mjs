import test from "node:test";
import assert from "node:assert/strict";
import { buildSync } from "esbuild";

const { outputFiles: [bundle] } = buildSync({
  entryPoints: ["lib/replay-visit.ts"], bundle: true, write: false,
  platform: "node", format: "esm", logLevel: "silent",
});
const { isReplayVisit } = await import("data:text/javascript;base64," +
  Buffer.from(bundle.contents).toString("base64"));

const visit = {
  bot: "signal", seed: 6, scans: 8, frame: null, comparison: 2,
  target: "bill", costs: true, comparing: false, commands: false, top: 415,
};

test("a replay return contains only bundled choices and a link position", () => {
  for (const bot of ["signal","always"]) for (let seed = 1; seed <= 6; seed++) {
    for (let scans = 0; scans <= 24; scans++) {
      assert.ok(isReplayVisit({ ...visit, bot, seed, scans }));
    }
  }
  assert.ok(isReplayVisit({ ...visit, target:"starter", costs:false }));
  assert.ok(isReplayVisit({ ...visit, frame: 0, comparison: 6, comparing: true, commands: true, top: -9 }));
});

test("malformed history cannot reach setup commands, scroll targets or replay indexes", () => {
  for (const bad of [null, false, [], "", Object.create(visit), {...visit, url: "extra"}]) {
    assert.equal(isReplayVisit(bad), false);
  }
  for (const [field, cases] of Object.entries({
    target: ["", "arbitrary-id", "#bill", ["starter"], true],
    costs: [null, 1, "true"],
    bot: [1, "manual", "always ", ["signal"]],
    seed: [null, true, -1, 0, 7, "1", 2.5],
    scans: [-1, 25, "1", false, 1.5],
    frame: [-1, "2", 0.5, Infinity, 500],
    comparison: [-1, 7, "5", 1.25],
    comparing: [0, null], commands: [1, "true"], top: [1.5, "320", NaN, Infinity, 1e25],
  })) {
    for (const value of cases) assert.equal(isReplayVisit({...visit, [field]: value}), false);
  }
});
