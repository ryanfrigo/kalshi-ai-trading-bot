import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { play, requestLog } from "../lib/timing.ts";

const repo = fileURLToPath(new URL("../../", import.meta.url));
const hasPaper = existsSync(join(repo, "kalshi_toolbox/paper/forecasts.py"));
const python = {skip: hasPaper ? false : "Requires the Python package alongside web/"};

test("only a snapshot at or after the reply can fill, at most once per event", () => {
  for (let delay = 0; delay <= 4000; delay++) {
    const r = play(delay, 1);
    const early = delay <= 1000, late = delay <= 3000;
    assert.equal(r.net, early ? 660 : late ? 52 : -4);
    assert.equal(r.contracts, early ? 20 : late ? 4 : 0);
    assert.equal(r.score, late ? 0.19 : null);
    assert.equal(r.net, r.gross - r.fees - r.calls);
  }
  assert.equal(play(1001, 14).net, 0);
  assert.equal(play(1001, 15).net, -4);
  assert.equal(play(null, 1).net, -4);
  assert.equal(play(null, 0).net, 0);
  assert.notEqual(requestLog(null, 1), requestLog(4000, 1));
});

test("download contains four fictional attempts, including unanswered calls", () => {
  const rows = requestLog(null, 3).trim().split("\n").map(JSON.parse);
  assert.equal(rows.length, 4);
  for (const [n, r] of rows.entries()) {
    assert.deepEqual(r, {
      ticker:"SIM-"+(n+1), request_id:"DEMO-SIM-"+(n+1), requested_at:"2031-03-0"+(n+1)+"T00:59:59Z",
      available_at:null, yes_pct:null, cost_microusd:30000,
    });
  }
  const first = delay => JSON.parse(requestLog(delay, 0).split("\n")[0]).available_at;
  assert.equal(first(0), "2031-03-01T00:59:59Z");
  assert.equal(first(999), "2031-03-01T00:59:59.999Z");
  assert.equal(first(3000), "2031-03-01T01:00:02Z");
  assert.equal(first(3001), "2031-03-01T01:00:02.001Z");
});

test("keep bad timing and billing values out of the log and the chart", () => {
  for (const fn of [play, requestLog]) {
    for (const bad of [-1, true, undefined, 0.1, NaN, "", {}, 4001, Infinity]) {
      assert.throws(() => fn(bad, 1), RangeError);
      assert.throws(() => fn(1, bad), RangeError);
    }
    assert.throws(() => fn(1, null), RangeError);
    assert.throws(() => fn(1, 26), RangeError);
  }
});

test("default timing presets reproduce the public JSONL examples byte for byte", python, () => {
  for (const [delay, name] of [[1000, "early"], [1001, "late"]]) {
    assert.equal(requestLog(delay, 1), readFileSync(join(repo, "examples/forecast_pair/"+name+".jsonl"), "utf8"));
  }
});

test("replaying the browser download in Python matches the on-screen report", python, () => {
  const dir = mkdtempSync(join(tmpdir(), "fictional-timing-"));
  const file = join(dir, "requests.jsonl");
  try {
    for (const [delay, cost] of [[0,0],[999,1],[1000,25],[1001,1],[3000,14],[3001,2],[4000,0],[null,1]]) {
      writeFileSync(file, requestLog(delay, cost));
      const py = spawnSync("python3", ["-SB", "-m", "kalshi_toolbox.paper",
        "--books", "examples/forecast_pair/two_quotes.jsonl", "--outcomes", "examples/forecast_pair/outcomes.jsonl",
        "--rule", "examples/forecast.json", "--requests", file,
        "--compare-requests", "examples/forecast_pair/early.jsonl", "--json"], {
        cwd:repo, env:{PATH:process.env.PATH, HOME:dir}, encoding:"utf8", timeout:10000,
      });
      assert.equal(py.status, 0, py.stderr);
      const {summary:r, net_difference_cents:gap} = JSON.parse(py.stdout);
      const p = play(delay, cost);
      assert.equal(p.net, r.net_cents);
      assert.equal(p.net - 660, gap);
      assert.equal(p.calls, r.forecast_cost_cents);
      assert.equal(p.fees, r.fees_cents);
      assert.equal(p.contracts, r.contracts);
      assert.equal(p.score, r.forecast_brier ?? null);
      assert.equal(r.unanswered_requests, delay === null ? 4 : 0);
    }
  } finally {
    rmSync(dir, {recursive:true, force:true});
  }
});
