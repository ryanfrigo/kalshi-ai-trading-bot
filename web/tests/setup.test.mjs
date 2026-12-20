import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const html = readFileSync(
  new URL("../public/setup.html", import.meta.url),
  "utf8",
);
const get = (tag) => {
  const matches = [
    ...html.matchAll(new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`, "g")),
  ];
  assert.equal(matches.length, 1);
  return matches[0][1];
};
const plan = vm.runInNewContext(
  get("script") + "\nsetupPlan",
  Object.create(null),
  { timeout: 300 },
);
const names = [
  "python",
  "dependencies",
  "reports",
  "quote",
  "receipt",
  "sqlite",
];
const sources = ["source", "installed", "other"];
const scenarios = ["first", "missing", "failed"];
const systems = ["unix", "windows"];
const tour = (system) =>
  (system === "windows" ? "py -3.12" : "python3.12") + " -B -S cli.py tour";
const clone =
  "git clone --single-branch --branch review/verified-toolkit https://github.com/ryanfrigo/kalshi-ai-trading-bot.git kalshi-toolbox-preview";

test("setup uses its own hashed code and local tour, with no upload or free-text input", () => {
  for (const tag of ["script", "style"]) {
    const hash = createHash("sha256").update(get(tag)).digest("base64");
    assert.ok(html.includes(`${tag}-src 'sha256-${hash}'`));
  }
  for (const name of [
    "default-src",
    "connect-src",
    "form-action",
    "base-uri",
  ]) {
    assert.ok(html.includes(`${name} 'none'`));
  }
  assert.doesNotMatch(
    html,
    /<form\b|<textarea\b|<iframe\b|<img\b|\bsrc=|contenteditable|localStorage|sessionStorage|document\.cookie|navigator\.sendBeacon|\bfetch\(|XMLHttpRequest|innerHTML|document\.write|eval\(|unsafe-inline/i,
  );
  for (const [, attrs] of html.matchAll(/<input\b([^>]*)>/gi)) {
    assert.match(attrs, /type="(radio|checkbox)"/);
  }
  assert.ok(html.includes("<noscript>"));
  assert.match(html, /href="start.html"/);
  assert.ok(!/href="(?!start\.html|#)/.test(html));
});

test("first run follows the install source and does not touch a pre-existing folder", () => {
  for (const system of systems) {
    assert.equal(plan("source", system, "first", []).command, tour(system));
    assert.equal(
      plan("installed", system, "first", []).command,
      "kalshi-bot tour",
    );
    const fresh = plan("other", system, "first", []);
    assert.equal(fresh.command, clone);
    assert.match(fresh.description, /network|GitHub/);
    assert.doesNotMatch(fresh.command, /[;&|]/);
  }
});

test("a new clone can reproduce the same reviewed build used for the offline samples", () => {
  const {revision} = JSON.parse(readFileSync(new URL("../lib/checkup-samples.json", import.meta.url)));
  assert.match(revision, /^[a-f0-9]{40}$/);
  for (const system of systems) {
    const {steps} = plan("other", system, "first", []);
    const pin = steps.find(step => step.includes("git -C"));
    assert.equal(pin, "git -C kalshi-toolbox-preview switch --detach " + revision);
    assert.match(steps[steps.indexOf(pin) - 1], /only after a successful clone/i);
  }
});

test("recovery choices are bounded, ordered, and never imply that an unchecked test passed", () => {
  for (const source of sources)
    for (const system of systems)
      for (const scenario of scenarios) {
        for (let mask = 0; mask < 64; mask++) {
          const selected = names.filter((_, i) => mask & (1 << i));
          const result = plan(source, system, scenario, selected);
          assert.ok(
            result.title && result.description && result.steps.length >= 1,
          );
          assert.ok(
            typeof result.summary === "string" && result.summary.length < 360,
          );
          assert.doesNotMatch(
            result.summary,
            /https?:|username|@|\.env|API_KEY|passed|successful|ready/i,
          );
          assert.doesNotMatch(
            result.command,
            /\b(?:run|setup|status|health|buy|sell|live|order|cancel|backup|install|pip|remove)\b|\r|\n|[;&|<>]/i,
          );
          assert.ok(
            [
              "",
              clone,
              tour(system),
              "kalshi-bot tour",
              "python cli.py self-test",
              "kalshi-bot self-test",
              "python3.12 --version",
              "py -3.12 --version",
              "kalshi-bot --help",
            ].includes(result.command),
          );
          if (scenario === "failed") {
            assert.match(result.summary, /unchecked|unreported/i);
            for (const item of selected)
              assert.ok(result.summary.includes(item));
            if (!selected.length) assert.match(result.title, /select|choose/i);
            if (selected.includes("receipt") || selected.includes("quote")) {
              assert.match(result.steps.join(" "), /paused/i);
              assert.doesNotMatch(result.command, /tour$/);
            }
            if (selected.includes("reports"))
              assert.doesNotMatch(result.command, /tour$/);
          } else {
            assert.equal(
              JSON.stringify(result),
              JSON.stringify(plan(source, system, scenario, [])),
            );
          }
        }
      }
});

test("no external values enter commands or the copyable summary", () => {
  for (const args of [
    ["other", "windows", "failed", ["injected"]],
    ["other", "windows", "failed", "receipt"],
    ["<unsafe>", "unix", "first", []],
    ["source", "invalid", "first", []],
    ["installed", "unix", "debug", []],
  ])
    assert.throws(() => plan(...args), /option/i);
});
