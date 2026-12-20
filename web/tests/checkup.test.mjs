import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { cases, explanations, sampleCommand, supportNote } from "../lib/checkup.ts";
import { localHref } from "../scripts/offline/links.ts";

const read = name => readFileSync(new URL("../" + name, import.meta.url), "utf8");
const exported = JSON.parse(read("lib/checkup-samples.json"));
const { revision, issues, reasons, examples } = exported;

test("the guide covers exactly the known checkup codes and local receipt reasons", () => {
  assert.equal(Object.keys(issues).length, 22);
  assert.equal(Object.keys(reasons).length, 16);
  assert.deepEqual(Object.keys(explanations).sort(), Object.keys({ ...issues, ...reasons }).sort());
  for (const [code, text] of Object.entries(explanations)) {
    assert.match(code, /^[a-z_]+$/);
    assert.ok(text.length >= 35 && text.length < 230);
    assert.doesNotMatch(text, /https?:|<[^>]*>|([0-9]+\.){2,}|\/Users\/|@/);
  }
  assert.match(explanations.baseline, /reset/i);
  assert.match(explanations.resting_match, /partial/i);
  assert.match(explanations.snapshot_changed, /between|changed/i);
  assert.match(explanations.entry_fee, /zero/i);
  assert.match(explanations.receipt_overlap, /twice/i);
});

test("practice questions and support notes use the fixed samples and only offline commands", () => {
  assert.deepEqual(cases.map(c => c.id), ["fee", "exit", "matched"]);
  for (const c of cases) {
    const row = examples[c.id];
    assert.equal(c.options.length, 3);
    assert.equal(new Set(c.options.map(a => a.label)).size, 3);
    assert.equal(c.options.filter(a => a.correct).length, 1);
    assert.ok(c.options.every(a => a.feedback.length > 25));
    assert.equal(sampleCommand(c.id), "kalshi-bot checkup --database " + row.file + " --explain");
    const note = supportNote(c.id);
    assert.ok(note.includes(row.text) && note.includes(sampleCommand(c.id)) && note.includes(revision));
    assert.match(note, /fictional/i);
    assert.doesNotMatch(note, /[\\/](?:Users|home)\/|api[_ -]?key=|token=|https?:|\.env|U1FMaXRl/);
    assert.ok(note.length < 1000);
    assert.equal(row.report.coverage_verified, false);
  }
  assert.throws(() => sampleCommand("../../bad.db"));
  assert.throws(() => supportNote("constructor"));
  assert.throws(() => supportNote("fee\nanything"));
});

test("downloads contain only the three checked SQLite samples in either build", () => {
  const mime = "data:application/vnd.sqlite3;base64,";
  for (const sample of Object.values(examples)) {
    const raw = Buffer.from(sample.sqlite, "base64");
    assert.equal(raw.toString("ascii",0,16),"SQLite format 3\x00");
    assert.equal(createHash("sha256").update(raw).digest("hex"), sample.sha256);
    const href = mime + sample.sqlite;
    assert.equal(localHref(href, "#/reference/checkup"), href);
    assert.equal(localHref(href+"#", ""), undefined);
  }
  for (const invalid of [mime+"AAAA", "data:text/html,hello", "https:bad", "blob:bad"]) {
    assert.equal(localHref(invalid,""), undefined);
  }
});

test("fixed choices only, without account inputs, posting, file reads or selection tracking", () => {
  const route = "/reference/checkup";
  const page = read("app"+route+"/page.tsx") + read("app"+route+"/Guide.tsx");
  assert.doesNotMatch(page, /<input|<textarea|<form|fetch\s*\(|localStorage|sessionStorage|URLSearchParams|\.readText\(|FileReader|sendBeacon|dangerouslySetInnerHTML|XMLHttpRequest|window\.location/);
  assert.match(page, /download=\{/);
  assert.match(page, /<noscript>/);
  for (const file of ["app/sitemap.ts","components/Footer.tsx","components/HowItWorks.tsx","scripts/offline/index.tsx"]) {
    assert.ok(read(file).includes(route), file);
  }
});
