import { readFileSync } from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import { repositoryCounts } from "../scripts/github-counts.mjs";
import { GITHUB_URL } from "../lib/quickstart.ts";

const date = "Sun, 20 Dec 2026 01:02:03 GMT";
const sample = {
  id: 1026850533,
  full_name: "ryanfrigo/kalshi-ai-trading-bot",
  private: false, visibility: "public", archived: false,
  stargazers_count: 42, forks_count: 0,
  description: "untrusted", owner: { email: "example" },
};

test("the GitHub example keeps only public counts and the UTC observation date", () => {
  assert.equal("https://github.com/" + sample.full_name, GITHUB_URL);
  assert.deepEqual(repositoryCounts(sample, date), { asOf: "2026-12-20", stars: 42, forks: 0 });
  assert.deepEqual(repositoryCounts({ ...sample, stargazers_count: 0, forks_count: 1300 }, date),
    { asOf: "2026-12-20", stars: 0, forks: 1300 });
});

test("an error, different repository or ambiguous date cannot supply a count", () => {
  for (const bad of [null, {}, { message: "rate limited" }, ...[
    { id: 1 }, { full_name: "other/copy" }, { private: true }, { visibility: "private" },
    { archived: true }, { stargazers_count: "42" }, { stargazers_count: -1 },
    { stargazers_count: NaN }, { forks_count: false }, { forks_count: null },
    { forks_count: 0.5 }, { forks_count: Number.MAX_SAFE_INTEGER + 1 },
  ].map(p => ({ ...sample, ...p }))]) {
    assert.throws(() => repositoryCounts(bad, date));
  }
  for (const bad of [undefined, "", "yesterday", "2026-12-20", date.replace("20", "32"), date.replace("Sun", "Sat")]) {
    assert.throws(() => repositoryCounts(sample, bad));
  }
});

test("the checked-in snapshot has no other fields and round trips through the reader", () => {
  const stored = JSON.parse(readFileSync(new URL("../lib/github.json", import.meta.url), "utf8"));
  assert.match(stored.asOf, /^\d{4}-\d{2}-\d{2}$/);
  const day = new Date(stored.asOf + "T00:00:00Z").toUTCString();
  assert.deepEqual(repositoryCounts({
    ...sample, stargazers_count: stored.stars, forks_count: stored.forks,
  }, day), stored);
});
