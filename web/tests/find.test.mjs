import assert from "node:assert/strict";
import test from "node:test";
import { destinations, searchSite } from "../lib/find.ts";
import { endpoints } from "../lib/fields.ts";
import { explanations } from "../lib/checkup.ts";
import { localHref } from "../scripts/offline/links.ts";

const find = q => searchSite(q, endpoints, explanations);

test("a question goes straight to the most useful page", () => {
  const questions = {
    "how do I install the bot?": "/replay#how-it-works",
    "how to install": "/replay#how-it-works",
    "get started": "/replay#how-it-works",
    "Do I need API keys?": "/replay#how-it-works",
    "manual position": "/investigation.html",
    "Why did I lose money with a 90% win rate?": "/tools/win-rate-lab",
    "open orders": "/reference/checkup#journal",
    "pip error": "/setup.html",
    "no module named mcp": "/lab#install",
    "win rate": "/tools/win-rate-lab",
    "slippage": "/book-lab.html",
    "What are the fees?": "/tools/kalshi-fee-calculator",
    "break even": "/tools/kalshi-fee-calculator",
    "expected value": "/tools/kalshi-edge-calculator",
    "fee rounding": "/tools/kalshi-fee-calculator#split-fills",
    "separate orders": "/tools/kalshi-fee-calculator#split-fills",
    "fill rebate": "/tools/kalshi-fee-calculator#split-fills",
    "partial fill": "/reference/checkup#journal",
    "order timeout": "/reference/checkup#journal",
    "share an account": "/investigation.html",
    "manual trades": "/investigation.html",
    "close a position": "/order-effects.html",
    "MCP permissions": "/lab#access",
    "ai bill": "/guide/sample#bill",
    "model budget": "/guide/sample#budget",
    "response time": "/tools/forecast-lab#timing",
    "latency": "/tools/forecast-lab#timing",
    "per day": "/guide/sample#planner",
    "walkthrough": "/start.html",
    "paper trading": "/replay#replay",
    "seed 2": "/replay#replay",
    "median": "/replay#compare-seeds",
    "simulation report": "/replay#compare-seeds",
    "compare seeds": "/replay#compare-seeds",
    "outlier": "/replay#compare-seeds",
    "replay costs": "/replay#ai-costs",
    "add AI costs": "/replay#ai-costs",
    "average lead": "/replay#compare-seeds",
    "first test": "/contribute",
    "bad response": "/contribute",
    "regression tests": "/contribute",
    "github issue": "/#community",
    "guide": "/guide",
    "price ticks": "/reference/kalshi-fields#ticks",
    "API fields": "/reference/kalshi-fields",
    "checkup": "/reference/checkup",
    "AI lab": "/lab",
  };
  for (const [question, expected] of Object.entries(questions)) {
    assert.equal(find(question)[0]?.href,expected,question);
  }
});

test("a partial code offers fixed completions, without displacing tools or exact hits", () => {
  assert.deepEqual(find("yes_bid").map(r=>r.title),["yes_bid_dollars", "yes_bid_size_fp"]);
  assert.deepEqual(find("YES BID"),find("yes_bid"));
  assert.deepEqual(find("orderbook_fp.ye").map(r=>r.title),["orderbook_fp.yes_dollars"]);
  assert.deepEqual(find("exit-f").map(r=>r.title),["exit_fee","exit_fills"]);
  assert.equal(find("entry_").filter(r=>r.kind==="Warning").length,6);
  assert.equal(find("fee_c")[0].title,"fee_cost");
  assert.equal(find("order")[0].title,"Order recovery");
  assert.equal(find("balance").length,2);
  assert.equal(find("fi").some(r=>r.kind==="API field"),false);
  assert.equal(find("yes_bid_PRIVATE-MARKER").length,0);
  assert.equal(find("exit_").length,8);
});

test("partial names preserve the exact warning text and unit of every matching endpoint", () => {
  for(const q of ["entry", "exit_", "client ord", "yes_p", "book_s", "upd", "ticke","last_", "snap"]) {
    const matches=find(q).filter(r=>["Warning","API field"].includes(r.kind));
    assert.ok(matches.length,q);
    assert.equal(new Set(matches.map(r=>r.kind+r.title)).size,matches.length);
    for (const item of matches) {
      assert.deepEqual(item,find(item.title).find(r=>r.kind===item.kind && r.title===item.title));
    }
  }
});

test("all published warnings return their exact explanation without adding a URL parameter", () => {
  for (const [code, detail] of Object.entries(explanations)) {
    const row = find("  " + code.toUpperCase() + "  ").find(r => r.kind === "Warning");
    assert.equal(row?.detail,detail,code);
    assert.equal(row.title,code);
    assert.equal(row.href,"/reference/checkup#codes");
  }
  assert.match(find("receipt overlap")[0].detail,/same request/);
});

test("every known API field shows its units for each endpoint, including ambiguous names", () => {
  for (const group of endpoints) {
    for (const {names,unit} of group.rows) {
      for (const name of names) {
        const row=find(name).find(r => r.kind==="API field");
        assert.equal(row?.title, name);
        assert.ok(row.detail.includes(group.name + " · " + unit),name);
        assert.equal(row.href,"/reference/kalshi-fields#fields");
      }
    }
  }
  assert.deepEqual(find("balance").slice(0,2).map(r=>r.kind).sort(),["API field","Warning"]);
});

test("empty search is short and every destination works in both editions", () => {
  assert.ok(find("").length>=4 && find("  ").length<=6);
  assert.ok(new Set(destinations.map(row=>row.href)).size===destinations.length);
  for (const row of destinations) {
    assert.match(row.href,/^\/[a-z0-9/-]*(?:\.html|#[a-z0-9-]+)?$/);
    assert.match(localHref(row.href,"#/lab"),/^(#\/|\.\/lessons\/)/);
    assert.ok(find(row.title).some(r=>r.href===row.href),row.title);
  }
});

test("a query never becomes a URL or result text", () => {
  for (const text of ["<script>PRIVATE-MARKER</script>", "fee PRIVATE-MARKER",
    "snapshot_changed/PRIVATE-MARKER", "__proto__", "javascript:alert(1)", "https://example.invalid",
    "…", "🤖", "q".repeat(1000), "constructor", "keys for my account 0000"]) {
    assert.deepEqual(find(text),[],text);
  }
  assert.deepEqual(find("  Fee  CALC "),find("fee calc"));
  assert.deepEqual(find("fees fees"),find("fees"));
});
