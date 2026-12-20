import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { PREVIEW, setupCommands } from "../lib/quickstart.ts";
import { searchSite } from "../lib/find.ts";
import { localHref } from "../scripts/offline/links.ts";

const read = p => readFileSync(new URL("../" + p, import.meta.url), "utf8");
const {revision, matched, conflict, missing} = JSON.parse(read("lib/quarter.json"));
const periods = [...Object.values(matched.months), matched.totals];

function cents(text) {
  assert.match(text, /^-?\d+\.\d{2}0000$/);
  return Number(text.replace(".", "").slice(0,-4));
}

test("the complete fictional quarter ties transfers, cash, fees and marks to the cent", () => {
  assert.equal(revision, PREVIEW);
  assert.equal(matched.source, "fictional");
  assert.equal(matched.status, "checked");
  assert.equal(matched.receipts, "matched");
  assert.equal(matched.coverage_verified, false);
  assert.deepEqual(Object.keys(matched.months), ["2032-01","2032-02","2032-03"]);
  assert.deepEqual(periods.map(row => cents(row.net_pnl_usd)), [90, -600, 145, -365]);
  assert.deepEqual(periods.map(row => row.checkpoints), [32,30,32,92]);
  for (const [i,row] of periods.entries()) {
    const amount = field => cents(row[field + "_usd"]);
    const change = amount("closing_equity") - amount("opening_equity");
    assert.equal(amount("net_pnl"), change - amount("deposits") + amount("withdrawals"));
    assert.equal(amount("net_pnl"), amount("contract_cash") + amount("change_in_marks")
      + amount("rebates") - amount("fees") + amount("other_net"));
    for (const side of ["opening","closing"]) {
      assert.equal(amount(side+"_cash") + amount(side+"_marks"), amount(side+"_equity"));
    }
    if (i === 1 || i === 2) {
      for (const key of ["cash","marks","equity"]) {
        assert.equal(row["opening_"+key+"_usd"],periods[i-1]["closing_"+key+"_usd"]);
      }
    }
  }
  for (const key of ["net_pnl","contract_cash","change_in_marks","fees","rebates","deposits","withdrawals"]) {
    const field = key + "_usd";
    assert.equal(periods.slice(0,3).reduce((v,row)=>v+cents(row[field]),0), cents(matched.totals[field]));
  }
});

test("link the unrounded observations and preserve the prior peak across a month boundary", () => {
  // Independently reconstruct each moving checkpoint from the invented cash and marks.
  // Transfers occur after the named checkpoint. Flat days do not change the return.
  const jan = [[10000], [9490+800], [9490+700,5000], [14490+600]];
  const feb = [[14490+600], [14490+300], [14490,-5000], [9490]];
  const mar = [[9490], [9185+350], [9333+225], [9635]];
  const quarter = [...jan,...feb.slice(1),...mar.slice(1)];
  for (const [i,points] of [jan,feb,mar,quarter].entries()) {
    let previous = points[0][0], nav = 1, peak = 1, worst = 0;
    for (const [value,transfer=0] of points.slice(1)) {
      nav *= value / previous;
      previous = value + transfer;
      peak = Math.max(nav, peak);
      worst = Math.max(worst, 1 - nav / peak);
    }
    assert.equal(((nav-1)*100).toFixed(6),periods[i].time_weighted_return_pct);
    assert.equal((worst*100).toFixed(6),periods[i].max_observed_drawdown_pct);
  }
  assert.ok(periods.slice(0,3).every(p=>Number(p.max_observed_drawdown_pct) < Number(periods[3].max_observed_drawdown_pct)));
});

test("a reused request has no totals, partial months or identifiers", () => {
  assert.deepEqual(conflict, {
    status:"withheld",reason:"receipt_identity",
    note:"Check market, order and request references across every month.",
  });
  assert.doesNotMatch(read("lib/quarter.json"),/order_id|client_order_id|fill_id|ticker|opaque|DEMO-/i);
});

test("the quiet month must have independent fill pages even with no fills",()=>{
  assert.equal(matched.months["2032-02"].fills,0);
  assert.deepEqual(missing, {
    status:"withheld",reason:"receipt_input",
    note:"Supply stable, independent fill pages for each month without links.",
  });
});

test("only the exact fictional source ZIP can be opened from the offline page",()=>{
  const files = JSON.parse(read("lib/quarter-files.json"));
  assert.equal(files.revision,PREVIEW);
  const href = "data:application/zip;base64," + files.archive;
  assert.equal(localHref(href,"#/reference/statement"),href);
  for (const other of [href+"!",href.slice(0,-2),"data:application/zip;base64,UEs="]) {
    assert.equal(localHref(other,"#/reference/statement"),undefined);
  }
});

test("reproduction uses only the three fixed months commands without private paths",()=>{
  for (const platform of ["unix","windows"]) {
    const setup = setupCommands(platform,{kind:"demo",seed:1}).slice(0,2);
    const bin = platform === "unix" ? ".venv/bin/" : ".\\.venv\\Scripts\\";
    for (const state of ["matched","conflict","missing"]) {
      const cmd = "python -B -m kalshi_toolbox.agent.months --demo"+(state==="matched"?"":"-"+state)+" --json";
      assert.deepEqual(setupCommands(platform,{kind:"statement",state}),[...setup,bin+cmd]);
    }
    for (const state of [undefined,"--directory",true,0,"conflict ",["matched"],"matched\n", "conflict&&true"]) {
      assert.throws(()=>setupCommands(platform,{kind:"statement",state}));
    }
  }
});

test("the quarterly exercise has a route and is easy to find in both editions",()=>{
  const path = "/reference/statement";
  for (const q of ["quarterly statement","time weighted","withdrawal","missing pages","monthly report","transfer"]) {
    assert.equal(searchSite(q,[],{})[0]?.href,path,q);
  }
  assert.equal(localHref(path,"#/reference/journals"),"#"+path);
  for (const f of ["app/sitemap.ts","scripts/offline/index.tsx","app/reference/journals/page.tsx"]) {
    assert.ok(read(f).includes(path),f);
  }
});
