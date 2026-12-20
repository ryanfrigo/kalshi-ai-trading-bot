import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

import { setupCommands } from "../lib/quickstart.ts";
import { searchSite } from "../lib/find.ts";
import { localHref } from "../scripts/offline/links.ts";

test("the downloadable ledger is the unedited fictional Python example", () => {
  const html = readFileSync(new URL("../public/paper-ledger.html", import.meta.url), "utf8");
  assert.equal(createHash("sha256").update(html).digest("hex"),
    "bd167def17abce881ebf369bfd217e5b696cb0a7e36f3da74fc0316dfb40ab7a");
  assert.match(html, /^<!doctype html>\n<!-- kalshi-toolbox:fictional-paper-v1 -->/);
  assert.doesNotMatch(html, /private-paper|<script|<form|\b(?:src|href)=|:\/\//i);
  for (const text of ["No real orders", "Fees $0.14", "$0.06", "−$0.08", "−$1.21", "$0.79", "66.7%", "NO pays $1.00", "$0.43 − $0.43 − $0.02 = −$0.02"]) {
    assert.ok(html.includes(text), text);
  }
  assert.equal(new Set(html.match(/DEMO-\d{2}/g)).size, 10);
  assert.equal(localHref("/paper-ledger.html", ""), "./lessons/paper-ledger.html");
});

test("paper dashboard setup never accepts a custom destination or a private scan", () => {
  for (const os of ["unix","windows"]) {
    const [venv,install] = setupCommands(os,{kind:"demo",seed:1});
    const run = os === "unix" ? ".venv/bin/python" : ".\\.venv\\Scripts\\python";
    assert.deepEqual(setupCommands(os,{kind:"paper",path:"private.db",mode:"--dashboard"}),
      [venv,install,run + " -B -m kalshi_toolbox.paper.runner --example paper-ledger.html"]);
  }
});

test("look up the ledger and reach its instructions even offline", () => {
  for (const query of ["paper ledger","paper dashboard","paper report","pending scenarios"]) {
    const hit=searchSite(query,[],{})[0];
    assert.equal(hit?.href, "/tools/win-rate-lab#paper-ledger",query);
    assert.equal(localHref(hit.href,""),"#/tools/win-rate-lab#paper-ledger");
  }
});

test("the web download contains the identical reviewed bytes and rejects edits", async () => {
  const { paperDownload, encodeExample } = await import("../lib/paper-download.ts");
  assert.match(paperDownload,/^data:text\/html;charset=utf-8;base64,/);
  const data=readFileSync(new URL("../public/paper-ledger.html", import.meta.url));
  assert.deepEqual(Buffer.from(paperDownload.split(",")[1],"base64"),data);
  for (const edited of [
    Buffer.from(data.toString().replace("fictional-paper","private-paper")),
    Buffer.concat([data,Buffer.from("extra")]),
  ]) assert.throws(()=>encodeExample(edited),/fictional paper/);
});
