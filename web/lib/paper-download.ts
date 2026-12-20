// This module runs only during the static web build. The ZIP uses the file
// already in its lessons directory and never imports the filesystem reader.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import example from "./paper-example.json" with { type: "json" };

export function encodeExample(data: Buffer) {
  if (createHash("sha256").update(data).digest("hex") !== example.sha256) {
    throw new Error("Expected the reviewed fictional paper ledger");
  }
  return "data:text/html;charset=utf-8;base64," + data.toString("base64");
}

export const paperDownload = encodeExample(readFileSync("public/paper-ledger.html"));
