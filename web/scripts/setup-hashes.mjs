// Refresh only after reviewing changes to the standalone page’s inline sources.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

const file = process.argv[2] ?? "setup";
if (!["setup", "order-effects", "playbook"].includes(file) || process.argv.length > 3) {
  throw new Error("Choose setup, order-effects or playbook");
}
const path = new URL("../public/" + file + ".html", import.meta.url);
const original = readFileSync(path, "utf8");
let output = original;
const tags = file === "playbook" ? ["style"] : ["script", "style"];
for (const tag of tags) {
  const blocks = [
    ...original.matchAll(new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`, "g")),
  ];
  const ref = new RegExp(`${tag}-src 'sha256-[A-Za-z0-9+/]{43}='`, "g");
  if (blocks.length !== 1 || [...original.matchAll(ref)].length !== 1) {
    throw new Error(`Expected one ${tag} block and one matching policy entry`);
  }
  const digest = createHash("sha256").update(blocks[0][1]).digest("base64");
  output = output.replace(ref, `${tag}-src 'sha256-${digest}'`);
}
if (output !== original) writeFileSync(path, output, "utf8");
