import { buildSync } from "esbuild";

const { outputFiles: [bundle] } = buildSync({
  entryPoints: ["lib/practice-fills.ts"], bundle: true, write: false,
  platform: "node", format: "esm", logLevel: "silent",
});

export const { explainFills, fillsCsv } = await import("data:text/javascript;base64," +
  Buffer.from(bundle.contents).toString("base64"));
