// Bundle the same TypeScript and fixed examples as the browser.
import { buildSync } from "esbuild";

const { outputFiles: [bundle] } = buildSync({
  entryPoints: ["lib/replay-cost.ts"], bundle: true, write: false,
  platform: "node", format: "esm", logLevel: "silent",
});
export const { modelCurve, costCsv, planJson } = await import("data:text/javascript;base64," +
  Buffer.from(bundle.contents).toString("base64"));
