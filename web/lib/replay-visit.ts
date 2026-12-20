import runs from "./replays.json";
import type { ScanExample } from "./quickstart";
import { replayCounts } from "./scan-cost";

export type ReplayVisit = Omit<ScanExample, "kind"> & {
  target: "bill" | "starter";
  costs: boolean;
  frame: number | null;
  comparison: number;
  comparing: boolean;
  commands: boolean;
  top: number;
};

const fields = ["target", "costs", "bot", "seed", "scans", "frame", "comparison", "comparing", "commands", "top"];

// History entries may come from a different build. Check indexes against
// this edition before restoring the chart, setup commands or scroll position.
export function isReplayVisit(value: unknown): value is ReplayVisit {
  if (!value || typeof value !== "object" || Object.keys(value).length !== fields.length ||
    !fields.every(name => Object.hasOwn(value, name))) return false;
  const { target, costs, bot, seed, scans, frame, comparison, comparing, commands, top } = value as ReplayVisit;
  const run = runs.find(row => row.seed === seed);
  return (target === "bill" || target === "starter") && typeof costs === "boolean"
    && !!run && (bot === "signal" || bot === "always") && replayCounts.includes(scans)
    && (frame === null || (Number.isInteger(frame) && frame >= 0 && frame < run[bot].balance.length))
    && Number.isInteger(comparison) && comparison >= 0 && comparison <= runs.length
    && typeof comparing === "boolean" && typeof commands === "boolean" && Number.isSafeInteger(top);
}
