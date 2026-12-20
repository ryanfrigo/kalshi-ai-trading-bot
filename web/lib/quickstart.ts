export const GITHUB_URL = "https://github.com/ryanfrigo/kalshi-ai-trading-bot";
// Public revision used for the replays, lab calls and sample databases.
export const PREVIEW = "cef358a552dbaa494969fabc64ad8f317efbe34b";

export type Platform = "unix" | "windows";
export type StatementState = "matched" | "conflict" | "missing";
export const journalCases = ["timeout", "accepted", "partial", "lost"] as const;
export type JournalCase = typeof journalCases[number];
export const comparisonCases = ["rollback", "restored", "duplicate", "shared", "separate"] as const;
export type ComparisonCase = typeof comparisonCases[number];
const allJournalCases = [...journalCases, ...comparisonCases];
export type ScanExample = { kind: "plan"; bot: "signal" | "always"; seed: number; scans: number };

// This name appears in both download attributes and shell commands.
export function planName({ bot, seed, scans }: ScanExample) {
  if ((bot !== "signal" && bot !== "always") || !Number.isInteger(seed) || seed < 1 || seed > 6 ||
    !Number.isInteger(scans) || scans < 0 || scans > 24) {
    throw new TypeError("Unknown cost example");
  }
  return "kalshibot-plan-" + bot + "-" + seed + "-" + scans + ".json";
}

export function starterFile(count: number) {
  if (!Number.isInteger(count) || count < 1 || count > 10) throw new RangeError("Invalid practice size");
  return "kalshibot_practice_" + count + ".py";
}

export function reportFile(seed: number, count: number) {
  if (!Number.isInteger(seed) || seed < 1 || seed > 6) throw new RangeError("Invalid practice seed");
  starterFile(count);
  return "practice-" + seed + "-" + count + ".html";
}

export type Example =
  | ScanExample
  | { kind: "demo"; seed: number }
  | { kind: "practice"; seed: number; count: number }
  | { kind: "lab" }
  | { kind: "fills" }
  | { kind: "costs" }
  | { kind: "paper" }
  | { kind: "revisions" }
  | { kind: "statement"; state: StatementState }
  | { kind: "journal"; name: JournalCase | ComparisonCase };

export function setupCommands(platform: Platform, example: Example) {
  if (platform !== "unix" && platform !== "windows") throw new TypeError("Unknown platform");
  const windows = platform === "windows";
  const python = windows ? "py -3.12" : "python3.12";
  const bin = windows ? ".\\.venv\\Scripts\\" : ".venv/bin/";
  const archive = GITHUB_URL + "/archive/" + PREVIEW + ".zip";
  const create = python + " -m venv .venv";
  const install = bin + "python -m pip install ";
  if (example.kind === "lab") {
    return [
      create,
      install + '"kalshi-ai-trading-bot[mcp] @ ' + archive + '"',
      bin + "kalshi-lab-mcp --check",
    ];
  }
  if (example.kind === "practice") {
    const { seed, count } = example;
    const run = "python -I -B -m kalshi_toolbox.cli practice --strategy " + starterFile(count) +
      " --seed " + seed + " --html " + reportFile(seed, count);
    return [create, install + '"' + archive + '"', bin + run];
  }
  if (example.kind === "fills") {
    return [create, install + '"' + archive + '"', bin + "python -B -m kalshi_toolbox.agent.fill_costs --demo"];
  }
  if (example.kind === "paper") {
    return [
      create,
      install + '"' + archive + '"',
      bin + "python -B -m kalshi_toolbox.paper.runner --example paper-ledger.html",
    ];
  }
  if (example.kind === "plan") {
    const file = planName(example);
    const check = bin + "python -B -m kalshi_toolbox.agent.scan_plan --stdin --json";
    return [create, install + '"' + archive + '"', windows
      ? "Get-Content -Raw -LiteralPath .\\" + file + " | " + check
      : check + " < " + file];
  }
  if (example.kind === "revisions") {
    return [create, install + '"' + archive + '"', bin + "python -B -m kalshi_toolbox.agent.revisions --demo --json"];
  }
  if (example.kind === "statement") {
    const option = example.state === "matched" ? "--demo" :
      example.state === "conflict" ? "--demo-conflict" :
      example.state === "missing" ? "--demo-missing" : null;
    if (!option) throw new TypeError("Unknown receipt example");
    return [create, install + '"' + archive + '"', bin + "python -B -m kalshi_toolbox.agent.months " + option + " --json"];
  }
  if (example.kind === "costs") {
    return [create, install + '"' + archive + '"', bin + "kalshi-bot costs --demo --json"];
  }
  if (example.kind === "journal") {
    if (!allJournalCases.includes(example.name)) throw new TypeError("Unknown example");
    return [
      create,
      install + '"' + archive + '"',
      bin + "python -B -m kalshi_toolbox.agent.journal_check --example " + example.name,
    ];
  }
  // These strings go straight to the clipboard. Only offer the six bundled runs.
  if (example.kind !== "demo" || !Number.isInteger(example.seed) || example.seed < 1 || example.seed > 6) {
    throw new TypeError("Unknown example");
  }
  return [
    create,
    install + '"' + archive + '"',
    bin + "kalshi-bot demo --quiet --seed " + example.seed + " --html",
  ];
}
