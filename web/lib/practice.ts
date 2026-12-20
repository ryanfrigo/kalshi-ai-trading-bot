import samples from "./practice.json" with { type: "json" };

export const practiceSeeds = [1, 2, 3, 4, 5, 6] as const;

export function practiceSeed(hash: string) {
  return practiceSeeds.find(n => hash === "#seed-" + n || hash === "#/tools/bot-starter#seed-" + n) ?? null;
}

export function practice(seed: number, count: number) {
  const row = samples.runs.find(r => r.seed === seed && r.count === count);
  if (!row) throw new RangeError("Choose a built-in practice example");
  return row;
}

// The CLI wrote this file. Keep every byte identical except for the single
// integer, checked against the installed starter in tests/practice.test.mjs.
export function starterCode(count: number) {
  if (!Number.isInteger(count) || !samples.runs.some(r => r.count === count)) {
    throw new RangeError("Choose a built-in practice size");
  }
  return samples.starter.replace(/^COUNT = 10$/m, "COUNT = " + count);
}
