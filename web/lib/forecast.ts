// A fixed two-event replay, based on the public paired_scores regression.
// One price and one model probability apply to every fictional YES fill.
export const forecastDefaults = { ferry: 5, probability: 70 } as const;
export const sampleFile = "kalshibot-forecast-example.json";

function validate(ferry: number, probability: number, missing: boolean) {
  if (!Number.isInteger(ferry) || ferry < 1 || ferry > 9 ||
      !Number.isInteger(probability) || probability < 5 || probability > 95 ||
      typeof missing !== "boolean") throw new RangeError("Invalid forecast example");
}

// Work in hundredths of probability, squaring before any division.
// All comparisons use the unrounded difference from the same 50¢ baseline.
function score(squared: number, count: number) {
  const scale = 10_000 * count;
  return { error: squared / scale, gain: (2_500 * count - squared) / scale };
}

export function forecastTrial(ferry: number, probability: number, missing: boolean) {
  validate(ferry, probability, missing);
  const yes = (100 - probability) ** 2;
  const no = probability ** 2;
  return {
    ferryError: yes / 10_000, trainError: no / 10_000,
    fill: score(yes * ferry + no, ferry + 1),
    // Within each event all predictions and outcomes are identical here.
    event: missing ? null : score(yes + no, 2),
  };
}

export function forecastJson(ferry: number, probability: number, missing: boolean) {
  validate(ferry, probability, missing);
  const common = { how: "settled", price: 0.5, est_prob: probability / 100 };
  const yes = {
    ...common, won: true, event_ticker: "FERRY",
    opened: "2032-01-01T09:00:00Z", closed: "2032-01-02T09:00:00Z",
  };
  const no = {
    ...common, won: false, ...(missing ? {} : { event_ticker: "TRAIN" }),
    opened: "2032-01-02T09:00:00Z", closed: "2032-01-03T09:00:00Z",
  };
  return JSON.stringify({ source: "fictional", rows: [...Array(ferry).fill(yes), no] }, null, 2) + "\n";
}
