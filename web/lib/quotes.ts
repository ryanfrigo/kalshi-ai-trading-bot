// One whole-contract fill at a whole-cent price, multiplier 1.
// Default matches kalshi_toolbox.utils.fees. Direct mode uses a $0.0001 grid.
// https://docs.kalshi.com/getting_started/fee_rounding
export const feeModels = {
  taker: { label: "Taker", bps: 700 },
  maker: { label: "Paid maker", bps: 175 },
  none: { label: "No fee", bps: 0 },
} as const;

export type FeeModel = keyof typeof feeModels;
export type Rounding = "cent" | "direct";

function whole(value: number, min: number, max: number) {
  return Number.isInteger(value) && value >= min && value <= max;
}

// A basis-point coefficient times a price and its complement in cents is
// in hundredths of a microdollar. The largest accepted product is below 2^53.
function fillCharge(price: number, contracts: number, model: FeeModel, rounding: Rounding) {
  const modelUnits = feeModels[model].bps * contracts * price * (100 - price);
  const tradeMicros = Math.ceil(modelUnits / 100);
  const grid = rounding === "direct" ? 100 : 10_000;
  const debit = Math.ceil(tradeMicros / grid) * grid;
  return { tradeMicros, grid, debit };
}

export function quote(
  price: number, contracts: number, model: FeeModel, extra: number, rounding: Rounding = "cent",
) {
  if (!whole(price, 1, 99) || !whole(contracts, 1, 1_000_000) ||
      !whole(extra, 0, 5) || typeof model !== "string" || !Object.hasOwn(feeModels, model) ||
      (rounding !== "cent" && rounding !== "direct")) return null;

  // No prior fills or rebate carry. Principal already aligns to both grids.
  const { debit } = fillCharge(price, contracts, model, rounding);
  return afterFees(price, contracts, extra, debit);
}

function afterFees(price: number, contracts: number, extra: number, feeMicros: number) {
  const feeHundredths = feeMicros / 100;
  const principal = contracts * price;
  const costHundredths = (principal + contracts * extra) * 100 + feeHundredths;
  return {
    price, contracts, principal, extra, costHundredths,
    fee: feeHundredths / 100,
    total: costHundredths / 100,
    profit: (10_000 * contracts - costHundredths) / 100,
    breakEven: Math.ceil(costHundredths / contracts) / 100,
  };
}

export type Quote = NonNullable<ReturnType<typeof quote>>;

// An illustration of up to ten fills. Prices, contract quantities, fees and
// balance rounding are the same in both paths. Only order boundaries change.
export const maxFills = 10;

export function compareFills(
  price: number, contracts: number, model: FeeModel, extra: number, rounding: Rounding, fills: number,
) {
  const single = quote(price, contracts, model, extra, rounding);
  if (!single || !whole(fills, 1, Math.min(maxFills, contracts))) return null;
  let carryMicros = 0;
  let gross = 0;
  let refunds = 0;
  const rows = Array.from({ length: fills }, (_, i) => {
    const units = Math.floor(contracts / fills) + (i < contracts % fills ? 1 : 0);
    const { tradeMicros, grid, debit } = fillCharge(price, units, model, rounding);
    // Whole-cent principal already aligns to both balance grids. A fresh
    // order has no prior rounding and can never claim a first-fill rebate.
    const roundingMicros = debit - tradeMicros;
    carryMicros += roundingMicros;
    const rebateMicros = Math.floor(Math.min(carryMicros, debit) / grid) * grid;
    carryMicros -= rebateMicros;
    gross += debit;
    refunds += rebateMicros;
    return { units, tradeMicros, roundingMicros, rebateMicros, carryMicros };
  });
  return {
    single, rows,
    shared: afterFees(price, contracts, extra, gross - refunds),
    separate: afterFees(price, contracts, extra, gross),
    rebateMicros: refunds,
  };
}

// Find a two-decimal percentage strictly between both *unrounded* thresholds.
// Choose the middle of the valid interval as an illustration, never a prediction.
export function oppositeValues({ shared, separate }: { shared: Quote; separate: Quote }) {
  const first = Math.floor(shared.costHundredths / shared.contracts) + 1;
  const last = Math.min(10_000, Math.ceil(separate.costHundredths / separate.contracts) - 1);
  if (first > last) return null;
  const bps = Math.floor((first + last) / 2);
  return {
    probability: bps / 100,
    shared: expectedHundredths(shared, bps) / 100,
    separate: expectedHundredths(separate, bps) / 100,
  };
}

function expectedHundredths(q: Quote, bps: number) {
  // A basis point on a $1 payout is 1/100 of a cent.
  return Math.max(0, bps) * q.contracts - q.costHundredths;
}

// Probability in percentage points. Monetary inputs and outputs in cents.
export function evaluate(q: Quote, probability: number, bankrollCents: number) {
  const bps = Math.round(probability * 100);
  if (!whole(bps, 0, 10_000) || bps / 100 !== probability ||
      !whole(bankrollCents, 1, 10_000_000_000)) return null;

  const net = expectedHundredths(q, bps);
  const ev = net / 100;
  // The product with a large bankroll can exceed Number.MAX_SAFE_INTEGER.
  // Keep both sides exact until division floors the illustration to cents.
  const numerator = Math.max(0, net);
  const denominator = (10_000 * q.contracts - q.costHundredths) * 4;
  const quarter = denominator > 0 ? numerator / denominator : 0;
  const stake = denominator > 0
    ? Number(BigInt(bankrollCents) * BigInt(numerator) / BigInt(denominator))
    : 0;
  return {
    probability,
    grossPoints: probability - q.price,
    netPoints: ev / q.contracts,
    ev,
    quarter,
    stake,
    overBudget: q.costHundredths > 100 * bankrollCents,
    scenarios: [0, 5, 10].map(drop => ({
      probability: Math.max(0, probability - drop),
      ev: expectedHundredths(q, bps - 100 * drop) / 100,
    })),
  };
}

export type Estimate = NonNullable<ReturnType<typeof evaluate>>;

const dollars = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 4,
});
export function money(cents: number) {
  return dollars.format(cents / 100);
}

// The smallest nonzero unit difference is 0.01 cent across a million contracts.
export function points(value: number) {
  return value !== 0 && Math.abs(value) < 0.005
    ? value.toFixed(8).replace(/0+$/, "")
    : value.toFixed(2);
}

// Ten separate fictional orders. Money stays in hundredths of a cent, including in the CSV.
export function tenTrades(size: number, model: FeeModel, rounding: Rounding, winsPerEvent: 1 | 3) {
  if (!whole(size, 1, 50) || ![1, 3].includes(winsPerEvent)) throw new RangeError("Invalid example");
  const win = quote(40, 1, model, 0, rounding);
  const loss = quote(40, size, model, 0, rounding);
  if (!win || !loss) throw new RangeError("Invalid assumptions");

  let net = 0;
  let fees = 0;
  const rows = Array.from({ length: 10 }, (_, i) => {
    const order = i < 9 ? win : loss;
    const payout = i < 9 ? 10_000 : 0;
    const cost = order.principal * 100;
    const fee = order.costHundredths - cost;
    const change = payout - order.costHundredths;
    net += change;
    fees += fee;
    return {
      trade: i + 1, event: Math.floor(i / winsPerEvent) + 1,
      contracts: order.contracts, price: order.price * 100,
      cost, fee, payout, net: change, total: net,
    };
  });

  // The nine winners all have identical one-contract fills. Each group has the same net.
  const wins = rows[8].total;
  let firstLoss = 1;
  while (quote(40, firstLoss, model, 0, rounding)!.costHundredths <= wins) firstLoss++;
  return {
    rows, net, fees, wins, winCount: 9, firstLoss, events: rows[9].event,
    withoutBest: net - rows[0].net * winsPerEvent,
  };
}

export function receiptsCsv(sample: ReturnType<typeof tenTrades>) {
  const dollars = (value: number) => (value / 10_000).toFixed(4);
  return [
    "trade,event,contracts,price_usd,cost_usd,fee_usd,payout_usd,net_usd,running_net_usd",
    ...sample.rows.map(row => [
      row.trade, row.event, row.contracts, ...[row.price, row.cost, row.fee, row.payout, row.net, row.total].map(dollars),
    ].join(",")),
  ].join("\r\n") + "\r\n";
}
