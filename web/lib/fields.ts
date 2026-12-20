// A curated index of binary-market response fields. Always consult the
// linked schema for optionality, precision, filters and product differences.
type Row = { unit: string; names: string[] };
type Endpoint = { name: string; path: string; schema: string; note: string; rows: Row[] };

const docs = "https://docs.kalshi.com/api-reference/";
const direction = [
  { unit: "Direction", names: ["outcome_side", "book_side"] },
  { unit: "Legacy", names: ["action", "side"] },
];

export const endpoints: Endpoint[] = [
  {
    name: "Market",
    path: "/markets/{ticker}",
    schema: docs + "market/get-market",
    note: "Check the price bands for this market. For settlement, compare the status, result, time and payout.",
    rows: [
      { unit: "USD", names: [
        "yes_bid_dollars","yes_ask_dollars","no_bid_dollars","no_ask_dollars",
        "last_price_dollars","previous_price_dollars","previous_yes_bid_dollars",
        "previous_yes_ask_dollars","notional_value_dollars","settlement_value_dollars",
      ] },
      { unit: "Contracts", names: ["yes_bid_size_fp","yes_ask_size_fp","volume_fp","volume_24h_fp","open_interest_fp"] },
      { unit: "Price grid", names: ["price_ranges", "price_level_structure"] },
      { unit: "Time", names: ["close_time", "updated_time", "settlement_ts"] },
      { unit: "Outcome", names: ["status", "result"] },
    ],
  },
  {
    name: "Order book",
    path: "/markets/{ticker}/orderbook",
    schema: docs + "market/get-market-orderbook",
    note: "Each side lists bids from low to high. For a binary YES ask, subtract the highest NO bid from $1 and check its size. An empty side supplies no price.",
    rows: [{ unit: "(USD, size)", names: ["orderbook_fp.yes_dollars","orderbook_fp.no_dollars"] }],
  },
  {
    name: "Balance",
    path: "/portfolio/balance",
    schema: docs + "portfolio/get-balance",
    note: "Prefer the dollar fields. The older portfolio_value rounds down to cents. Confirm the subaccount and exchange scope before comparing totals.",
    rows: [
      { unit: "USD", names: ["balance_dollars","portfolio_value_dollars"] },
      { unit: "Cents", names: ["balance","portfolio_value"] },
      { unit: "Breakdown", names: ["balance_breakdown"] },
      { unit: "Time", names: ["updated_ts"] },
    ],
  },
  {
    name: "Positions",
    path: "/portfolio/positions",
    schema: docs + "portfolio/get-positions",
    note: "A positive binary position is YES and a negative one is NO. Exposure tracks remaining cost before fees. Realized P&L also excludes fees.",
    rows: [
      { unit: "Contracts", names: ["position_fp"] },
      { unit: "USD", names: ["market_exposure_dollars","realized_pnl_dollars","fees_paid_dollars","total_traded_dollars"] },
      { unit: "Time", names: ["last_updated_ts"] },
      { unit: "Identifiers", names: ["ticker","exchange_index"] },
    ],
  },
  {
    name: "Fills",
    path: "/portfolio/fills",
    schema: docs + "portfolio/get-fills",
    note: "A fill is an execution. Match each fee to its fill ID and link it to the order. Check the historical cutoff and follow every page before reconciling.",
    rows: [
      { unit: "Contracts", names: ["count_fp"] },
      { unit: "USD", names: ["fee_cost","yes_price_dollars","no_price_dollars"] },
      { unit: "Identifiers", names: ["fill_id","trade_id","order_id","ticker","market_ticker","exchange_index","subaccount_number"] },
      ...direction,
      { unit: "Boolean", names: ["is_taker"] },
      { unit: "Time", names: ["created_time"] },
    ],
  },
  {
    name: "Orders",
    path: "/portfolio/orders",
    schema: docs + "orders/get-orders",
    note: "Compare requested, executed and remaining sizes. An acknowledged order can have no fills. Use both client and exchange order IDs to match records.",
    rows: [
      { unit: "Contracts", names: ["initial_count_fp","fill_count_fp","remaining_count_fp"] },
      { unit: "USD", names: ["yes_price_dollars","no_price_dollars","taker_fill_cost_dollars","maker_fill_cost_dollars","maker_fees_dollars","taker_fees_dollars"] },
      { unit: "Identifiers", names: ["order_id","client_order_id","ticker"] },
      ...direction,
      { unit: "State", names: ["type","status"] },
      { unit: "Time", names: ["created_time","last_update_time","expiration_time"] },
    ],
  },
];

export function fieldCount(groups: Endpoint[]) {
  return groups.reduce((n, group) => n + group.rows.reduce((v, row) => v + row.names.length, 0), 0);
}

export function searchFields(query: string, scope = ""): Endpoint[] {
  const words = query.toLowerCase().match(/[a-z0-9_]+/g) ?? [];
  return endpoints
    .filter(group => !scope || group.name === scope)
    .map(group => ({
      ...group,
      rows: group.rows.map(row => ({
        unit: row.unit,
        names: row.names.filter(name => {
          const corpus = [group.name, group.path, row.unit, name].join(" ").toLowerCase();
          return words.every(word => {
            if (word === "id") return name.endsWith("_id");
            return word.includes("_") ? name.includes(word) : corpus.includes(word);
          });
        }),
      })).filter(row => row.names.length),
    }))
    .filter(group => group.rows.length);
}
