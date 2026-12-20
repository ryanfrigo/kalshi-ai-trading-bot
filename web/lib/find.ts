// The index is a list of fixed routes. Search text never becomes a URL,
// a clipboard value or a command. The same destinations work in the ZIP.
type Result = { href: string; title: string; detail: string; kind: string };
type Destination = Result & { keywords: string };
type Group = { name: string; rows: { unit: string; names: string[] }[] };

export const destinations: Destination[] = [
  { title: "Strategy replay", href: "/replay#replay", kind: "Demo",
    detail: "Compare six runs of two simulated bots.",
    keywords: "paper trading chart backtest strategy seed 1 2 3 4 5 6 drawdown profit cash equity csv" },
  { title: "Strategy builder", href: "/", kind: "Tool",
    detail: "Set a limit and download the matching Python file.",
    keywords: "build strategy paper simulator signals download rules forecast decision log" },
  { title: "Fee calculator", href: "/tools/kalshi-fee-calculator", kind: "Tool",
    detail: "Estimate fees and break-even probability.",
    keywords: "fees maker taker cost contract payout probability" },
  { title: "Install the bot", href: "/replay#how-it-works", kind: "Setup",
    detail: "Run a demo locally without keys.",
    keywords: "start get started quickstart python command windows mac linux pip download tutorial need API keys" },
  { title: "Order recovery", href: "/reference/checkup#journal", kind: "Guide",
    detail: "Follow a timeout, a partial fill or a lost receipt.",
    keywords: "pending unconfirmed journal status duplicate request open order orders" },
  { title: "AI lab", href: "/lab", kind: "Demo",
    detail: "Review a simulated trade and the assistant’s answer.",
    keywords: "agent examples model tool calls claude prompts" },
  { title: "Compare all 6 seeds", href: "/replay#compare-seeds", kind: "Demo",
    detail: "See which run flips the average. Save a simulation report.",
    keywords: "paired results summary chart mean median outlier average lead print html export comparison leave one out" },
  { title: "Bot starter", href: "/tools/bot-starter", kind: "Tool",
    detail: "Edit your first bot and try both fill assumptions.",
    keywords: "build own python practice template code count file order size strategy change download displayed quantity" },
  { title: "Add AI costs", href: "/replay#ai-costs", kind: "Tool",
    detail: "Charge a hypothetical model bill to the selected replay.",
    keywords: "replay costs scans profit simulation frequency model cost overhead scenarios CSV" },
  { title: "Fee rounding", href: "/tools/kalshi-fee-calculator#split-fills", kind: "Tool",
    detail: "Compare one order with a new order per fill.",
    keywords: "split fills fill rebate rebates accumulator rounding credit separate orders trade fee direct non-direct" },
  { title: "Edge calculator", href: "/tools/kalshi-edge-calculator", kind: "Tool",
    detail: "Compare a forecast with price and fees.",
    keywords: "expected value ev probability cost profit break even payout" },
  { title: "Win rate lab", href: "/tools/win-rate-lab", kind: "Tool",
    detail: "See how nine wins can still lose money.",
    keywords: "winrate hit ratio average risk loss profit roi trade 90 losing" },
  { title: "Paper ledger", href: "/tools/win-rate-lab#paper-ledger", kind: "Demo",
    detail: "Inspect fees and pending scenarios in a fictional paper report.",
    keywords: "dashboard settled settlement p&l pnl push void printable html python sample" },
  { title: "Order book", href: "/book-lab.html", kind: "Tool",
    detail: "See how size changes the average fill price.",
    keywords: "vwap depth bids asks liquidity slippage spread ladder orderbook" },
  { title: "Order lab", href: "/order-effects.html", kind: "Tool",
    detail: "See when orders close or flip a position.",
    keywords: "side buy sell yes no net exposure holdings reduce exit offset" },
  { title: "Whose profit is it?", href: "/investigation.html", kind: "Case",
    detail: "Separate manual trades from bot activity.",
    keywords: "share shared account device journal attribution ownership portfolio mixed pnl positions holdings" },
  { title: "Operator guide", href: "/guide", kind: "Guide",
    detail: "Browse the workbook and its free exercises.",
    keywords: "chapter course pdf book contents" },
  { title: "Checkup guide", href: "/reference/checkup", kind: "Guide",
    detail: "Look up a warning or inspect fictional receipts.",
    keywords: "check database sqlite code problem troubleshooting error" },
  { title: "API field map", href: "/reference/kalshi-fields", kind: "Reference",
    detail: "Look up fields, units and endpoints.",
    keywords: "kalshi schema fixed point decimal dollars cents fp identifiers" },
  { title: "Price ticks", href: "/reference/kalshi-fields#ticks", kind: "Reference",
    detail: "Check price steps and precision.",
    keywords: "bands subpenny tick size grid" },
  { title: "AI permissions", href: "/lab#access", kind: "Guide",
    detail: "Check what each MCP server can read or change.",
    keywords: "tool access scope writes read only risk safety claude" },
  { title: "Install the AI lab", href: "/lab#install", kind: "Setup",
    detail: "Run the MCP checks without an account.",
    keywords: "no module named mcp missing setup dependency importerror claude" },
  { title: "Setup help", href: "/setup.html", kind: "Setup",
    detail: "Fix common Python or pip errors.",
    keywords: "failed install environment venv windows command not found dependencies" },
  { title: "Free chapter", href: "/guide/sample", kind: "Guide",
    detail: "Estimate the cost of running a model.",
    keywords: "sample AI guide workbook tokens cost scan" },
  { title: "AI bill check", href: "/guide/sample#bill", kind: "Case",
    detail: "Match each model charge to a request.",
    keywords: "cost invoice usage provider billing difference spend" },
  { title: "Scan planner", href: "/guide/sample#planner", kind: "Tool",
    detail: "Price a day or a week of calls.",
    keywords: "AI model per day daily tokens cost estimate frequency" },
  { title: "Model budget", href: "/guide/sample#budget", kind: "Guide",
    detail: "Set a local limit on model spend.",
    keywords: "AI cost cap tracking budget" },
  { title: "Model evaluation", href: "/guide/sample#evaluation", kind: "Guide",
    detail: "Check whether a forecast covers its cost.",
    keywords: "compare performance baseline fees" },
  { title: "Offline tour", href: "/start.html", kind: "Guide",
    detail: "Try a guided walkthrough of the tools.",
    keywords: "portable lessons beginner" },
  { title: "Operator’s playbook", href: "/playbook.html", kind: "Guide",
    detail: "Read the offline reference.",
    keywords: "guide documentation docs book" },
  { title: "Contributor exercise", href: "/contribute", kind: "Case",
    detail: "Catch a partial order book and run four Python tests.",
    keywords: "contribute contribution first test regression tests bug fix practice bad response partial 206 volunteer" },
  { title: "Crash test", href: "/reference/restart", kind: "Demo",
    detail: "Stop a fictional bot just before or after it sends an order.",
    keywords: "restart retry send interrupt lost request process stopped journal duplicate recovery reboot" },
  { title: "Compare journals", href: "/reference/journals", kind: "Demo",
    detail: "Spot a missing order, a repeated request or a shared market.",
    keywords: "journal comparison old backup compare restore copies overlap duplicate separate bots ledger conflict" },
  { title: "Forecast lab", href: "/tools/forecast-lab", kind: "Tool",
    detail: "Compare forecast error by fill and by event.",
    keywords: "brier score forecast error ferry fills train event weight weighting repeated prices accuracy predictions squared grouped" },
  { title: "Response time", href: "/tools/forecast-lab#timing", kind: "Tool",
    detail: "Delay a forecast and see which quote can fill.",
    keywords: "latency delay response time requests speed slow timing missed quote millisecond milliseconds" },
  { title: "Report correction", href: "/reference/revisions", kind: "Demo",
    detail: "See how a revised mark changes the peak and drawdown.",
    keywords: "correction revisions corrected statement price return decline historical review risk change" },
  { title: "Quarterly statement", href: "/reference/statement", kind: "Demo",
    detail: "Trace deposits and losses through a fictional quarter.",
    keywords: "monthly report transfer withdrawal time weighted return drawdown period deposit profit net receipts request equity statement missing pages quiet month" },
  { title: "Community", href: "/#community", kind: "Project",
    detail: "Find the code and contribution links.",
    keywords: "github issue bug report discuss discussion repository source contribute support" },
];

const skip = new Set("a an the do does did i can my me it of what why how are is kalshi to with".split(" "));
const words = (text: string): string[] => text.toLowerCase().match(/[a-z0-9]+/g) ?? [];

function rank(row: Destination, terms: string[]) {
  const title = words(row.title);
  const all = words(row.keywords + " " + row.detail);
  let score = 0;
  for (const term of terms) {
    if (title.includes(term)) score += 10;
    else if (title.some(word => word.startsWith(term))) score += 6;
    else if (all.includes(term)) score += 3;
    else if (all.some(word => word.startsWith(term))) score += 1;
    else return 0;
  }
  return score;
}

export function searchSite(input: string, fields: Group[], warnings: Record<string, string>): Result[] {
  const query = input.trim().toLowerCase();
  if (!query) return destinations.slice(0, 5);
  if (query.length > 80) return [];

  const references: Result[] = [];
  const key = [...new Set(query.split(/\s+/))].join("_").replace(/-+/g, "_");
  // Only carry a known name to the reference page. A field may have units
  // in several endpoints, and one name can be both a field and a warning.
  const matchesName = (name: string) => name === key || (key.length >= 3 && name.startsWith(key));
  for (const [title, detail] of Object.entries(warnings)) {
    if (matchesName(title)) references.push({ title, detail, kind: "Warning", href: "/reference/checkup#codes" });
  }
  const units = new Map<string, string[]>();
  for (const group of fields) {
    for (const row of group.rows) {
      for (const name of row.names.filter(matchesName)) {
        const label = group.name + " · " + row.unit;
        units.set(name, [...(units.get(name) ?? []), label]);
      }
    }
  }
  for (const [title, labels] of units) {
    references.push({ title, detail: labels.join("  /  "), kind: "API field", href: "/reference/kalshi-fields#fields" });
  }
  const exact = references.filter(item => item.title === key);
  const terms = [...new Set(words(query).filter(word => !skip.has(word)))];
  const topics = destinations.map(row => ({ row, score: rank(row, terms) }))
    .filter(match => match.score > 0)
    .sort((a, b) => b.score - a.score)
    .map(({ row }) => row);
  if (exact.length) return [...exact, ...topics].slice(0, 8);
  if (references.length && /[_.-]/.test(query)) return references.slice(0, 8);
  return [...topics, ...references].slice(0, 8);
}
