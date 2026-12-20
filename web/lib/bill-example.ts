// Fictional teaching records only. The CLI demo supplies the aggregate meters.
// The statements below are invented here to show why matching totals is insufficient.
type Charge = { id: string; micros: number };
type Exception = { id: string; issue: "missing" | "duplicate" | "amount" | "unknown" };

function index(rows: readonly Charge[]) {
  let micros = 0;
  const charges = new Map<string, number[]>();
  for (const row of rows) {
    if (typeof row.id !== "string" || !row.id || row.id.trim() !== row.id ||
        !Number.isSafeInteger(row.micros) || row.micros < 0) {
      throw new RangeError("Use an exact ID and a whole, nonnegative microdollar charge.");
    }
    micros += row.micros;
    if (!Number.isSafeInteger(micros)) throw new RangeError("Total is too large.");
    const entries = charges.get(row.id) ?? [];
    entries.push(row.micros);
    charges.set(row.id, entries);
  }
  return { micros, charges };
}

export function compareCalls(expected: readonly Charge[], statement: readonly Charge[]) {
  const left = index(expected);
  const right = index(statement);
  let matched = 0;
  const exceptions: Exception[] = [];
  for (const id of new Set([...left.charges.keys(), ...right.charges.keys()])) {
    const calls = left.charges.get(id);
    const paid = right.charges.get(id);
    if (!calls) exceptions.push({ id, issue: "unknown" });
    else if (!paid) exceptions.push({ id, issue: "missing" });
    else if (calls.length !== 1 || paid.length !== 1) exceptions.push({ id, issue: "duplicate" });
    else if (calls[0] !== paid[0]) exceptions.push({ id, issue: "amount" });
    else matched++;
  }
  return {
    kind: exceptions.length ? "review" : matched ? "matched" : "empty",
    expectedCount: expected.length, expectedMicros: left.micros,
    billedCount: statement.length, billedMicros: right.micros,
    matched, exceptions,
  };
}

export function billingLesson(micros: number) {
  const gateway = Array.from({ length: 306 }, (_, i) => ({
    id: String(i + 1), micros, reply: i === 300 ? "timeout" : "received",
  }));
  const statement = gateway.map(({ id, micros }) => ({ id, micros }));
  // One mislabelled line. Neither the sum nor the number of rows changes.
  const first = statement.map(row => row.id === "306" ? { ...row, id: "305" } : row);
  return {
    gateway, first, statement,
    original: compareCalls(gateway, first),
    corrected: compareCalls(gateway, statement),
  };
}
