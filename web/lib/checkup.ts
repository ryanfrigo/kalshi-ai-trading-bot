import samples from "./checkup-samples.json" with { type: "json" };

export type Example = keyof typeof samples.examples;
export type Warning = keyof typeof samples.issues | keyof typeof samples.reasons;

export const explanations: Record<Warning, string> = {
  snapshot_changed: "A second read could not confirm the first. A new fill, a changed mark, a file replacement or the UTC day changing can explain this.",
  account_read: "The tool could not finish a private account check. Check the selected environment and client setup locally. Keep credentials out of support messages.",
  balance: "The cash and position value must describe the same reading. A missing value, a failed response or conflicting cents and dollars makes the total unreliable.",
  positions: "Every page matters. Check the final cursor, repeated market names and fractional quantities before treating an empty result as a flat account.",
  orders: "The checker needs every resting order, its identifier and its remaining quantity. An unreadable page can hide a commitment.",
  resting_match: "An order in a local record may still be open. A partial fill can leave a live remainder. Match the original request and order IDs before counting inventory.",
  receipt_overlap: "Two records refer to the same request or order. Counting both could count a fill twice. Preserve both records and trace the original fill IDs.",
  gross_size: "The screen adds held contracts and potential fills at full face value within a market. It does not assume offsetting orders will both fill.",
  basis: "The cost assigned to the remaining position is missing or inconsistent. A current market price cannot reconstruct the original cost.",
  held_size: "The stored cost of a holding is above the configured position limit. Review the whole account, including manual activity. Keep ownership separate.",
  cash: "The combined face value of resting orders exceeds the available cash in this check. Inspect open commitments, possible partial fills and fees together.",
  halt: "An operator stop or risk limit is active. Leave the stop in place. Review the source of the halt privately with whoever owns the account.",
  baseline: "The saved daily starting value or high point could not support this check. Compare dates and external cash flows. Do not reset the baseline to clear a warning.",
  policy: "A saved rule file may be missing, malformed or out of date. Preserve the file and compare its date and inputs with the record used to create it.",
  journal: "The checker cannot reconstruct the recorded decisions. Compare the original journal and a verified backup. Keep incomplete rows for investigation.",
  pending: "A timeout does not tell you whether an order arrived. Find the original request in order and fill history. Do not send another copy.",
  daily: "A daily order receipt may have a request with no confirmed response. Keep the original request and any acknowledgement together.",
  history: "Account holdings, decisions and settlement records disagree or lack coverage. Manual trades may explain a difference. Leave uncertain activity unassigned.",
  runtime: "The tool could not verify its local files. Check which directory the running copy uses and whether the files belong to that environment.",
  database: "The reader needs an inactive, complete database copy. An active writer, a missing table or an interrupted copy can make the evidence unreliable.",
  entries: "A purchase record needs review. The local checker can identify the first failed purchase check in a separate, inactive copy.",
  exits: "A sale record needs review. Trace the sale through the original request, each fill and the inventory remaining after the sale.",
  copy_unavailable: "The copy could be absent, changing or incomplete. Preserve the original and all related files. Do not delete a journal or write-ahead log to force a read.",
  schema_incomplete: "One or more receipt tables are missing. Check the application version and how the backup was made. Do not add empty tables to the original.",
  entry_identity: "A purchase needs a unique request and position reference. A repeated ID after a restore can make separate rows look like separate purchases.",
  entry_pending: "The purchase request has no confirmed outcome. A missing acknowledgement can still mean a fill. Keep the hold and inspect the original request.",
  entry_review: "The stored purchase status explicitly requires review. Compare the request and the exchange response privately before relying on its size.",
  entry_fee: "The purchase has a reported fill but no verified fee. A blank fee is different from a confirmed zero. Use the original record for that fill.",
  entry_record: "Some purchase fields do not agree. Check requested and filled counts, the limit, the average price and the fee in their original units.",
  entry_position: "The purchase and linked position differ. Verify market, side, quantity and price before counting the position as part of this record.",
  exit_identity: "A sale request or exchange ID is repeated or conflicts with a purchase. Trace each receipt to one original request.",
  exit_pending: "The sale may have reached the exchange. A missing response cannot establish whether any quantity remains. Keep the hold and do not retry.",
  exit_resting: "Some of a sale may still be waiting to fill. Check the original order, the filled quantity and the amount left open before counting available inventory.",
  exit_reference: "A position still points to an unresolved or different sale. Follow its original request and order references instead of matching by time.",
  exit_fee: "A sale fee is unverified. Compare the original charge to the recorded fills before treating gross proceeds as net cash.",
  exit_fills: "The sale and individual fills disagree or cannot be linked. Check each fill ID, amount, fee and timestamp, including late and repeated rows.",
  exit_inventory: "The sequence of sales cannot explain the remaining position. Start with the verified purchase quantity and subtract each confirmed fill once.",
  exit_record: "A sale record is incomplete or inconsistent. Compare the requested amount and limit to the exact proceeds, filled quantity and remaining quantity.",
};

type Exercise = {
  id: Example;
  name: string;
  question: string;
  clue: string;
  options: {label: string; correct: boolean; feedback: string}[];
};

export const cases: Exercise[] = [
  {
    id: "fee", name: "Missing fee", question: "How do you verify the cost?",
    clue: "Ten contracts filled at 40¢ each. The fee field is empty.",
    options: [
      { label: "Record a zero fee", correct: false, feedback: "An empty field says the fee is unknown. A verified zero would be a different record." },
      { label: "Find the original fill receipt", correct: true, feedback: "The receipt can confirm the fee. Until then, the total cost is unknown." },
      { label: "Use a calculator estimate", correct: false, feedback: "A model can estimate costs for a simulation. The actual charge needs its own evidence." },
    ],
  },
  {
    id: "exit", name: "Pending sale", question: "Did the sale go through?",
    clue: "The local copy records a request to sell two contracts. The response never arrived.",
    options: [
      { label: "Check the original order and fills", correct: true, feedback: "Keep the hold. Match the request and order IDs to all fills and any remaining amount." },
      { label: "Assume the timeout means rejection", correct: false, feedback: "Only the response went missing. The exchange may have accepted some or all of the order." },
      { label: "Mark the position closed", correct: false, feedback: "There is no confirmed fill. Even a complete fill of two would leave eight of the original ten." },
    ],
  },
  {
    id: "matched", name: "Matched copy", question: "What does a clean check prove?",
    clue: "The purchase and the saved position agree. A second person can also use the account.",
    options: [
      { label: "Every trade belongs to the bot", correct: false, feedback: "A match inside this copy cannot assign manual trades. Ownership needs independent records." },
      { label: "All account activity is present", correct: false, feedback: "This check reads one database. Entire orders, other programs or older history may be absent." },
      { label: "These local checks found no issue", correct: true, feedback: "Exactly. This copy passed the checks performed. Coverage, ownership and account performance remain unverified." },
    ],
  },
];

function example(id: Example) {
  if (!Object.hasOwn(samples.examples, id)) throw new RangeError("Unknown sample");
  return samples.examples[id];
}

export function sampleCommand(id: Example) {
  return "kalshi-bot checkup --database " + example(id).file + " --explain";
}

// Only the fixture and its captured output belong in a support example.
// The separately selected reference code stays out of this text.
export function supportNote(id: Example) {
  const sample = example(id);
  return [
    "Fictional local checkup example",
    "Reference revision " + samples.revision,
    "Example SHA-256 " + sample.sha256,
    "",
    sampleCommand(id),
    "",
    "Expected output from the sample",
    sample.text,
    "",
    "Only the fictional database is checked. No account access is needed.",
  ].join("\n");
}
