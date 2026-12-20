export const workbook = {
  title: "Build & Run an AI Kalshi Bot",
  description: "A paper trading workbook for developers. Trace model bills, missing receipts and settlement errors with fictional data.",
  pages: 28,
  checks: 12,
  price: 49,
} as const;

// The inactive preview describes a book. Only the validated checkout setting
// in lib/site.ts may supply a destination for an offer.
export function bookMetadata(checkout: string | null) {
  return {
    "@context": "https://schema.org",
    "@type": "Book",
    name: workbook.title,
    description: workbook.description,
    bookFormat: "https://schema.org/EBook",
    numberOfPages: workbook.pages,
    inLanguage: "en",
    url: "https://kalshi-community.vercel.app/guide",
    ...(checkout ? {
      offers: {
        "@type": "Offer",
        price: workbook.price.toFixed(2),
        priceCurrency: "USD",
        url: checkout,
      },
    } : {}),
  };
}

export const chapters = [
  {
    n: "01",
    page: 4,
    tool: "/guide/sample",
    exercise: "Set a daily scan budget",
    title: "Controlling AI spend",
    points: [
      "Estimate the cost of a scan from call volume and token prices",
      "Set a local budget and check it against the provider invoice",
      "Check whether another model call fits under a daily cap",
    ],
  },
  {
    n: "02",
    page: 7,
    tool: "/reference/kalshi-fields",
    exercise: "Look up the market fields",
    title: "Handling API changes",
    points: [
      "Read fixed-point prices and sizes without guessing at units",
      "Check which side of the book is actually available",
      "Catch a missing day before comparing two forecasts",
    ],
  },
  {
    n: "03",
    page: 10,
    tool: "/playbook.html",
    exercise: "Investigate a quiet scan",
    title: "Reading the dashboard",
    points: [
      "Check when the governor pauses trading",
      "Separate cash from exposure and review resting orders",
      "Recover evidence when an order reply goes missing",
    ],
  },
  {
    n: "04",
    page: 13,
    tool: "/investigation.html",
    exercise: "Find the missing receipt",
    title: "Running a paper trial",
    points: [
      "Choose a comparison and record decisions before settlement",
      "Measure forecast error and check calibration",
      "Trace mixed activity and missing receipts before scoring the journal",
    ],
  },
  {
    n: "05",
    page: 16,
    tool: "/book-lab.html",
    exercise: "Compare full and partial fills",
    title: "Testing an apparent advantage",
    points: [
      "Compare a snapshot with an executable price and size",
      "Group related outcomes by the event that drives them",
      "Test fee, spread and fill assumptions",
    ],
  },
  {
    n: "06",
    page: 19,
    tool: "/start.html",
    exercise: "Separate mixed settlements",
    title: "Reviewing settlement rules",
    points: [
      "Identify the exact source, timing and units for resolution",
      "Check which data was available at decision time",
      "Decide when the evidence is too weak to keep a result",
    ],
  },
  {
    n: "A",
    page: 22,
    tool: "/lab",
    exercise: "Check an AI answer",
    title: "Appendix · Operator checklist",
    points: ["Review exposure, outstanding orders and recovery procedures. Rebuild a return after a deposit."],
  },
  {
    n: "B",
    page: 24,
    tool: "/setup.html",
    exercise: "Diagnose a failed setup",
    title: "Appendix · Troubleshooting",
    points: ["Trace a fault from setup to settlement and verify what an AI assistant tells you."],
  },
];
