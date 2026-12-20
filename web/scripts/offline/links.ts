import samples from "../../lib/checkup-samples.json" with { type: "json" };
import quarterFiles from "../../lib/quarter-files.json" with { type: "json" };

// Permit only the three SQLite files built from fictional receipts.
const databases = new Set(Object.values(samples.examples).map(row =>
  "data:application/vnd.sqlite3;base64," + row.sqlite));
const records = "data:application/zip;base64," + quarterFiles.archive;

// The paper example is already present in the extracted folder.
export const paperDownload = null;

// Keep the downloadable edition independent of the host, port and folder name.
export const lessons = [
  "book-lab.html", "investigation.html", "order-effects.html",
  "paper-ledger.html", "playbook.html", "setup.html", "start.html",
];

const path = /^\/(?:[a-z0-9-]+(?:\/[a-z0-9-]+)*)?$/;
const anchor = /^[a-zA-Z0-9_-]*$/;

export function locationParts(hash: string): [string, string] {
  const value = hash.replace(/^#/, "");
  const old = value.replace(/^\/#/, "");
  if (["replay", "ai-costs", "compare-seeds", "how-it-works"].includes(old)) return ["/replay", old];
  if (!value.startsWith("/")) return ["/", anchor.test(value) ? value : ""];
  const [page, target = ""] = value.split("#");
  return [path.test(page) ? page : "/missing", anchor.test(target) ? target : ""];
}

export function localHref(href: string, hash: string): string | undefined {
  if (databases.has(href) || href === records) return href;
  if (/^https:\/\//.test(href) || /^data:text\/csv[;,]/.test(href)) return href;
  const [page, target = "", extra] = href.split("#");
  if (!anchor.test(target) || extra !== undefined) return;
  const suffix = target ? "#" + target : "";
  if (page.startsWith("/") && lessons.includes(page.slice(1))) {
    return "./lessons" + page + suffix;
  }
  const route = page || locationParts(hash)[0];
  if (path.test(route)) return "#" + route + suffix;
}
