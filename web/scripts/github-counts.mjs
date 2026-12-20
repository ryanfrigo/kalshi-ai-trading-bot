// Optional maintainer check. No automatic refresh or file writes.
import { GITHUB_URL } from "../lib/quickstart.ts";

const name = GITHUB_URL.slice("https://github.com/".length);
const count = value => Number.isSafeInteger(value) && value >= 0;

export function repositoryCounts(data, observed) {
  if (data?.id !== 1026850533 || data.full_name !== name || data.private !== false ||
      data.visibility !== "public" || data.archived !== false ||
      !count(data.stargazers_count) || !count(data.forks_count)) {
    throw new Error("Expected public counts for the original project.");
  }
  const date = new Date(observed);
  if (!Number.isFinite(date.getTime()) || date.toUTCString() !== observed) {
    throw new Error("Missing or invalid GitHub response date.");
  }
  return {
    asOf: date.toISOString().slice(0, 10),
    stars: data.stargazers_count,
    forks: data.forks_count,
  };
}

if (import.meta.main) {
  const response = await fetch("https://api.github.com/repos/" + name, {
    redirect: "error", credentials: "omit", signal: AbortSignal.timeout(15000),
    headers: { Accept: "application/vnd.github+json", "Cache-Control": "no-cache" },
  });
  if (response.status !== 200) throw new Error("GitHub metadata unavailable.");
  const counts = repositoryCounts(await response.json(), response.headers.get("date"));
  console.log(JSON.stringify(counts, null, 2));
}
