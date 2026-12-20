import snapshot from "@/lib/github.json";
import { GITHUB_URL } from "@/lib/site";
import { Icon } from "./Icon";

const stars = snapshot.stars.toLocaleString("en-US");
const forks = snapshot.forks.toLocaleString("en-US");
const day = new Date(snapshot.asOf + "T00:00:00Z").toLocaleDateString("en-US", {
  day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
});
const label = `GitHub, ${stars} stars on ${day}`;

export default function GitHubStats() {
  return (
    <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer" aria-label={label} title={label}>
      <Icon name="github" size={18} /> GitHub
      <span><Icon name="star" size={14} />{stars}</span>
    </a>
  );
}

export function ProjectNumbers() {
  return (
    <span>
      {stars} stars · {forks} forks
      <time dateTime={snapshot.asOf}>As of {day}</time>
    </span>
  );
}
