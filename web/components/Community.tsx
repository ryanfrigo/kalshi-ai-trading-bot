import { GITHUB_URL, DISCUSSIONS_URL, ISSUES_URL, PREVIEW } from "@/lib/site";
import { Icon } from "./Icon";
import { ProjectNumbers } from "./GitHubStats";
import ui from "./home.module.css";

export default function Community() {
  return (
    <section id="community" className={ui.community}>
      <div>
        <h2>Contribute to KalshiBot</h2>
        <p className={ui.body}>Ask a question in GitHub Discussions or share a failing example with fictional data. Keep keys and account records private.</p>
        <div className={ui.links}>
          <a className={ui.darkButton} href={GITHUB_URL} target="_blank" rel="noopener noreferrer">
            View on GitHub <Icon name="northeast" size={16}/>
          </a>
          <ProjectNumbers />
        </div>
      </div>
      <div className={ui.resources}>
        <a href="/contribute">Try a contributor exercise <Icon name="arrow"/></a>
        <a href="/guide">Read the operator workbook <Icon name="arrow"/></a>
        <a href={DISCUSSIONS_URL} target="_blank" rel="noopener noreferrer">Ask in GitHub Discussions <Icon name="northeast"/></a>
        <a href={ISSUES_URL} target="_blank" rel="noopener noreferrer">Report a bug <Icon name="northeast"/></a>
        <a href={GITHUB_URL + "/blob/" + PREVIEW + "/CONTRIBUTING.md"} target="_blank" rel="noopener noreferrer">Contribute code <Icon name="northeast"/></a>
      </div>
    </section>
  );
}
