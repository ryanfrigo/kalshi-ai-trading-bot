import { Fragment } from "react";
import { Icon } from "@/components/Icon";
import { GITHUB_URL, PREVIEW } from "@/lib/quickstart";
import servers from "@/lib/server-access.json";
import ui from "./access.module.css";

const keys = ["lab", "review", "trading"] as const;
type Server = (typeof keys)[number];

const labels: Record<string, string> = {
  example: "Fictional", offline: "Offline", check: "Account check",
  private: "Private read", market: "Market data", records: "Local read",
  append: "Local append", update: "Local write", order: "Live order",
};

function Permissions({ id }: { id: Server }) {
  const { tools } = servers[id];
  const has = (...kinds: string[]) => tools.some(tool => kinds.includes(tool.access));
  const changes = has("append", "update", "order");
  const orders = has("order");
  const facts = [
    ["Account data", has("private") ? "Private details" : has("check") ? "Checks only" : "None"],
    ["Local records", changes ? "Read and write" : has("records", "check") ? "Read only" : "No access"],
    ["Live orders", orders ? "Can submit" : "No order tools"],
  ];

  return (
    <dl className={ui.permissions}>
      {facts.map(([name, value], index) =>
        <div key={name}>
          <dt>
            <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
              {index === 0 && <><circle cx="12" cy="7.5" r="4" /><path d="M4 21v-1a7 6 0 0 1 7-6h2a7 6 0 0 1 7 6v1" /></>}
              {index === 1 && <path d="M3 18V6a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Zm0-8h18"/>}
              {index === 2 && <path d="M3 7h17l-4-4m4 4-4 4M21 17H4l4-4m-4 4 4 4"/>}
            </svg>
            {name}
          </dt>
          <dd data-caution={(index === 2 && orders) || (index === 1 && changes)}>{value}</dd>
        </div>
      )}
    </dl>
  );
}

function Report({ id }: { id: Server }) {
  const server = servers[id];
  return (
    <div className={ui.report} data-report={id} id={`permissions-${id}`} role="region" aria-label={`${server.label} permissions`}>
      <div className={ui.summary}>
        <div>
          <code>{server.command}</code>
          <h3 id={`summary-${id}`}>{server.headline}</h3>
          <p>{server.advice}</p>
        </div>
        <Permissions id={id} />
      </div>
      <details>
        <summary><Icon name="down" /> Inspect {server.tools.length} tools</summary>
        <ul>
          {server.tools.map(tool =>
            <li key={tool.name}>
              <code>{tool.name}</code>
              <span data-access={tool.access}>{labels[tool.access]}</span>
              <p>{tool.note}</p>
            </li>
          )}
        </ul>
      </details>
    </div>
  );
}

export default function Access() {
  return (
    <section id="access" tabIndex={-1} className={ui.access} aria-labelledby="access-title">
      <span className={ui.eyebrow}><Icon name="controls" size={17} /> Before you connect</span>
      <h2 id="access-title">What can your AI access?</h2>
      <p>Compare three MCP servers. Switching views here never connects your account.</p>
      <fieldset className={ui.picker}>
        <legend>Compare MCP servers</legend>
        {keys.map(id =>
          <Fragment key={id}>
            <input
              id={`server-${id}`} type="radio" name="server" value={id}
              defaultChecked={id === "lab"} aria-controls={`permissions-${id}`} aria-describedby={`summary-${id}`}
            />
            <label htmlFor={`server-${id}`}>{servers[id].label}</label>
          </Fragment>
        )}
        {keys.map(id => <Report key={id} id={id} />)}
      </fieldset>
      <div className={ui.foot}>
        <p>Your AI client may share inputs and replies with its model provider. Keep keys and real trades out of chat.</p>
        <a href={`${GITHUB_URL}/blob/${PREVIEW}/docs/MCP.md`} target="_blank" rel="noopener noreferrer">
          Server guide <Icon name="northeast" size={15} />
        </a>
      </div>
    </section>
  );
}
