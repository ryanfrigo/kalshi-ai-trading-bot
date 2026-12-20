"use client";

import { useEffect, useRef, useState } from "react";
import { useReferenceSelection } from "@/components/ReferenceSelection";
import { endpoints, fieldCount, searchFields } from "@/lib/fields";
import { Icon } from "@/components/Icon";
import ui from "./fields.module.css";

export default function FieldIndex() {
  const input = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [scope, setScope] = useState("");
  const [entry, select] = useReferenceSelection();
  useEffect(() => {
    if (entry?.kind !== "API field") return;
    setScope("");
    setQuery(entry.title);
    select(null);
    const section = document.getElementById("fields");
    section?.focus({ preventScroll: true });
    section?.scrollIntoView({ block: "start" });
  }, [entry, select]);

  const groups = searchFields(query, scope);
  const count = fieldCount(groups);
  const active = Boolean(scope || query);

  function clear() {
    setQuery("");
    setScope("");
    input.current?.focus();
  }

  return (
    <section id="fields" tabIndex={-1} className={ui.index} aria-label="Field index">
      <div className={ui.sidebar}>
        <div className={ui.filters} role="group" aria-label="Filter by endpoint">
          <p>Endpoints</p>
          {["", ...endpoints.map(e => e.name)].map(name => (
            <button type="button" key={name} aria-pressed={name === scope}
              onClick={() => setScope(name)}>
              {name || "All endpoints"}
              <span aria-hidden="true">{fieldCount(searchFields(query,name))}</span>
            </button>
          ))}
        </div>
        <div className={ui.tip}>
          <Icon name="code" size={19} />
          <p>The same digits can mean different things.</p>
          <dl>
            <div><dt>Dollar price</dt><dd>0.4015 → 40.15¢</dd></div>
            <div><dt>Contract count</dt><dd>1.25 → 1¼ contracts</dd></div>
          </dl>
          <a href="#ticks">Price steps <Icon name="down" size={14} /></a>
        </div>
      </div>
      <div className={ui.results}>
        <div className={ui.search}>
          <Icon name="search" size={20} />
          <input ref={input} type="search" maxLength={72} autoComplete="off" spellCheck={false} value={query}
            aria-label="Search field names, units or endpoints"
            placeholder="Search fields, units or endpoints"
            onChange={event => setQuery(event.target.value)}
            onKeyDown={event => { if (event.key === "Escape") { event.preventDefault(); clear(); } }}/>
        </div>
        <div className={ui.count}>
          <p role="status">{count} {count === 1 ? "field" : "fields"} in {groups.length} {groups.length === 1 ? "endpoint" : "endpoints"}</p>
          {active && <button type="button" onClick={clear}>Clear filters</button>}
        </div>

        {groups.length === 0 && (
          <div className={ui.empty}>
            <h2>No matching fields</h2>
            <p>Try a shorter name or search all endpoints. Only selected fields are listed here.</p>
          </div>
        )}
        {groups.map(group => (
          <section className={ui.api} key={group.path}>
            <header>
              <h2><span>GET</span><code>{group.path}</code></h2>
              <a href={group.schema} target="_blank" rel="noopener noreferrer"
                aria-label={group.name + " schema on Kalshi, opens in a new tab"}>
                Schema <Icon name="northeast" size={15} />
              </a>
            </header>
            <p>{group.note}</p>
            <dl>
              {group.rows.map(row => (
                <div key={row.unit}>
                  <dt>{row.unit}</dt>
                  <dd>{row.names.map(field => <code key={field}>{field}</code>)}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </section>
  );
}
