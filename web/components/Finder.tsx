"use client";

import { useEffect, useRef, useState, type KeyboardEvent as ReactKey } from "react";
import Link from "next/link";
import { useReferenceSelection } from "./ReferenceSelection";
import { explanations } from "@/lib/checkup";
import { endpoints } from "@/lib/fields";
import { searchSite } from "@/lib/find";
import { Icon, type SymbolName } from "./Icon";
import ui from "./finder.module.css";

const symbols: Record<string, SymbolName> = {
  Tool: "controls", Demo: "play", Guide: "book", Setup: "terminal", Project: "github",
  Warning: "terminal", Case: "layers", Reference: "code", "API field": "code",
};

export default function Finder() {
  const modal = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const results = useRef<HTMLDivElement>(null);
  const [, select] = useReferenceSelection();
  const [query, setQuery] = useState("");
  const [shortcut, setShortcut] = useState("");
  const matches = searchSite(query, endpoints, explanations);

  function open() {
    const dialog = modal.current;
    if (!dialog || dialog.open) return;
    setQuery("");
    if (results.current) results.current.scrollTop = 0;
    dialog.showModal();
    input.current?.focus();
  }

  useEffect(() => {
    if (!modal.current?.showModal) return;
    setShortcut(/Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ K" : "Ctrl K");

    function keys(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing || event.altKey || event.shiftKey ||
          event.repeat || !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k") return;
      if (document.querySelector("dialog[open]") ||
          (event.target instanceof HTMLElement &&
            (event.target.isContentEditable || event.target.closest("input,textarea,select")))) return;
      event.preventDefault();
      open();
    }

    // A restored page should not resurrect a previous search.
    const clear = () => modal.current?.close();
    document.addEventListener("keydown", keys);
    window.addEventListener("pagehide", clear);
    window.addEventListener("hashchange", clear);
    return () => {
      document.removeEventListener("keydown", keys);
      window.removeEventListener("pagehide", clear);
      window.removeEventListener("hashchange", clear);
    };
  }, []);

  function navigate(event: ReactKey) {
    if (event.nativeEvent.isComposing || event.altKey || event.ctrlKey || event.metaKey ||
        event.shiftKey || !results.current || !input.current) return;
    const links = [...results.current.querySelectorAll("a")];
    if (event.key === "Enter" && event.target === input.current) {
      event.preventDefault();
      links[0]?.click();
    }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    const items = [input.current, ...links];
    const i = items.findIndex(item => item === event.target);
    if (i === -1 || !links.length) return;
    event.preventDefault();
    items[(i + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
  }

  return <>
    <button type="button" className={ui.trigger} onClick={open} disabled={!shortcut}
      aria-haspopup="dialog" aria-label="Search KalshiBot" aria-keyshortcuts="Meta+k Control+k">
      <Icon name="search" size={18} />
      <kbd aria-hidden="true">{shortcut}</kbd>
    </button>
    <dialog ref={modal} className={ui.dialog} aria-label="Search KalshiBot"
      onClose={event => {
        // A close event can run after a keyboard shortcut has reopened the dialog.
        if (!event.currentTarget.open) setQuery("");
      }} onKeyDown={navigate}
      onClick={event => { if (event.target === event.currentTarget) modal.current?.close(); }}>
      <div className={ui.panel}>
        <div className={ui.bar}>
          <Icon name="search" size={22} />
          <input ref={input} type="text" value={query} maxLength={80} autoComplete="off"
            autoCapitalize="off" spellCheck={false} enterKeyHint="go"
            aria-label="Search tools, guides and codes" placeholder="Search tools, guides and codes"
            onChange={event => {
              setQuery(event.target.value);
              if (results.current) results.current.scrollTop = 0;
            }}/>
          <button type="button" aria-label="Close search" onClick={() => modal.current?.close()}>
            <Icon name="close" size={20}/>
          </button>
        </div>
        <p className={ui.count} role="status">
          {!query.trim() ? "Quick links" : matches.length === 8 ? "Top matches" :
            matches.length ? matches.length + (matches.length === 1 ? " result" : " results") : "No matches"}
        </p>
        <div className={ui.results} ref={results}>
          {matches.map(item => {
            const body = <>
              <span className={ui.symbol}><Icon name={symbols[item.kind]} size={18}/></span>
              <span className={ui.words}>
                <strong>{item.kind === "Warning" || item.kind === "API field" ? <code>{item.title}</code> : item.title}</strong>
                <span>{item.detail}</span>
              </span>
              <span className={ui.kind}>{item.kind}</span>
              <Icon name="arrow" size={16}/>
            </>;
            const { kind, title, href } = item;
            if (kind === "Warning" || kind === "API field") {
              return <Link key={kind + title} href={href} prefetch={false} onClick={event => {
                if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
                select({ kind, title });
                modal.current?.close();
              }}>{body}</Link>;
            }
            return <a key={href} href={href} onClick={() => {
              select(null);
              modal.current?.close();
            }}>{body}</a>;
          })}
          {!matches.length && <div className={ui.empty}>
            <p>Try a tool name, a warning code or an API field.</p>
            <div>{["fees","order timeout","fee_cost"].map(term =>
              <button type="button" key={term} onClick={() => {
                setQuery(term);
                input.current?.focus();
              }}>{term}</button>
            )}</div>
          </div>}
        </div>
        <div className={ui.hint}>
          <span>Search runs on this device.</span>
          <span><kbd>↑</kbd> <kbd>↓</kbd> Move <kbd>↵</kbd> Open <kbd>Esc</kbd> Close</span>
        </div>
      </div>
    </dialog>
  </>;
}
