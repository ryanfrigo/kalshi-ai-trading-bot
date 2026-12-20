"use client";

import { useEffect, useRef } from "react";
import { usePathname } from "next/navigation";
import Link from "next/link";
import { DOCS_URL } from "@/lib/site";
import GitHubStats from "./GitHubStats";
import Finder from "./Finder";
import { Icon, Mark } from "./Icon";
import ui from "./chrome.module.css";

const pages = [
  ["Builder", "/"],
  ["Tools", "/#tools"],
  ["AI lab", "/lab"],
  ["Community", "/#community"],
];

function Links() {
  const current = usePathname();
  function active(url: string) {
    if (url === current) return "page";
    if (url === "/#tools" && current?.startsWith("/tools/")) return "location";
  }
  return <>
    {pages.map(([name, url]) => (
      <Link key={url} href={url} prefetch={false} aria-current={active(url)}>{name}</Link>
    ))}
    <a href={DOCS_URL} target="_blank" rel="noopener noreferrer">Docs <Icon name="northeast" size={14} /></a>
  </>;
}

export default function Navbar() {
  const menu = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const panel = menu.current;
    if (!panel) return;
    function outside(event: Event) {
      if (panel?.open && !panel.contains(event.target as Node)) panel.open = false;
    }
    function escape(event: KeyboardEvent) {
      if (event.key === "Escape" && panel?.open) {
        panel.open = false;
        panel.querySelector("summary")?.focus();
      }
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
      document.removeEventListener("keydown", escape);
    };
  }, []);
  return (
    <header className={ui.header}>
      <a href="#content" className="skip-link">Skip to content</a>
      <nav className={ui.frame} aria-label="Main">
        <Link href="/" prefetch={false} className={ui.wordmark} aria-label="Kalshi Bot home"><Mark />KalshiBot</Link>
        <div className={ui.desktop}><Links /></div>
        <div className={ui.actions}>
          <Finder />
          <div className={ui.repository}><GitHubStats /></div>
        </div>
        <details className={ui.mobile} ref={menu}>
          <summary aria-label="Navigation menu"><Icon name="menu" size={22}/><Icon name="close" size={22}/></summary>
          <div className={ui.sheet} onClick={event => {
            if ((event.target as Element).closest("a") && menu.current) menu.current.open = false;
          }}>
            <Links />
            <Link href="/replay#how-it-works" prefetch={false}>Get started <Icon name="arrow" /></Link>
          </div>
        </details>
      </nav>
    </header>
  );
}
