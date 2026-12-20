import { useLayoutEffect, useRef, useSyncExternalStore } from "react";
import { createRoot } from "react-dom/client";
import "@/app/globals.css";
import "./reading.css";
import Navbar from "@/components/Navbar";
import { ReferenceSelection } from "@/components/ReferenceSelection";
import Footer from "@/components/Footer";
import ToolLayout from "@/app/tools/layout";
import * as Home from "@/app/page";
import * as Replay from "@/app/replay/page";
import * as Contribute from "@/app/contribute/page";
import * as Lab from "@/app/lab/page";
import * as Guide from "@/app/guide/page";
import * as Sample from "@/app/guide/sample/page";
import * as Fields from "@/app/reference/kalshi-fields/page";
import * as Checkup from "@/app/reference/checkup/page";
import * as Restart from "@/app/reference/restart/page";
import * as Revisions from "@/app/reference/revisions/page";
import * as Statement from "@/app/reference/statement/page";
import * as Journals from "@/app/reference/journals/page";
import * as Fees from "@/app/tools/kalshi-fee-calculator/page";
import * as Edge from "@/app/tools/kalshi-edge-calculator/page";
import * as Starter from "@/app/tools/bot-starter/page";
import * as Forecast from "@/app/tools/forecast-lab/page";
import * as Wins from "@/app/tools/win-rate-lab/page";
import * as Missing from "@/app/not-found";
import { locationParts } from "./links";

const routes = new Map(
  [Home, Replay, Contribute, Lab, Guide, Sample, Fields, Checkup, Restart, Journals, Statement, Revisions, Fees, Edge, Wins, Forecast, Starter].map(page =>
    [page.metadata.alternates.canonical, page] as const),
);

function currentHash() {
  return window.location.hash;
}

function followLinks(notify: () => void) {
  window.addEventListener("hashchange", notify);
  return () => window.removeEventListener("hashchange", notify);
}

function moveTo(target: string, changedPage: boolean) {
  const section = target && document.getElementById(target);
  if (section) {
    section.scrollIntoView({ block: "start" });
    if (section.hasAttribute("tabindex")) section.focus({ preventScroll: true });
  } else {
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    if (changedPage) document.getElementById("content")?.focus({ preventScroll: true });
  }
}

function App() {
  const hash = useSyncExternalStore(followLinks, currentHash);
  const [path, target] = locationParts(hash);
  const { default: Page, metadata } = routes.get(path) ?? Missing;
  const lastPage = useRef(path);
  // The router owns scrolling. A new hash can get its own restoration
  // mode in WebKit, even when the page and target are unchanged.
  useLayoutEffect(() => {
    try {
      if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    } catch { /* Some file viewers expose a read-only history. */ }
  }, [hash]);

  useLayoutEffect(() => {
    const changed = lastPage.current !== path;
    lastPage.current = path;
    document.title = metadata.title + " · Offline";
    // Refs are mounted. Waiting another frame can steal focus from a visitor
    // who already reached a control on the new page.
    // A returning visitor may already have focus on the link they used.
    if (!changed || !document.querySelector("#content :focus")) moveTo(target, changed);
  }, [path, target, metadata.title]);

  // Clicking a second time on the same section produces no hashchange event.
  useLayoutEffect(() => {
    function again(event: MouseEvent) {
      if (event.button || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      const link = event.target instanceof Element && event.target.closest("a");
      if (link && hash && link.getAttribute("href") === hash) moveTo(target, false);
    }
    document.addEventListener("click", again);
    return () => document.removeEventListener("click", again);
  }, [hash, target]);

  return <>
    <ReferenceSelection>
      <Navbar />
      <div id="content" tabIndex={-1} data-route={path}>
        {path.startsWith("/tools/") ? <ToolLayout><Page /></ToolLayout> : <Page />}
      </div>
      <Footer />
    </ReferenceSelection>
  </>;
}

createRoot(document.getElementById("app")!).render(<App />);
