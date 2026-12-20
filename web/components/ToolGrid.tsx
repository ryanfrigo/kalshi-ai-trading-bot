"use client";

import { useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import ForecastExample from "./ForecastExample";
import ui from "./home.module.css";

export default function ToolGrid({ children }: { children: ReactNode }) {
  const grid = useRef<HTMLDivElement>(null);
  const [drop, setDrop] = useState(5);

  function remember(event: MouseEvent<HTMLDivElement>) {
    if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    const link = event.target instanceof Element && event.target.closest("a");
    if (!link || link.target || link.hasAttribute("download")) return;
    const slot = Array.from(event.currentTarget.querySelectorAll("a")).indexOf(link);
    if (slot < 0) return;
    // Only three numbers from this fictional exercise. Never serialize the
    // page, a URL, a search query or values from a visitor's calculators.
    const kalshiTools = { slot, drop, top: Math.round(link.getBoundingClientRect().top) };
    try {
      history.replaceState({ ...history.state, kalshiTools }, "");
    } catch {
      // A restricted file viewer can still open the ordinary link.
    }
  }

  useLayoutEffect(() => {
    let frame = 0;
    let disposed = false;
    function restore() {
      const { kalshiTools: back, ...other } = history.state ?? {};
      if (!back || !Number.isInteger(back.slot) || !Number.isInteger(back.top)
        || !Number.isInteger(back.drop) || back.drop < 0 || back.drop > 10) return;
      const link = grid.current?.querySelectorAll("a")[back.slot];
      if (!link) return;
      // Consume one return. Reload and future visits start at five points.
      // Keep the framework's own routing state intact.
      try { history.replaceState(other, ""); } catch { /* Read-only viewer. */ }
      setDrop(back.drop);
      // Measure after the saved example and the two local fonts have settled.
      // On a narrow screen a single wrapped label can move the directory.
      const previous = document.activeElement;
      void document.fonts.ready.then(() => {
        if (disposed) return;
        frame = requestAnimationFrame(() => {
          if (document.activeElement !== previous || !link.isConnected) return;
          const box = link.getBoundingClientRect();
          const header = document.querySelector("header")?.getBoundingClientRect().height ?? 0;
          const top = Math.max(header + 8, Math.min(back.top, innerHeight - box.height - 8));
          window.scrollTo({ top: window.scrollY + box.top - top, behavior: "instant" });
          link.focus({ preventScroll: true });
        });
      });
    }
    restore();
    function resume(event: PageTransitionEvent) {
      if (event.persisted) restore();
    }
    window.addEventListener("pageshow", resume);
    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      window.removeEventListener("pageshow", resume);
    };
  }, []);

  return (
    <div className={ui.toolsGrid} id="features" ref={grid} onClick={remember}>
      <ForecastExample drop={drop} onChange={setDrop}/>
      {children}
    </div>
  );
}
