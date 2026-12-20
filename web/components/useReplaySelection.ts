"use client";

import { useLayoutEffect, useState, type MouseEvent } from "react";
import runs from "@/lib/replays.json";
import { isReplayVisit, type ReplayVisit } from "@/lib/replay-visit";
import { lastCall } from "@/lib/scan-cost";

function panel(id: string) {
  return document.querySelector<HTMLDetailsElement>("#" + id);
}

export function useReplaySelection() {
  const [sample, chooseSample] = useState(0);
  const [bot, chooseBot] = useState<ReplayVisit["bot"]>("signal");
  const [frame, setFrame] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [hover, inspect] = useState<number | null>(null);
  const [scans, setScans] = useState<number>(lastCall.plan.scans);
  const [comparison, setComparison] = useState(0);

  function visitReplayLink(event: MouseEvent<HTMLAnchorElement>, target: ReplayVisit["target"]) {
    if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.altKey ||
      event.shiftKey || event.currentTarget.target) return;
    const kalshiReplay: ReplayVisit = {
      target, costs: !!panel("ai-costs")?.open,
      bot, seed: runs[sample].seed, frame, scans, comparison,
      comparing: !!panel("compare-seeds")?.open,
      commands: !!panel("check-costs")?.open,
      top: Math.round(event.currentTarget.getBoundingClientRect().top),
    };
    // Store only the fixed fictional choices on this history entry. Keep the
    // framework state intact and never prevent normal navigation.
    try { history.replaceState({ ...history.state, kalshiReplay }, ""); }
    catch { /* The same link works in viewers with read-only history. */ }
  }

  useLayoutEffect(() => {
    let next = 0;
    function resume() {
      const { kalshiReplay: back, ...other } = history.state ?? {};
      if (!isReplayVisit(back)) return;
      const costs = panel("ai-costs");
      const link = document.getElementById(back.target === "starter" ? "replay-starter-link" : "replay-bill-link");
      if (!costs || !link) return;
      try { history.replaceState(other, ""); } catch { /* Read-only viewer. */ }
      chooseSample(runs.findIndex(row => row.seed === back.seed));
      chooseBot(back.bot);
      setScans(back.scans);
      setComparison(back.comparison);
      inspect(null);
      setPlaying(false);
      setFrame(back.frame);
      for (const [id, open] of [["compare-seeds", back.comparing], ["check-costs", back.commands]] as const) {
        const section = panel(id);
        if (section) section.open = open;
      }
      costs.open = back.target === "bill" || back.costs;
      link.focus({ preventScroll: true });
      // Measure after the chart and expanded receipt have their final height.
      // Never steal focus from a visitor who has already moved on.
      next = requestAnimationFrame(() => {
        if (document.activeElement !== link) return;
        const box = link.getBoundingClientRect();
        const header = document.querySelector("header")?.getBoundingClientRect().height ?? 0;
        const top = Math.max(header + 8, Math.min(back.top, innerHeight - box.height - 8));
        window.scrollTo({ top: window.scrollY + box.top - top, behavior: "instant" });
      });
    }
    function fromCache(event: PageTransitionEvent) {
      if (event.persisted) resume();
    }
    resume();
    window.addEventListener("pageshow", fromCache);
    return () => {
      window.removeEventListener("pageshow", fromCache);
      cancelAnimationFrame(next);
    };
  }, []);

  return { sample, chooseSample, bot, chooseBot, frame, setFrame, playing, setPlaying, hover,
    inspect, scans, setScans, comparison, setComparison, visitReplayLink };
}
