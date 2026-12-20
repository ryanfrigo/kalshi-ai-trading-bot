"use client";

import { useEffect, useState } from "react";
import { averageLeads, compareReplays } from "@/lib/replay";
import { downloadText } from "@/lib/download";
import { comparisonReport } from "@/lib/comparison-report";
import runs from "@/lib/replays.json";
import { money } from "@/lib/quotes";
import ReplayPanel from "./ReplayPanel";
import ui from "./comparison.module.css";

const names = { signal: "Signal bot", always: "Always YES" };
const chart = averageLeads(runs);
type Bot = keyof typeof names;
type Props = {
  seed: number;
  bot: Bot;
  choice: number;
  setChoice: (value: number) => void;
  onShow: (seed: number, bot: Bot) => void;
};

function signed(cents: number) {
  return (cents > 0 ? "+" : "") + money(cents);
}

function saveComparison(omit?: number) {
  const { file, html } = comparisonReport(omit);
  downloadText(file, html, "text/html");
}

export default function ReplayComparison({ seed, bot, choice, setChoice, onShow }: Props) {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { omit, leader, gap } = chart[choice];
  const { rows, signal, always, count } = compareReplays(runs, omit);
  const scope = omit === undefined ? "All " + count + " seeds" : "Without seed " + omit;

  return (
    <ReplayPanel id="compare-seeds" icon="bars" label={`Compare all ${rows.length} seeds`} hint="Which bot did better?">
      <div className={ui.body}>
        <section>
          <h3>One run flips the average.</h3>
          <p>Each bot starts with {money(runs[0].signal.balance[0])} on the same fictional markets.
            <span className={ui.hint}> Pick a row to see what changes when you leave out one pair of runs.</span></p>
          <fieldset className={ui.chart}>
            <legend>Average lead per run</legend>
            <div className={ui.legend} aria-hidden="true">
              <span>Always YES</span>
              <span>Signal bot</span>
            </div>
            {chart.map((row, index) => {
              const label = row.omit === undefined ? "All " + row.count + " seeds" : "Without seed " + row.omit;
              const amount = money(Math.abs(row.gap));
              const result = row.leader === "tie" ? "Tied to the cent" : names[row.leader] + " leads by " + amount;
              return (
                <label key={index} className={ui.choice} data-leading={row.leader} data-active={index === choice}>
                  <span><input type="radio" name="seed-window" disabled={!ready}
                    checked={index === choice} onChange={() => setChoice(index)}
                    aria-label={label + ", " + result} />{label}</span>
                  <span className={ui.track} aria-hidden="true">
                    <span style={{ width: row.width * 50 + "%" }} />
                  </span>
                  <span className={ui.amount}><span className="sr-only">{row.leader === "tie" ? "Tie" : names[row.leader]} </span>{amount}</span>
                </label>
              );
            })}
          </fieldset>
          <p role="status" className={ui.story}>
            {leader === "tie" ? "The averages are equal to the cent." : <>
              <strong>{names[leader]}</strong> leads by <strong>{money(Math.abs(gap))}</strong> per run on average
              {omit === undefined ? " across all six pairs." : " without seed " + omit + "."}
            </>}
            <span className={ui.hint}>{omit === undefined ? " Try leaving out seed 2." : " Select all six to restore the full comparison."}</span>
          </p>
        </section>
        <section>
          <h3>{scope}</h3>
          <table aria-label="Comparison summary" className={ui.stats}>
            <thead><tr><th scope="col">Per run</th><th scope="col">Signal bot</th><th scope="col">Always YES</th></tr></thead>
            <tbody>
              <tr><th scope="row">Average</th><td>{signed(signal.mean)}</td><td>{signed(always.mean)}</td></tr>
              <tr><th scope="row">Median</th><td>{signed(signal.median)}</td><td>{signed(always.median)}</td></tr>
              <tr><th scope="row">Ahead</th><td>{signal.higher} of {count}</td><td>{always.higher} of {count}</td></tr>
              <tr><th scope="row">Profitable</th><td>{signal.positive} of {count}</td><td>{always.positive} of {count}</td></tr>
            </tbody>
          </table>
          <h4>Net result by seed</h4>
          <p className={ui.hint}>Choose an amount to inspect that replay.</p>
          <table aria-label="Net result by seed" className={ui.runs}>
            <thead><tr><th scope="col">Seed</th><th scope="col">Signal bot</th><th scope="col">Always YES</th></tr></thead>
            <tbody>{rows.map(row =>
              <tr key={row.seed} data-excluded={omit === row.seed}>
                <th scope="row">{row.seed}{omit === row.seed && <span> Out</span>}</th>
                {(["signal", "always"] as const).map(id => (
                  <td key={id}>
                    <button type="button" disabled={!ready} onClick={() => onShow(row.seed, id)}
                      aria-label={"Show " + names[id] + " on seed " + row.seed + ", " + signed(row[id])}
                      aria-current={bot === id && seed === row.seed}
                      data-negative={row[id] < 0}>{signed(row[id])}</button>
                  </td>
                ))}
              </tr>
            )}</tbody>
          </table>
        </section>
      </div>
      <div className={ui.export}>
        <div>
          <h4>Simulation report</h4>
          <p>Includes fees and final payouts. These six examples cannot predict future returns.</p>
        </div>
        <button disabled={!ready} type="button" onClick={() => saveComparison(omit)}>
          <svg aria-hidden="true" width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
            <path d="M10 2v10m-4-4 4 4 4-4M3 13v4h14v-4" />
          </svg>
          Save comparison <span>HTML</span>
        </button>
      </div>
    </ReplayPanel>
  );
}
