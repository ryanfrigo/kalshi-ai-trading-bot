"use client";

import { useEffect, useMemo, useRef } from "react";
import { useReplaySelection } from "./useReplaySelection";
import runs from "@/lib/replays.json";
import { money } from "@/lib/quotes";
import { lowestCash, observation, replayCsv, scale, series } from "@/lib/replay";
import HowItWorks from "./HowItWorks";
import ReplayComparison from "./ReplayComparison";
import ReplayCost from "./ReplayCost";
import { Icon } from "./Icon";
import ui from "./hero.module.css";

function signed(value: number) {
  return (value > 0 ? "+" : "") + money(value);
}

function pct(value: number) {
  return (value > 0 ? "+" : "") + value.toFixed(2) + "%";
}

export default function Hero() {
  const {
    sample, chooseSample, bot, chooseBot, frame, setFrame, playing, setPlaying, hover,
    inspect, scans, setScans, comparison, setComparison, visitReplayLink,
  } = useReplaySelection();
  const viewer = useRef<HTMLElement>(null);
  const slider = useRef<HTMLInputElement>(null);
  const run = runs[sample];
  const csv = useMemo(() => "data:text/csv;charset=utf-8," + encodeURIComponent(replayCsv(run,bot)), [run,bot]);
  const report = run[bot];
  const path = series(report.balance);
  const last = path.length - 1;
  const cursor = Math.min(frame ?? last, last);
  const position = Math.min(hover ?? cursor, cursor);
  const selected = path[position];
  const cash = report.cash[position];
  const invested = selected.value - cash;
  const label = observation(position, report.days, path.length);
  const axis = scale(report.balance);
  const x = (n: number) => n / last * 100;
  const y = (v: number) => axis.top(v) * 100;
  const line = path.slice(0, cursor+1).map(({ index, value }) => [x(index)*10, y(value)*2]).join(" L");
  const active = frame !== null && cursor !== last;

  function end() {
    setPlaying(false);
    setFrame(null);
    inspect(null);
  }

  function play() {
    inspect(null);
    if (playing) {
      setPlaying(false);
    } else {
      if (!active) setFrame(0);
      setPlaying(true);
    }
  }

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setFrame(previous => Math.min((previous ?? 0)+1, last));
    }, 220);
    return () => window.clearInterval(id);
  }, [playing, last]);

  useEffect(() => {
    if (playing && frame === last) setPlaying(false);
  }, [frame, last, playing]);

  return (
    <>
    <section className={ui.hero}>
      <div className={ui.intro}>
        <div><h1>Strategy replay</h1>
          <p>Two simulated bots on the same markets. The signal bot gets a built-in advantage. Always YES buys every available contract up to the position cap.</p>
        </div>
        <div className={ui.actions}>
          <a className={ui.primary} href="#how-it-works">Run in Python <Icon name="arrow" size={19}/></a>
          <a className={ui.secondary} href="#replay" onClick={() => {
            viewer.current?.focus({ preventScroll:true });
            if (!playing) play();
          }}><Icon name="play" size={16}/> Watch replay</a>
        </div>
      </div>

      <section id="replay" tabIndex={-1} ref={viewer} className={ui.product} aria-label="Interactive strategy replay">
        <div className={ui.toolbar}>
          <h2><Icon name="steps" size={20}/>Strategy replay</h2>
          <span className={ui.tag}>Simulated</span>
          <div className={ui.inputs}>
            <div className={ui.pair} role="group" aria-label="Demo strategy">
              {(["signal", "always"] as const).map(id => (
                <button type="button" key={id} aria-pressed={bot===id} onClick={() => {
                  if (bot!==id) { end(); chooseBot(id); }
                }}>{id === "signal" ? "Signal bot" : "Always YES"}</button>
              ))}
            </div>
            <label className={ui.pick}>
              <select aria-label="Fictional market sample" value={sample} onChange={e=>{end(); chooseSample(Number(e.target.value));}}>
                {runs.map(({seed},i)=><option key={seed} value={i}>Seed {seed}</option>)}
              </select>
              <Icon name="down" size={14}/>
            </label>
          </div>
        </div>

        <div className={ui.overview}>
          <div className={ui.visual}>
            <div className={ui.balance}>
              <div>
                <p>Portfolio value{position !== last && <> · {label}</>}</p>
                <strong>{money(selected.value)}</strong>
                <span data-negative={selected.pct<0}>{pct(selected.pct)}</span>
              </div>
              <button type="button" className={ui.play} onClick={play}>
                <Icon name={playing?"pause":active?"play":"replay"} size={16}/>{playing?"Pause":active?"Resume":"Replay"}
              </button>
            </div>
            <div className={ui.graph}>
              <div className={ui.plot}>
                {axis.labels.map((value,n)=><div className={ui.grid} key={value} style={{top:n*25+"%"}}>
                  <span>{money(value).replace(".00","")}</span>
                </div>)}
                <svg viewBox="0 0 1000 200" preserveAspectRatio="none" aria-hidden="true">
                  <defs><linearGradient id="replayFill" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="currentColor" stopOpacity=".23" />
                    <stop offset="100%" stopColor="currentColor" stopOpacity=".012" />
                  </linearGradient></defs>
                  <path d={"M"+line+" V200 H0Z"} fill="url(#replayFill)" />
                  <path d={"M"+line} stroke="currentColor" vectorEffect="non-scaling-stroke" strokeWidth="2.5" strokeLinejoin="round" fill="none"/>
                </svg>
                <div className={ui.point} style={{left:x(position)+"%",top:y(selected.value)+"%"}} />
                {hover!==null && <div className={ui.probe} style={{left:x(position)+"%"}}>
                  <span style={{transform:"translateX("+(-x(position))+"%)"}}>{label}</span>
                </div>}
                <input ref={slider} type="range" aria-describedby="replay-breakdown" className={ui.scrubber} min={0} max={last} value={position}
                  onPointerDown={event=>{
                    const box = event.currentTarget.getBoundingClientRect();
                    const n = Math.round((event.clientX-box.left) * last / box.width);
                    setPlaying(false); inspect(null); setFrame(Math.min(last, Math.max(0, n)));
                  }}
                  onPointerMove={event=>{
                    if (event.pointerType !== "mouse" || event.buttons || playing) return;
                    const box=event.currentTarget.getBoundingClientRect();
                    inspect(Math.max(0,Math.min(cursor,Math.round((event.clientX-box.left)*last/box.width))));
                  }}
                  onPointerLeave={()=>inspect(null)}
                  onChange={e=>{setPlaying(false);inspect(null);setFrame(Number(e.target.value));}}
                  onBlur={()=>inspect(null)}
                  aria-label="Inspect replay balance" aria-description="Steps show 30 daily observations followed by final payouts. Use the arrow keys to step through them." aria-valuetext={label+", "+money(selected.value)} />
                {[0,10,20,last].map(index=><span className={ui.tick} key={index} style={{left:x(index)+"%"}}>
                  {observation(index,report.days,path.length)}
                </span>)}
              </div>
            </div>
            <div className={ui.allocation}>
              <dl aria-label="Portfolio breakdown" id="replay-breakdown">
                <div><dt>Cash</dt><dd>{money(cash)}</dd></div>
                <div><dt>{report.open[position]} open {report.open[position] === 1 ? "position" : "positions"}</dt><dd>{money(invested)}</dd></div>
              </dl>
              <div className={ui.mix} aria-hidden="true">
                <div style={{width:(selected.value > 0 ? cash / selected.value * 100 : 0)+"%"}}/>
              </div>
            </div>
            <div className={ui.caption}>
              {active ? <button type="button" onClick={end}>Jump to end <Icon name="arrow" size={14}/></button>
                : <button type="button" onClick={()=>{
                  inspect(null);
                  setFrame(lowestCash(report));
                  slider.current?.focus({preventScroll:true});
                }}>Find lowest cash <Icon name="arrow" size={14}/></button>}
              <a href={csv} download={"kalshibot-simulation-"+bot+"-"+run.seed+".csv"}>
                <svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>
                </svg>Full run CSV
              </a>
            </div>
          </div>

          <div className={ui.summary}>
            <h3>{hover!==null && position!==cursor ? label + " summary" : !active ? "Full run summary" : playing ? "Replay in progress" : "Replay paused"}</h3>
            <dl>
              <div><dt>Starting balance</dt><dd>{money(report.balance[0])}</dd></div>
              <div><dt>Net P&amp;L</dt><dd data-profit={selected.pnl>0} data-negative={selected.pnl<0}>{signed(selected.pnl)}</dd></div>
              <div><dt>Max drawdown</dt><dd>{(100*selected.worst).toFixed(1)}%</dd></div>
              <div><dt>Fees paid</dt><dd>{money(report.feesPaid[position])}</dd></div>
              <div><dt>Fills</dt><dd>{report.fillsToDate[position]}</dd></div>
            </dl>
            <p>{report.open[position] > 0
              ? "Open positions count toward portfolio value. Their price can change before payout."
              : bot==="signal"
                ? "This bot gets a noisy estimate of each fictional market’s true probability."
                : "This bot tries to buy YES on every market. Risk limits can block new orders."}</p>
          </div>
        </div>
        <ReplayComparison seed={run.seed} bot={bot} choice={comparison} setChoice={setComparison} onShow={(seed, nextBot) => {
          end();
          chooseBot(nextBot);
          chooseSample(runs.findIndex(entry => entry.seed === seed));
          viewer.current?.focus({ preventScroll: true });
          viewer.current?.scrollIntoView({ block: "start" });
        }} />
        <ReplayCost seed={run.seed} bot={bot} scans={scans} setScans={setScans} onVisit={event => visitReplayLink(event,"bill")}/>
        <noscript>Enable JavaScript to inspect checkpoints and try the other simulated examples.</noscript>
      </section>
      <div className={ui.foot}>
        <p>Fictional markets · Simulated fees · No real orders</p>
        <a href="#how-it-works">Reproduce in Python <Icon name="arrow" size={15}/></a>
      </div>
    </section>
    <HowItWorks seed={run.seed} onVisit={event => visitReplayLink(event,"starter")} />
    </>
  );
}
