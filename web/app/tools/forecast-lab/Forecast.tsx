"use client";

import { useEffect, useState } from "react";
import { Icon } from "@/components/Icon";
import { downloadText } from "@/lib/download";
import { forecastDefaults, forecastTrial, forecastJson, sampleFile } from "@/lib/forecast";
import { GITHUB_URL, PREVIEW } from "@/lib/quickstart";
import ui from "./forecast.module.css";

function Arrival({ferry}: {ferry: boolean}) {
  return <svg viewBox="0 0 124 86" width="124" height="86" aria-hidden="true"
              stroke="#232520" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" fill="none">
    <circle cx={ferry ? 92 : 90} cy={ferry ? 28 : 31} r="15" fill="#ff6b30" stroke="none"/>
    {ferry ? <>
      <path d="M16 26q4-2 7 2 2-5 7-5m-3-7q4-1 6 2 2-4 6-4"/>
      <path fill="#fffdfa" d="M22 57V43h10V33h42l8 10h9v12"/>
      <path fill="#252621" d="M37 33l-2-12h11l2 12Zm14 0-2-12h10l2 12Z"/>
      <path d="M67 33V17m1 2 9 3-9 2" fill="#fcf9f3"/>
      <path d="M29 43h54m-45-5h5m6 0h5m6 0h5m6 0h3"/>
      <path strokeWidth="3.4" strokeDasharray="2.1 6.4" d="M29 49h58"/>
      <path fill="#262722" d="M14 55h60l35-5-13 17H23Z"/>
      <path stroke="#fffdfa" d="M81 58h7"/>
      <path fill="#fff8e9" d="M9 65q5 6 11 0 6 6 12 0 6 6 12 0 6 6 12 0 6 6 12 0 6 6 12 0 6 6 12 0 6 6 12 0 5 6 11 0"/>
      <path d="M32 74h22m6 0h9m6 0h19"/>
    </> : <>
      <path d="M13 23h22m3-6h19M16 31h11"/>
      <path d="M36 34l12-8h14l7 8m-21-8 4-4h9"/>
      <path fill="#fffdfa" d="M9 35h56q11 0 21 8l23 15q5 4 2 7H9"/>
      <path fill="#272924" d="M68 40h12l13 10H78Zm-51 0h10v9H17Zm16 0h10v9H33Zm16 0h10v9H49Z"/>
      <path stroke="#fa5a20" strokeWidth="3.5" d="M11 56h80l10 5"/>
      <path fill="#272924" d="M23 65a6 6 0 0 0 12 0m30 0a6 6 0 0 0 12 0"/>
      <path d="M11 71h104m-93 5h14m33 0h23"/>
    </>}
  </svg>;
}

function Ticket({ferry, count, missing = false}: {ferry:boolean; count:number; missing?:boolean}) {
  return <div className={ui.ticket}>
    <div className={ui.picture}><Arrival ferry={ferry}/></div>
    <div className={ui.route}>
      <h3>{ferry ? "Ferry" : "Train"} on time</h3>
      <p>{count} {count === 1 ? "fill" : "fills"}{missing && <span> · ID missing</span>}</p>
    </div>
    <div className={ui.stamp} data-yes={ferry}>
      <span className="sr-only">Resolved </span>
      <Icon name={ferry ? "check" : "close"} size={15}/>{ferry ? "YES" : "NO"}
    </div>
  </div>;
}

function Slider({label,id,value,min,max,change,unit=""}: {
  label:string; id:string; value:number; min:number; max:number; change:(n:number)=>void; unit?:string
}) {
  return <div className={ui.slider}>
    <label htmlFor={id}>{label}<span aria-hidden="true">{value}{unit}</span></label>
    <input type="range" id={id} min={min} max={max} value={value} step={1}
      aria-valuetext={value+unit} onChange={e=>change(e.currentTarget.valueAsNumber)}
      style={{backgroundSize:(value-min)/(max-min)*100+"% 4px,100% 4px"}}/>
  </div>;
}

function scoreText(x:number) {
  return x.toFixed(5);
}

function gainText(x:number) {
  return (x>0 ? "+" : x<0 ? "−" : "") + scoreText(Math.abs(x));
}

function Score({ferry, probability, missing, perEvent}: {
  ferry:number; probability:number; missing:boolean; perEvent:boolean
}) {
  const trial = forecastTrial(ferry,probability,missing);
  const active = perEvent ? trial.event : trial.fill;
  const n = ferry + 1;
  const weight = perEvent ? "Each arrival counts once." : ferry === 1 ?
    "Each arrival has one fill." : ferry+" of "+n+" fills depend on the same ferry.";
  return <div className={ui.outcome} aria-live="polite" aria-atomic="true">
    {active ? <>
      <p className={ui.reading}>Brier score <span>Lower is better</span></p>
      <h3>{active.gain>0 ? "Model beats price" : active.gain<0 ? "Price beats model" : "Scores are tied"}</h3>
      <dl className={ui.bars}>
        {[{label:"Model",error:active.error},{label:"Entry price",error:0.25}].map(({label,error})=>
          <div key={label}>
            <dt>{label}</dt><dd>{scoreText(error)}</dd>
            <dd className={ui.track} aria-hidden="true"><span style={{width:error*100+"%"}}/></dd>
          </div>)}
      </dl>
      <div className={ui.gain}>
        <span>Model gain</span><strong data-sign={Math.sign(active.gain)}>{gainText(active.gain)}</strong>
      </div>
      <p className={ui.verdict}>{weight} {missing ? "One missing ID prevents an event comparison." :
        perEvent ? "Change the number of ferry fills. This score stays put." :
        "Switch to Per event to give both arrivals equal weight."}</p>
    </> : <div className={ui.withheld}>
      <p className={ui.reading}>Event score withheld</p>
      <h3>One ID is missing</h3>
      <p>The train fill has no event ID. We can still score individual fills, but we can’t assign every fill to a group.</p>
      <p>Restore the ID below or choose Per fill to inspect the records.</p>
    </div>}
  </div>;
}

function Method({ferry, probability, missing}: {ferry:number; probability:number; missing:boolean}) {
  const {ferryError, trainError, fill, event} = forecastTrial(ferry,probability,missing);
  const yes = (probability/100).toFixed(2);
  return <details className={ui.detail}>
    <summary><Icon name="calculator" size={18}/>How the score works<Icon name="down"/></summary>
    <div className={ui.explain}>
      <p>A YES outcome is 1 and a NO is 0. Subtract the outcome from the forecast and square
        the difference. A perfect prediction scores 0. The 50¢ benchmark scores 0.25 either way.</p>
      <dl>
        <div><dt>Ferry</dt><dd>({yes} − 1)² = {ferryError.toFixed(4)}</dd></div>
        <div><dt>Train</dt><dd>({yes} − 0)² = {trainError.toFixed(4)}</dd></div>
        <div><dt>Per fill</dt><dd>({ferry} × {ferryError.toFixed(4)} + {trainError.toFixed(4)}) ÷ {ferry + 1} ≈ {scoreText(fill.error)}</dd></div>
        <div><dt>Per event</dt><dd>{event ?
          "("+ferryError.toFixed(4)+" + "+trainError.toFixed(4)+") ÷ 2 = "+scoreText(event.error)
          : "Missing event ID"}</dd></div>
      </dl>
      <p>Model gain is the benchmark’s score minus the model’s score. A positive number means
        the model has smaller forecast errors on average. The score has no dollar units.</p>
    </div>
  </details>;
}

const code = `import json
from pathlib import Path
from kalshi_toolbox.sim.evidence import paired_scores

sample = json.loads(Path("${sampleFile}").read_text(encoding="utf-8"))
print(paired_scores(sample["rows"]))`;

export default function Forecast() {
  const [ferry, setFerry] = useState<number>(forecastDefaults.ferry);
  const [probability, setProbability] = useState<number>(forecastDefaults.probability);
  const [perEvent, setPerEvent] = useState(false);
  const [missing, setMissing] = useState(false);
  const [ready, setReady] = useState(false);
  useEffect(()=>setReady(true),[]);
  const {fill,event} = forecastTrial(ferry,probability,missing);
  function reset() {
    setFerry(forecastDefaults.ferry);
    setProbability(forecastDefaults.probability);
    setPerEvent(false);
    setMissing(false);
  }
  return <section className={ui.panel} aria-label="Compare forecast errors">
    <div className={ui.board}>
      <div className={ui.inputs}>
        <div className={ui.heading}>
          <h2>{ferry+1} fills · 2 arrivals</h2>
          <button type="button" disabled={!ready} onClick={reset}><Icon name="replay" size={16}/>Reset</button>
        </div>
        <Ticket ferry count={ferry}/>
        <Ticket ferry={false} count={1} missing={missing}/>
        <fieldset disabled={!ready} className={ui.control}>
          <legend className="sr-only">Change the sample</legend>
          <Slider id="ferry" label="Ferry fills" min={1} max={9} value={ferry} change={setFerry}/>
          <Slider id="probability" label="Model forecast for both" unit="%" min={5} max={95} value={probability} change={setProbability}/>
        </fieldset>
        <div className={ui.print} role="group" aria-label="Printed forecast settings">
          <p>Model forecast <b>{probability}% YES</b> for both</p>
          <p>Selected weight <b>{perEvent ? "Per event" : "Per fill"}</b></p>
          <p>Model gain per fill <b>{gainText(fill.gain)}</b></p>
          <p>Model gain per event <b>{event ? gainText(event.gain) : "Withheld"}</b></p>
        </div>
        <noscript><p>The model forecasts YES with a 70% probability for each arrival.
          When each event counts once its score is 0.29000, worse than the entry price.
          Enable JavaScript to test other forecasts or save the sample.</p></noscript>
      </div>
      <div className={ui.panelBody}>
        <div className={ui.score}>
          <fieldset className={ui.switch} disabled={!ready}>
            <legend className="sr-only">Weight by</legend>
            {["Per fill","Per event"].map((label,i)=><label key={label}>
              <input type="radio" name="weight" checked={perEvent===(i===1)} onChange={()=>setPerEvent(i===1)}/>
              <span>{label}</span>
            </label>)}
          </fieldset>
          <Score ferry={ferry} probability={probability} missing={missing} perEvent={perEvent}/>
        </div>
      </div>
    </div>
    <div className={ui.actions}>
      <label><input type="checkbox" checked={missing} disabled={!ready}
        onChange={e=>setMissing(e.currentTarget.checked)}/>Remove the train’s event ID</label>
      <button type="button" disabled={!ready} onClick={()=>{
        downloadText(sampleFile,forecastJson(ferry,probability,missing),"application/json");
      }}><Icon name="download" size={16}/>Save sample JSON</button>
    </div>
    <Method ferry={ferry} probability={probability} missing={missing}/>
    <details className={ui.detail}>
      <summary><Icon name="terminal" size={18}/>Check in Python<Icon name="down"/></summary>
      <div className={ui.explain}>
        <p>The download includes all {ferry+1} fictional fills with the current forecast.
          With the <a href="/replay#how-it-works">Python preview</a> installed, save the sample to an empty folder and
          run this snippet in Python from that folder.</p>
        <pre tabIndex={0}>{code}</pre>
        <p>Look for <code>brier_gain</code> of {fill.gain.toFixed(5)} and <code>brier_gain_per_event</code> of {event ? event.gain.toFixed(5) : "None"}.
          Python suppresses trailing zeros. This sample is too small for an interval.</p>
        <a href={GITHUB_URL + "/blob/" + PREVIEW + "/kalshi_toolbox/sim/evidence.py"}
           target="_blank" rel="noopener noreferrer">Python scorer · {PREVIEW.slice(0,8)} ↗</a>
      </div>
    </details>
  </section>;
}
