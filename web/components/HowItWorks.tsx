"use client";

import type { MouseEventHandler } from "react";
import SetupConsole from "./SetupConsole";
import { DOCS_URL } from "@/lib/site";
import { Icon } from "./Icon";
import ui from "./home.module.css";

export default function HowItWorks({seed, onVisit}: {seed:number; onVisit: MouseEventHandler<HTMLAnchorElement>}) {
  return (
    <section className={ui.setup} id="how-it-works">
      <div className={ui.split}>
        <div>
          <p className={ui.eyebrow}><Icon name="terminal" size={17} /> Quickstart</p>
          <h2>Run it yourself.</h2>
          <p className={ui.body}>
            Start in an empty folder with Python 3.12. Run one command at a time.
            Only the install needs internet. No API keys required.
            To rerun seed {seed}, repeat the last step.
          </p>
          <a className={ui.practice} id="replay-starter-link" href={"/tools/bot-starter#seed-" + seed}
            onClick={onVisit}>Edit your first bot <Icon name="arrow" size={16}/></a>
          <div className={ui.links}>
            <a href={DOCS_URL} target="_blank" rel="noopener noreferrer">Source <Icon name="northeast" size={16}/></a>
            <a href="/setup.html">Setup help <Icon name="arrow" size={16}/></a>
            <a href="/reference/checkup">Checkup <Icon name="arrow" size={16}/></a>
          </div>
        </div>
        <SetupConsole example={{kind:"demo", seed}} />
      </div>
    </section>
  );
}
