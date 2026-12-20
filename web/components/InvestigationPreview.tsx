import { INVESTIGATION_URL } from "@/lib/site";
import styles from "./investigation.module.css";

function Ferry() {
  return (
    <svg className={styles.art} viewBox="0 0 500 236" role="img"
      aria-label="An illustrated ferry on the harbor at sunrise" preserveAspectRatio="xMidYMid slice">
      <rect width="500" height="236" fill="#ffdfbf" />
      <circle cx="341" cy="89" r="58" fill="#ff682c" />
      <path fill="#f6ad77" d="M0 60l68 45 50-42 46 29 34-12 64 42 34-16 41 4 36-10 64-47 63 26v82H0z" />
      <path fill="#d86b38" d="M0 100l44-16 54 30 40-15 49 31h111l57-8 39-21 31 4 34-32 41 23v49H0z" />
      <path fill="#303936" d="M0 128h500v108H0z" />
      <g fill="none" stroke="#8e9787" strokeWidth="2">
        <path d="M0 134h500M19 151h59m12 0h34m248 0h72M70 174h95m138 0h75m54 0h68M22 199h39m67 0h108m163 0h61M0 223h108m158 0h71m20 0h52" />
      </g>
      <g fill="none" stroke="#423b31" strokeWidth="2.5" strokeLinecap="round">
        <path d="M131 48q7-6 14 1 7-7 14-1m28-14q5-4 10 1 5-5 10-1m165 15q8-5 13 1 7-6 14-1" />
      </g>
      <path d="M102 137h278l-45 40H142z" fill="#141a18"/>
      <path d="M109 144h263l-9 8H117z" fill="#ff6c2e"/>
      <path d="M126 137v-34h62V80h91l24 23h41l12 34z" fill="#fffbec"/>
      <path d="M141 120h197" stroke="#474943" strokeWidth="15" strokeDasharray="15 5"/>
      <path d="M199 91h84" stroke="#474943" strokeWidth="10" strokeDasharray="17 5"/>
      <path d="M180 78h103" stroke="#171c19" strokeWidth="5"/>
      <path d="M210 75V50h19v25z" fill="#20201e"/>
      <path d="M210 53h19" stroke="#ff6c2e" strokeWidth="7"/>
      <path d="M260 77V33" stroke="#34312c" strokeWidth="2"/>
      <path d="M260 33h-28l7 7-7 7h28z" fill="#e74e14"/>
      <path d="M84 180h99m-10 5h115m47-9h54m-62 14h50" fill="none" stroke="#ffdfbd" strokeWidth="3"/>
      <path fill="#1c2420" d="M0 236v-42l83 18 29 24zm500-60-62 21-31 23-47 16h140z"/>
    </svg>
  );
}

export default function InvestigationPreview({ wide = false }: { wide?: boolean }) {
  return (
    <section className={`${styles.preview} ${wide ? styles.wide : ""}`} aria-label="Interactive fictional case">
      <Ferry />
      <div className={styles.copy}>
        <p className={styles.tag}>Interactive case · 5 minutes</p>
        <h2>Whose profit is it?</h2>
        <p>
          A trader and a bot bought the same contract. The fictional account gained <strong>$10.28</strong>. Can you tell how much came from the bot?
        </p>
        <div className={styles.actions}>
          <a href={INVESTIGATION_URL}>Open the case <span aria-hidden="true">→</span></a>
          <a href={INVESTIGATION_URL} download="investigation.html">Save offline <span aria-hidden="true">↓</span></a>
        </div>
      </div>
    </section>
  );
}
