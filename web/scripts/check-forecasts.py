"""Check each public forecast lab download against the installed offline simulator."""

import json
from pathlib import Path
import subprocess

from kalshi_toolbox.sim.evidence import paired_scores

ROOT = Path(__file__).resolve().parents[1]
EXPORT = """
import { forecastTrial, forecastJson } from "./lib/forecast.ts";
for (let n = 1; n <= 9; n++) {
  for (let p = 5; p <= 95; p++) {
    for (const missing of [false, true]) {
      const packet = JSON.parse(forecastJson(n, p, missing));
      const screen = forecastTrial(n, p, missing);
      console.log(JSON.stringify({ n, p, missing, packet, screen }));
    }
  }
}
"""


def check(n, p, missing, packet, screen):
    assert packet["source"] == "fictional"
    rows = packet["rows"]
    assert [row["won"] for row in rows] == [True] * n + [False]
    assert all(row["est_prob"] == p / 100 and row["price"] == 0.5 for row in rows)
    scores = paired_scores(rows)
    assert scores["paired_n"] == n + 1 and scores["entry_days"] == 2
    assert scores["brier_book"] == 0.25
    assert scores["brier_gain_ci95"] is None
    assert scores["unlinked_pairs"] == int(missing)
    # Python displays absolute errors to four places and gains to five.
    assert abs(scores["brier_model"] - screen["fill"]["error"]) <= 0.00005 + 1e-14
    assert scores["brier_gain"] == round(screen["fill"]["gain"], 5)
    if missing:
        assert scores["paired_events"] is scores["brier_gain_per_event"] is None
        assert screen["event"] is None
    else:
        assert scores["paired_events"] == scores["paired_groups"] == 2
        assert scores["brier_gain_per_event"] == round(screen["event"]["gain"], 5)
        assert abs(screen["event"]["error"] + scores["brier_gain_per_event"] - 0.25) < 1e-14
    return len(rows)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep assertions enabled")
    output = subprocess.check_output(
        ["node", "--input-type=module", "-e", EXPORT], cwd=ROOT, text=True, timeout=30
    )
    examples = [json.loads(line) for line in output.splitlines()]
    assert len(examples) == 9 * 91 * 2
    count = sum(check(**example) for example in examples)
    print(f"{len(examples):,} settings and {count:,} fictional fills match the Python scorer.")
