#!/bin/sh
# Container entry point: one governed cycle every BOT_INTERVAL_SECONDS (default one day).
# With no KALSHI_API_KEY it runs the no-keys demo and exits.
set -u

if [ -z "${KALSHI_API_KEY:-}" ]; then
  echo "[start-bot] KALSHI_API_KEY is not set: running the demo on generated markets."
  exec kalshi-bot demo
fi

INTERVAL="${BOT_INTERVAL_SECONDS:-86400}"
MODE="${KALSHI_DAILY_MODE:-dry}"
FLAG=""
if [ "$MODE" = "live" ]; then
  FLAG="--live"
fi

while true; do
  echo "[start-bot] $(date -u +%Y-%m-%dT%H:%M:%SZ) mode=$MODE"
  # Price snapshot for the backtester: no orders involved. A failure does not stop the cycle.
  python -m kalshi_toolbox.data.corpus || echo "[start-bot] corpus capture failed"
  kalshi-bot daily $FLAG || echo "[start-bot] daily run failed (exit $?)"
  echo "[start-bot] next cycle in ${INTERVAL}s"
  sleep "$INTERVAL"
done
