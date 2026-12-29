# Security Policy

This project signs requests to a real-money exchange. Treat your credentials accordingly.

## Reporting a Vulnerability

Keep possible credential exposure, unexpected orders and risk-limit failures private. Do not post details in an issue, pull request or Discussion.

1. Check the repository's [Security page](https://github.com/ryanfrigo/kalshi-ai-trading-bot/security). If **Report a vulnerability** is available, use that private form.
2. If the button is unavailable, open a blank issue asking only for a private contact method. For example, “How can I reach the maintainer privately?” Wait for a private channel before describing the problem. [GitHub's reporting guide](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately) explains the options.
3. Use a fictional reproduction and a public commit ID. Never send keys, signed requests, account statements, raw logs or private strategies, even in a private report.

## Handling Your Credentials

- **Never commit** `.env`, `kalshi_private_key`, or any `*.pem` file. They are
  gitignored, and CI runs a secret scan (gitleaks) on every push — but the scan
  is a backstop, not a license to be careless.
- If a key ever lands in a commit (even one you amended away), **rotate it
  immediately** in your Kalshi account settings. Public git history is forever.
- For development, use `python cli.py demo` (offline, fictional markets, no key) and the
  default dry-run commands. The bot talks to Kalshi's production API only, so a key
  made on demo.kalshi.co does not work.
- Live orders need an explicit `--live` flag (or `confirm=true` over MCP). Everything
  defaults to dry-run. Read the execution path and test in paper mode first.

## Test Suite Safety

A plain `pytest` run is safe: tests that touch the real Kalshi API or spend LLM
credits are marked `live` and skipped unless you explicitly opt in with
`RUN_LIVE_TESTS=1 pytest -m live`. Some live tests **place real orders** — only
run them against an account whose losses you accept.
