# Security Policy

This project signs requests to a real-money exchange. Treat your credentials accordingly.

## Reporting a Vulnerability

Please **do not open a public issue** for security problems. Use
[GitHub private vulnerability reporting](https://github.com/ryanfrigo/kalshi-ai-trading-bot/security/advisories/new)
instead. You'll get a response within a few days. Anything that could cause
unintended order placement, credential exposure, or position oversizing is in scope.

## Handling Your Credentials

- **Never commit** `.env`, `kalshi_private_key`, or any `*.pem` file. Inspect
  your staged diff before pushing. [CI](.github/workflows/ci.yml) includes a
  secret scan on pull requests and pushes to main.
- If a key ever lands in a commit (even one you amended away), **rotate it
  immediately** in your Kalshi account settings. Public git history is forever.
- Use [Kalshi's demo environment](https://demo.kalshi.co) for development and
  experiments before pointing anything at production.
- Review the exact entry point before using it. CLI flags, MCP permissions and
  direct client calls have different safeguards. Separate paper work from live
  credentials and state. A manual position can share the same market as a bot.

## Test Suite Safety

For development, use a clean environment without credentials and run
`python -m pytest -q -m "not live"`. Tests marked `live` can **place or cancel
real orders** or spend model credits. Never use them to check installation.

The preview requires both a literal `RUN_LIVE_TESTS=1` and an explicit
`-m live` selection in the pytest invocation. Inherited marker expressions,
broader selections, collection and setup previews leave real tests disabled.
The [guard](tests/conftest.py) also disables dotenv loading during ordinary
test collection. The three order integration tests refuse standalone execution.
Pytest cannot isolate credentials already exported in the shell or protect
arbitrary scripts. Use only invented inputs in fixtures.
