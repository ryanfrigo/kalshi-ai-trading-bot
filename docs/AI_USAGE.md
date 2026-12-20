# Account for model calls

Run a baseline before spending anything. The [strategy builder](https://kalshi-community.vercel.app/), [paper demo](PAPER_STUDY.md) and [Python demo](STRATEGY_TESTING.md) work without a model account. A forecast file can hold predictions made by a human or software.

## When using OpenRouter

The gateway checks `DAILY_AI_COST_LIMIT` before a call, retry or fallback. A single response can cost more than the remaining allowance. Set a separate provider-side limit, verify pricing and keep the same private working directory. These local records cannot constrain another directory, browser, service or key.

- The gateway uses a valid [reported charge](https://openrouter.ai/docs/cookbook/administration/usage-accounting) when available, including zero. When absent on an ordinary reply it estimates cost from token counts and a local price table. Missing token counts require a rough size estimate. Estimates can be wrong.
- An empty answer or a rejected trade idea can still cost money. Check `get_cost_summary()` for `reported_charges` and `estimated_charges`. Each counts responses in the current client. Account for all calls in your study, including those that produce no position.
- New gateway diagnostic rows store charge category, date, token count and cost. Prompts, answers, market identifiers and strategy names are withheld. Older rows and other jobs can still contain sensitive material. A prompt sent to an external model leaves your machine. Keep private inputs out of model calls.
- A structured refusal can allow another attempt. The gateway checks [provider error status](https://openrouter.ai/docs/api_reference/errors-and-debugging), the error body and any billing evidence. A 400 can move to another model. A 429 or 503 can retry after backoff. A delay outside the retry window stops the call. Authentication and credit failures stop fallbacks.

## What a model decision means

The directional decision job reads [contract rules](https://docs.kalshi.com/api-reference/market/get-market) and sends the question, rules, price references, volume, time remaining and any news context. Keep sensitive material out of those fields. Position sizing and the account balance stay local to this job. This protection does not cover custom prompts, unrelated strategies or third-party integrations.

A reference of 45 means 45 cents. An internal price of 0.45 dollars and a bid/ask pair of 40 and 50 cents both yield that reference. The price a buyer can actually pay may be higher. With a missing quote the reference stays unknown.

The model proposes a side and a maximum price in whole cents. Its confidence is the estimated payout probability for that side on a 0 to 1 scale. The decision job considers only an explicit buy with a valid side and a reference at or below the maximum. A skip or sell cannot create an entry. Incomplete JSON, conflicting sides, duplicate keys and ambiguous proposals are rejected. A fallback may generate a separate proposal.

A proposal is research input. Recheck executable prices, fees, liquidity, exposure, account ownership and risk controls independently before any execution.

## If the client stops

`logs/daily_openrouter_usage.pkl` is the local gateway record. The legacy wrapper also mirrors its calls to `logs/daily_ai_usage.pkl`. They can describe the same work. **Do not add their totals.** Both use the local calendar day. Existing valid records carry forward on upgrade.

1. Stop all workers using this directory. Keep the usage files, adjacent `.lock`, `.pending`, `.invalid` files and database private. A lock file alone is normal. A pending file means a call or update may have been interrupted.
2. Check write access, storage space and the working directory. Use one local filesystem with working file locks. Avoid symlinks, shared folders and older clients writing concurrently.
3. Compare the provider statement with all known calls since the last confirmed record. A timeout, cancellation or damaged record can leave a cost unresolved. Repeated requests, switching directories or deleting a record can hide that cost.
4. Resume only after an operator verifies billing and reconciles the records. An unresolved marker persists through a restart and midnight. The client will not discard it automatically. Use the offline demo while investigating.

An unresolved model charge says nothing about the state of exchange orders. Check those independently.
