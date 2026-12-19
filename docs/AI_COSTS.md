# Review local model charges

A model can incur a charge even when it produces no trade. A missing row does not establish a zero bill. Compare the provider statement with all applications that use the same credits. Include failed attempts, timeouts, retries and skipped decisions.

## Try the fictional mismatch

```bash
kalshi-bot costs --demo
```

The database and wrapper show $2.10. The gateway shows $2.142 and six more requests than the wrapper. At the exercise rate of $0.007 per request the difference is $0.042. This is consistent with six additional charges. It cannot tell you whether a timeout, a separate application or another cause explains them. Compare distinct request identifiers against the provider statement. A duplicated charge and an omitted request can cancel out in the totals.

## Read a private copy

Use a consistent, inactive copy of the entire launch directory. Keep SQLite sidecars with the database. If they are present, the command refuses to treat the database as an inactive snapshot. Never delete sidecars to force a result.

```bash
kalshi-bot costs --directory /path/to/private-copy
```

The command checks today's local date, reads the three sources below and prints fixed statuses. It never initializes the database, repairs a record, loads API keys or contacts a provider. Add `--json` for structured output. Only `--values` requests private amounts and counts. Missing, pending, stale, damaged, legacy-only or changing records suppress those amounts even with that flag. Keep the output local.

| Status | Interpretation |
| --- | --- |
| `consistent` | All three views agree within one billionth of a dollar. The two request counts also agree. The invoice is still unverified. |
| `different` | Amounts or request counts disagree. Multiple application scopes are possible. |
| `partial` or `empty` | Some or all views are missing for the current local day. A direct client may have no wrapper. Check the working directory. |
| `unavailable` | Preserve the records and investigate the affected file or database before relying on a total. |

The invented example returns success when it demonstrates the gap. A local check returns success only for `consistent`, and exits with 1 for any other result. These statuses describe the comparison only. They grant no permission to spend money.

The evaluation job uses the largest readable current amount for local threshold comparisons. Its seven-date cost trend includes that value once and the preceding six calendar dates from the database. Invalid daily evidence withholds the trend. The local total can omit work done in another process, environment or billing window. It cannot replace billing records.

## Know what overlaps

Run from a stable, private working directory. The following files are relative to the process working directory.

| Record | Scope |
| --- | --- |
| `logs/daily_openrouter_usage.pkl` | Requests recorded by the OpenRouter client. |
| `logs/daily_ai_usage.pkl` | The compatibility wrapper's view of its delegated work. |
| `trading_system.db` | Default database path. Only clients connected to that database can update it. |

The same request can appear in all three. Do not add their totals together or subtract a reported charge from strategy returns twice. Separate processes, working directories, direct SDK calls, subscriptions and third-party tools can have their own records. The counters follow the machine's local calendar day. Check the provider's time zone and billing window separately.

`DAILY_AI_COST_LIMIT` applies to recorded usage. The decision job also has a separate `daily_ai_budget` check. A request can take the running amount past a local threshold. Token estimates, local pricing and provider charges can differ. Use provider-side controls where available. A local balance is never proof of a hard spending cap.

## What counts as a charge

The gateway uses the [reported OpenRouter cost](https://openrouter.ai/docs/cookbook/administration/usage-accounting) when the reply contains a valid amount, including zero. It estimates only when the cost field is absent. The client summary separates `reported_charges` and `estimated_charges` for that instance. A billed empty answer still counts. Add any external expenses such as credit purchase fees separately.

One gateway instance queues its calls. Before each SDK attempt it reserves the remaining local allowance under a private marker, so another cooperating process using the same file cannot spend against the same snapshot. This prevents overlapping requests. It cannot promise an upper bound on the next charge. An unexpected change to the meter, marker or billing day leaves the request unresolved.

The [provider error reference](https://openrouter.ai/docs/api-reference/errors) distinguishes routing rejections from timeouts. A structured 429 or 503 without billing evidence can be retried with backoff. A numeric Retry-After longer than 30 seconds or an unsupported delay stops the chain. HTTP 400 can move to the next model. Access and credit errors stop the chain. Timeout, cancellation, invalid cost, ambiguous error or conflicting evidence leaves the marker in place across restarts. This deliberately changes earlier retries based on matching words in exception text. Consult the provider statement before resuming. The marker contains only a local day and a random identifier.

## What stays private

For new calls through this gateway, the optional `llm_queries` table records one row per accounted attempt, including billed attempts with unusable answers. The row keeps the timestamp, the token count, USD and a fixed `reported_charge` or `estimated_charge` category. Prompt and reply fields contain `[withheld]`. Strategy is `unassigned`. Market, decision and confidence are empty. Older records and rows supplied by other callers are unchanged. Code that grouped new rows by market, strategy or recommendation must no longer infer those from this table.

The gateway and compatibility wrapper omit model choices and amounts from their own diagnostic messages. The evaluation job logs health status, local budget utilization and recommendation counts. Its Python return values and explicit `--values` output are private. Keep the entire working directory private, including old databases, logs and backups. Other code paths and verbose SDK logging can still expose sensitive information. Recording less locally does not change what a user sends to a provider. Use fictional inputs for demonstrations.

## After an interruption

- Each cooperating client locks a stable sibling file while reading and applying an increment. The replacement is private. The lock file can remain on disk between runs. Never delete it to resolve contention.
- A `.pending` marker means a write may be incomplete. New requests stop while it remains. A failed save also stops that process from reusing stale spend. If all writers have stopped and the marker remains, preserve the entire working folder, check the provider statement and reconcile the last good record before any restart. Do not clear an uncertain charge by deleting files, moving to a new folder or raising the cap.
- Small damaged inputs are retained as owner-only `.invalid` evidence alongside a blocked record. Linked, oversized or inaccessible files block the reader. Keep backups private. The client accepts only a bounded, canonical form of its legacy Python 3.12+ tracker. No object from the file is deserialized with [Python's pickle loader](https://docs.python.org/3/library/pickle.html). Never run a legacy loader against untrusted files.
- Stop older processes before upgrading. Legacy writers do not participate in the lock. Network filesystems and concurrent changes to the directory itself are outside the guarantee. An absent file on first use can also mean the wrong directory. Check the launch location before relying on the counters.
