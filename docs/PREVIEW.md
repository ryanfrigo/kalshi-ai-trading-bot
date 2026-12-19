# Try the toolkit preview

**One price, ten contracts. How many could actually fill?** Download [the tour](start.html) from this branch using **Download raw file**, then open it in your browser. Answer the first question before revealing the math. A fictional snapshot shows 6.50 contracts within the limit. The other 3.50 stay unfilled. [Open the field guide](TOUR.md) to try two more cases.

You can also use a [separate preview checkout](../README.md#try-this-preview) and run `python3.12 -B -S cli.py tour`. The one-line installer in the README fetches the default branch. It can have different commands. No account or model key is needed here.

## Change one assumption

With the [preview installed](../README.md#from-a-git-checkout), run these commands in a new private directory. They use only fictional inputs.

```sh
kalshi-bot self-test
kalshi-bot depth --demo
kalshi-bot depth --demo --limit 0.4015
```

The lower limit buys just **1.25** of the ten contracts in the simulation. You avoid the more expensive levels and leave more of the order unfilled. Neither scenario guarantees execution. Explore the [interactive order book](DEPTH.md) to see what changes when fees and cash rounding are included.

## Choose the next question

| You want to know | Run from a fresh installation | What to look for |
| --- | --- | --- |
| Did the bot own the trade? | `kalshi-bot attribution --demo --html` | [Match the order IDs](INVESTIGATION.md). Unmatched manual activity stays outside the strategy. |
| Did a deposit mask a loss? | `kalshi-bot equity --demo-ledger --html` | [Remove transfers](ACTIVITY.md). Try **Extra cent** to see when a result is withheld. |
| Does a small cost change the result? | `kalshi-bot demo --quiet --html` | [Compare the bots](STRATEGY_REVIEW.md). Move the cost slider and review the drawdown. |
| Would limited depth change my strategy? | `kalshi-bot practice --starter my_strategy.py --html` | [Compare two fill assumptions](PRACTICE.md). Both runs lose money in the default exercise. Use a new filename. |
| Can I do this with an assistant? | `kalshi-lab-mcp --check` | The [optional AI lab](AI_LAB.md) checks four fictional tools. It has no trading tools or account connection. |

Open generated HTML in `data/reports/` under your working directory. Keep code, browser exercises and real account records separate. The commands above use built-in examples. Only execute strategy files you trust.

## Coming from an earlier version?

The preview changes order handling, report paths and the local database. It has no release number of its own. Record the branch and commit you tested.

1. Leave production and existing jobs alone while evaluating the preview. Use a fresh clone and private scratch folder. Avoid pointing the preview at a working database, journal or runtime folder.
2. Before a migration, stop every writer and preserve a consistent private backup. Check both the [launch directory and old history location](STRATEGY_REVIEW.md#find-the-local-trade-history). Read [installer recovery](INSTALL.md) before replacing an installation.
3. Review the [SQLite changes and holds](EXIT_RECEIPTS.md) on an isolated copy with [`kalshi-bot checkup --database COPY --explain`](EXIT_RECEIPTS.md#check-a-database-copy-offline). Replace `COPY` with the backup path. Pending or inconsistent requests can block purchases **and sales** on other markets. Adapters must acknowledge successful commits explicitly. A timeout can also stop the current run. Never try a second order to test what happened to the first.
4. Check the [separate guarded journal](STRATEGY_REVIEW.md#interrupted-guarded-orders). A missing response or a zero position cannot establish who traded. Other systems and manual activity need independent reconciliation.
5. If a migration fails, stop. Retain both copies and the original evidence. Keep earlier software paired with its original data. Never run two versions against the same live account to compare them.

For installation problems, use [the offline diagnostic](../README.md#troubleshooting). For test isolation, see [test safety](../SECURITY.md#test-suite-safety). Review [all unreleased changes](../CHANGELOG.md#unreleased) before adopting the preview.
