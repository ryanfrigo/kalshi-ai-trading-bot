# KalshiBot strategy builder

[Open the builder](https://kalshi-community.vercel.app/) or run the [standalone Python example](../docs/WORKBENCH.md). No account, keys or external model required.

1. Change the price limit or switch to **Forecast**. Both modes use the same 48 fictional markets.
2. Open a row in **Decision log** to see the quantity, fee and settlement. **Compare samples** keeps the rule fixed across six sets.
3. Open **[Stress test](https://kalshi-community.vercel.app/#stress-test)**. On sample 1 with the defaults, the last 12 markets earn $3.08. Select bar 42 to inspect the $3.83 gain. Removing it leaves a $0.75 loss.
4. Choose **Pin as baseline**, change the rule and compare the last 12 again. The gap subtracts the baseline from the current rule on each market. **Excl. best** subtracts the largest positive contribution to that gap. The 1¢ and 2¢ rows replay the trades at worse prices.
5. Open **Run locally** for a pair of rule files and the [local comparison workflow](../docs/PAPER_STUDY.md). The stress view includes `--holdout-pct 25 --explain` in the command. Use fresh events for any rule you tuned after seeing these results.
6. Click **Download Python**. Review the file, then run `python3 strategy.py --csv` with Python 3.12+. Compare the result with **Full CSV** in the browser.

The [replay](https://kalshi-community.vercel.app/replay) runs a different two-bot exercise with a synthetic signal advantage. Some reference tools use the public preview revision in [lib/quickstart.ts](lib/quickstart.ts). Their setup commands include that revision. No performance example here is a live result.

### Reopen a rule

Select **Save** under Entry rule. The JSON contains one rule and its sample. To compare two files, **Open** the first, **Pin as baseline**, then **Open** the second. Both run on the second file's sample. The pinned settings survive a successful import. Reset clears both. **Run locally** can save both files on the same sample for Python.

Files are read on this device. The builder accepts only the [same JSON settings as Python](../docs/PAPER_STUDY.md#run-a-second-rule), up to 16 KiB. Opening an invalid file leaves the current controls and baseline alone. No code is executed from a file. Keep private settings off shared devices.

### Find the trades that changed the result

From **Reset**, pin the default rule on Sample 1. Choose **Forecast**, then set **Cost per forecast** to 1¢. The current rule finishes 60¢ behind. In **Performance**, the dashed line now tracks the baseline after costs. Both lines accumulate the results on the same markets, including paid requests that led to no trade. Use the arrow keys on the chart to inspect a point. **Escape** returns to the total.

The two links show the largest positive and negative differences on individual markets. Market 8 added $4.91 relative to the baseline and market 19 cost $4.11. Open either link to see both decisions, then use **Back to chart**. Equal differences use the first occurrence. Clear the baseline to see the current rule before and after costs again.

### Why did worse prices help?

[Open sample 5 at +2¢](https://kalshi-community.vercel.app/#missed-fill). In the final 12 fictional markets, the forecast rule buys 15 contracts instead of 19. It spends 30¢ more on the 15 it keeps, avoids a $1.84 loss on four contracts and pays 6¢ less in fees. Forecast costs are unchanged. The result improves by $1.60.

Open **Market 40** to see the original fill. The 51% forecast covered the minimum margin at 46¢. At 48¢, the fee consumes too much of that margin. The [Python breakdown](../docs/PAPER_STUDY.md#explain-a-change-in-profit) uses the same numbers. None of these fictional outcomes predicts future performance.

### Test a delayed forecast

In [Response time](https://kalshi-community.vercel.app/tools/forecast-lab#timing), switch between 1,000 and 1,001 milliseconds. Each of four fictional events has two recorded quotes. The same 70% forecast gets the same score, but only four of 20 contracts fill in the later run. Set the request charge to 14¢ to find its break-even point. Try an unanswered call to see which costs remain.

Expand **Replay these requests in Python** and save `timing.jsonl` beside your checkout. Run the displayed command from the repository root. The [request log test](tests/timing.test.mjs) checks both presets against the public fixtures and runs the download through [the Python replay](../docs/PAPER_STUDY.md#pay-once-per-forecast-request). Only the observed quotes are available in this example. The difference does not predict the effect of one millisecond in an actual market.

### Reproduce a reference example

The preview revision has its own [installation guide](https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/cef358a552dbaa494969fabc64ad8f317efbe34b/docs/PREVIEW.md), [practice inputs](https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/cef358a552dbaa494969fabc64ad8f317efbe34b/docs/PRACTICE.md), [AI examples](https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/cef358a552dbaa494969fabc64ad8f317efbe34b/docs/AI_LAB.md) and [restart tests](https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/cef358a552dbaa494969fabc64ad8f317efbe34b/tests/test_journal_restart.py). The builder at the top of the site works with this repository's default branch.

## Try a first contribution

In the [workshop](https://kalshi-community.vercel.app/contribute), decide which parts of a fictional book can be used safely. Compare the [original parser](https://github.com/ryanfrigo/kalshi-ai-trading-bot/commit/a14f50be00baae92bac6a61447821e1b1a857f26) and the [fix](https://github.com/ryanfrigo/kalshi-ai-trading-bot/commit/d1f2dc9333e5559024647481d8d61c4e7dc6a17f). The exercise includes a standalone regression test. Keep real trade records out of reproductions.

## Local development

Use Node.js 24 and Python 3.12 or 3.13. From the `web` directory run the following commands.

```sh
npm ci
npm test
python3 -ISB scripts/sync-workbench.py
npm run build -- --webpack
npm run dev
```

The [browser calculation](lib/workbench.ts) and the [download](../kalshi_toolbox/workbench.py) use integer cents. Tests run the bundled Python in isolated mode and compare every column of 36 CSVs. When the Python package is present, [the holdout test](tests/holdout.test.mjs) checks a further 36 rule and sample combinations against the chronological runner. `scripts/sync-workbench.py` checks that the bundled file matches the reviewed source hash. When updating the runner, review the new public commit, update its revision and hash in the script and test, and regenerate the bundle with `--write`.

With Playwright for Python and the browser binaries installed, `python3 -IB scripts/check-site.py --all` tests the local production build. Add `--portable` for the offline edition. `npm run offline` creates the ZIP in `build/`.

## Static site

Use a clean checkout with no environment files. Build the static edition with `STATIC_EXPORT=1 npm run build -- --webpack`. Run `python3 -IB scripts/check-site.py --all` again to test navigation, downloads and search against a freshly packaged copy of `out/`. The checker detects the build format automatically. To prepare a release, run `python3 -ISB scripts/static-output.py build/static-output` with a fresh target. This creates a Vercel Build Output directory containing only public static assets and routing metadata. Nothing is deployed by either command.

Keep updates reproducible with generated examples. Do not add API credentials, broker records, model traces or real trading data to this directory. Publish examples only after reviewing the generated files as well as their source.
