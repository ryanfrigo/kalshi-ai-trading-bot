# KalshiBot strategy builder

[Open the builder](https://kalshi-community.vercel.app/) or run the [standalone Python example](../docs/WORKBENCH.md). No account, keys or external model required.

1. Change the price limit or switch to **Forecast**. Both modes use the same 48 fictional markets.
2. Open a row in **Decision log** to see the quantity, fee and settlement. **Compare samples** keeps the rule fixed across six sets.
3. Click **Download Python**. Review the file, then run `python3 strategy.py --csv` with Python 3.12+. Compare the result with **Full CSV** in the browser.

The [replay](https://kalshi-community.vercel.app/replay) runs a different two-bot exercise with a synthetic signal advantage. Some reference tools use the public preview revision in [lib/quickstart.ts](lib/quickstart.ts). Their setup commands include that revision. No performance example here is a live result.

## Local development

Use Node.js 24 and Python 3.12 or 3.13. From the `web` directory run the following commands.

```sh
npm ci
npm test
python3 -ISB scripts/sync-workbench.py
npm run build -- --webpack
npm run dev
```

The [browser calculation](lib/workbench.ts) and the [download](../kalshi_toolbox/workbench.py) use integer cents. Tests run the bundled Python in isolated mode and compare every column of 36 CSVs. `scripts/sync-workbench.py` checks that the bundled file matches the reviewed source hash. When updating the runner, review the new public commit, update its revision and hash in the script and test, and regenerate the bundle with `--write`.

With Playwright for Python and the browser binaries installed, `python3 -IB scripts/check-site.py --all` tests the local production build. Add `--portable` for the offline edition. `npm run offline` creates the ZIP in `build/`.

## Static site

Use a clean checkout with no environment files. Build the static edition with `STATIC_EXPORT=1 npm run build -- --webpack` and run `python3 -ISB scripts/static-output.py build/static-output` with a fresh target. This creates a Vercel Build Output directory containing only public static assets and routing metadata. Nothing is deployed by either command.

Keep updates reproducible with generated examples. Do not add API credentials, broker records, model traces or real trading data to this directory. Publish examples only after reviewing the generated files as well as their source.
