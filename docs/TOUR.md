# Three checks before you trust a bot

**[Get the tour](start.html)**. On GitHub, select **Download raw file** in the file toolbar. If you're reading this in a checkout, open `docs/start.html` directly in a browser. The entire lesson is one HTML file with built-in JavaScript. It runs offline, has no sign-in, requests no keys and forgets your answers when you close it.

![The order book exercise asks how much of a ten-contract order fits under the limit](assets/toolbox-tour.png)

Choose an answer, or use **Show the math**. You can change your choice or skip straight to the **Field guide**. Each case is independent and fictional.

| Check | Try it | Take it further |
| --- | --- | --- |
| Order book | Add up the asks you could reach at the quoted limit. | [Change the limit and compare fees](DEPTH.md). Displayed size can disappear. |
| Ownership | Match the bot's records in a shared account. | [Investigate a missing receipt](INVESTIGATION.md). Keep unassigned trades out of the strategy total. |
| Cash flows | Decide whether the account made money after deposits and withdrawals. | [Replay a statement](ACTIVITY.md). See why a one-cent mismatch prevents a report. |

**Field guide** includes a print view of the solutions and a separate download button for each extended exercise. Open the saved HTML in your browser. All three also work on their own. A browser that blocks downloads can still run the questions. Tab moves between controls and Enter or Space chooses one.

## Try it with an assistant

The [AI lab](AI_LAB.md) exposes the same examples as four practice tools. Compare the assistant's answer with the field guide, including whether it withholds results when the statement fails to reconcile. Use the fictional cases without sending any account data.

## If the file opens as text

Check that the filename ends in `.html`. Open the downloaded copy in a browser with JavaScript enabled. An editor or GitHub's code view shows the source. If your device blocks local scripts, the linked written guides cover the same examples. Keep your device's security settings in place.

## Generate a fresh copy

In the [preview checkout](../README.md#try-this-preview), use Python 3.12 or newer. The tour and these three commands use only the standard library. The four files appear under `data/reports/`.

```bash
python3.12 -B -S cli.py tour                        # tour.html
python3.12 -B -S cli.py depth --demo --html         # book-lab.html
python3.12 -B -S cli.py attribution --demo --html   # investigation.html
python3.12 -B -S cli.py equity --demo-ledger --html # account-replay.html
```

On Windows, use `py -3.12` in place of `python3.12`. In an installed preview, `kalshi-bot tour` works too. Choose a new destination with `kalshi-bot tour --html my-tour.html`. An unrelated file with the same name blocks the export. The tour accepts no account inputs.

## Updating the exercises

Edit the [tour template](../kalshi_toolbox/data/tour.html), [builder](../kalshi_toolbox/tour.py) or the corresponding fictional examples. The builder runs the same Python calculations as the separate exercises. All three completed exercise files are embedded in the handout.

Regenerate and test from the root of the development checkout.

```bash
python -B -S cli.py tour --html docs/start.html
python -m pytest -q tests/test_tour.py tests/test_self_test.py
```

The tests check the handout against a fresh export, compare the downloads to the standalone exercises and verify the embedded script's content hash. Also try a small screen, keyboard navigation, printing and saving each exercise in a browser. Commit the generated `docs/start.html` with the source change. Keep personal reports and local output folders out of Git.
