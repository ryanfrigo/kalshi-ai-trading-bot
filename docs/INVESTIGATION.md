# Whose profit is it?

A fictional account made $10.28 across three settled markets. A person traded from a phone and a bot used a journal. Can you trace the money before crediting the bot?

## Try the case

From the repository root, Python 3.12 or newer can build the exercise using only its standard library. No package installation is needed for this command.

```sh
python3.12 -B -S cli.py attribution --demo --html
```

With the [package installed](../README.md#from-a-git-checkout), use `kalshi-bot attribution --demo --html`. Open `data/reports/investigation.html` in a browser. No login, API key, server or external assets are required. You can supply a different destination after `--html`. Choose a new file ending in `.html`. A repeat run can refresh a prior copy of this case. Other files and symbolic links are protected.

![The fictional investigation opens with a shared ferry win, an unassigned train loss and one matched beacon settlement](assets/order-investigation.png)

1. Open a settlement to see its payout, cost and fees. Decide what evidence the journal has for the ferry.
2. Trace the missing request to an exchange order. Check how many contracts filled before the rest were canceled.
3. Compare the account total with the matched subset. Increase the extra cost to five cents per matched contract. Which numbers stay fixed?

Use Tab to move between controls, Enter or Space to select an answer and arrow keys to adjust costs. **Print** includes the current review and fee breakdowns. **Start over** restores the opening evidence. Closing the file discards your answers.

<details>
<summary>Check your work</summary>

| Fictional settlement | Payout | Purchase | Fees | Net | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Harbor ferry | $20.00 | $7.00 | $0.32 | +$12.68 | Four journal contracts and sixteen manual contracts share one settlement. |
| Night train | $0.00 | $3.72 | $0.10 | −$3.82 | Request REQ-42 matches T-42. Two fills cover six contracts. Four were canceled. |
| East beacon | $5.00 | $3.50 | $0.08 | +$1.42 | One journal order covers the complete NO position. |
| **Account** | **$25.00** | **$14.22** | **$0.50** | **+$10.28** | All three settlements count. |

The journal initially matches only the beacon. Recovering the train receipt changes the matched subset from +$1.42 to −$2.40. The combined ferry settlement stays under owner review. Adding five cents of hypothetical friction on eleven matched contracts takes the subset to −$2.95. The recorded figures stay fixed.

**Review is still required.** A verified order ID establishes a link to a record. It cannot establish who decided to trade. The unresolved shared market and the tiny sample prevent a strategy claim. A real portfolio also needs complete history, open marks and cash flows. All amounts in this case are invented, including the fees.

</details>

## Follow the code

[The example](../kalshi_toolbox/agent/investigation.py) calls [order attribution](../kalshi_toolbox/agent/attribution.py), [receipt validation](../kalshi_toolbox/agent/pending.py), [settlement accounting](../kalshi_toolbox/agent/settle.py), [outcome matching](../kalshi_toolbox/agent/learnings.py) and [the verdict check](../kalshi_toolbox/agent/edge.py). The HTML contains a fixed before-and-after snapshot. JavaScript switches between them and calculates the optional cost adjustment in integer cents.

`kalshi-bot attribution --demo --json` prints the opening evidence flags. The HTML command refuses files and account sources. For real records, follow the [private review guide](STRATEGY_REVIEW.md#review-a-shared-account). Keep all real receipts, IDs and results out of issues, screenshots and pull requests.

## Contributor exercise

What happens if the two copies of an archived fill disagree? Add a test to [test_attribution.py](../tests/test_attribution.py) using invented IDs and the night train as inspiration.

- Give a single order two fills of four and two contracts. An identical repeat of either fill must leave the order count at one.
- Change the repeated quantity under the same fill ID. The review must reject conflicting evidence before returning any totals.
- Check that a missing journal entry leaves the order unassigned. Confirm it as manual only with independent matching owner evidence.

Run `python -m pytest -q tests/test_investigation.py tests/test_attribution.py`. Look for an uncovered case before opening a pull request. Use the [contributor guide](../CONTRIBUTING.md) for scope and test conventions.
