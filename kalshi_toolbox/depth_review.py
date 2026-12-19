"""Command-line review of a fictional or explicitly supplied binary book."""

import json
from pathlib import Path

from kalshi_toolbox.utils.depth import demo_book, review_depth
from kalshi_toolbox.utils.records import open_record
from kalshi_toolbox.utils.strict_json import exchange_object

_MAX_BYTES = 4 * 1024 * 1024


def _read(path: str) -> dict:
    with open_record(Path(path).expanduser()) as stream:
        payload = stream.read(_MAX_BYTES + 1)
    if len(payload) > _MAX_BYTES:
        raise ValueError("Too large")
    return exchange_object(payload)


def _display(report: dict) -> None:
    source = "Fictional" if report["source"] == "fictional" else "Local, unverified"
    print(
        f"{source} snapshot | {report['side'].upper()} | {report['contracts']} requested | ${report['limit_dollars']} limit"
    )
    print("      Ask   Visible    Taken")
    for row in report["levels"][:10]:
        print(f"  ${row['ask_dollars']:>6} {row['visible']:>9} {row['taken']:>8}")
    if len(report["levels"]) > 10:
        print("  First ten levels shown. Totals include all levels. Use --json for details.")
    reasons = {
        "complete": "Requested size covered",
        "limit": "Next ask exceeds the limit",
        "empty": "No displayed ask",
        "depth": "Displayed size exhausted",
    }
    print(
        f"{report['filled']} filled in simulation, {report['remaining']} unfilled. {reasons[report['stop']]}."
    )
    print(
        f"Principal ${report['notional_dollars']}, including ${report['price_impact_dollars']} above the best ask for the filled size."
    )
    print("Balance grid       Net fee      Cash used     Break-even")
    for key, label in (("direct", "Direct"), ("non_direct", "Non-direct")):
        row = report["precision"][key]
        value = row["break_even_pct"]
        pct = f"{value}%" if value is not None else "N/A"
        print(
            f"  {label:<11}   ${row['fee_dollars']:>8}     ${row['cash_dollars']:>8}     {pct:>8}"
        )
    print(
        f"One taker fill per level at multiplier {report['multiplier']}. Check the series, depth and actual fills."
    )


def render_lesson() -> str:
    """Build only the fixed fictional scenarios. No user data enters the HTML."""
    import base64
    import hashlib
    from importlib.resources import files

    from kalshi_toolbox.utils.orderbook import read_book

    book = demo_book()
    cases = []
    for side, floor in (("yes", "0.3900"), ("no", "0.6000")):
        limits = [floor, *(str(price) for price, _ in read_book(book).asks(side))]
        for quantity in ("1", "2.5", "5", "10", "15", "25"):
            for limit in limits:
                cases.append(review_depth(book, side=side, contracts=quantity, limit=limit))
    data = json.dumps(cases, sort_keys=True, allow_nan=False, separators=(",", ":"))
    template = (
        files("kalshi_toolbox").joinpath("data").joinpath("depth.html").read_text(encoding="utf-8")
    )
    page = template.replace("__LADDER__", data.replace("<", "\\u003c"))
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return page.replace("__SCRIPT_HASH__", digest)


def run(args) -> None:
    if args.html is not None and (
        not args.demo
        or (args.side, args.contracts, args.limit, args.multiplier) != ("yes", "10", "0.4300", "1")
    ):
        raise SystemExit(
            "Use depth --demo --html for the fixed lesson. Change controls on the page."
        )
    if args.demo:
        snapshot = demo_book()
    else:
        try:
            snapshot = _read(args.file)
        except (ValueError, OSError, RecursionError, RuntimeError):
            raise SystemExit(
                "Cannot read the snapshot. Use one regular JSON file up to 4 MiB."
            ) from None
    try:
        report = review_depth(
            snapshot,
            side=args.side,
            contracts=args.contracts,
            limit=args.limit,
            multiplier=args.multiplier,
        )
    except ValueError:
        raise SystemExit(
            "Check both bid arrays, positive contract count (up to two decimals), "
            "dollar limit between zero and one (up to four decimals) and nonnegative multiplier."
        ) from None
    report.update(
        source="fictional" if args.demo else "local_unverified", model="one_taker_fill_per_level"
    )
    if args.html is not None:
        from kalshi_toolbox.utils.local_html import write_local_html

        try:
            write_local_html(args.html, render_lesson())
        except (ValueError, OSError, RuntimeError):
            raise SystemExit(
                "Could not write HTML. Check the installation and use a new .html file."
            ) from None
        report["html_written"] = True
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        _display(report)
        if report.get("html_written"):
            print(
                "Open the interactive book in "
                + (
                    "data/reports/book-lab.html"
                    if args.html == "data/reports/book-lab.html"
                    else "your chosen HTML file."
                )
            )
