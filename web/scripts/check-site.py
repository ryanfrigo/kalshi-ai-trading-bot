"""Smoke-test a prebuilt free preview with Playwright. Never start a web server."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import mimetypes
import re
import runpy
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / ".next"
APP = BUILD / "server/app"
PUBLIC = ROOT / "public"
ORIGIN = "http://127.0.0.1:43419"


def local_response(route, request):
    """Resolve only local build assets. Mimic missing analytics."""
    url = urlsplit(request.url)
    if request.method != "GET" or url.scheme + "://" + url.netloc != ORIGIN:
        return route.abort()
    path = unquote(url.path.lstrip("/"))
    if ".." in path or path.startswith("/") or "\\" in path:
        return route.abort()
    headers = {}
    if path.startswith("_vercel/"):
        return route.fulfill(content_type="application/javascript", body="")
    if path.startswith("_next/static/"):
        directory, target = BUILD / "static", path.removeprefix("_next/static/")
    elif (PUBLIC / path).is_file():
        directory, target = PUBLIC, path
    elif path == "icon.svg":
        directory, target = ROOT / "app", "icon.svg"
    else:
        data = "_rsc=" in url.query or request.headers.get("rsc")
        directory = APP
        page = path or "index"
        segment = request.headers.get("next-router-segment-prefetch")
        if data and segment:
            # Next 16.5 requests a route tree and individual page segments.
            # Returning the whole page here causes repeated prefetch attempts.
            if not re.fullmatch(r"(?:/[a-zA-Z0-9_-]+)+", segment):
                return route.abort()
            target = f"{page}.segments{segment}.segment.rsc"
            headers["x-nextjs-postponed"] = "2"
        else:
            target = page + (".rsc" if data else ".html")
    file = (directory / target).resolve()
    if not file.is_relative_to(directory.resolve()) or not file.is_file():
        return route.abort()
    mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    if file.suffix == ".rsc":
        mime = "text/x-component"
    if mime.startswith("text/"):
        mime += "; charset=utf-8"
    route.fulfill(path=file, content_type=mime, headers=headers)


def visit(page, path):
    if page.url.startswith("file:"):
        folder = page.url.partition("#")[0].rsplit("/", 1)[0]
        if folder.endswith("/lessons"):
            folder = folder.rsplit("/", 1)[0]
        page.goto(folder + "/index.html#" + path, wait_until="load")
        expect(page.locator("#content")).to_have_attribute("data-route", path)
        expect(page.locator("main h1")).to_have_count(1)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        return
    page.goto(ORIGIN + path, wait_until="networkidle")
    expect(page.locator("main h1")).to_have_count(1)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    canonical = page.locator('link[rel="canonical"]').get_attribute("href")
    assert urlsplit(canonical).path.rstrip("/") == urlsplit(path).path.rstrip("/")
    expect(page.locator('meta[property="og:url"]')).to_have_attribute(
        "content", canonical
    )


def return_to_tools(page):
    """Back restores the demo, keyboard focus and reading position even from a file."""
    visit(page, "/")
    control = page.locator("#forecast-error")
    area = page.locator("#features")
    reduced = page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches")
    page.emulate_media(reduced_motion="no-preference")
    if page.url.startswith("file:"):
        # The hash router owns position. Native restoration or an old smooth
        # scroll can move the link off screen a few frames after Back.
        assert page.evaluate("history.scrollRestoration") == "manual"
        assert page.evaluate("getComputedStyle(document.documentElement).scrollBehavior") == "auto"
    positions = []
    page.expose_function("rememberExampleTop", lambda y: positions.append(y))
    for name, path, key, setting in [
        ("Score a forecast", "/tools/forecast-lab", "End", 10),
        ("Fee calculator", "/tools/kalshi-fee-calculator", "Home", 0),
    ]:
        control.press(key)
        expect(control).to_have_value(str(setting))
        link = area.get_by_role("link", name=re.compile("^" + name))
        # On a narrow screen a prior range key can still be scrolling the
        # document. Measure the real activation, before the grid handles it.
        link.evaluate("""a => {
            a.focus({preventScroll:true});
            a.scrollIntoView({block:"center", behavior:"instant"});
            a.addEventListener("click", () => {
                window.rememberExampleTop(a.getBoundingClientRect().top);
            }, {once:true});
        }""")
        link.press("Enter")
        page.wait_for_url("**" + path)
        expect(control).to_have_count(0)
        page.evaluate("history.back()")
        expect(link).to_be_focused()
        expect(control).to_have_value(str(setting))
        expect(area.locator("output")).to_have_text(f"{setting} points")
        expect(area).to_contain_text(f"{48 - setting}%")
        assert len(positions) == 1
        before = positions.pop()
        box = link.bounding_box()
        height = page.evaluate("innerHeight")
        header = page.get_by_role("banner").bounding_box()["height"]
        assert header <= box["y"] and box["y"] + box["height"] <= height
        # A key may activate an off-screen link mid-scroll. In that case,
        # returning it to view takes precedence over its previous offset.
        if header + 8 <= before <= height - box["height"] - 8:
            assert abs(box["y"] - before) <= 4
        assert "kalshiTools" not in page.url
        assert page.evaluate("history.state?.kalshiTools === undefined")
    if reduced:
        page.emulate_media(reduced_motion="reduce")
    page.reload(wait_until="networkidle")
    expect(control).to_have_value("5")
    expect(area.locator("output")).to_have_text("5 points")
    if page.url.startswith("file:"):
        # A local viewer can refuse the history write. The link must still open.
        page.evaluate("""() => {
            const replace = history.replaceState.bind(history);
            history.replaceState = (state, ...rest) => {
                if (state?.kalshiTools) throw new DOMException("Unavailable", "SecurityError");
                return replace(state, ...rest);
            };
        }""")
        area.get_by_role("link", name="Score a forecast").press("Enter")
        page.wait_for_url("**/tools/forecast-lab")
        expect(page.locator("main h1")).to_have_text("Did the model beat the price?")
        page.evaluate("delete history.replaceState")


def skip_to_content(page):
    """A second use also works on a nested page of the offline edition."""
    visit(page, "/guide/sample")
    skip = page.get_by_role("banner").get_by_role("link", name="Skip to content")
    for _ in range(2):
        skip.press("Enter")
        expect(page.locator("#content")).to_be_focused()
        page.wait_for_url("**/guide/sample#content")
        expect(page.locator("#per-day")).to_have_text("$1.68")


def quickstart(page, javascript, *, seed=None, journal=None, costs=False, paper=False,
               comparison=False, statement=None, revisions=False, plan=None, fills=False, practice=None):
    """Read the installed commands, exercising success and denied copy without a host clipboard."""
    revision = json.loads((ROOT / "lib/checkup-samples.json").read_text(encoding="utf-8"))["revision"]
    archive = f"https://github.com/ryanfrigo/kalshi-ai-trading-bot/archive/{revision}.zip"
    requirements = archive if (seed or journal or costs or paper or statement or revisions or plan or fills or practice) else "kalshi-ai-trading-bot[mcp] @ " + archive
    if practice:
        n, count = practice
        hint = f"practice-{n}-{count}.html"
        command = (f"python -I -B -m kalshi_toolbox.cli practice --strategy kalshibot_practice_{count}.py"
                   f" --seed {n} --html {hint}")
        shell = page.locator("#practice-file")
    elif fills:
        command = "python -B -m kalshi_toolbox.agent.fill_costs --demo"
        shell = page.locator("#fill-example")
        hint = "41.70% and 42.00%"
    elif plan:
        command = "python -B -m kalshi_toolbox.agent.scan_plan --stdin --json"
        shell = page.locator("#check-costs")
        hint = "adjusted_net_usd"
    elif revisions:
        command = "python -B -m kalshi_toolbox.agent.revisions --demo --json"
        hint = '"status": "changed"'
        shell = page.locator("#reproduce")
    elif statement:
        flag = {"matched": "--demo", "conflict": "--demo-conflict", "missing": "--demo-missing"}[statement]
        command = f"python -B -m kalshi_toolbox.agent.months {flag} --json"
        hint = {"matched": "coverage_verified", "conflict": "receipt_identity", "missing": "receipt_input"}[statement]
        shell = page.locator("#reproduce")
    elif paper:
        command = "python -B -m kalshi_toolbox.paper.runner --example paper-ledger.html"
        hint = "Fictional example"
        shell = page.locator("#paper-ledger > details")
    elif costs:
        command = "kalshi-bot costs --demo --json"
        hint = "invoice_verified"
        shell = page.locator('[aria-label="Fictional billing exercise"] details').first
    elif journal:
        command = f"python -B -m kalshi_toolbox.agent.journal_check --example {journal}"
        hint = "fictional_example"
        shell = page.locator("#commands") if comparison else page.locator("#journal details").first
    elif seed:
        command = f"kalshi-bot demo --quiet --seed {seed} --html"
        hint = f"seed {seed}"
        shell = page.locator("#how-it-works")
    else:
        command = "kalshi-lab-mcp --check"
        hint = "four passing checks"
        shell = page.locator("#install")

    def expected(python, folder):
        last = folder + command
        if plan:
            last = (last + " < " + plan if folder.startswith(".venv/") else
                    "Get-Content -Raw -LiteralPath .\\" + plan + " | " + last)
        return [
            python + " -m venv .venv",
            folder + 'python -m pip install "' + requirements + '"',
            last,
        ]

    name = "Scan plan commands" if plan else "Setup commands"
    setup = shell.get_by_role("region", name=name, exact=True)
    initial = expected("python3.12", ".venv/bin/")
    windows = expected("py -3.12", ".\\.venv\\Scripts\\")
    assert setup.text_content().splitlines() == initial
    copy = shell.get_by_role("button", name="Copy all setup commands")
    win = shell.get_by_role("button", name="Windows", exact=True)
    steps = shell.get_by_role("button", name="Copy step")
    if not javascript:
        expect(copy).to_be_disabled()
        expect(steps).to_have_count(0)
        expect(setup.locator("button:disabled")).to_have_count(3)
        expect(win).to_be_disabled()
        shell.locator("noscript summary").press("Enter")
        alt = shell.locator("noscript pre")
        expect(alt).to_be_visible()
        assert alt.inner_text().split("\n\n") == windows
        return

    expect(steps).to_have_count(3)
    page.evaluate("""() => {
      Object.defineProperty(navigator, 'clipboard', {configurable:true, value:{
        writeText:async text => {window.capturedSetup = text;}
      }});
    }""")
    try:
        assert setup.locator("[data-command] span").evaluate_all(
            "flags => flags.length > 0 && flags.every(flag => flag.getClientRects().length === 1)"
        )
        for index, line in enumerate(initial):
            steps.nth(index).press("Enter")
            expect(shell.get_by_role("status")).to_contain_text(f"Copied step {index + 1}")
            assert page.evaluate("window.capturedSetup") == line
        copy.press("Enter")
        expect(copy).to_have_text("Copied")
        assert page.evaluate("window.capturedSetup").splitlines() == initial
        win.press("Space")
        expect(win).to_have_attribute("aria-pressed", "true")
        expect(copy).to_have_text("Copy all")
        assert setup.text_content().splitlines() == windows
        assert setup.locator("[data-command] span").evaluate_all(
            "flags => flags.length > 0 && flags.every(flag => flag.getClientRects().length === 1)"
        )
        copy.click()
        expect(copy).to_have_text("Copied")
        assert page.evaluate("window.capturedSetup").splitlines() == windows
        for index, line in enumerate(windows):
            steps.nth(index).click()
            expect(shell.get_by_role("status")).to_contain_text(f"Copied step {index + 1}")
            assert page.evaluate("window.capturedSetup") == line
        page.evaluate("() => { navigator.clipboard.writeText = () => Promise.reject(); }")
        for index, line in enumerate(windows):
            steps.nth(index).press("Space")
            expect(shell.get_by_role("status")).to_contain_text(f"step {index + 1} manually")
            assert page.evaluate("getSelection().toString()") == line
        copy.press("Enter")
        expect(shell.get_by_role("status")).to_contain_text("manually")
        selected = page.evaluate("getSelection().toString()")
        assert [line for line in selected.splitlines() if line] == windows
        shell.get_by_role("button", name="macOS / Linux").click()
        expect(shell.get_by_role("status")).to_contain_text(hint)
        assert setup.text_content().splitlines() == initial
        assert not page.evaluate("getSelection().toString().trim()")
        if seed:
            page.evaluate("""() => {
              window.copyTests = [];
              navigator.clipboard.writeText = () => new Promise((resolve, reject) =>
                window.copyTests.push({resolve, reject}));
            }""")
            steps.first.press("Enter")
            steps.last.press("Enter")
            page.evaluate("window.copyTests[1].resolve()")
            expect(shell.get_by_role("status")).to_contain_text("Copied step 3")
            page.evaluate("window.copyTests[0].reject()")
            assert not page.evaluate("getSelection().toString().trim()")
            expect(shell.get_by_role("status")).to_contain_text("Copied step 3")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.evaluate("delete navigator.clipboard; delete window.capturedSetup; delete window.copyTests")


def replay_costs(page, javascript):
    # The panel follows the selected full replay, even while the chart is paused.
    player = page.locator("#replay")
    costs = player.locator("#ai-costs")
    summary = costs.locator(":scope > summary")
    summary.press("Enter")
    result = costs.get_by_role("status").first
    slider = costs.get_by_role("slider", name="Scans per day")
    bill = costs.get_by_role("region", name="Example AI bill")
    expect(result).to_contain_text("-$6.65")
    expect(result).to_contain_text("0 of 6 simulated runs")
    expect(bill).to_contain_text("$0.002 over")
    expect(bill).to_contain_text("$60.06")
    if not javascript:
        expect(slider).to_be_disabled()
        assert "Enable JavaScript to change the scan count" in costs.locator("noscript").first.inner_text()
        summary.press("Enter")
        return
    expect(slider).to_have_value("12")
    slider.press("ArrowLeft")
    expect(result).to_contain_text("-$1.61")
    expect(bill).to_contain_text("Within the $2.00")
    costs.get_by_role("button", name="Try 10 scans").press("Enter")
    expect(result).to_contain_text("+$3.43")
    expect(result).to_contain_text("2 of 6 simulated runs")
    expect(bill).to_contain_text("$49.98")
    with page.expect_download() as event:
        costs.get_by_role("button", name="Save 300 scenarios").click()
    download = event.value
    assert download.suggested_filename == "kalshibot-simulated-ai-costs.csv"
    rows = download.path().read_bytes().decode().splitlines()
    assert len(rows) == 301
    [selected] = [line for line in rows[1:] if line.split(",")[3] == "true"]
    revision = json.loads((ROOT / "lib/checkup-samples.json").read_text(encoding="utf-8"))["revision"]
    assert selected == (
        "simulation,signal,6,true,30,10,20,19,238,38,7000,1666000,2000000,false,"
        f"5341,4998,343,{revision}"
    )
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    verify = costs.locator("#check-costs")
    verify.locator(":scope > summary").press("Enter")
    with page.expect_download() as event:
        verify.get_by_role("button", name="Save plan").click()
    plan = event.value
    assert plan.suggested_filename == "kalshibot-plan-signal-6-10.json"
    assert json.loads(plan.path().read_bytes()) == {
        "days": 30, "markets_per_scan": 20, "scans_per_day": 10, "extra_percent": 19,
        "call_price_usd": "0.007000", "daily_budget_usd": "2.000000",
        "simulated_net_usd": "53.41",
    }
    quickstart(page, True, plan=plan.suggested_filename)
    costs.get_by_role("button", name="Reset example").click()
    expect(verify.locator("pre")).to_contain_text("kalshibot-plan-signal-6-12.json")
    verify.locator(":scope > summary").press("Enter")
    expect(result).to_contain_text("-$6.65")
    slider.press("End")
    expect(result).to_contain_text("-$66.71")
    expect(costs.get_by_role("button", name="One more scan")).to_be_disabled()
    slider.press("Home")
    expect(result).to_contain_text("+$53.41")
    expect(costs.get_by_role("button", name="One fewer scan")).to_be_disabled()
    costs.get_by_role("button", name="One more scan").click()
    expect(bill.locator("dd").nth(2)).to_have_text("24")
    player.get_by_role("button", name="Always YES").click()
    expect(costs).to_contain_text("Always YES · Seed 6")
    expect(result).to_contain_text("-$542.71")
    player.get_by_role("combobox").select_option(label="Seed 2")
    expect(costs).to_contain_text("Always YES · Seed 2")
    expect(result).to_contain_text("+$4,748.97")
    expect(slider).to_have_value("1")
    expect(slider).to_have_attribute("aria-valuetext", "1 scan per day. +$4,748.97 after AI costs.")
    # A detail visit starts with the replay's bill. Revising the separate
    # planner must not edit the replay or lose the selected bot and seed.
    model_bill = costs.get_by_role("region", name="Example AI bill").get_by_role("link", name="Adjust scan plan")
    assert model_bill.bounding_box()["height"] >= 44
    model_bill.press("Enter")
    page.wait_for_url("**/guide/sample#replay-bill-1")
    expect(page.locator("#scans")).to_have_value("1")
    expect(page.locator("#extraPercent")).to_have_value("19")
    expect(page.locator("#per-day")).to_have_text("$0.168")
    expect(page.locator("#per-run")).to_have_text("$5.04")
    change = page.locator("#run-change")
    expect(change).to_have_text("Same cost as the replay.")
    page.locator("#extraPercent").press("End")
    expect(page.locator("#per-run")).to_have_text("$8.40")
    expect(change).to_have_text("$3.36 more than the replay over 30 days.")
    page.locator("#scans").press("Home")
    expect(change).to_have_text("$5.04 less than the replay over 30 days.")
    page.locator("#last-call").get_by_role("button", name="Reset").press("Enter")
    expect(page.locator("#per-run")).to_have_text("$5.04")
    expect(change).to_have_text("Same cost as the replay.")
    page.go_back()
    expect(model_bill).to_be_focused()
    expect(model_bill).to_be_in_viewport()
    expect(player.get_by_role("button", name="Always YES")).to_have_attribute("aria-pressed", "true")
    expect(costs).to_contain_text("Always YES · Seed 2")
    expect(slider).to_have_value("1")
    expect(result).to_contain_text("+$4,748.97")
    assert page.evaluate("history.state?.kalshiReplay === undefined")
    # Restore the starting example for the separate chart checks.
    player.get_by_role("button", name="Signal bot").click()
    player.get_by_role("combobox").select_option(label="Seed 6")
    costs.get_by_role("button", name="Try 10 scans").press("Enter")
    costs.get_by_role("button", name="Reset example").press("Enter")
    summary.press("Enter")
    expect(result).to_be_hidden()


def return_to_bill(page, direct=True):
    """A direct fragment must not scroll past the restored link after Back."""
    visit(page, "/guide/sample")
    local = page.url.startswith("file:")
    base = page.url.partition("#")[0] + "#/replay" if local else ORIGIN + "/replay"
    page.emulate_media(reduced_motion="no-preference")
    page.goto(base + ("#ai-costs" if direct else ""), wait_until="networkidle")
    costs = page.locator("#ai-costs")
    if not direct:
        player = page.locator("#replay")
        player.get_by_role("button", name="Always YES", exact=True).click()
        player.get_by_role("combobox").select_option(label="Seed 4")
        chart = player.get_by_role("slider", name="Inspect replay balance")
        chart.press("Home")
        for _ in range(3):
            chart.press("ArrowRight")
        compare = page.locator("#compare-seeds")
        compare.locator(":scope > summary").press("Enter")
        pick = compare.get_by_role("radio", name="Without seed 2")
        pick.press("Space")
        costs.locator(":scope > summary").press("Enter")
    slider = costs.get_by_role("slider", name="Scans per day")
    expect(slider).to_be_enabled()
    slider.press("Home")
    verify = costs.locator("#check-costs")
    verify.locator(":scope > summary").press("Enter")
    link = costs.get_by_role("region", name="Example AI bill").get_by_role("link", name="Adjust scan plan")
    link.evaluate("a => a.scrollIntoView({block:'center', behavior:'instant'})")
    link.press("Enter")
    expect(page.locator("#per-run")).to_have_text("$0.00")
    expect(page.locator("#last-call")).to_be_focused()
    page.go_back(wait_until="networkidle")
    expect(link).to_be_focused()
    plan = "signal-6" if direct else "always-4"
    expect(verify.locator("pre")).to_contain_text(f"kalshibot-plan-{plan}-0.json")
    if not direct:
        expect(pick).to_be_checked()
        expect(chart).to_have_value("3")
    expect(slider).to_have_value("0")
    expect(link).to_be_in_viewport(ratio=1)
    assert link.bounding_box()["y"] > page.get_by_role("banner").bounding_box()["height"]
    if local and direct:
        page.evaluate("""() => {
            const replace = history.replaceState.bind(history);
            history.replaceState = (state, ...rest) => {
                if (state?.kalshiReplay) throw new DOMException("Unavailable", "SecurityError");
                return replace(state, ...rest);
            };
        }""")
        slider.press("End")
        link.press("Enter")
        expect(page.locator("#per-run")).to_have_text("$120.12")
        page.evaluate("delete history.replaceState")
    page.emulate_media(reduced_motion="reduce")


def reopen_rule(page, board, results):
    """Exercise local file choice without passing a user path or any outside file."""
    save = board.get_by_role("button", name="Save rule file")
    with page.expect_download() as first:
        save.press("Enter")
    assert first.value.suggested_filename == "rule.json"
    data = first.value.path().read_bytes()
    assert json.loads(data)["sample"] == 3
    assert json.loads(data)["rule"]["cost"] == 1

    board.get_by_role("button", name="Buy NO", exact=True).click()
    results.get_by_role("combobox").select_option("2")
    open_rule = board.get_by_role("button", name="Open rule file")
    opened_url = page.url

    def choose(content):
        with page.expect_file_chooser() as chooser:
            open_rule.press("Enter")
        chooser.value.set_files({"name": "local-only.json", "mimeType": "application/json",
                                 "buffer": content})

    for bad in (b'{"notes":"omit-this"}', data.ljust(16385)):
        choose(bad)
        expect(board).to_contain_text("Rule unchanged")
        expect(board).not_to_contain_text("omit-this")
        expect(board).not_to_contain_text("local-only")
        expect(results.get_by_role("combobox")).to_have_value("2")
        expect(board.get_by_role("button", name="Buy NO", exact=True)).to_have_attribute("aria-pressed", "true")
    choose(data)
    expect(board).to_contain_text("Opened rule on sample 3.")
    expect(results.get_by_role("combobox")).to_have_value("3")
    expect(board.get_by_role("slider", name="Cost per forecast")).to_have_value("1")
    expect(board.get_by_role("button", name="Clear baseline")).to_be_visible()
    expect(results.get_by_role("button", name=re.compile("^Sample 1"))).to_contain_text("-$0.60")
    with page.expect_download() as second:
        save.press("Enter")
    assert second.value.path().read_bytes() == data and page.url == opened_url
    assert board.get_by_label("Rule JSON").input_value() == ""
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def strategy_builder(page, javascript):
    visit(page, "/")
    board = page.get_by_role("region", name="Paper trading simulator")
    results = board.get_by_role("region", name="Simulation results")
    expect(results).to_contain_text("-$1.11")
    expect(results).to_contain_text("+$0.84")
    expect(board).to_contain_text("$3.09")
    # Keep the minus sign on the same line as the tick amount, even on small phones.
    ticks = results.locator("[data-zero] span")
    expect(ticks).to_have_count(5)
    assert ticks.evaluate_all("""ticks => ticks.every(node => {
      const box = node.getBoundingClientRect();
      return box.height <= parseFloat(getComputedStyle(node).lineHeight) + 1 && box.left >= 0;
    })""")
    if not javascript:
        return
    board.get_by_role("button", name="Stress test").press("Enter")
    expect(results).to_contain_text("+$3.08")
    expect(results).to_contain_text("-$0.75")
    bar = results.get_by_role("button", name=re.compile("^Market 42,"))
    results.get_by_role("button", name=re.compile("^Market 41,")).press("ArrowRight")
    expect(bar).to_be_focused()
    bar.press("Enter")
    details = board.get_by_role("region", name="Decision log")
    opened = details.get_by_role("button", name="Explain market 42")
    expect(opened).to_be_focused()
    expect(opened).to_have_attribute("aria-expanded", "true")
    expect(details).to_contain_text("$3.83")
    details.get_by_role("button", name="Back to stress test").press("Enter")
    expect(bar).to_be_focused()
    expect(bar).to_be_in_viewport()
    instructions = board.locator("summary", has_text="Run locally")
    instructions.press("Enter")
    expect(board).to_contain_text("--holdout-pct 25 --explain")
    instructions.press("Enter")
    # Reverse the apparent improvement: worse prices can suppress a loss.
    board.get_by_role("button", name="Forecast", exact=True).press("Enter")
    board.get_by_role("slider", name="Cost per forecast").press("ArrowRight")
    results.get_by_role("combobox").select_option("5")
    toggle = results.get_by_role("button", name="Explain +2¢ move")
    toggle.press("Enter")
    expect(toggle).to_have_attribute("aria-expanded", "true")
    change = results.get_by_role("region", name="Net change at +2¢")
    for text in ("+$1.60", "19 → 15", "-$0.30", "+$1.84", "+$0.06", "4 YES at 46¢ lost"):
        expect(change).to_contain_text(text)
    missed = change.get_by_role("button", name="Open original decision for market 40")
    missed.press("Enter")
    original = details.get_by_role("button", name="Explain market 40")
    expect(original).to_be_focused()
    expect(original).to_have_attribute("aria-expanded", "true")
    details.get_by_role("button", name="Back to stress test").press("Enter")
    expect(missed).to_be_focused()
    expect(missed).to_be_in_viewport()
    board.get_by_role("button", name="Pin as baseline").click()
    board.get_by_role("button", name="Buy NO", exact=True).click()
    paired = results.get_by_role("region", name="Gap change at +2¢")
    expect(paired).to_contain_text("Baseline")
    expect(paired).to_contain_text("+$1.84")
    expect(paired.get_by_role("button", name="Open original decision for market 40")).to_have_count(1)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    results.get_by_role("button", name="Explain +1¢ move").click()
    expect(toggle).to_have_attribute("aria-expanded", "false")
    board.get_by_role("slider", name="Adverse price move").press("End")
    expect(toggle).to_have_count(0)
    expect(paired).to_have_count(0)
    board.get_by_role("button", name="Reset").click()
    board.get_by_role("button", name="Pin as baseline").click()
    board.get_by_role("button", name="Forecast", exact=True).press("Enter")
    board.get_by_role("button", name="Compare samples").click()
    expect(results).to_contain_text("Total net-$7.06")
    expect(results).to_contain_text("Profitable2 / 6")
    expect(results).to_contain_text("Beat baseline5 / 6")
    board.get_by_role("button", name="Performance", exact=True).click()
    board.get_by_role("slider", name="Cost per forecast").press("ArrowRight")
    expect(results).to_contain_text("-$0.60 vs baseline")
    expect(results).to_contain_text("Baseline net")
    scrub = results.get_by_role("slider", name="Inspect cumulative profit by market")
    scrub.press("Home")
    scrub.press("ArrowRight")
    expect(scrub).to_have_attribute("aria-valuetext", re.compile(r"Market 1, -\$0.01 after costs, baseline \$0.00"))
    for _ in range(7):
        scrub.press("ArrowRight")
    expect(scrub).to_have_attribute("aria-valuetext", "Market 8, +$0.80 after costs, baseline -$10.07")
    assert scrub.evaluate("""control => {
      const plot = control.parentElement;
      const tooltip = plot.querySelector("b").parentElement.getBoundingClientRect();
      const area = plot.getBoundingClientRect();
      const amounts = [...plot.querySelectorAll("data")];
      if (amounts.length !== 2 || !amounts.every(node => {
        const r = node.getBoundingClientRect();
        return r.height <= parseFloat(getComputedStyle(node).lineHeight) + 1 && r.right <= tooltip.right;
      })) return false;
      const dots = [...plot.querySelectorAll("i")];
      return dots.length === 2 && tooltip.left >= area.left - 1 && tooltip.right <= area.right + 1
        && dots.every(dot => {
          const box = dot.getBoundingClientRect();
          return box.left >= tooltip.right || box.right <= tooltip.left;
        });
    }""")
    scrub.press("Escape")
    for market, gap in ((8, "+$4.91"), (19, "-$4.11")):
        move = results.get_by_role("button", name=f"Compare market {market}, {gap} vs baseline")
        move.press("Enter")
        opened = details.get_by_role("button", name=f"Explain market {market}", exact=True)
        expect(opened).to_be_focused()
        expect(opened).to_have_attribute("aria-expanded", "true")
        expect(details).to_contain_text("Baseline")
        expect(details).to_contain_text(gap)
        back = details.get_by_role("button", name="Back to chart")
        back.press("Enter")
        expect(move).to_be_focused()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    board.get_by_role("button", name="Stress test").click()
    expect(results).to_contain_text("-$3.24")
    expect(results).to_contain_text("rule minus baseline")
    board.get_by_role("button", name="Compare samples").click()
    expect(results.get_by_role("button", name=re.compile("^Sample 1"))).to_contain_text("-$0.60")
    board.get_by_role("combobox", name="Market sample").select_option("3")
    local = board.locator("summary",has_text="Run locally")
    local.press("Enter")
    for file, method in (("rule.json", "forecast"), ("baseline.json", "yes")):
        with page.expect_download() as part:
            board.get_by_role("button",name=file,exact=True).click()
        assert part.value.suggested_filename == file
        plan = json.loads(part.value.path().read_bytes())
        assert plan["format"] == "kalshibot.rule.v1"
        assert plan["sample"] == 3 and plan["rule"]["method"] == method
    local.press("Enter")
    reopen_rule(page, board, results)
    board.get_by_role("button", name="Reset").click()
    expect(board).not_to_contain_text("Opened rule")
    log = board.get_by_role("region", name="Decision log")
    expect(log).not_to_contain_text("-$0.00")
    log.get_by_role("button", name="Explain market 1", exact=True).press("Enter")
    expect(log).to_contain_text("exceeds the 60¢ limit")
    log.get_by_role("button", name="Trades", exact=True).click()
    expect(log).to_contain_text("1–6 of 29")
    log.get_by_role("button", name="Next").click()
    expect(log).to_contain_text("7–12 of 29")
    board.get_by_role("slider", name="Max price").press("Home")
    expect(results).to_contain_text("0 / 48")
    log.get_by_role("button", name="Trades", exact=True).click()
    expect(log).to_contain_text("No fills")
    board.get_by_role("button", name="Forecast", exact=True).press("Enter")
    board.get_by_role("slider", name="Cost per forecast").press("ArrowRight")
    expect(results).to_contain_text("-$0.48")
    board.get_by_role("button", name="Reset").click()
    board.get_by_role("button", name="Forecast", exact=True).click()
    board.get_by_role("slider", name="Adverse price move").press("ArrowRight")
    board.get_by_role("button", name="Compare samples").click()
    results.get_by_role("button", name=re.compile("^Sample 4")).press("Enter")
    expect(results.get_by_role("combobox")).to_have_value("4")
    results.get_by_role("slider").press("Home")
    expect(results).to_contain_text("Start")
    results.get_by_role("slider").press("Escape")
    with page.expect_download() as source:
        board.get_by_role("button", name="Download Python").click()
    assert source.value.suggested_filename == "strategy.py"
    bundled = json.loads((ROOT / "lib/workbench-source.json").read_bytes())["source"]
    exported = bundled.replace('RULE = Rule("yes",', 'RULE = Rule("forecast",').replace(
        "move=0)\nSAMPLE = 1", "move=1)\nSAMPLE = 4")
    assert source.value.path().read_text(encoding="utf-8") == exported
    with page.expect_download() as report:
        log.get_by_role("button", name="Full CSV").click()
    assert report.value.suggested_filename == "sample-4.csv"
    assert len(report.value.path().read_text(encoding="utf-8").splitlines()) == 49
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("localStorage.length + sessionStorage.length") == 0


def replay(page):
    visit(page, "/replay")
    replay_costs(page, True)
    player = page.locator("#replay")
    player.get_by_role("button", name="Always YES").click()
    expect(player.locator("strong").first).to_have_text("$462.33")
    slider = player.get_by_role("slider")
    breakdown = player.locator("#replay-breakdown")
    player.get_by_role("button", name="Find lowest cash").press("Enter")
    expect(slider).to_be_focused()
    expect(slider).to_have_value("5")
    expect(breakdown.locator("dd").first).to_have_text("$0.00")
    for _ in range(5):
        slider.press("ArrowRight")
    expect(slider).to_have_attribute("aria-valuetext", "Day 10, $971.36")
    expect(breakdown.locator("dd")).to_have_text(["$0.06", "$971.30"])
    expect(breakdown).to_contain_text("15 open positions")
    expect(player.get_by_text("Fees paid", exact=True).locator("..")).to_contain_text("$51.02")
    expect(player.get_by_text("Fills", exact=True).locator("../dd")).to_have_text("25")
    expect(player.get_by_text("Net P&L", exact=True).locator("../dd")).to_have_text("-$28.64")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as pending:
        player.get_by_role("link", name="Full run CSV").click()
    download = pending.value
    assert download.suggested_filename == "kalshibot-simulation-always-6.csv"
    lines = download.path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 33
    assert lines[11] == "simulation,6,always,Day 10,6,97130,97136,-2864,5102,25,15"
    assert lines[-1] == "simulation,6,always,Final,46233,0,46233,-53767,7297,34,0"
    player.get_by_role("button", name="Jump to end").press("Enter")
    expect(breakdown.locator("dd")).to_have_text(["$462.33", "$0.00"])
    player.get_by_role("combobox").select_option(label="Seed 2")
    expect(player.locator("strong").first).to_have_text("$5,754.01")
    expect(page.locator("#how-it-works pre")).to_contain_text("--seed 2 --html")
    player.get_by_role("slider").press("Home")
    expect(player.get_by_role("slider")).to_have_attribute(
        "aria-valuetext", "Start, $1,000.00"
    )
    player.get_by_role("button", name="Jump to end").click()
    page.get_by_role("link", name="Watch replay").click()
    player.get_by_role("button", name="Pause").click()
    expect(player.get_by_role("heading", name="Replay paused")).to_be_visible()
    compare = player.locator("#compare-seeds")
    compare.locator("summary").press("Enter")
    scores = compare.get_by_role("table", name="Comparison summary")
    expect(scores).to_contain_text("+$25.61")
    expect(scores).to_contain_text("+$473.43")
    expect(scores).to_contain_text("-$310.42")
    all_rows = compare.get_by_role("table", name="Net result by seed")
    expect(all_rows.get_by_role("row")).to_have_count(7)
    choices = compare.get_by_role("radio")
    expect(choices).to_have_count(7)
    pick = compare.get_by_role("radio", name="Without seed 2")
    all_seeds = compare.get_by_role("radio", name="All 6 seeds")
    expect(all_seeds).to_be_checked()
    all_seeds.press("ArrowDown")
    expect(compare.get_by_role("radio", name="Without seed 1")).to_be_checked()
    page.keyboard.press("ArrowDown")
    expect(pick).to_be_checked()
    expect(compare.get_by_role("status")).to_contain_text("$402.32")
    expect(scores).to_contain_text("+$19.63")
    expect(scores).to_contain_text("-$382.69")
    expect(compare.get_by_role("status")).to_contain_text("Signal bot")
    expect(all_rows).to_contain_text("+$4,754.01")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    all_rows.get_by_role("button", name="Show Signal bot on seed 4").press("Enter")
    expect(player).to_be_focused()
    expect(player.locator("strong").first).to_have_text("$984.97")
    expect(page.locator("#how-it-works pre")).to_contain_text("--seed 4 --html")
    expect(pick).to_be_checked()
    report = compare.get_by_role("button", name="Save comparison")
    with page.expect_download() as pending:
        report.click()
    download = pending.value
    assert download.suggested_filename == "kalshibot-simulation-without-2.html"
    summary = download.path().read_text(encoding="utf-8")
    assert "Fictional simulation" in summary and "Without seed 2" in summary
    assert all(s in summary for s in ("+$4,754.01", "-$714.99", "$402.32", "-$382.69", "+$473.43"))
    assert "<script" not in summary.lower() and "default-src 'none'" in summary
    all_seeds.check()
    with page.expect_download() as pending:
        report.click()
    assert pending.value.suggested_filename == "kalshibot-simulation-all-6.html"
    expect(scores).to_contain_text("+$473.43")
    all_rows.get_by_role("button", name="Show Always YES on seed 2").click()
    expect(player.locator("strong").first).to_have_text("$5,754.01")
    expect(page.locator("#how-it-works pre")).to_contain_text("--seed 2 --html")
    compare.locator("summary").press("Enter")
    expect(scores).to_be_hidden()
    quickstart(page, True, seed=2)


def starter(page, javascript=True):
    """The installed template, visible code and sample-specific command agree."""
    bundled = json.loads((ROOT / "lib/practice.json").read_bytes())
    player = page.locator("#replay")
    link = page.locator("#replay-starter-link")
    if javascript:
        visit(page, "/replay")
        player.get_by_role("button", name="Always YES").click()
        player.get_by_role("combobox").select_option(label="Seed 5")
        expect(link).to_have_attribute("href", re.compile(r"/tools/bot-starter#seed-5$"))
        link.press("Enter")
    else:
        visit(page, "/tools/bot-starter")
    panel = page.get_by_role("region", name="Practice simulator")
    result = panel.get_by_role("status")
    sample = panel.get_by_role("combobox", name="Practice sample")
    slider = panel.get_by_role("slider", name="Contracts per order")
    save = page.get_by_role("button", name="Save Python file")
    source = page.locator("#practice-source")
    expect(slider).to_have_value("10")
    if javascript:
        expect(sample).to_have_value("5")
        expect(result).to_contain_text("+$20.83")
        expect(result).to_contain_text("-$3.07")
        sample.select_option("6")
    expect(result).to_contain_text("-$44.32")
    expect(result).to_contain_text("-$4.68")
    expect(result).to_contain_text("Both lost money")
    source.locator("summary").press("Enter")
    assert source.locator("pre").text_content() == bundled["starter"]
    evidence = page.locator("#practice-breakdown")
    evidence.locator("summary").press("Enter")
    expect(evidence).to_contain_text("From -$44.32 to -$4.68")
    expect(evidence).to_contain_text("297 fewer contracts")
    expect(evidence).to_contain_text("+$35.68")
    expect(evidence).to_contain_text("+$0.07")
    expect(evidence).to_contain_text("+$3.89")
    expect(evidence).to_contain_text("+$39.64")
    expect(evidence.get_by_role("table")).to_contain_text("-$5.68")
    next_price = evidence.get_by_role("button", name="Next price change")
    export = evidence.get_by_role("button", name="All 80 markets")
    if not javascript:
        for control in (slider, sample, save, next_price, export):
            expect(control).to_be_disabled()
        quickstart(page, False, practice=(6, 10))
        return
    slider.press("Home")
    expect(result).to_contain_text("-$4.77")
    expect(slider).to_have_value("1")
    expect(panel.get_by_role("button", name="Try 10")).to_be_visible()
    expect(evidence).to_contain_text("Both runs filled the same quantities")
    expect(evidence).to_contain_text("From -$4.75 to -$4.77")
    expect(evidence).to_contain_text("-$0.02")
    expect(evidence.get_by_role("table")).to_contain_text("-$0.57")
    next_price.press("Enter")
    expect(evidence).to_contain_text("2 of 10")
    evidence.get_by_role("button", name="Previous price change").press("Space")
    expect(evidence).to_contain_text("Market 03")
    with page.expect_download() as event:
        export.click()
    assert event.value.suggested_filename == "fictional-fills-6-1.csv"
    csv = event.value.path().read_text().splitlines()
    assert len(csv) == 81
    assert csv[3] == "fictional,6,1,3,0,9,1,55,2,-57,11,1,54,2,-56,0,1,0,1"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    evidence.locator("summary").press("Enter")
    samples = page.locator("#practice-samples")
    samples.locator("summary").press("Enter")
    expect(samples.locator("tbody tr")).to_have_count(6)
    expect(samples.locator('[aria-current="true"]')).to_contain_text("-$4.77")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as event:
        save.click()
    assert event.value.suggested_filename == "kalshibot_practice_1.py"
    python = bundled["starter"].replace("COUNT = 10", "COUNT = 1")
    assert source.locator("pre").text_content() == python
    assert event.value.path().read_bytes() == python.encode()
    quickstart(page, True, practice=(6, 1))
    page.go_back()
    expect(link).to_be_focused()
    expect(link).to_be_in_viewport()
    expect(player.get_by_role("button", name="Always YES")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#how-it-works pre")).to_contain_text("--seed 5 --html")
    expect(page.locator("#ai-costs")).not_to_have_attribute("open", "")
    assert page.evaluate("history.state?.kalshiReplay === undefined")


def calculators(page):
    visit(page, "/tools/kalshi-fee-calculator")
    result = page.get_by_label("Hypothetical result")
    expect(result).to_contain_text("41.70%")
    panel = page.locator("#split-fills")
    outcome = panel.get_by_role("status")
    slider = panel.get_by_role("slider", name="Number of fills", exact=True)
    expect(slider).to_be_enabled()
    expect(slider).to_have_value("10")
    expect(outcome).to_contain_text("$0.03 more")
    forecast = panel.locator("#fill-forecast")
    forecast.locator("summary").press("Enter")
    for value in ("41.85%", "+$0.015", "-$0.015"):
        expect(forecast).to_contain_text(value)
    forecast.locator("summary").press("Enter")
    math = panel.locator("#fill-math")
    math.locator("summary").press("Enter")
    expect(math.get_by_role("listitem")).to_have_count(10)
    expect(math.get_by_role("listitem").nth(3)).to_contain_text("Rebate$0.010000")
    math.locator("summary").press("Enter")
    setup = panel.locator("#fill-example > summary")
    setup.press("Enter")
    quickstart(page, True, fills=True)
    setup.press("Enter")
    slider.press("Home")
    expect(outcome.locator("dt")).to_have_count(1)
    slider.press("ArrowRight")
    slider.press("ArrowRight")
    expect(slider).to_have_value("3")
    expect(panel.locator("#fill-sizes")).to_have_text("1 × 4 contracts, then 2 × 3 contracts")
    direct = page.get_by_role("button", name="Direct · 0.01¢")
    direct.press("Enter")
    expect(result).to_contain_text("$0.168")
    expect(result).to_contain_text("41.68%")
    page.locator("#extra").press("ArrowRight")
    expect(result).to_contain_text("42.68%")
    page.get_by_role("navigation", name="Calculator").get_by_role(
        "link", name="Edge"
    ).click()
    expect(direct).to_have_attribute("aria-pressed", "true")
    expect(result).to_contain_text("$0.532")
    expect(slider).to_have_value("3")
    page.get_by_role("button", name="Whole cent · 1¢").click()
    expect(result).to_contain_text("$0.53")
    expect(page.locator("#extra")).to_have_value("1")
    price = page.get_by_label("Price per contract", exact=True)
    price.fill("101")
    expect(panel).not_to_contain_text("$")
    expect(result).to_contain_text("Check the highlighted inputs")
    expect(result).not_to_contain_text("$")
    page.get_by_role("button", name="Reset example").click()
    expect(result).to_contain_text("$0.63")
    expect(slider).to_have_value("10")
    page.get_by_label("Win probability", exact=True).fill("41.8")
    expect(outcome).to_contain_text("$0.01 expected value")
    expect(outcome).to_contain_text("-$0.02 expected value")
    price.fill("9")
    count = page.get_by_label("Contracts", exact=True)
    count.fill("3")
    page.get_by_role("button", name="Paid maker").click()
    direct.click()
    expect(slider).to_have_value("3")
    forecast.locator("summary").press("Enter")
    expect(forecast).to_contain_text("no probability")
    expect(forecast).not_to_contain_text("$")
    forecast.locator("summary").press("Enter")
    for fee in ("$0.0043", "$0.0044", "$0.0045"):
        expect(outcome).to_contain_text(fee)
    page.get_by_role("button", name="No fee", exact=True).click()
    expect(outcome).to_contain_text("No fee · direct rounding")
    count.fill("1")
    expect(slider).to_be_disabled()
    expect(outcome.locator("dt")).to_have_count(1)


def lab(page):
    visit(page, "/lab")
    quickstart(page, True)
    page.locator("main summary").filter(has_text="Inspect the tool call").click()
    cases = json.loads((ROOT / "lib/lab-cases.json").read_text(encoding="utf-8"))
    for group in cases.values():
        key = group[0]["request"]["name"]
        label = {
            "book_demo": "Order book",
            "ownership_demo": "Ownership",
            "statement_demo": "Cash flows",
            "payoff_demo": "Payoff",
        }[key]
        page.get_by_role("group", name="Exercise").get_by_role(
            "button", name=label
        ).click()
        choices = page.get_by_label("Select an example").get_by_role("button")
        expect(choices).to_have_count(len(group))
        for i, sample in enumerate(group):
            choices.nth(i).click()
            for field in ("request", "response"):
                value = page.locator(
                    "pre[aria-label=" + field.title() + "]"
                ).inner_text()
                assert json.loads(value) == sample[field]
            if key == "statement_demo" and not sample["response"]["result"].get(
                "metrics"
            ):
                answer = page.get_by_label("Fictional answer")
                expect(answer).to_contain_text("Withheld")
                expect(answer).not_to_contain_text("$")


def server_access(page):
    profiles = json.loads((ROOT / "lib/server-access.json").read_text(encoding="utf-8"))
    guide = page.locator("#access")
    page.get_by_role("link", name="server permissions").click()
    expect(guide).to_be_in_viewport()
    expect(guide.get_by_role("radio", name="Lab")).to_be_checked()
    expect(guide.get_by_role("link", name="Server guide")).to_have_attribute(
        "href", re.compile(r"/blob/[a-f0-9]{40}/docs/MCP[.]md$")
    )
    for key, profile in profiles.items():
        radio = guide.get_by_role("radio", name=profile["label"])
        if key != "lab":
            guide.locator("input:checked").press("ArrowRight")
        expect(radio).to_be_checked()
        expect(radio).to_have_accessible_description(profile["headline"])
        panel = guide.get_by_role("region", name=profile["label"] + " permissions")
        expect(guide.locator("[data-report]:visible")).to_have_count(1)
        expect(panel).to_contain_text(profile["command"])
        expect(panel.locator("dd")).to_have_text({
            "lab": ["None", "No access", "No order tools"],
            "review": ["Checks only", "Read only", "No order tools"],
            "trading": ["Private details", "Read and write", "Can submit"],
        }[key])
        summary = panel.locator("summary")
        summary.press("Enter")
        expect(panel.locator("li code")).to_have_text([t["name"] for t in profile["tools"]])
        expect(panel.locator("li p")).to_have_text([t["note"] for t in profile["tools"]])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        summary.press("Space")
        expect(panel.locator("ul")).not_to_be_visible()
    guide.locator('label[for="server-lab"]').click()
    expect(guide.get_by_role("radio", name="Lab")).to_be_checked()
    expect(guide.get_by_role("region", name="Trading permissions")).not_to_be_visible()


def checkup(page, javascript):
    visit(page, "/reference/checkup")
    data = json.loads((ROOT / "lib/checkup-samples.json").read_text(encoding="utf-8"))
    codes = {**data["issues"], **data["reasons"]}
    reference = page.locator("#codes")
    if not javascript:
        rows = reference.locator("noscript details")
        expect(rows).to_have_count(len(codes))
        row = rows.filter(has_text="snapshot_changed")
        row.locator("summary").press("Enter")
        expect(row.locator("p").last).to_have_text(codes["snapshot_changed"])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        return

    tabs = page.get_by_role("group", name="Fictional database")
    choices = page.get_by_role("group", name="Possible answers")
    selector = reference.get_by_role("combobox", name="Warning code")
    expect(selector.locator("option")).to_have_count(len(codes))
    for key, label, answer in (
        ("fee", "Missing fee", 1),
        ("exit", "Pending sale", 0),
        ("matched", "Matched copy", 2),
    ):
        sample = data["examples"][key]
        tab = tabs.get_by_role("button", name=label)
        tab.press("Enter")
        expect(tab).to_have_attribute("aria-pressed", "true")
        expect(page.locator('pre[aria-label="Captured checkup output"]')).to_have_text(
            sample["text"]
        )
        expect(choices.locator('[aria-pressed="true"]')).to_have_count(0)
        choices.get_by_role("button").nth((answer + 1) % 3).press("Enter")
        expect(page.get_by_text("Try again.", exact=True)).to_be_visible()
        choices.get_by_role("button").nth(answer).press("Enter")
        expect(page.get_by_text("Correct.", exact=True)).to_be_visible()

        with page.expect_download() as pending:
            page.get_by_role("link", name="Get sample database").click()
        download = pending.value
        assert download.suggested_filename == sample["file"]
        assert hashlib.sha256(download.path().read_bytes()).hexdigest() == sample["sha256"]
        page.get_by_text("Run this check locally", exact=True).press("Enter")
        command = "kalshi-bot checkup --database " + sample["file"] + " --explain"
        expect(page.locator("details[open] code")).to_have_text(command)
        page.get_by_text("Prepare a sample bug report", exact=True).press("Enter")
        note = page.locator("details[open] code").last
        expect(note).to_contain_text(sample["sha256"])
        expect(note).to_contain_text(sample["text"])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    original = note.text_content()
    for warning in ("entry_fee", "snapshot_changed", "exit_reference"):
        selector.select_option(warning)
        expect(reference.locator("h3 code")).to_have_text(warning)
        expect(reference.get_by_role("status")).to_contain_text(codes[warning])
        assert note.text_content() == original
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def recovery(page, javascript):
    panel = page.locator("#journal")
    data = json.loads((ROOT / "lib/journal-examples.json").read_text(encoding="utf-8"))
    if javascript:
        warning = page.get_by_role("combobox", name="Warning code")
        for code in ("journal", "pending"):
            warning.select_option(code)
            expect(page.get_by_role("link", name="Try the order recovery examples")).to_be_visible()
        page.get_by_role("link", name="Try the order recovery examples").click()
        expect(panel.get_by_role("heading", name="Did the order fill?")).to_be_in_viewport()
    panel.locator("summary").first.press("Enter")
    if not javascript:
        quickstart(page, False, journal="timeout")
        return

    for name, label in (
        ("timeout", "Timeout"), ("accepted", "Accepted"),
        ("partial", "Partial fill"), ("lost", "Lost journal"),
    ):
        report = data["examples"][name]["report"]
        button = panel.get_by_role("button", name=label, exact=True)
        button.press("Space")
        expect(button).to_have_attribute("aria-pressed", "true")
        expect(panel.locator("[aria-pressed=true]").first).to_have_text(label)
        summary = panel.get_by_role("status").first
        expect(summary).to_contain_text(report["message"])
        expect(summary.locator("code")).to_have_text(report["code"])
        expect(summary).to_contain_text("1.25" if name == "partial" else "Unknown")
        if name == "partial":
            expect(summary).to_contain_text("3.75 canceled")
        if name == "lost":
            expect(summary).not_to_contain_text("60¢")
        quickstart(page, True, journal=name)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def restart(page, javascript):
    page.get_by_role("link", name="Try the crash test").click()
    expect(page.get_by_role("heading", name="Did the order get through?")).to_be_visible()
    assert page.url.endswith("/reference/restart")
    if not javascript:
        body = page.locator("body").inner_text()
        assert "Only step 4 reaches" in body and "The recent order was manual" in body
        return

    panel = page.get_by_role("region", name="Simulated order")
    radio = panel.get_by_role("radio")
    expect(radio).to_have_count(6)
    expect(radio.nth(3)).to_be_checked()
    saved = panel.locator("article").inner_text()
    panel.get_by_role("button", name="Compare with step 3").press("Enter")
    expect(radio.nth(2)).to_be_checked()
    expect(panel.get_by_role("status")).to_contain_text("Nothing received")
    assert panel.locator("article").inner_text() == saved
    radio.nth(2).press("ArrowRight")
    expect(radio.nth(3)).to_be_checked()
    expect(panel.get_by_role("status")).to_contain_text("Received once")
    for idx in (0, 1, 4, 5):
        radio.nth(idx).check()
        card = panel.locator("article")
        expect(card).to_contain_text("Accepted" if idx == 5 else "Pending")
        expect(card.locator("dd").first).to_have_text("Missing" if idx == 0 else "Saved")
        expect(card.locator("dd").last).to_have_text("Unknown")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    choices = page.get_by_role("region", name="Which fill is ours?")
    choices.get_by_role("button", name="Recent order").press("Enter")
    expect(choices.get_by_role("status")).to_contain_text("request ID is missing")
    choices.get_by_role("button", name="Archived order").press("Enter")
    expect(choices.get_by_role("status")).to_contain_text("mixed market")
    expect(choices.get_by_role("button", name="Recent order")).to_have_attribute(
        "aria-pressed", "false"
    )
    page.get_by_role("link", name="Explore four order receipts").click()
    expect(page.locator("#journal h2")).to_be_in_viewport()


def compare_journals(page, javascript):
    visit(page, "/reference/journals")
    panel = page.get_by_role("region", name="Journal comparison")
    commands = panel.locator("#commands")
    commands.locator("summary").first.press("Enter")
    if not javascript:
        # Playwright's text matcher skips noscript descendants.
        fallback = panel.locator(":scope > noscript > p")
        expect(fallback).to_be_visible()
        assert "The reference shows a second order" in fallback.inner_text()
        assert "A complete copy can also be out of date" in fallback.inner_text()
        expect(panel.get_by_role("radio")).to_have_count(0)
        quickstart(page, False, journal="rollback", comparison=True)
        return

    pairs = json.loads((ROOT / "lib/comparisons.json").read_bytes())["examples"]
    choices = panel.get_by_role("radio")
    expect(choices).to_have_count(5)
    expect(panel.get_by_text("No second record", exact=True)).to_be_visible()
    buttons = ["Try the full backup", "Compare two bots", "Try different IDs",
               "Try another market", "Try the older backup"]
    for i, (name, sample) in enumerate(pairs.items()):
        expect(choices.nth(i)).to_be_checked()
        expect(panel.get_by_text("Check passed", exact=True)).to_have_count(2)
        for k, side in enumerate(("left", "right")):
            records = panel.get_by_role("article").nth(k).locator("li")
            for pos, row in enumerate(sample[side]):
                expect(records.nth(pos)).to_contain_text(f"Request R{row['request']}")
                expect(records.nth(pos)).to_contain_text(f"Order #{row['order']}")
                expect(records.nth(pos)).to_contain_text("Market " + ("A" if row["market"] == 1 else "B"))
        report = sample["report"]
        expect(commands.get_by_text(report["code"], exact=True)).to_be_visible()
        expect(commands).to_contain_text(report["message"])
        expect(commands).to_contain_text(f"exit {int(report['review_required'])}")
        label = "Review required" if report["review_required"] else "Comparison passed"
        expect(panel.get_by_text(label, exact=True)).to_be_visible()
        quickstart(page, True, journal=name, comparison=True)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        panel.get_by_role("button", name=buttons[i], exact=True).press("Enter")
    expect(choices.first).to_be_checked()
    choices.first.press("ArrowRight")
    expect(choices.nth(1)).to_be_checked()
    expect(commands.get_by_text("restore_matched", exact=True)).to_be_visible()
    choices.nth(1).press("ArrowLeft")
    expect(choices.first).to_be_checked()
    expect(commands.get_by_text("restore_short", exact=True)).to_be_visible()
    page.get_by_role("link", name="Try the crash test", exact=True).click()
    expect(page.get_by_role("heading", name="Did the order get through?")).to_be_visible()
    page.get_by_role("link", name="Compare two journals", exact=True).click()
    expect(page.get_by_role("heading", name="Compare two journals.")).to_be_visible()


def early_keyboard_input(page):
    """Simulate a visitor reaching the first button before the next paint."""
    page.evaluate(
        """() => {
          const next = window.requestAnimationFrame;
          const callbacks = [];
          window.requestAnimationFrame = cb => callbacks.push(cb);
          window.finishNavigation = () => {
            window.requestAnimationFrame = next;
            delete window.finishNavigation;
            for (const cb of callbacks) cb(performance.now());
          };
          location.hash = "/tools/win-rate-lab";
        }"""
    )
    expect(page.locator("#content")).to_have_attribute("data-route", "/tools/win-rate-lab")
    button = page.get_by_role("button", name="12×", exact=True)
    button.focus()
    page.evaluate("window.finishNavigation()")
    expect(button).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_label("Ten fictional trades")).to_contain_text("+$0.21")


def revisions(page, javascript):
    visit(page, "/reference/revisions")
    expect(page.get_by_role("heading", name="Why did drawdown change?")).to_be_visible()
    panel = page.get_by_role("region", name="Q1 2032 UTC")
    before = panel.get_by_role("radio", name="Original", exact=True)
    after = panel.get_by_role("radio", name="Corrected", exact=True)
    expect(after).to_be_checked()
    expect(panel.locator("[data-curve=after]")).to_be_visible()
    expect(panel.locator("[data-curve=before]")).to_be_hidden()
    expect(panel.locator("[data-curve=after]")).to_contain_text("6.44%")
    after.press("ArrowLeft")
    expect(before).to_be_checked()
    expect(panel.locator("[data-curve=before]")).to_be_visible()
    expect(panel.locator("[data-curve=after]")).to_be_hidden()
    expect(panel.locator("[data-curve=before]")).to_contain_text("5.54%")
    expect(panel.locator("[data-curve=before]")).to_contain_text("−$3.65")
    before.press("ArrowRight")
    expect(after).to_be_checked()
    expect(panel.locator("[data-curve=after]")).to_contain_text("−$3.65")
    expect(page.get_by_role("table")).to_contain_text("−$6.00")
    expect(page.locator('td[data-changed="true"]')).to_have_text(["2.57%", "6.44%"])
    printable = panel.get_by_role("button", name="Print comparison")
    if javascript:
        page.evaluate("window.print = () => window.printRequested = true")
        printable.press("Enter")
        assert page.evaluate("window.printRequested")
    else:
        expect(printable).to_have_count(0)
    with page.expect_download() as event:
        page.get_by_role("link", name="Sample records").press("Enter")
    expected = json.loads((ROOT / "lib/quarter-files.json").read_bytes())
    assert hashlib.sha256(event.value.path().read_bytes()).hexdigest() == expected["sha256"]
    page.locator("#reproduce > summary").press("Enter")
    quickstart(page, javascript, revisions=True)


def statement(page, javascript):
    visit(page, "/reference/statement")
    panel = page.get_by_role("region", name="Quarterly statement")
    expect(panel).to_contain_text("−$3.65")
    expect(panel).to_contain_text("−1.31%")
    expect(panel).to_contain_text("5.54%")
    records = page.get_by_role("link", name="Sample records")
    with page.expect_download() as event:
        records.press("Enter")
    source = event.value
    assert source.suggested_filename == "kalshibot-fictional-records-q1-2032.zip"
    package = source.path().read_bytes()
    expected = json.loads((ROOT / "lib/quarter-files.json").read_bytes())
    assert hashlib.sha256(package).hexdigest() == expected["sha256"]
    with ZipFile(io.BytesIO(package)) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 16
        assert "fictional-quarter/missing/2032-02.jsonl" not in archive.namelist()
        assert json.loads(archive.read("fictional-quarter/q1-plan.json")) == {
            "scope": "fiction", "start": "2032-01", "end": "2032-03"
        }
    exercise = panel.locator("#report-period")
    exercise.locator("summary").press("Enter")
    expect(exercise).to_contain_text("March only")
    if javascript:
        switch = exercise.get_by_role("button")
        expect(exercise.get_by_role("status")).to_contain_text("+$1.45")
        before = switch.evaluate("e => e.getBoundingClientRect().top + scrollY")
        switch.press("Enter")
        expect(switch).to_be_focused()
        expect(exercise.get_by_role("status")).to_contain_text("−$3.65")
        assert abs(switch.evaluate("e => e.getBoundingClientRect().top + scrollY") - before) <= 1
        expect(exercise).to_contain_text("q1-plan.json")
        switch.press("Space")
        expect(exercise.get_by_role("status")).to_contain_text("+$1.45")
    else:
        # Playwright's aggregate text omits noscript descendants.
        fallback = exercise.locator("noscript p")
        expect(fallback).to_be_visible()
        assert "−$3.65" in fallback.inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    exercise.locator("summary").press("Enter")
    panel.locator("#reproduce > summary").press("Enter")
    quickstart(page, javascript, statement="matched")
    if not javascript:
        assert "withholds" in panel.locator(":scope > noscript p").inner_text()
        expect(panel.get_by_role("radio")).to_have_count(0)
        expect(panel.get_by_role("button", name="Save statement")).to_have_count(0)
        return

    options = panel.get_by_role("radio")
    expect(options).to_have_count(4)
    expect(options.last).to_be_checked()
    details = panel.get_by_role("article", name="Selected period")
    height = panel.bounding_box()["height"]
    for i, (month, net, count) in enumerate([
        ("January", "+$0.90", 32), ("February", "−$6.00", 30),
        ("March", "+$1.45", 32), ("Quarter", "−$3.65", 92),
    ]):
        if i == 0:
            options.first.check()
        else:
            options.nth(i - 1).press("ArrowRight")
        expect(options.nth(i)).to_be_checked()
        expect(details).to_contain_text(month + " breakdown")
        expect(details).to_contain_text(f"{count} checkpoints")
        expect(details).to_contain_text(net)
        assert abs(panel.bounding_box()["height"] - height) <= 1
    options.nth(1).check()
    save = panel.get_by_role("button", name="Save statement")
    with page.expect_download() as pending:
        save.press("Enter")
    report = pending.value
    assert report.suggested_filename == "kalshibot-fictional-q1-2032.html"
    html = report.path().read_text(encoding="utf-8")
    for label in ("Fictional", "−$6.00", "+$0.90", "+$1.45", "−$3.65", "−1.31%", "5.54%"):
        assert label in html
    assert "<script" not in html and "file:" not in html
    panel.get_by_role("button", name="Reuse a request ID").press("Enter")
    expect(panel.get_by_role("table", name="Fill receipts")).to_be_visible()
    expect(exercise).to_have_count(0)
    expect(panel.get_by_text("R1", exact=True)).to_have_count(2)
    expect(save).to_have_count(0)
    expect(options).to_have_count(0)
    assert "$" not in panel.inner_text() and "%" not in panel.inner_text()
    quickstart(page, True, statement="conflict")
    expect(panel).to_contain_text("exit 2")
    panel.get_by_role("button", name="Restore matched IDs").press("Enter")
    expect(options.nth(1)).to_be_checked()
    panel.get_by_role("button", name="Remove February’s file").press("Enter")
    restore = panel.get_by_role("button", name="Restore February’s file")
    expect(restore).to_be_focused()
    expect(exercise).to_have_count(0)
    grid = panel.get_by_role("table", name="Monthly files")
    expect(grid.get_by_role("row", name="February Present Missing")).to_be_visible()
    expect(options).to_have_count(0)
    expect(save).to_have_count(0)
    assert "$" not in panel.inner_text() and "%" not in panel.inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    quickstart(page, True, statement="missing")
    expect(panel).to_contain_text("receipt_input · exit 2")
    restore.press("Enter")
    expect(options.nth(1)).to_be_checked()
    expect(details).to_contain_text("−$6.00")
    expect(save).to_be_visible()
    expect(panel).to_contain_text("exit 0")
    panel.locator("details summary").first.press("Enter")
    expect(panel).to_contain_text("Multiply the growth factors")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def forecast_lab(page, javascript):
    visit(page, "/tools/forecast-lab")
    timing = page.locator("#timing")
    expect(timing).to_contain_text("−$6.08")
    expect(timing.locator("tbody tr:last-child")).to_contain_text("+$6.60+$0.52")
    if javascript:
        page.get_by_role("link", name="Test response time").press("Enter")
        expect(timing.get_by_role("heading")).to_be_in_viewport()
        delay = timing.get_by_role("slider", name="Response time")
        delay.press("ArrowLeft")
        expect(timing).to_contain_text("caught the first quote")
        expect(timing.locator("strong[data-loss]")).to_have_text("$0.00")
        delay.press("ArrowRight")
        expect(timing).to_contain_text("−$6.08")
        timing.get_by_role("slider", name="Cost per request").fill("14")
        expect(timing.locator("tbody tr:last-child td:last-child")).to_have_text("$0.00")
        timing.get_by_role("button", name="3,001 ms").press("Enter")
        expect(timing).to_contain_text("Unscored")
        expect(timing).to_contain_text("−$0.56")
        delay.press("End")
        expect(timing).to_contain_text("unanswered")
        timing.locator("summary").press("Enter")
        expect(timing.locator("pre")).to_contain_text("--requests ../timing.jsonl --compare-requests")
        with page.expect_download() as result:
            timing.get_by_role("button", name="Save timing.jsonl").press("Enter")
        assert result.value.suggested_filename == "timing.jsonl"
        log = [json.loads(row) for row in result.value.path().read_bytes().splitlines()]
        assert len(log) == 4
        assert all(r["cost_microusd"] == 140000 and r["available_at"] is None for r in log)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    else:
        expect(timing.locator("input").first).to_be_hidden()
    sample = page.get_by_role("region", name="Compare forecast errors")
    weights = sample.get_by_role("radio")
    items = sample.locator("[aria-live=polite]")
    expect(items).to_contain_text("Model beats price")
    expect(items).to_contain_text("0.15667")
    expect(items).to_contain_text("+0.09333")
    download = sample.get_by_role("button", name="Save sample JSON")
    if not javascript:
        assert "0.29000" in sample.locator("noscript p").inner_text()
        expect(download).to_have_count(0)
        expect(weights).to_have_count(0)
        sample.locator("summary").first.press("Enter")
        expect(sample.get_by_text("0.29000", exact=False).first).to_be_visible()
        return

    def saved():
        with page.expect_download() as pending:
            download.press("Enter")
        result = pending.value
        assert result.suggested_filename == "kalshibot-forecast-example.json"
        data = json.loads(result.path().read_bytes())
        assert data["source"] == "fictional"
        return data["rows"]

    rows = saved()
    assert [i["event_ticker"] for i in rows] == ["FERRY"] * 5 + ["TRAIN"]
    assert all(i["est_prob"] == 0.70 and i["price"] == 0.5 for i in rows)
    height = sample.bounding_box()["height"]
    weights.first.press("ArrowRight")
    expect(weights.last).to_be_checked()
    expect(items).to_contain_text("Price beats model")
    expect(items).to_contain_text("−0.04000")
    assert saved() == rows
    ferry = sample.get_by_role("slider", name="Ferry fills")
    ferry.press("End")
    expect(sample).to_contain_text("10 fills")
    expect(items).to_contain_text("−0.04000")
    prob = sample.get_by_role("slider", name="Model forecast for both")
    prob.fill("50")
    expect(items).to_contain_text("Scores are tied")
    prob.press("ArrowRight")
    expect(items).to_contain_text("−0.00010")
    gap = sample.get_by_role("checkbox")
    gap.check()
    expect(items).to_contain_text("Event score withheld")
    assert "Model gain" not in items.inner_text()
    assert abs(sample.bounding_box()["height"] - height) <= 1
    incomplete = saved()
    assert len(incomplete) == 10 and "event_ticker" not in incomplete[-1]
    assert all(i["est_prob"] == 0.51 for i in incomplete)
    assert [i["won"] for i in incomplete] == [True] * 9 + [False]
    sample.locator("summary").last.press("Enter")
    expect(sample).to_contain_text("brier_gain_per_event of None")
    weights.last.press("ArrowLeft")
    expect(items).to_contain_text("+0.00790")
    page.emulate_media(media="print")
    try:
        printed = sample.get_by_label("Printed forecast settings")
        expect(printed).to_be_visible()
        for phrase in ("51% YES", "Per fill", "+0.00790", "Withheld"):
            expect(printed).to_contain_text(phrase)
        expect(download).to_be_hidden()
    finally:
        page.emulate_media(media="screen")
    sample.get_by_role("button", name="Reset").press("Enter")
    expect(gap).not_to_be_checked()
    expect(sample).to_contain_text("brier_gain_per_event of -0.04000")
    expect(items).to_contain_text("+0.09333")
    assert saved() == rows
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def win_rate(page, javascript):
    visit(page, "/tools/win-rate-lab")
    sample = page.get_by_label("Ten fictional trades")
    expect(sample).to_contain_text("-$3.12")
    if javascript:
        page.get_by_role("button", name="12×", exact=True).press("Enter")
        expect(sample).to_contain_text("+$0.21")
        page.locator("#loss-size").press("ArrowRight")
        expect(sample).to_contain_text("-$0.20")
        page.get_by_role("button", name="Direct", exact=True).click()
        expect(sample).to_contain_text("-$0.1696")
        page.get_by_role("button", name="3 events").click()
        expect(page.get_by_text("-$1.9192", exact=True)).to_be_visible()
    else:
        expect(page.locator("#loss-size")).to_be_hidden()
    # A worksheet must include the selected assumptions and all receipts,
    # even when printed from a phone with the disclosure still closed.
    page.emulate_media(media="print")
    try:
        expect(page.locator("#paper-ledger")).to_be_hidden()
        summary = page.get_by_label("Printed assumptions")
        expect(summary).to_be_visible()
        expect(summary).to_contain_text(
            "13 contracts · Taker · Direct · 3 winning events"
            if javascript
            else "20 contracts · Taker · Whole cent · 9 winning events"
        )
        expect(page.locator("main tbody tr").last).to_be_visible()
        expect(page.locator("main tfoot")).to_contain_text(
            "$8.80" if javascript else "$11.60"
        )
        expect(page.locator(".skip-link")).to_be_hidden()
    finally:
        page.emulate_media(media="screen")
    expect(page.locator("main tbody tr").last).to_be_hidden()
    page.get_by_text("View all 10 trades", exact=True).press("Enter")
    expect(page.locator("main table tbody tr")).to_have_count(10)
    link = page.get_by_role("link", name="Save CSV")
    data = unquote(link.get_attribute("href")).split(",", 1)[1].splitlines()
    if page.url.startswith("file:"):
        with page.expect_download() as event:
            link.click()
        download = event.value
        assert download.suggested_filename == "kalshibot-fictional-trades.csv"
        assert download.path().read_text(encoding="utf-8").splitlines() == data
    assert len(data) == 11 and data[-1].endswith(
        ",-0.1696" if javascript else ",-3.1200"
    )
    ledger = page.locator("#paper-ledger")
    ledger.get_by_text("Check the answer", exact=True).press("Enter")
    expect(ledger.get_by_text("Estimated fees of", exact=False)).to_be_visible()
    ledger.get_by_text("Recreate the ledger in Python", exact=True).press("Enter")
    quickstart(page, javascript, paper=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    save = ledger.get_by_role("link", name="Save HTML")
    if page.url.startswith("file:"):
        expect(save).to_have_count(0)
    else:
        with page.expect_download() as pending:
            save.click()
        download = pending.value
        assert download.suggested_filename == "paper-ledger.html"
        assert download.path().read_bytes() == (PUBLIC / "paper-ledger.html").read_bytes()
    ledger.get_by_role("link", name="Open the ledger").click()
    expect(page.get_by_text("Fictional example", exact=True)).to_be_visible()
    expect(page.locator(".value")).to_have_text("−$0.08")
    expect(page.locator("#history tbody tr")).to_have_count(10)
    push = page.get_by_text("What share of the seats will be full?", exact=True)
    push.press("Enter")
    expect(page.get_by_text("DEMO-07", exact=True)).to_be_visible()
    expect(page.get_by_text("$0.43 − $0.43 − $0.02 = −$0.02", exact=False)).to_be_visible()
    page.get_by_text("Will the lantern festival start early?", exact=True).press("Enter")
    expect(page.get_by_text("NO pays $1.00", exact=False)).to_be_visible()
    expect(page.get_by_text("$1.00 − $0.62 − $0.02 = $0.36", exact=False)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.emulate_media(media="print")
    try:
        expect(page.locator("#history")).to_be_hidden()
        expect(page.locator(".value")).to_be_visible()
    finally:
        page.emulate_media(media="screen")


def billing(page, javascript):
    panel = page.get_by_role("region", name="Fictional billing exercise")
    expect(panel.locator("h3")).to_have_text("Local totals")
    expect(panel.get_by_role("table")).to_contain_text("306")
    status = panel.locator("div[role=status]").first
    expect(status).to_contain_text("+$0.042")
    button = panel.get_by_role("button", name="Check request IDs")
    if javascript:
        button.press("Enter")
        expect(panel.locator("h3")).to_be_focused()
        expect(status).to_contain_text("304 of 306 matched")
        expect(panel.locator("tbody tr")).to_have_count(6)
        expect(panel.locator("tbody tr").first).to_contain_text("Timeout")
        expect(panel.locator("[data-issue=true]")).to_have_count(2)
        expect(panel.locator("tbody tr").last).to_contain_text("Missing")
        panel.get_by_role("button", name="See correction").press("Space")
        expect(status).to_contain_text("306 of 306 matched")
        expect(status).to_contain_text("$2.142")
        expect(panel.locator("[data-issue=true]")).to_have_count(0)
        panel.get_by_role("button", name="Back").click()
        expect(status).to_contain_text("304 of 306 matched")
        panel.get_by_role("button", name="See correction").click()
        panel.get_by_role("button", name="Start over").press("Enter")
        expect(button).to_be_visible()
    else:
        expect(button).to_be_hidden()
        assert "Worked answer." in panel.inner_text()
    panel.locator("details > summary").first.press("Enter")
    quickstart(page, javascript, costs=True)
    page.emulate_media(media="print")
    try:
        expect(panel.get_by_text("Worked answer.", exact=True)).to_be_visible()
        expect(button).to_be_hidden()
    finally:
        page.emulate_media(media="screen")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def reading(page, javascript):
    visit(page, "/guide")
    data = page.locator('main script[type="application/ld+json"]').first
    guide = json.loads(data.text_content())
    assert "offers" not in guide, "Build the free preview first"
    page.get_by_text("Hold it", exact=True).press("Enter")
    expect(page.get_by_text("Correct.", exact=True)).to_be_visible()
    page.get_by_role("link", name="Recreate it in the planner").click()
    page.wait_for_url("**/guide/sample#last-call")
    if javascript:
        expect(page.locator("#per-day")).to_have_text("$2.002")
        page.locator("#extraPercent").press("ArrowLeft")
        expect(page.locator("#per-day")).to_have_text("$1.988")
    else:
        # inner_text reads the user-visible fallback inside noscript.
        assert "$1.988" in page.locator("#last-call").inner_text()
        expect(page.locator("#extraPercent")).to_be_hidden()
    entry = page.locator('footer a[href$="/guide/sample#bill"]')
    entry.press("Enter")
    page.wait_for_url("**/guide/sample#bill")
    expect(page.locator("#bill")).to_be_in_viewport()
    billing(page, javascript)

    visit(page, "/reference/kalshi-fields")
    fields = page.locator("main section section dd code")
    if javascript:
        search = page.get_by_role("searchbox")
        search.fill("fee_cost")
        expect(fields).to_have_count(1)
        expect(fields).to_have_text("fee_cost")
        expect(page.locator("main section section dt")).to_have_text("USD")
        search.press("Escape")
    expect(fields).to_have_count(76)


def portable_lessons(page, index):
    """Follow local links in the extracted copy and complete the shared account case."""
    base = index.parent / "lessons"

    def open_lesson(name):
        visit(page, "/")
        link = page.locator(f'a[href="./lessons/{name}.html"]:not([download])').last
        expect(link).to_have_count(1)
        expect(page.locator('a[download][href^="./lessons/"]')).to_have_count(0)
        link.click()
        expect(page).to_have_url((base / (name + ".html")).as_uri())
        expect(page.locator("h1").first).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    open_lesson("investigation")
    page.locator('[data-pick="all"]').click()
    expect(page.locator("#next")).to_be_hidden()
    page.locator('[data-pick="hold"]').click()
    page.locator("#next").click()
    page.locator('[data-pick="recover"]').click()
    page.locator("#finish").click()
    expect(page.locator("#matched")).to_contain_text("$")
    expect(page.locator("#scene2")).to_contain_text("A profit hid a loss.")

    open_lesson("book-lab")
    expect(page.locator("#filled")).to_have_text("6.50")
    page.locator("#compare").click()
    expect(page.locator("#filled")).to_have_text("10.00")

    open_lesson("order-effects")
    page.locator("#less").click()
    expect(page.locator("#filledCount")).to_have_text("7.99")

    open_lesson("setup")
    page.get_by_text("Check failed", exact=True).click()
    expect(page.locator('input[name="scenario"][value="failed"]')).to_be_checked()

    open_lesson("start")
    page.locator('[data-case="2"]').click()
    expect(page.locator('[data-case="2"]')).to_have_attribute("aria-current", "step")

    open_lesson("playbook")
    page.get_by_role("link", name="Free chapter").click()
    expect(page.locator("#content")).to_have_attribute("data-route", "/guide/sample")
    expect(page.locator("#per-day")).to_have_text("$1.68")
    page.go_back()
    expect(page).to_have_url((base / "playbook.html").as_uri())


def portable_no_script(page, index):
    # Playwright's text selector excludes noscript even when a browser renders it.
    assert "Turn on JavaScript" in page.locator("body").inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    answers = {
        "See the math": "-$0.20",
        "Can a bill match and still be wrong?": "Only 304 calls match",
        "Did the order get through?": "Both journal entries say pending",
        "Why compare two journals?": "review the missing request",
        "Did the model beat the price?": "Six fills gave us only two outcomes",
        "What did the account earn?": "a $3.65 loss",
        "Why did drawdown change?": "from 5.54% to 6.44%",
        "Can the bot pay for AI?": "a $6.65 loss",
    }
    for panel in page.locator("noscript details").all():
        button = panel.locator("summary")
        answer = answers.pop(button.inner_text().strip())
        button.press("Enter")
        assert answer in panel.inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not answers
    expect(page.locator("noscript dd").last).to_be_visible()
    expect(page.locator('noscript a[href="./lessons/paper-ledger.html"]')).to_be_visible()
    page.locator('noscript a[href="./lessons/playbook.html"]').click()
    expect(page.locator("h1")).to_contain_text("Operator’s Playbook")
    page.get_by_role("link", name="offline setup guide").click()
    expect(page.locator("h1")).to_contain_text("Get the demo running")
    expect(page).to_have_url((index.parent / "lessons/setup.html").as_uri())


def finder(page):
    """Select a fixed suggestion on two reference pages without sharing a query."""
    background_routes = []

    def count_prefetch(request):
        if request.headers.get("next-router-segment-prefetch"):
            background_routes.append(urlsplit(request.url).path)

    page.on("request", count_prefetch)
    visit(page, "/")
    page.remove_listener("request", count_prefetch)
    assert not background_routes, background_routes
    button = page.get_by_role("button", name="Search KalshiBot")
    expect(button).to_be_enabled()
    button.press("Control+k")
    box = page.get_by_role("dialog", name="Search KalshiBot")
    field = box.get_by_role("textbox")
    expect(field).to_be_focused()
    expect(box.get_by_role("link")).to_have_count(5)
    field.fill("PRIVATE-MARKER")
    expect(box).to_contain_text("No matches")
    expect(box.get_by_role("link")).to_have_count(0)
    box.get_by_role("button", name="fees", exact=True).click()
    expect(field).to_have_value("fees")
    expect(field).to_be_focused()
    field.press("Escape")
    expect(box).to_be_hidden()
    expect(button).to_be_focused()
    button.click()
    expect(field).to_have_value("")
    field.fill("receipt_overlap")
    # A native close event from the last opening can arrive after re-entry.
    box.dispatch_event("close")
    expect(field).to_have_value("receipt_overlap")
    expect(box).to_contain_text("same request")
    field.press("ArrowDown")
    expect(box.get_by_role("link").first).to_be_focused()
    page.keyboard.press("Enter")
    expect(box).to_be_hidden()
    warning = page.get_by_role("combobox", name="Warning code")
    expect(warning).to_have_value("receipt_overlap")
    expect(page.locator("#codes")).to_be_in_viewport()
    assert page.url.endswith("/reference/checkup#codes")
    button.press("Meta+k")
    field.fill("snapshot_changed")
    field.press("Enter")
    expect(warning).to_have_value("snapshot_changed")
    assert page.url.endswith("/reference/checkup#codes")

    button.click()
    field.fill("exit-f")
    codes = box.get_by_role("link")
    expect(codes).to_have_count(2)
    expect(codes.nth(0)).to_contain_text("exit_fee")
    expect(codes.nth(1)).to_contain_text("exit_fills")
    codes.nth(1).click()
    expect(warning).to_have_value("exit_fills")
    assert page.url.endswith("/reference/checkup#codes")

    button.click()
    field.fill("balance")
    expect(box.get_by_role("link")).to_have_count(2)
    box.get_by_role("link", name=re.compile("Balance · Cents")).click()
    term = page.get_by_role("searchbox", name="Search field names, units or endpoints")
    expect(term).to_have_value("balance")
    assert page.url.endswith("/reference/kalshi-fields#fields")
    expect(term).to_be_in_viewport()
    # Host and browser text editing shortcuts should win inside editable fields.
    term.focus()
    term.press("Control+k")
    expect(box).to_be_hidden()
    page.get_by_role("button", name=re.compile("^Market")).first.click()
    button.click()
    field.fill("client_order_id")
    field.press("Enter")
    expect(term).to_have_value("client_order_id")
    expect(page.locator("main")).to_contain_text("1 field in 1 endpoint")
    assert page.url.endswith("/reference/kalshi-fields#fields")

    button.click()
    field.fill("yes_bid")
    expect(codes).to_have_count(2)
    expect(codes.nth(0)).to_contain_text("yes_bid_dollars")
    expect(codes.nth(1)).to_contain_text("yes_bid_size_fp")
    field.press("ArrowUp")
    expect(codes.nth(1)).to_be_focused()
    page.keyboard.press("Enter")
    expect(term).to_have_value("yes_bid_size_fp")
    expect(page.locator("main")).to_contain_text("1 field in 1 endpoint")
    assert page.url.endswith("/reference/kalshi-fields#fields")

    button.click()
    field.fill("order timeout")
    field.press("Enter")
    expect(page.locator("#journal")).to_be_in_viewport()
    assert page.url.endswith("/reference/checkup#journal")
    # Follow an actual result from another route, then reopen the same URL.
    comparison = page.locator("#compare-seeds")
    for term in ("median", "simulation report"):
        button.click()
        field.fill(term)
        field.press("Enter")
        expect(comparison.get_by_role("radio", name="All 6 seeds")).to_be_visible()
        expect(comparison.locator("summary")).to_be_in_viewport()
        assert page.url.endswith("/replay#compare-seeds")
        comparison.locator("summary").press("Enter")
        expect(comparison.get_by_role("table").first).to_be_hidden()
    for term in ("add AI costs", "replay costs"):
        button.click()
        field.fill(term)
        field.press("Enter")
        bill = page.locator("#ai-costs")
        expect(bill.get_by_role("slider")).to_be_visible()
        expect(bill.locator(":scope > summary")).to_be_in_viewport()
        assert page.url.endswith("/replay#ai-costs")
        bill.locator(":scope > summary").press("Enter")
        expect(bill.get_by_role("slider")).to_be_hidden()
    assert page.evaluate("localStorage.length + sessionStorage.length") == 0
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def contribute(page, javascript):
    """Compare each prediction, the displayed source and the downloaded file."""
    visit(page, "/contribute")
    save = page.get_by_role("button", name="Save Python test")
    source = page.locator("main details pre")
    page.get_by_text("Inspect the Python file").click()
    expect(source).to_contain_text("class BookReplyTest")
    if not javascript:
        expect(save).to_be_disabled()
        return

    choices = page.get_by_role("radio")
    use = page.get_by_role("button", name="Use the bids")
    reject = page.get_by_role("button", name="Reject the reply")
    status = page.get_by_role("status")
    expect(choices).to_have_count(4)
    for i in range(4):
        expect(choices.nth(i)).to_be_checked()
        (use if i == 1 else reject).click()
        expect(status).to_contain_text("Correct.")
        expect(page.get_by_text(f"{i + 1} of 4 reviewed")).to_be_visible()
        if i < 3:
            page.get_by_role("button", name="Next reply").click()
    with page.expect_download() as event:
        save.click()
    download = event.value
    assert download.suggested_filename == "test_book_reply.py"
    assert download.path().read_bytes() == source.text_content().encode()
    page.get_by_role("button", name="Start over").click()
    expect(page.get_by_text("0 of 4 reviewed")).to_be_visible()
    choices.first.press("ArrowRight")
    expect(choices.nth(1)).to_be_checked()
    reject.press("Enter")
    expect(status).to_contain_text("These bids pass.")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def inspect(browser, width, javascript=True, index=None, handler=local_response):
    context = browser.new_context(
        viewport={"width": width, "height": 900},
        java_script_enabled=javascript,
        reduced_motion="reduce",
        service_workers="block",
        proxy={"server": "http://127.0.0.1:1"},
    )
    try:
        errors = []
        if index:

            def audit_request(request):
                if urlsplit(request.url).scheme not in {"file", "data"}:
                    errors.append("unexpected network request")

            context.on("request", audit_request)
        else:
            context.route("**/*", handler)

            def require_local(request):
                if urlsplit(request.url).scheme in ("http", "https") and not request.url.startswith(ORIGIN + "/"):
                    errors.append("external web request")

            context.on("request", require_local)

        def no_search_input(request):
            if any(token in request.url for token in (
                "PRIVATE-MARKER", "snapshot_changed", "receipt_overlap", "client_order_id"
            )):
                errors.append("search text in request")

        context.on("request", no_search_input)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(f"browser exception ({error.name})"))
        page.set_default_timeout(6500)
        if index:
            page.on(
                "console",
                lambda msg: errors.append("browser console error")
                if msg.type == "error"
                else None,
            )
            page.goto(index.as_uri(), wait_until="load")
            if javascript:
                early_keyboard_input(page)
            if not javascript:
                portable_no_script(page, index)
                assert not errors, errors
                return
        strategy_builder(page, javascript)
        if javascript:
            finder(page)
            replay(page)
            return_to_bill(page)
            if width == 1366:
                page.set_viewport_size({"width": 768, "height": 828})
                return_to_bill(page, direct=False)
                page.set_viewport_size({"width": width, "height": 900})
            return_to_tools(page)
            calculators(page)
            starter(page)
            lab(page)
            server_access(page)
            skip_to_content(page)
        else:
            skip_to_content(page)
            visit(page, "/replay")
            replay_costs(page, False)
            panel = page.locator("#compare-seeds")
            panel.locator("summary").press("Enter")
            expect(panel.get_by_role("table", name="Comparison summary")).to_contain_text("-$310.42")
            expect(panel.get_by_role("table", name="Net result by seed")).to_contain_text("+$4,754.01")
            expect(panel.get_by_role("button").first).to_be_disabled()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            quickstart(page, False, seed=6)
            starter(page, False)
            visit(page, "/tools/kalshi-fee-calculator")
            expect(page.get_by_label("Price per contract", exact=True)).to_be_disabled()
            expect(page.locator("#fill-count")).to_be_disabled()
            expect(page.locator("#split-fills")).to_contain_text("$0.03 more")
            page.locator("#fill-example > summary").press("Enter")
            quickstart(page, False, fills=True)
            visit(page, "/lab")
            quickstart(page, False)
            server_access(page)
        # This statistic must be useful with third-party traffic blocked and JS off.
        visit(page, "/")
        recorded = json.loads((ROOT / "lib/github.json").read_text(encoding="utf-8"))
        stamp = page.locator("#community time")
        expect(stamp).to_be_visible()
        expect(stamp).to_have_attribute("datetime", recorded["asOf"])
        expect(page.locator("#community")).to_contain_text(
            f"{recorded['stars']:,} stars · {recorded['forks']:,} forks"
        )
        if width >= 900:
            expect(page.locator("header a[title]").first).to_have_accessible_name(
                re.compile(f"GitHub, {recorded['stars']:,} stars on ")
            )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        contribute(page, javascript)
        checkup(page, javascript)
        recovery(page, javascript)
        restart(page, javascript)
        compare_journals(page, javascript)
        statement(page, javascript)
        revisions(page, javascript)
        forecast_lab(page, javascript)
        win_rate(page, javascript)
        reading(page, javascript)
        if index:
            portable_lessons(page, index)
        assert page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert not errors, errors
    finally:
        context.close()


@contextmanager
def preview(portable):
    if not portable:
        config = json.loads((BUILD / "required-server-files.json").read_text())["config"]
        if config.get("output") != "export":
            yield None, local_response
            return
        # An exported app loads .txt assets for client navigation. A server
        # response here forces a reload and loses in-memory search selections.
        tools = runpy.run_path(str(ROOT / "scripts/static-output.py"))
        with TemporaryDirectory(prefix="Static preview ") as temp:
            output = Path(temp) / "output"
            tools["package"](ROOT / "out", output)
            resolve = tools["preview_routes"](output)

            def static_response(route, request):
                url = urlsplit(request.url)
                if request.method != "GET" or url.scheme + "://" + url.netloc != ORIGIN:
                    return route.abort()
                file, status, headers = resolve(unquote(url.path))
                mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                if mime.startswith("text/"):
                    mime += "; charset=utf-8"
                route.fulfill(path=file, status=status, headers=headers, content_type=mime)

            yield None, static_response
        return
    # Only open the archive that has just been built by this checkout.
    packer = runpy.run_path(str(ROOT / "scripts/pack-offline.py"))
    data = packer["package"]()
    with TemporaryDirectory(prefix="Fictional kit # ") as temp:
        with ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(temp)
        yield Path(temp).resolve() / "KalshiBot/index.html", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Also test WebKit and Firefox"
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Build and exercise a freshly extracted ZIP",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep assertions enabled")
    if not args.portable and not (APP / "index.html").is_file():
        parser.error("First run npm run build -- --webpack with checkout disabled")
    engines = ["chromium", "webkit", "firefox"] if args.all else ["chromium"]
    with preview(args.portable) as (index, handler), sync_playwright() as api:
        for name in engines:
            browser = getattr(api, name).launch()
            try:
                for width, js in [(1366, True), (390, True), (320, True), (320, False)]:
                    inspect(browser, width, js, index, handler)
                    print(f"{name} | {width}px | JS {js} | passed", flush=True)
            finally:
                browser.close()


if __name__ == "__main__":
    main()
