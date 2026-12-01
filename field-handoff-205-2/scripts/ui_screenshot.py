#!/usr/bin/env python3
"""Optional end-to-end UI verification: drive the local SnowSection UI against
the GSB-205-2 library and save screenshots into annotated/."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:8428"
WS_ID = "983591d78cd649e7b6af6d9033f69e0d"


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1680, "height": 1050})
        page.goto(BASE + "/", wait_until="networkidle")
        page.select_option("#survey-select", WS_ID)
        page.wait_for_selector("#capture-list button", timeout=15000)
        # open the primary (Before transmitted) capture: first capture button
        page.click("#capture-list button:first-child")
        page.wait_for_selector("#capture-image", state="visible", timeout=15000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(ROOT / "annotated" / "workbench-ui-measure.png"), full_page=False)
        print("measure screenshot saved")

        page.click("#results-tab")
        page.wait_for_selector("#saved-list .finding-item, #saved-list button", timeout=15000)
        page.wait_for_timeout(800)
        # open the scale cross-check finding (first in list is newest = distance?
        # list order is created_at DESC; click the item whose text mentions scale)
        items = page.query_selector_all("#saved-list button")
        clicked = False
        for it in items:
            txt = (it.inner_text() or "")
            if "scale" in txt.lower() or "cross-check" in txt.lower():
                it.click(); clicked = True; break
        if not clicked and items:
            items[-1].click()
        page.wait_for_selector("#saved-detail:not([hidden])", timeout=15000)
        page.wait_for_selector("#saved-image", timeout=15000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(ROOT / "annotated" / "workbench-ui-findings.png"), full_page=False)
        print("findings screenshot saved")
        browser.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("UI screenshot skipped:", type(exc).__name__, exc, file=sys.stderr)
        sys.exit(2)
