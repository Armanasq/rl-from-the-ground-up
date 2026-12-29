"""The browser that the tests of the interactive parts share. browser("09-errors") opens the rendered page of a chapter, once per run.

It needs `quarto render` first, and playwright. The browser is Chrome; ENGINE=webkit or ENGINE=firefox takes another one,
after `playwright install` has fetched it.
"""
import functools
import http.server
import os
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "_book"
PARTS = {p.parent.name: p.read_text(encoding="utf-8").count("\n```{ojs}") for p in sorted(ROOT.glob("chapters/*/index.qmd"))}       # one interactive part per ojs block


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="session")
def browser():
    sync = pytest.importorskip("playwright.sync_api")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(BOOK)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync.sync_playwright() as p:
        engine = os.environ.get("ENGINE")
        browser = getattr(p, engine).launch() if engine else p.chromium.launch(channel="chrome")

        def visit(name):
            if not (BOOK / f"chapters/{name}/index.html").exists():
                pytest.skip("run `quarto render` first")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.problems = []
            page.on("pageerror", lambda e: page.problems.append(str(e)))
            page.on("console", lambda m: page.problems.append(f"{m.text} {m.location['url']}") if m.type == "error" and not m.location["url"].endswith("favicon.ico") else None)
            page.goto(f"http://127.0.0.1:{server.server_port}/chapters/{name}/index.html")
            page.wait_for_function(f"document.querySelectorAll('.gridworld').length === {PARTS[name]}", timeout=30000)
            return page

        yield functools.lru_cache(None)(visit)
        browser.close()
    server.shutdown()
    server.server_close()
