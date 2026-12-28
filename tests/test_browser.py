"""The interactive parts of the rendered pages. Needs `quarto render` first and playwright; skipped without them.

The expected numbers are the ones done by hand in the text, not read from the page's own code.
"""
import functools
import http.server
import threading
from pathlib import Path

import pytest

sync = pytest.importorskip("playwright.sync_api")
BOOK = Path(__file__).resolve().parents[1] / "_book"
PAGE = "chapters/00-the-problem/index.html"
if not (BOOK / PAGE).exists():
    pytest.skip("run `quarto render` first", allow_module_level=True)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def page():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(BOOK)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync.sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        page.on("console", lambda m: page.problems.append(m.text) if m.type == "error" and not m.location["url"].endswith("favicon.ico") else None)
        page.goto(f"http://127.0.0.1:{server.server_port}/{PAGE}")
        page.wait_for_function("document.querySelectorAll('.gridworld').length === 4", timeout=30000)
        yield page
        browser.close()
    server.shutdown()
    server.server_close()


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_blind_game(page):
    game = part(page, "Game")
    sign = {v: k for k, v in game.evaluate("e => e.meaning").items()}
    assert sorted(sign) == ["down", "left", "right", "up"]
    press = lambda route: [game.get_by_text(sign[move], exact=True).first.click() for move in route.split()]
    said = game.locator(".big[aria-live]")
    unknown = game.locator(".unknown:visible")
    assert unknown.count() == 11                                  # everything but room A
    press("up")
    assert "still in room A" in said.inner_text() and unknown.count() == 11
    press("right")
    assert "from room A to room B" in said.inner_text() and unknown.count() == 10
    press("down")                                                 # the dark cell shows itself when it is hit
    assert "still in room B" in said.inner_text() and unknown.count() == 9
    game.get_by_text("Start again").click()                       # an attempt can be left, and does not count
    assert "Finished attempts: none" in game.inner_text()
    for route, total in (("right right right", "+1"), ("down down right right right", "+6"), ("right right down right", "−13"), ("up right right right", "0")):
        press(route)
        assert f"total of {total}." in said.inner_text()
        assert game.get_by_text(sign["up"], exact=True).first.is_disabled()
        page.wait_for_timeout(450)                                # the robot glides for 0.35 s
        assert not game.evaluate("""e => { const r = e.querySelector('.robot').getBoundingClientRect();
            return [...e.querySelectorAll('svg text')].filter(t => t.checkVisibility({visibilityProperty: true})).some(t => { const b = t.getBoundingClientRect();
                return b.left < r.right && b.right > r.left && b.top + 3 < r.bottom && b.bottom - 3 > r.top; }); }"""), "the robot covers a label"
        game.get_by_text("Start again").click()
    assert "Finished attempts: +1, +6, −13, 0" in game.inner_text()
    assert unknown.count() == 0
    game.get_by_text("Show me the answer").click()
    assert f"{sign['up']} is up" in game.inner_text() and "5 moves and brings +6" in game.inner_text()
    press("right")                                                # the game goes on with the answer in view
    assert "from room A to room B" in said.inner_text()


def test_loop(page):
    loop = part(page, "The agent-environment loop")
    for _ in range(10):
        loop.get_by_text("Next message").click()
    text = loop.inner_text()
    assert "add up to +6" in text and "A₀ = down,  R₁ = −1,  S₁ = D" in text.replace("\xa0", " ") or "A₀ = down, R₁ = −1, S₁ = D" in " ".join(text.split())
    assert loop.get_by_text("Next message").is_disabled()


def test_policy_editor(page):
    editor = part(page, "Policy editor")
    assert "total +1." in editor.inner_text()

    def turn(room, times):
        cell = editor.locator(f"[aria-label^='Room {room},']")
        cell.focus()
        for _ in range(times):
            cell.press("Enter")
    turn("A", 1), turn("D", 2), turn("F", 1), turn("G", 2), turn("H", 1)      # down, down, right, right, right
    assert "A → D → F → G → H → charger, total +6." in editor.inner_text()
    turn("C", 1), turn("E", 1)                                                # down, down
    assert editor.locator("[aria-label='Room C, arrow down, total from here +8']").count() == 1
    turn("B", 2), turn("A", 3)                                                # A right, B left
    assert "never reaches an end. After 50 moves it has collected −50" in editor.inner_text()


def test_learner(page):
    player = part(page, "A recorded learner")
    slider = player.locator("input[type=range]")
    route = player.locator("polyline.path")
    assert "nothing is remembered" in player.inner_text() and not route.get_attribute("points")
    slider.fill("60")
    assert route.get_attribute("points")
    assert "leads to the charger" in player.inner_text()
    player.get_by_text("Never explores").click()
    slider.fill("60")
    assert "leads to the socket" in player.inner_text()
    player.get_by_text("Play", exact=True).click()
    page.wait_for_timeout(1200)
    player.get_by_text("Pause").click()
    assert 1 <= int(slider.input_value()) < 60


def test_page_is_clean(page):
    assert page.problems == []
    for width in (1440, 768, 390):
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"scrolls sideways at {width} px"
