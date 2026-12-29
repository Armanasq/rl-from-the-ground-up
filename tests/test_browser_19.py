"""The interactive parts of chapter 19. Expected numbers are worked out by hand, except the share of the best player, which validate.py checks."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("19-rainbow")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def slide(part, name, value):
    part.get_by_label(name).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input', {bubbles: true})); }", str(value))


def test_catch(page):
    game = part(page, "Catch the balls")
    where = lambda: [int(v) for v in re.search(r"Paddle in column (\d), balls in row (\d), column (\d) and row (\d), column (\d)", game.inner_text()).groups()]
    for key, change in (("Left", -1), ("Right", 1), ("Stay", 0)):
        before = where()
        game.get_by_text(key, exact=True).click()
        after = where()
        assert after[0] == min(9, max(0, before[0] + change))
        assert (after[3] - after[1]) == 5                                  # always five rows apart
    before = where()
    game.get_by_text("Stay", exact=True).focus()
    page.keyboard.press("ArrowLeft")
    assert where()[0] == max(0, before[0] - 1)
    share = lambda: [int(v) for v in re.search(r"(\d+) of (\d+) balls caught", game.inner_text()).groups()]
    for name, right in (("100 moves of the best player", 0.847), ("100 moves at random", 0.10)):
        game.get_by_text("Start again").click()
        for _ in range(20):
            game.get_by_text(name).click()
        caught, balls = share()
        assert balls == 400 and abs(caught / balls - right) < 0.08         # more than four standard errors
    assert "catches 84.7\u202f%" in game.inner_text()


def test_filters(page):
    game = part(page, "Slide a filter")                                    # balls at (2, 2) and (7, 6) before, at (3, 3) and (8, 5) now
    said = game.locator(".big")
    assert said.inner_text() == "Answer at row 2, column 2: 1."
    assert "Picture before 1, picture now 1, constant −1, sum 1." in game.inner_text()
    assert "The filter answers at row 2, column 2 (1)." in game.inner_text()
    slide(game, "Row", 7)
    slide(game, "Column", 4)
    assert "Picture before 0, picture now 1, constant −1, sum 0." in game.inner_text()
    game.get_by_text("Ball that moves left").click()
    assert said.inner_text() == "Answer at row 7, column 4: 1."
    assert "The filter answers at row 7, column 4 (1)." in game.inner_text()
    game.get_by_text("Any ball").click()
    assert "The filter answers at row 2, column 2 (1) and at row 7, column 4 (1)." in game.inner_text()


def test_news(page):
    game = part(page, "How fast the news")
    said, copy = game.locator(".big"), game.get_by_text("Learn, then copy")
    copy.click()
    assert said.inner_text() == "After 1 copy, 1 of 9 rows know about the reward."
    for _ in range(8):
        copy.click()
    assert said.inner_text() == "After 9 copies, 9 of 9 rows know about the reward." and "All values are right." in game.inner_text()
    slide(game, "Moves in the target", 3)
    game.get_by_text("Half of the recordings").click()
    for _ in range(3):
        copy.click()
    # 0.95^8/2, 0.95^7/2, 0.95^6, 0.95^5/2, 0.95^4/2, 0.95^3, ...
    assert "Values from row 0 to row 8: 0.33, 0.35, 0.74, 0.39, 0.41, 0.86, 0.9, 0.95, 1." in game.inner_text()
    assert "4 values too low" in game.inner_text()
    slide(game, "Moves in the target", 1)
    for _ in range(9):
        copy.click()
    assert "All values are right." in game.inner_text()                    # one step asks for the best action, whatever was recorded
