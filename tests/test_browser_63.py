"""The interactive parts of chapter 63. Expected numbers are worked out by hand from the rules in the text."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("63-curiosity")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_lock(page):
    game = part(page, "Game: a lock")
    buttons = [game.get_by_role("button", name=f"button {i}") for i in (1, 2)]
    code = game.evaluate("e => e.code")
    buttons[1 - code[0]].click()
    assert "Wrong button. You stay at door 1." in game.inner_text()
    buttons[code[0]].click(), buttons[code[1]].click(), buttons[1 - code[2]].click()
    assert "Wrong button at door 3. You are back at door 1." in game.inner_text() and "4 presses so far" in game.inner_text()
    game.get_by_text("Show my notes").click()
    cells = [[int(x) for x in row.inner_text().split("\t")[1:]] for row in game.locator("tbody tr").all()]
    assert cells[code[0]][0] == 1 and cells[1 - code[0]][0] == 1 and cells[code[1]][1] == 1 and cells[1 - code[2]][2] == 1 and sum(map(sum, cells)) == 4
    for right in code:
        buttons[right].click()
    assert "All 8 doors are open after 12 presses." in game.inner_text() and buttons[0].is_disabled()
    game.get_by_text("New lock").click()
    assert "0 presses so far." in game.inner_text() and "Your finished locks: 12 presses." in game.inner_text()
    game.get_by_text("Let 100 robots").click()
    mean = int(re.search(r"They needed (\d+) presses", game.inner_text()).group(1))
    assert abs(mean - 510) < 260                                               # 2^9 - 2, five standard errors


def test_television(page):
    game = part(page, "A curious robot")
    reward, tv = game.locator("select").all()

    def after_4000(kind, screen):
        reward.select_option(kind), tv.select_option(screen)
        assert "The robot starts in the upper left room" in game.inner_text()
        game.get_by_role("button", name="2000 steps").click(), game.get_by_role("button", name="2000 steps").click()
        assert "After 4000 steps. Of the last 1000" in game.inner_text()
        bonus = re.search(r"Its bonus there was ([\d.]+) on average", game.inner_text())
        return game.evaluate("e => e.share"), bonus and float(bonus.group(1))

    share, bonus = after_4000("error", "on")                                   # 16 dots x 1/4 = 4, a little more while the average is learned
    assert share > 0.85 and 3.95 < bonus < 4.2
    share, bonus = after_4000("picture", "on")                                 # almost all of the 65536 pictures are new, so 1 / sqrt(1)
    assert share > 0.85 and 0.95 < bonus <= 1
    for kind, screen in (("room", "on"), ("error", "off"), ("picture", "off")):
        assert after_4000(kind, screen)[0] < 0.15                              # 1 / 36 without a favourite
    game.get_by_text("Start again").click()
    game.get_by_text("One step", exact=True).click()
    assert "After 1 step. Of the last 1, 0 % were" in game.inner_text()
