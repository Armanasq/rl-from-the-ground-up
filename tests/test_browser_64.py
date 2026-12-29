"""The interactive parts of chapter 64. Expected numbers are worked out by hand from the formulas in the text."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("64-goals")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def move(box, value):
    box.evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", value)


def test_lamps(page):
    game = part(page, "Game: five buttons")
    buttons = [game.get_by_role("button", name=f"button {i}") for i in range(1, 6)]
    wire, lamps, goal = (game.evaluate(f"e => e.{name}") for name in ("wire", "lamps", "goal"))
    wrong = [i for i in range(5) if lamps[wire[i]] != goal[wire[i]]]
    for i in wrong:                                                            # one press for each lamp that differs
        buttons[i].click()
    assert "The pattern is there." in game.inner_text() and "1 run finished, pattern met in 1." in game.inner_text()
    game.get_by_text("What did this run teach?").click()
    pays = ", ".join(["−1"] * (len(wrong) - 1) + ["0"])
    assert f"For the wanted pattern the presses paid {pays}." in game.inner_text()
    game.get_by_text("Next run").click()
    for i in range(5):                                                         # at least two lamps differ, so one button alone never gives the goal
        buttons[0].click()
    game.get_by_text("What did this run teach?").click()
    assert "the pattern was not met" in game.inner_text() and "For the wanted pattern the presses paid −1, −1, −1, −1, −1." in game.inner_text()
    assert "the same presses paid 0, −1, 0, −1, 0." in game.inner_text()       # presses 1, 3 and 5 give the pattern of the end


def test_gamble(page):
    tester = part(page, "A gamble in hindsight")
    chance, steps, extra = tester.locator("input").all()
    assert "worth 0.7, and hindsight believes 0.921. The sure way is worth 0.9." in tester.inner_text()        # 0.7 x 5 / 3.8
    assert "takes the gamble, and that is wrong" in tester.inner_text()
    tester.get_by_text("Draw 5000 lessons").click()
    share = float(re.search(r"succeeded in ([\d.]+) %", tester.inner_text()).group(1))
    assert abs(share - 92.1) < 2.5
    move(extra, 0)
    assert "hindsight believes 0.7." in tester.inner_text() and "takes the sure way, and that is right" in tester.inner_text()
    move(chance, 100), move(extra, 10)
    assert "worth 1, and hindsight believes 1." in tester.inner_text() and "takes the gamble, and that is right" in tester.inner_text()
    move(chance, 50), move(steps, 3), move(extra, 3)                            # 0.5 x 4 / 2.5 = 0.8 against 0.81
    assert "believes 0.8. The sure way is worth 0.81." in tester.inner_text() and "takes the sure way" in tester.inner_text()


def test_far(page):
    tester = part(page, "A far goal")
    far, noise, via = tester.locator("input").all()
    said = tester.locator(".big")
    assert "38.9 % of the steps go the wrong way. With a subgoal after 7 steps it is 4.7 %." in said.inner_text()
    tester.get_by_text("Decide 2000 times").click()
    one, two = map(float, re.search(r"it was ([\d.]+) % and ([\d.]+) %", tester.inner_text()).groups())
    assert abs(one - 38.9) < 5.5 and abs(two - 4.7) < 2.5                      # five standard errors
    move(far, 100), move(via, 10)
    assert "44.4 % of the steps" in said.inner_text() and "14.7 %" in said.inner_text()
