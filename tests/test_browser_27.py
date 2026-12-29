"""The interactive parts of chapter 27. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_role("button", name=name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def number(text):
    return float(text.replace("−", "-"))


def find(pattern, node):
    return number(re.search(pattern, node.inner_text())[1])


def test_push(browser):
    game = part(browser("27-continuous"), "Game: keep the robot at the plate")
    total = 0
    for move in range(8):
        s = find(r"The robot is at (−?\d+(?:\.\d+)?)", game)
        push = round(-s / 2, 1)                                                    # the best rule, on the marks of the slider
        slide(game, "Push", push)
        total += 0.8 ** move * (3 * s * s + 4 * push * push)
        if move == 0:
            assert find(r"without a gust the robot would be at (−?\d+(?:\.\d+)?)".replace("without", "Without"), game) == pytest.approx(s + push, abs=0.011)
        click(game, "Push")
    assert find(r"Your costs are (\d+(?:\.\d+)?)", game) == pytest.approx(total, abs=0.3)      # positions are shown with two digits
    assert find(r"The best rule paid (\d+(?:\.\d+)?)", game) == pytest.approx(total, abs=1.5)
    assert game.get_by_role("button", name="Push", exact=True).is_disabled()
    game.get_by_role("checkbox").check()
    assert "Move 1 of 8" in game.inner_text()
    slide(game, "Push", 0.4)
    assert "4 × 0 = 0" in game.inner_text()                                        # only -1, 0 and 1 are left


def test_slope(browser):
    lab = part(browser("27-continuous"), "Estimate the slope of a rule")
    assert "The exact slope is 18.7." in lab.inner_text()                          # table of the solution of exercise 4
    click(lab, "200 estimates")
    wide = lab.evaluate("e => e.now")
    assert wide["mean"] == pytest.approx(18.7, abs=5 * 56.7 / 2000 ** 0.5)         # 2000 runs that scatter by 56.7
    slide(lab, "Spread of the pushes", 0.1)
    assert "The exact slope is 12.7." in lab.inner_text() and "Press the button" in lab.inner_text()
    click(lab, "200 estimates")
    narrow = lab.evaluate("e => e.now")
    assert narrow["off"] / narrow["g"] > 1.7 * wide["off"] / wide["g"]             # by the table (67 / 9.2) ** 0.5 = 2.7 times
    slide(lab, "Rule: push −k times the position, k", 0.5)
    assert "This is the best k" in lab.inner_text() and lab.evaluate("e => e.now.worth") == pytest.approx(-10.4)   # -10 - 40 * 0.1 ** 2


def test_range(browser):
    lab = part(browser("27-continuous"), "Actions with a limit")
    slide(lab, "Mean", 0)
    slide(lab, "Spread", 1)
    assert "The area under the curve is 0.61." in lab.inner_text() and "misses the bars" in lab.inner_text()
    lab.get_by_role("checkbox").check()
    assert "The area under the curve is 1." in lab.inner_text() and "lies on the bars" in lab.inner_text()
    lab.get_by_label("At the end of the range").select_option("clip")
    slide(lab, "Mean", 1)
    slide(lab, "Spread", 0.5)
    assert "The area under the curve is 0.5." in lab.inner_text()
    assert lab.evaluate("e => e.ends[1]") == pytest.approx(0.5, abs=0.02)          # half of all numbers are above the mean
