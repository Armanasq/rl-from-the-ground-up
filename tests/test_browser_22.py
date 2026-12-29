"""The interactive parts of chapter 22. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def number(text):
    return float(text.replace("−", "-"))


def test_praise_or_blame(browser):
    game = part(browser("22-actor-critic"), "Game: praise or blame")
    for turn in range(8):
        text = game.inner_text()
        got = number(re.search(r"It got (−?\d+(?:\.\d+)?)\. Praise", text)[1])
        worth = [number(x) for x in re.findall(r"worth (−?\d+(?:\.\d+)?)", text)]
        error = got + (worth[1] if len(worth) == 2 else 0) - worth[0]              # reward plus value of the next room minus value of this one
        click(game, "Praise" if error > 0 else "Blame")
        text = game.inner_text()
        assert "Yes, " in text and number(re.search(r"was expected, is (−?\d+(?:\.\d+)?)", text)[1]) == pytest.approx(error, abs=0.03)
        if turn == 0:
            click(game, "Repeat this move 10 000 times")
            found = re.search(r"10 000 times: (−?\d+(?:\.\d+)?) on average.* is (−?\d+(?:\.\d+)?)", game.inner_text())
            assert number(found[1]) == pytest.approx(number(found[2]), abs=0.4)    # single errors scatter by at most 7.8, so 0.08 for the average
        if turn < 7:
            click(game, "Next move")
    assert "You had 8 of 8 right" in game.inner_text()
    assert game.get_by_text("Next move", exact=True).is_disabled()
    click(game, "Start again")
    assert "Move 1 of 8" in game.inner_text()


def test_two_errors(browser):
    lab = part(browser("22-actor-critic"), "How good must the critic be")
    # table of the text: half the truth has a bias of 0.226 and a noise of 0.74, the returns have 57.1
    assert "With 10 runs the critic's slope has an error of 0.3, and the slope from returns 5.7." in lab.inner_text()
    assert "The returns take the lead after 249 runs" in lab.inner_text()
    slide(lab, "Runs per step", 4)
    assert "0.23, and the slope from returns 0.006" in lab.inner_text()
    slide(lab, "Critic knows", 1)
    assert "ahead for every number of runs" in lab.inner_text()
    slide(lab, "Critic knows", 0)
    assert "after 96 runs" in lab.inner_text() and "0.36" in lab.inner_text()
    lab.get_by_label("Policy").select_option("300")
    slide(lab, "Critic knows", 0.9)
    slide(lab, "Runs per step", 2)
    assert "has an error of 0.69, and the slope from returns 2.4" in lab.inner_text()   # solution of exercise 4
    click(lab, "Start again")
    assert "0.3, and the slope from returns 5.7" in lab.inner_text()
