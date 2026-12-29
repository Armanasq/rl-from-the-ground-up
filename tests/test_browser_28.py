"""The interactive parts of chapter 28. The expected numbers are hand calculations or come from the text."""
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


def numbers(node):
    return [number(x) for x in re.findall(r"−?\d+(?:\.\d+)?", node.inner_text())]


def test_climb(browser):
    game = part(browser("28-ddpg"), "Game: follow the critic")
    begin = game.evaluate("e => e.now")
    assert begin["truth"] == pytest.approx(-2 * (begin["a"] - begin["best"]) ** 2) and begin["tries"] == 0
    assert "12 tries left" in game.inner_text()
    for _ in range(12):                                                            # walk until the critic is flat, then try
        for _ in range(5):
            click(game, "Follow the critic")
        click(game, "Try the action")
    end = game.evaluate("e => e.now")
    assert abs(end["a"] - end["best"]) < abs(begin["a"] - begin["best"]) and end["truth"] > -0.1
    assert end["promise"] == pytest.approx(end["truth"], abs=0.1)                  # tried often here, so the critic is right
    assert game.get_by_role("button", name="Try the action", exact=True).is_disabled() and "0 tries left" in game.inner_text()
    click(game, "Show the truth")
    assert "In truth it pays" in game.inner_text() and "You used 12 tries" in game.inner_text()
    click(game, "New game")
    assert "12 tries left" in game.inner_text()


def test_ripples(browser):
    lab = part(browser("28-ddpg"), "Good values, bad slopes")
    assert "wrong by at most 0.05, the slope by up to 1.26." in lab.inner_text()   # 0.05 * 2 pi * 4
    now = lab.evaluate("e => e.now")
    assert 0.4 < now["a"] < 0.63                                                   # it can only stop where 2 a is at most 1.26
    slide(lab, "Height of the ripples", 0)
    assert abs(lab.evaluate("e => e.now")["a"]) < 0.01
    click(lab, "Start again")
    assert "0.05" in lab.inner_text()


def test_copies(browser):
    lab = part(browser("28-ddpg"), "A copy that follows")
    assert "After 138 steps" in lab.inner_text() and "0.7 % of the way" in lab.inner_text()
    slide(lab, "Share per step, τ", 0.05)
    assert "After 14 steps" in lab.inner_text()                                    # ln 2 / 0.0513 = 13.5
