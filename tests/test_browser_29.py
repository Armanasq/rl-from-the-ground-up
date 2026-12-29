"""The interactive parts of chapter 29. The expected numbers are hand calculations or come from the text."""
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


def test_promises(browser):
    game = part(browser("29-td3"), "Game: the best promise")
    slide(game, "Your action", 0.25)
    click(game, "Take this action")
    now = game.evaluate("e => e.now")
    assert numbers(game.locator("p.big"))[:2] == pytest.approx([now["promise"], now["truth"]], abs=0.006)
    assert game.get_by_role("button", name="Take this action", exact=True).is_disabled()
    click(game, "Next critic", "Take this action")
    assert "After 2 choices" in game.inner_text()
    click(game, "Let an actor choose 1000 times")
    one, two, low, truth = game.evaluate("e => e.now.sums")
    assert one - truth > 0.2 and abs(two - truth) < 0.03 and low < two             # errors of 0.2 scatter by 0.006 in 1000 rounds
    click(game, "Start again")
    assert "You were promised" not in game.inner_text() and "1000" in game.inner_text()


def test_spike(browser):
    lab = part(browser("29-td3"), "A spike in the critic")
    assert "The spike promises 0.16" in lab.inner_text()                           # 0.8 - 0.8 ** 2
    slide(lab, "Noise in the target", 0)
    top = lab.evaluate("e => e.now.top")                                           # the parabola falls by 1.6 there, which moves the top by 1.6 / (0.8 / 0.05 ** 2) = 0.005 to 0.495
    assert abs(top - 0.495) < 0.0051                                               # the page looks at steps of 0.01
    slide(lab, "Noise in the target", 0.2)
    now = lab.evaluate("e => e.now")                                               # a normal curve of width 0.05 seen through noise of 0.2 is 0.2425 times as high
    assert now["average"] == pytest.approx(0.8 * 0.05 / 0.0425 ** 0.5 - 0.64 - 0.04, abs=0.02) and abs(now["top"] + 0.3) < 0.05
