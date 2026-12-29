"""The interactive parts of chapter 14. Expected numbers are those worked out in the text."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("14-networks")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_three_bends(page):
    game = part(page, "Game: copy a curve")
    assert "Goal: below 0.05" in game.locator(".big").inner_text()
    secret = game.evaluate("e => e.secret")
    values = [secret["a"][0], secret["c"][0], secret["a"][1], secret["c"][1], secret["a"][2]]
    for box, value in zip(game.locator("input").all(), values):
        box.evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", value)
    assert "Copied. The largest gap is 0, after 5 changes." in game.inner_text()
    game.get_by_text("New curve").click()
    assert "Largest gap" in game.inner_text()
    game.get_by_text("Show the answer").click()
    assert "This is the answer" in game.inner_text()


def test_backwards(page):
    chain = part(page, "Forward and backward")
    said, step = chain.locator(".big"), chain.get_by_text("Next step")
    seen = []
    while step.is_enabled():
        step.click()
        seen.append(said.inner_text())
    assert "the loss is (3 − 1)² = 4" in seen[3] and "= 4 per unit of y" in seen[4]
    assert "slope of w₂ is 4 · 1 = 4" in seen[5] and "slope of w₁ is 12 · x = 24" in seen[7]
    chain.get_by_text("Test it").click()
    assert "changes by 24" in chain.inner_text()
    chain.locator("input").first.evaluate("e => { e.value = -0.5; e.dispatchEvent(new Event('input')); }")
    while step.is_enabled():
        step.click()
    assert "slope of w₁ is 0 · x = 0" in said.inner_text()


def test_forgetting(page):
    net = part(page, "Train a network")
    errors = lambda: [float(x) for x in re.search(r"typical error ([\d.]+) on the left and ([\d.]+) on the right", net.locator(".big").inner_text()).groups()]
    for _ in range(2):
        net.get_by_text("Train on the left half").click()
    left = errors()[0]
    for _ in range(2):
        net.get_by_text("Train on the right half").click()
    assert left < 0.05 and errors()[0] > 3 * left                # what was learned on the left is lost
    net.get_by_text("Start again").click()
    assert "random weights" in net.inner_text()
