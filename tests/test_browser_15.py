"""The interactive parts of chapter 15. Expected numbers are worked out by hand or come from Gymnasium."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("15-dqn")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_balance(page):
    game = part(page, "Game: keep the pole up")
    right, said = game.get_by_text("Push right"), game.locator(".big")
    assert "Every press is one move" in said.inner_text()
    presses = 0
    while right.is_enabled():
        right.click()
        presses += 1
    assert 8 <= presses <= 11 and f"The pole fell too far, after {presses} moves." in said.inner_text()      # Gymnasium: always right lasts 8 to 10 or 11 moves
    game.get_by_text("Start again").click()
    assert right.is_enabled() and f"Your best: {presses} moves" in game.inner_text()
    game.get_by_text("Push left").focus()
    page.keyboard.press("ArrowLeft")
    assert "1 move so far" in said.inner_text()
    game.get_by_text("Let time run").click()
    page.wait_for_function("e => /after \\d+ moves/.test(e.innerText)", arg=game.element_handle())


def test_watch(page):
    net = part(page, "Watch the network")
    said = net.locator(".big")
    assert net.locator("button", has_text="000").count() == 5
    net.get_by_text("One move").click()
    assert said.inner_text() == "Move 1."
    left, right, way = re.search(r"says ([\d.]+) for left and ([\d.]+) for right, so it pushes (left|right)", net.inner_text()).groups()
    assert way == ("right" if float(right) > float(left) else "left") or left == right
    for _ in range(8):
        if net.get_by_text("Knock the pole").is_enabled():
            net.get_by_text("Knock the pole").click()
    net.get_by_text("Run", exact=True).click()
    page.wait_for_timeout(300)
    assert int(re.search(r"\d+", said.inner_text())[0]) > 1
    net.locator("button", has_text="000").first.click()
    assert "Trained for 5\u202f000 moves" in said.inner_text()


def test_tug(page):
    rope = part(page, "One weight")
    said = rope.locator(".big")
    for _ in range(10):
        rope.locator("button", has_text="200 rounds").click()
    assert "After 2000 rounds the weight is 24.7. It has come to rest." in said.inner_text()
    rope.get_by_text("count as 1 at most").click()
    assert "starts at 1" in said.inner_text()
    for _ in range(5):
        rope.locator("button", has_text="200 rounds").click()
    a = float(re.search(r"weight is (\d+(?:\.\d+)?)", said.inner_text())[1])
    for _ in range(5):
        rope.locator("button", has_text="200 rounds").click()
    b = float(re.search(r"weight is (\d+(?:\.\d+)?)", said.inner_text())[1])
    assert abs(b - a - 79) < 0.11 and "Together 7.9" in rope.inner_text()
