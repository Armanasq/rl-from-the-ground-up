"""The interactive parts of chapter 68. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def test_price_game(browser):
    game = part(browser("68-safety"), "Game: how much")
    mix = game.get_by_text("Send the mixture", exact=True)
    assert not mix.is_visible() and game.get_by_text("Show me the answer").is_disabled()
    for charge, falls, total, kept in ((0, 110, "3.46", False), (6, 110, "3.46", False), (7, 14, "2.79", True), (46, 0, "2.17", True)):
        slide(game, "Extra charge for a fall", charge)
        click(game, "Plan and send 1000 robots")
        text = game.inner_text()
        assert f"{falls} of 1000 robots fall, and the average total is {total}." in text and ("The rule is kept." in text) == kept
    assert "4 tries" in game.inner_text()
    slide(game, "Robots with the first plan, in %", 37)                                      # 0.37 x 109.6 + 0.63 x 13.7 = 49.2, and 0.37 x 3.46 + 0.63 x 2.794 = 3.04
    mix.click()
    assert "49 of 1000 robots fall, and the average total is 3.04. The rule is kept." in game.inner_text()
    slide(game, "Robots with the first plan, in %", 39)
    mix.click()
    assert "The rule is broken." in game.inner_text() and "Your best that keeps the rule is 3.04." in game.inner_text()
    click(game, "Show me the answer")
    assert "37.9 %" in game.inner_text()
    click(game, "Start again")
    assert not mix.is_visible()


def test_learners(browser):
    lab = part(browser("68-safety"), "Learners under a rule")
    assert "Step 0: 37 of 1000 fall, average total 0.78, price 6.95." in lab.inner_text()
    lab.locator("select").select_option("ruled step")
    click(lab, "To the end")
    assert "Step 299: 50 of 1000 fall, average total 3.05." in lab.inner_text()
    lab.locator("select").select_option("price, rate 20")
    assert "Step 0:" in lab.inner_text() and "price 0." in lab.inner_text()
    click(lab, "One step", "One step")
    assert "Step 2:" in lab.inner_text()
    click(lab, "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[1].querySelector('.big').textContent.match(/Step (\\d+)/)[1] >= 40", timeout=30000)
    click(lab, "Pause")
    assert int(re.search(r"Step (\d+)", lab.inner_text())[1]) >= 40
    click(lab, "To the end")
    above = int(re.search(r"(\d+) of the 300 policies", lab.inner_text())[1])
    assert 60 < above < 200
    click(lab, "Start again")
    assert "Step 0:" in lab.inner_text()


def test_four_plans(browser):
    lab = part(browser("68-safety"), "Four plans")
    rows = lambda: [r.split("\t") for r in lab.locator("tbody").inner_text().strip().split("\n")]
    assert [r[1] for r in rows()] == ["3.46", "3.05", "1.67", "1.88"] and [r[2] for r in rows()][:3] == ["110", "50", "9"] and rows()[2][3] == "−1.31"
    slide(lab, "Slip of the real floor", 0.4)
    assert rows()[0][1] == "−0.72" and rows()[3][1] == "0.62"
    slide(lab, "Slip of the real floor", 0)
    assert rows()[0][1:] == ["7", "0", "7"]                                                   # B, C, E, H, charger: 3 moves for -1 and then 10
    assert rows()[3][1] == "2"                                                                # B, C, socket: -1 + 3
    assert lab.page.problems == pytest.approx([])
