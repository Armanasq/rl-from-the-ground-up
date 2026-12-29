"""The interactive parts of chapter 20. The expected numbers are hand calculations or come from the text."""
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


def test_one_knob(browser):
    game = part(browser("20-policies"), "Game: one knob")
    show = game.get_by_text("Show the curve")
    assert show.is_disabled()
    for share, moves, scatter in ((0.95, 44.2, 1.4), (0.5, 12, 0.33), (0.6, 11.67, 0.33)):         # (4 - 2p) / (p (1 - p)), and the standard error of 1000 walks
        slide(game, "Share of right", share)
        click(game, "1000 walks")
        said = float(re.search(r"took ([\d.]+) moves", game.inner_text())[1])
        assert abs(said - moves) < 5 * scatter
    show.click()
    assert "0.586, with 11.66 moves" in game.inner_text()
    click(game, "Walk once")
    assert game.get_by_text("1000 walks", exact=True).is_disabled()
    game.page.wait_for_function("document.querySelector('.gridworld .big').textContent.startsWith('Out after')", timeout=60000)
    click(game, "Start again")
    assert show.is_disabled() and "look the same" in game.inner_text()


def test_uphill(browser):
    lab = part(browser("20-policies"), "Uphill")
    text = lab.inner_text()
    assert "worth −24.63 in A" in text or "worth −24.62 in A" in text
    slope = lab.evaluate("e => e.now.slope")
    assert slope[0][3] == pytest.approx(6.9286 * 0.25 * 3.25, abs=1e-3) and sum(map(sum, slope)) == pytest.approx(0, abs=1e-9)
    assert "is in room A 6.93 times" in text and "5.629" in text
    click(lab, "One step")
    assert "1 step. The policy is worth −9.49 in A." in lab.inner_text()
    click(lab, "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[1].querySelector('.big').textContent.split(' ')[0] >= 100", timeout=30000)
    click(lab, "Pause")
    steps, value = re.search(r"(\d+) steps\. The policy is worth ([−\d.]*\d) in A", lab.inner_text()).groups()
    assert 0.7 < number(value) < 4.12 and int(steps) >= 100
    lab.get_by_label("Start from").select_option("habit")
    assert "0 steps. The policy is worth −0.38 in A." in lab.inner_text()
    lab.get_by_label("Room in the table").select_option("D")
    assert "is in room D 0.18 times" in lab.inner_text()
