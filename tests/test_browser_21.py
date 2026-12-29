"""The interactive parts of chapter 21. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def big(page, index, text, timeout=30000):
    page.wait_for_function(f"document.querySelectorAll('.gridworld')[{index}].querySelector('.big').textContent.includes('{text}')", timeout=timeout)


def test_two_sockets(browser):
    game = part(browser("21-reinforce"), "Game: two sockets")
    click(game, "One try")
    # without a baseline: from 0.5, left moves the difference by -1.0 and right by 1.1, so the share becomes 0.27 or 0.75
    text = game.inner_text()
    assert ("left socket and got 10" in text and "from 0.5 to 0.27" in text) or ("right socket and got 11" in text and "from 0.5 to 0.75" in text)
    click(game, "Start again")
    slide(game, "Baseline", 10.5)
    click(game, "One try")
    assert "from 0.5 to 0.51" in game.inner_text()                         # both tries move the difference by 0.05
    wrong = {}
    for b in (0, 10.5):
        slide(game, "Baseline", b)
        click(game, "200 learners")
        big(game.page, 0, "After 200 tries")
        wrong[b] = int(re.search(r"tries (\d+) of 200", game.inner_text())[1])
    assert wrong[10.5] == 0 and 50 < wrong[0] < 110                       # 40 % in 2000 learners, so 80 with a scatter of 7
    assert "0 with a baseline of 10.5" in game.inner_text()


def test_estimates(browser):
    lab = part(browser("21-reinforce"), "How noisy")
    scatter = {}
    for kind in ("whole", "to go, v"):
        lab.get_by_label("Weight of a step").select_option(kind)
        lab.get_by_label("Runs per estimate").select_option("1000")       # with 10 runs the tails are heavy, and a correct page fails in 2 % of the tries
        click(lab, "Draw 100 estimates")
        big(lab.page, 1, "have the right sign")
        found = re.search(r"scatter by ([\d.]+) around (−?[\d.]+), and the exact slope is 5.63", lab.inner_text())
        scatter[kind], mean = float(found[1]), float(found[2].replace("−", "-"))
        assert abs(mean - 5.63) < 5 * scatter[kind] / 10
    assert scatter["whole"] == pytest.approx(59.3 / 1000 ** 0.5, rel=0.4) and scatter["to go, v"] == pytest.approx(27.6 / 1000 ** 0.5, rel=0.4)
    assert lab.locator("tbody tr").count() == 2
    click(lab, "Start again")
    assert lab.locator("tbody tr").count() == 0
