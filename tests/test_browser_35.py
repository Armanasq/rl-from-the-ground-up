"""The interactive parts of chapter 35. The expected numbers are recomputed here or come from the text."""
import re
from statistics import pstdev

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


def test_stairs(browser):
    game = part(browser("35-ensembles"), "Game: stop before")
    said = lambda: game.locator(".big").inner_text()
    assert game.get_by_text("Make a test slide far from the stairs").is_disabled()

    def robots():
        click(game, "Let 1000 robots do the same")
        return [float(x) for x in re.search(r"paid (\d+(?:\.\d+)?)\. (\d+) of 1000 fell", said()).groups()]

    slide(game, "Distance to the edge that you aim at", 2.7)
    cost, falls = robots()
    assert cost == pytest.approx(3.05, abs=1.2) and falls <= 15    # 3.05 +- 0.18, and 3.5 +- 1.9 falls
    slide(game, "Distance to the edge that you aim at", 0)
    cost, falls = robots()
    assert cost == pytest.approx(50.4, abs=8) and falls == pytest.approx(500, abs=80)
    game.get_by_label("Floor", exact=True).select_option("new")
    assert "scatters with 2.24" in game.inner_text()
    click(game, "Make a test slide far from the stairs")
    off, side, fix = re.search(r"went (\d+(?:\.\d+)?) too (short|far), the robot corrects its aim by (\d+(?:\.\d+)?)", game.inner_text()).groups()
    assert float(fix) == pytest.approx(0.8 * float(off), abs=0.05) and "scatters with 1.34" in game.inner_text()
    slide(game, "Distance to the edge that you aim at", 3.5)
    cost, _ = robots()
    assert cost == pytest.approx(3.96, abs=1.5)
    click(game, "Slide to the stairs")
    assert re.search(r"It stopped [\d.]+ before the edge\. Cost [\d.]+\.|It slid [\d.]+ too far", said()) and "1 slide so far" in game.inner_text() and "scatters with 2.24" in game.inner_text()


def test_five_models(browser):
    lab = part(browser("35-ensembles"), "Lab: five models")

    def differ():
        words = re.search(r"five models say (.+)\. They differ by (\d+(?:\.\d+)?)\.", lab.locator(".big").inner_text())
        values = [number(v) for v in words[1].split(", ")]
        assert len(values) == 5 and float(words[2]) == pytest.approx(pstdev(values), abs=0.011)
        return float(words[2])

    differ()
    assert "40 measurements in all. None of them at this place." in lab.inner_text()
    for _ in range(3):
        click(lab, "Measure 10 times here")
    assert differ() < 0.05 and "70 measurements in all. 30 of them at this place" in lab.inner_text()
    slide(lab, "Place", 0)
    click(lab, "Measure 10 times here", "Measure 10 times here", "Show the world")
    text = lab.inner_text()
    assert 0.12 < float(re.search(r"they scatter by (\d+(?:\.\d+)?)", text)[1]) < 0.5 and "The world has 0 here, and measurements scatter by 0.28." in text
    click(lab, "Start again")
    assert "40 measurements" in lab.inner_text() and "The world has" not in lab.inner_text()


def test_how_long(browser):
    lab = part(browser("35-ensembles"), "How long should")
    said = lambda: lab.locator(".big").inner_text()

    def best(p, m, g):
        limit = [p * (g ** (k + 1) / (1 - g) ** 2 + g ** k / (1 - g)) + k * m / (1 - g) for k in range(61)]
        return limit.index(min(limit))

    assert best(0.1, 0.05, 0.95) == 14 and "14 imagined steps" in said()
    for p, m, g in ((0.1, 0.09, 0.95), (0.3, 0.02, 0.9), (0.05, 0.2, 0.95)):
        slide(lab, "Change of the policy", p)
        slide(lab, "Error of the model per step", m)
        slide(lab, "Discount", g)
        k = best(p, m, g)
        assert f"for {k} imagined step" in said()
    slide(lab, "Error of the model per step", 0)
    assert "still falls after 60" in said()
