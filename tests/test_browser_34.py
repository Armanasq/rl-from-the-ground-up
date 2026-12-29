"""The interactive parts of chapter 34. The expected numbers are recomputed here or come from the text."""
import math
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


def test_six_pushes(browser):
    game = part(browser("34-models"), "Game: six pushes")
    plan = [1, 1, 1, -1, -1, -1]
    for i, push in enumerate(plan, 1):
        game.get_by_label(f"Push {i}", exact=True).select_option(str(push))
    assert "promises position 0 and speed 0" in game.locator(".big").inner_text()
    click(game, "Make all moves without looking")
    assert "The robot is at −2.39 with a speed of −0.73." in game.inner_text() and "all at once with 1: 3.12 off" in game.inner_text()
    click(game, "Back to the start")
    slide(game, "The robot keeps this share of its speed", 0.9)
    plan = [1, 1, 0.5, 0, 0, -1.5]                                # found by trying all 9 ** 6 plans; ends at 0.00 with speed 0.11
    for i, push in enumerate(plan, 1):
        game.get_by_label(f"Push {i}", exact=True).select_option(str(push))
    p, v = -9, 0
    for push in plan:
        click(game, "Make one move, then look")
        v = 0.9 * v + push
        p += v
        cells = game.locator("tbody tr").last.locator("td").all_inner_texts()
        assert number(cells[2]) == pytest.approx(p, abs=6e-4) and number(cells[3]) == pytest.approx(v, abs=6e-4)
    assert "good enough to charge" in game.inner_text() and "looked after every move with 0.9: 0.11 off" in game.inner_text()


def test_two_pendulums(browser):
    lab = part(browser("34-models"), "Two pendulums")

    def apart(start, percent, steps):
        rods = [[start, 0.0], [start, 0.0]]
        for _ in range(steps):
            for rod, pull in zip(rods, (15, 15 * (1 + percent / 100))):
                rod[1] += 0.05 * pull * math.sin(rod[0])
                rod[0] += 0.05 * rod[1]
        return abs(math.degrees(rods[0][0] - rods[1][0]))

    said = lambda: float(re.search(r"off by ([\d.]+)°", lab.locator(".big").inner_text())[1])
    click(lab, "10 steps")
    assert said() == pytest.approx(apart(0.05, 5, 10), abs=0.006) == pytest.approx(0.54, abs=0.006)
    click(lab, "10 steps")
    assert said() == pytest.approx(6.87, abs=0.006)
    lab.get_by_label("Start", exact=True).select_option("bottom")
    click(lab, "10 steps", "10 steps")
    assert said() == pytest.approx(apart(math.pi - 0.05, 5, 20), abs=0.006) == pytest.approx(0.22, abs=0.006)
    slide(lab, "Error of the model in %", 0)
    click(lab, "Play")
    lab.page.wait_for_function("document.querySelectorAll('.gridworld')[1].querySelector('.big').textContent.startsWith('After 60')", timeout=20000)
    assert said() == 0 and lab.get_by_text("Play", exact=True).is_disabled()
    click(lab, "Start again")
    assert "Both pendulums start in the same place" in lab.inner_text()


def test_search(browser):
    lab = part(browser("34-models"), "Search for a plan")

    def cost(plan):
        p, v, total = -3, 0, 0
        for a in [*plan, 0, 0]:
            total += p * p + v * v + a * a
            v = 0.9 * v + a
            p += v
        return total

    best = lab.evaluate("e => e.lowest")
    assert best == pytest.approx([1.2626, -0.3041], abs=1e-3)       # found by a general-purpose minimiser
    assert lab.get_by_text("Show the exact best plan").is_disabled()
    for _ in range(5):
        click(lab, "Next: draw 20 plans", "Next: keep the best 5", "Next: fit the cloud to them")
    a, b, said = [number(x) for x in re.search(r"cloud is \(([−\d.]+), ([−\d.]+)\)\. This plan costs ([\d.]+)\.", lab.inner_text()).groups()]
    assert said == pytest.approx(cost((a, b)), abs=0.05) and said >= 17.39 and "100 plans" in lab.inner_text()
    click(lab, "Show the exact best plan")
    assert "(1.26, −0.3) and costs 17.4" in lab.inner_text()
