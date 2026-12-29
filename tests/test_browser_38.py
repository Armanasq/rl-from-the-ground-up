"""The interactive parts of chapter 38. Expected numbers are recomputed here or come from the text."""
import json
import math
from pathlib import Path

import numpy as np


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, name):
    node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def go_all(node, moves):
    for _ in range(moves):
        button = node.get_by_text("One move", exact=True)
        if button.is_disabled():
            break
        button.click()


def test_row(browser):
    lab = part(browser("38-latent-planning"), "A row of rooms")
    go_all(lab, 3)
    assert "It reached the small socket after 3 moves. That is worth 1.62 at the start, and 4.3 was possible." in lab.inner_text()
    for moves, end in ((2, "Room 3 after 4 moves."), (8, "small socket"), (9, "It reached the charger after 9 moves. That is worth 4.3")):
        slide(lab, "Moves in a plan", moves)
        go_all(lab, 9 if moves > 2 else 4)
        assert end in lab.inner_text()
    slide(lab, "Moves in a plan", 1)
    lab.get_by_label("Behind the plan it believes in", exact=True).select_option("right")
    go_all(lab, 9)
    assert "reached the charger after 9 moves" in lab.inner_text()


def test_tomorrow(browser):
    lab = part(browser("38-latent-planning"), "Going tomorrow")
    cells = [float(x.split(",")[0].replace("−", "-")) for x in lab.locator("td:nth-child(4)").all_inner_texts()]
    assert np.allclose(cells, [-1.5 * 1.9, -1.5 + 0.81, -0.81], atol=6e-3)
    click(lab, "Ten moves")
    assert f"it is in the hall and has paid {15 * (1 - 0.9 ** 10):.2f}".rstrip("0") in lab.inner_text()
    lab.get_by_label("It makes a new plan", exact=True).select_option("2")
    click(lab, "Ten moves")
    assert "in the room further on and has paid 1.5" in lab.inner_text()
    slide(lab, "Cost of waiting", 1.7)                              # above 2 * 0.81 waiting is never worth it
    click(lab, "Make a move")
    assert "in the room behind the door and has paid 0." in lab.inner_text()


def test_swing(browser):
    lab = part(browser("38-latent-planning"), "The pendulum with short plans")
    data = json.loads((Path(__file__).parents[1] / "chapters/38-latent-planning/data/value.json").read_text())
    v, spins = np.array(data["value"]).reshape(data["angles"], data["spins"]), data["spins"]
    i, j = 7, spins // 2 + 3                                         # the middle of four points of the grid
    angle, spin = -math.pi + (i + 0.5) * 2 * math.pi / (data["angles"] - 1), -8 + (j + 0.5) * 16 / (spins - 1)
    assert abs(lab.evaluate("(n, s) => n.parts.right(s)", [angle, spin]) - v[i:i + 2, j:j + 2].mean()) < 1e-6
    new = lab.evaluate("n => n.parts.pendulum([0.5, 1], 1)")
    speed = 1 + 0.05 * (15 * math.sin(0.5) + 3)
    assert np.allclose(new, [0.5 + 0.05 * speed, speed])
    total = lambda: float(lab.inner_text().split("return ")[1].split(".")[0].replace("−", "-"))
    click(lab, "Without waiting")
    assert "Move 200 of 200" in lab.inner_text() and total() < -1100
    lab.get_by_label("Add the value at the end of the plan", exact=True).check()
    click(lab, "Without waiting")
    assert -340 < total() < -290 and "5 moves without the value" in lab.inner_text() and "5 moves with the value" in lab.inner_text()
