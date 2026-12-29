"""The interactive parts of chapter 26. The expected numbers are hand calculations or come from a separate calculation in NumPy."""
import json
from pathlib import Path

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def now(node):
    return node.evaluate("e => e.now")


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def test_same_tries(browser):
    game = part(browser("26-ppo"), "Game: the same tries again")
    for batch, plain, held in ((0, (0.0022, 0.0035, 0.9943, 0.51), (0.2597, 0.2793, 0.4610, 1.05)), (1, (0.0022, 0.9964, 0.0014, 2), (0.2701, 0.4814, 0.2486, 1.36)), (2, (0.9951, 0.0030, 0.0019, 1), (0.4768, 0.2681, 0.2550, 1.14))):
        for rule, want in (("ratio", plain), ("clipped", held)):
            game.get_by_label("Objective").select_option(rule)    # starts again
            assert "0 passes over the same 12 tries" in game.inner_text()
            click(game, *["Twenty passes"] * 10)
            assert now(game)["p"] == pytest.approx(want[:3], abs=1e-4)
            assert f"200 passes over the same 12 tries. The robot now earns {want[3]:g} per press" in game.inner_text()
        click(game, "Twelve other tries")
    game.get_by_label("Objective").select_option("ratio")         # the first tries are back
    click(game, "One pass")                                       # advantages of the buttons add up to -3, -0.5 and 3.5
    assert "1 pass over" in game.inner_text() and now(game)["p"] == pytest.approx((0.2923, 0.3244, 0.3833), abs=1e-4)
    click(game, "Start again")
    assert now(game)["passes"] == 0


def test_four_cases(browser):
    lab = part(browser("26-ppo"), "One move and its slope")
    for gain, ratio, value, slope in (("1", 1.3, 1.2, 0), ("1", 0.7, 0.7, 1), ("-1", 0.7, -0.8, 0), ("-1", 1.3, -1.3, -1), ("1", 1, 1, 1), ("-1", 1, -1, -1)):
        lab.get_by_label("Advantage").select_option(gain)
        slide(lab, "Ratio", ratio)
        assert (now(lab)["value"], now(lab)["slope"]) == pytest.approx((value, slope), abs=1e-9)
    lab.get_by_label("Advantage").select_option("1")
    slide(lab, "Ratio", 1.3)
    slide(lab, "Clip range", 0.5)
    assert (now(lab)["value"], now(lab)["slope"]) == pytest.approx((1.3, 1)) and "inside the range" in lab.inner_text()


def test_film(browser):
    lab, data = part(browser("26-ppo"), "Film of the training"), json.loads(Path("chapters/26-ppo/data/ppo.json").read_text())
    for task, name in (("cart", "moves of training"), ("acrobot", "the hand")):
        lab.get_by_label("Task").select_option(task)
        for stage in data[task]:
            assert name in lab.inner_text() and f"after {stage['length']} moves" in lab.inner_text().replace("within", "after")
            assert now(lab)["frames"] == len(stage["frames"])
            click(lab, "Next stage")
    click(lab, "Play")
    lab.page.wait_for_function("document.querySelector(\".gridworld[aria-label^='Film of the training']\").now.t >= 3")
    click(lab, "Pause")
    t = now(lab)["t"]
    lab.page.wait_for_timeout(400)
    assert now(lab)["t"] == t
