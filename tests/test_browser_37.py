"""The interactive parts of chapter 37. Expected numbers are recomputed here, come from the text, or from PyTorch by way of data/dream.json."""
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


def cells(node):
    return [float(x.replace("−", "-")) for x in node.locator("td:nth-child(2)").all_inner_texts()]


def test_catch(browser):
    game = part(browser("37-dreams"), "Game: catch the balls")
    game.get_by_label("Camera", exact=True).select_option("off")
    dark = 0
    for _ in range(40):
        ball, drift, row, tray = game.evaluate("n => [n.world.ball, n.world.drift, n.world.row, n.world.tray]")
        if game.get_by_text("Right →", exact=True).is_disabled():
            break
        dark += "No picture" in game.inner_text()
        assert ("camera off" in game.inner_text()) == (row in (2, 3))
        for _ in range(4 - row):                                   # where it lands, by the rules of the text
            if not 0 <= ball + drift <= 4:
                drift = -drift
            ball += drift
        goal = 2 if row == 4 else ball
        click(game, "← Left" if goal < tray else "Right →" if goal > tray else "Stay")
    assert dark == 10 and "You caught 5 of 5 balls." in game.inner_text()
    assert "5 of 5 with a camera that goes off after two pictures of each ball" in game.inner_text()
    click(game, "New round")
    assert "Bring the tray under the ball" in game.inner_text()


def test_bound(browser):
    lab = part(browser("37-dreams"), "A bound for a light under a door")
    assert "The bound is 0.01 below the evidence." in lab.inner_text()
    assert cells(lab) == [-0.655, 0.223, -0.878, -0.868]
    click(lab, "Show the best q")
    assert "touches" in lab.inner_text() and "0.429" in lab.inner_text()
    lab.get_by_label("What the robot sees", exact=True).select_option("dark")
    slide(lab, "q, the belief that somebody is at home", 0.2)
    painted = 0.2 * math.log(0.1) + 0.8 * math.log(0.7)
    assert np.allclose(cells(lab), [painted, 0, painted, math.log(0.58)], atol=6e-4)


def test_dream(browser):
    page = browser("37-dreams")
    lab = part(page, "Inside the model")
    wanted = json.loads((Path(__file__).parents[1] / "chapters/37-dreams/data/dream.json").read_text())["test"]
    for got, want in zip(lab.evaluate("n => n.check()"), wanted):   # the same eight steps, computed by PyTorch
        for name in ("seen", "expected", "paint"):
            assert np.allclose(got[name], want[name], atol=1e-4)
        assert abs(got["pay"] - want["pay"]) < 1e-4
    click(lab, "Stay")
    assert "Step 1, eyes open" in lab.inner_text()
    click(lab, "Close the eyes")
    for name in ("← Left", "Right →", "Stay"):
        click(lab, name)
    assert "a dream" in lab.inner_text() and "3 dreamt steps" in lab.inner_text() and "eyes closed" in lab.inner_text()
    click(lab, "Let the robot play")
    page.wait_for_timeout(1600)
    click(lab, "Pause")
    click(lab, "Start again")
    assert "Step 0, eyes open" in lab.inner_text()
