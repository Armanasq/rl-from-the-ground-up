"""The interactive parts of chapter 25. The expected numbers are hand calculations, come from the text or from the equations of chapter 20."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def now(node):
    return node.evaluate("e => e.now")


def test_one_slope_how_far(browser):
    game = part(browser("25-trust"), "Game: one slope")
    assert "goes right with 0.05 and needs 82.1 moves" in game.inner_text() and "75.9 moves are saved per unit" in game.inner_text()
    game.get_by_label("Size", exact=True).select_option("0.1")
    click(game, "One step")                                       # the knob goes from -2.944 by 7.589
    assert "goes right with 0.99 and needs 214.2 moves" in game.inner_text() and "promised 576 moves" in game.inner_text()
    click(game, "One step")
    assert "against the same wall for ever" in game.inner_text()
    assert game.get_by_text("One step", exact=True).is_disabled()
    for size, steps in (("0.05", 4), ("0.03", 10), ("0.01", 38)):
        game.get_by_label("Size", exact=True).select_option(size)             # starts again
        click(game, *["Ten steps"] * 4)
        assert f"Within 0.1 of the best, 11.66, after {steps} steps" in game.inner_text()
    game.get_by_label("What the size means").select_option("behaviour")
    click(game, "One step")                                       # sqrt(2 * 0.01 / 0.0475) = 0.649, so the knob is at -2.296
    assert now(game)["share"] == pytest.approx(0.0915, abs=1e-4)
    click(game, "Start again")
    assert now(game)["steps"] == 0


def test_over_the_edge(browser):
    lab = part(browser("25-trust"), "Over the edge")
    assert "It was 3.64 before" in lab.inner_text()
    ruined = 0
    slide(lab, "Length of the step, power of ten", 1)
    for batch in range(20):
        assert f"These are runs {batch * 10 + 1} to" in lab.inner_text()
        ruined += now(lab)["gain"] < -1
        click(lab, "Ten new runs")
    assert 0 < ruined < 20 and "These are runs 1 to 10" in lab.inner_text()
    lab.get_by_label("Slope").select_option("exact")
    assert lab.get_by_text("Ten new runs", exact=True).is_disabled()
    for policy, power, gain, forecast, kl in (("after 300", 1, 0.3048, 0.3121, 0.12695), ("after 300", 2, 0.4009, 0.4128, 1.5774), ("even", 0, 11.324, 16.847, 0.018309), ("even", 0.2, 15.013, 27.130, 0.046773)):
        lab.get_by_label("Policy").select_option(policy)
        slide(lab, "Length of the step, power of ten", power)
        got = now(lab)
        assert (got["gain"], got["forecast"], got["kl"]) == pytest.approx((gain, forecast, kl), rel=2e-3)
    click(lab, "Start again")
    assert "A step of length 1 changes" in lab.inner_text() and "runs 1 to 10" in lab.inner_text()


def test_two_climbers(browser):
    lab = part(browser("25-trust"), "Two climbers")
    click(lab, "One step")
    assert "Measured in behaviour the policy is worth −0.2, with plain steps −0.38" in lab.inner_text()
    click(lab, *["One step"] * 16)
    assert "reached 4 after 17 steps" in lab.inner_text() and now(lab)["plain"] == pytest.approx(-0.358, abs=1e-3)
    lab.get_by_label("Start from").select_option("even")
    click(lab, "One step")
    assert (now(lab)["plain"], now(lab)["natural"]) == pytest.approx((-9.4926, -14.3818), abs=2e-3)
    click(lab, "Play")
    lab.page.wait_for_function("document.querySelector(\".gridworld[aria-label^='Two climbers']\").now.steps >= 4")
    click(lab, "Pause")
    steps = re.search(r"(\d+) steps\.", lab.inner_text())[1]
    lab.page.wait_for_timeout(600)
    assert f"{steps} steps." in lab.inner_text()
    click(lab, "Start again")
    assert now(lab)["steps"] == 0
