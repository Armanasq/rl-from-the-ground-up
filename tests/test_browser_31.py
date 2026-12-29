"""The interactive parts of chapter 31. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def numbers(text):
    return [float(x.replace("−", "-")) for x in re.findall(r"−?\d+(?:\.\d+)?", text)]


def test_budget(browser):
    game = part(browser("31-efficient"), "Game: twenty seconds")
    typed = {"1": ({1: 3.52, 32: 2.41}, 1), "10": ({1: 1.62, 8: 3.00, 32: 2.20}, 8), "100": ({1: -32.3, 16: 0.70}, 16)}       # rewards of the text, and the best choice
    for cost, (rewards, best) in typed.items():
        game.get_by_label("A move takes").select_option(cost)
        for updates, reward in rewards.items():
            game.get_by_role("button", name=str(updates), exact=True).click()
            moves, _, shown = numbers(game.locator("p").first.inner_text())
            assert moves == 20_000 // (int(cost) + updates)                   # by hand: 20 s through the time of a move and its updates
            assert shown == pytest.approx(reward, abs=0.006 if reward > -30 else 0.06)
        click(game, "Show all")
        assert f"The best choice here is {best}," in game.inner_text()
        assert "brings 4.12" in game.inner_text()
    click(game, "Start again")
    assert "Choose a number." in game.inner_text()


def test_asked(browser):
    lab = part(browser("31-efficient"), "How many critics to ask")
    # 1 / sqrt(pi) by hand, the others from the table of the text
    for critics, asked, actions, want in ((2, 1, 2, 0.5642), (2, 2, 1, -0.5642), (2, 2, 5, 0.38), (10, 2, 5, 0.38), (10, 2, 20, 0.93), (10, 3, 5, 0.00), (10, 10, 20, -0.55), (10, 1, 6, 1.27)):
        slide(lab, "Critics", critics)
        slide(lab, "Asked", asked)
        slide(lab, "Actions", actions)
        text = lab.locator("p").first.inner_text()
        found = numbers(text)[0] * (-1 if "too low" in text else 1)
        assert found == pytest.approx(want, abs=0.011)
        assert numbers(lab.locator("p").nth(1).inner_text())[-1] == pytest.approx(critics ** -0.5, abs=0.006)
    slide(lab, "Critics", 3)                                                  # nobody can ask more critics than there are
    slide(lab, "Asked", 8)
    assert lab.get_by_label("Asked", exact=True).input_value() == "3"
