"""The interactive parts of chapter 39. The expected numbers are hand calculations or come from the text."""
import re


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def dry(game):
    click(game, "Let the copy walk 50 steps")
    return float(re.search(r"dry for 50 steps in ([\d.]+) % of its walks", game.inner_text())[1])


def test_bridge(browser):
    game = part(browser("39-imitation"), "Game: teach a copy")
    walk = lambda moves: [game.get_by_label({"-": "left", "0": "straight on", "+": "right"}[m], exact=True).click() for m in moves]
    assert game.get_by_text("Let the copy walk 50 steps", exact=True).is_disabled()
    walk("0" * 12)
    assert "12 moves shown" in game.inner_text() and "for 1 tile of 5" in game.inner_text()
    assert dry(game) == 26.5
    click(game, "Start again")
    walk("0-++-")                                               # solution of exercise 7
    assert dry(game) == 89.1 and "The goal is 95 %" in game.inner_text()
    click(game, "Start again")
    walk("0--++-+0+-++-")                                       # 13 moves, found by a search over all walks
    assert dry(game) == 98.8 and "Your record: 13 moves" in game.inner_text()
    click(game, "Start again")
    walk("+++")                                                 # into the water and back to the middle
    assert "Splash" in game.inner_text()
    click(game, "Start again", "The copy walks, you answer")
    walk("0")
    assert "you say straight on there" in game.inner_text()
    click(game, "Show typical numbers")
    assert "89 %" in game.inner_text() and "47 %" in game.inner_text() and "65 %" in game.inner_text()


def test_add_up(browser):
    lab = part(browser("39-imitation"), "How mistakes add up")
    assert "In 100 steps the copy spends 37.2 steps lost." in lab.inner_text()          # the table of the text
    slide(lab, "Steps", 10)
    assert "In 10 steps the copy spends 0.5 steps lost." in lab.inner_text() and "3.7 times as many" in lab.inner_text()
    slide(lab, "Mistakes per 100 steps", 10)
    assert "spends 4.1 steps lost" in lab.inner_text()                                  # 10 - 0.9 (1 - 0.9^10) / 0.1 = 4.14
    slide(lab, "Chance to find back in a step", 0.9)
    assert "spends 1 steps lost" in lab.inner_text() and "which is 2 times" in lab.inner_text()   # r = 1 - e, exercise 3
