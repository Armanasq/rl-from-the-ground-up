"""The interactive parts of chapter 69. The expected numbers are hand calculations or come from the text."""
import json
from pathlib import Path

DATA = json.loads((Path(__file__).parents[1] / "chapters/69-generalisation/data/flats.json").read_text())


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def test_old_or_new(browser):
    game = part(browser("69-generalisation"), "Game: old flat")
    assert "Flat 1 of 10. Was the network trained in this flat?" in game.inner_text()
    assert game.get_by_text("Show me how to tell").is_disabled() and game.get_by_text("Next flat").is_disabled()
    known = [c["known"] for c in DATA["game"]["10"]]
    assert sum(known) == 5
    for k, old in enumerate(known):
        click(game, "It knows this flat")
        assert ("Right. The network was trained" if old else "Wrong. This flat is new to it.") in game.inner_text()
        assert game.get_by_text("It knows this flat").is_disabled()
        if k < 9:
            click(game, "Next flat")
    assert "5 of 10 guesses right." in game.inner_text() and game.get_by_text("Next flat").is_disabled()
    click(game, "Show me how to tell")
    assert "push against a wall" in game.inner_text()


def test_more_flats(browser):
    lab = part(browser("69-generalisation"), "One new flat")
    assert "Trained on 1 other flat: average total" in lab.inner_text()
    for _ in range(7):
        click(lab, "More flats")
    assert "Trained on 3000 other flats" in lab.inner_text() and lab.get_by_text("More flats", exact=True).is_disabled()
    click(lab, "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[1].querySelector('.big').textContent.match(/on (\\d+)/)[1] >= 10", timeout=30000)
    click(lab, "Pause", "Back to one")
    assert "Trained on 1 other flat" in lab.inner_text()


def test_floors(browser):
    lab = part(browser("69-generalisation"), "Which simulators")
    assert "Trained with a slip of 0 %. In the simulators this plan has an average total of 5.72." in lab.inner_text()
    click(lab, "Try the real floor")
    assert "On a real floor with a slip of 35 % it earns −0.22. The best plan for this floor earns 0.79." in lab.inner_text()
    slide(lab, "Largest slip in training, in %", 60)
    slide(lab, "Smallest slip in training, in %", 20)
    slide(lab, "Largest slip in training, in %", 50)
    assert "Trained with a slip of 20 to 50 %. In the simulators this plan has an average total of 0.59." in lab.inner_text()     # (1.601 + 1.408 + 1.143 + 0.791 + 0.340 - 0.226 - 0.923) / 7
    click(lab, "Try the real floor")
    assert "it earns 0.79. The best plan for this floor earns 0.79." in lab.inner_text()
    slide(lab, "Smallest slip in training, in %", 60)                  # the largest one has to follow
    click(lab, "Try the real floor")
    assert "Trained with a slip of 60 %." in lab.inner_text() and "it earns 0.6." in lab.inner_text()
    assert lab.page.problems == []
