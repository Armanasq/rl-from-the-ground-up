"""The interactive parts of chapter 16, against numbers worked out by hand."""
import re

import pytest


def part(page, name):
    return page.locator(f".gridworld[aria-label='{name}']")


def click(where, name):
    where.get_by_role("button", name=name, exact=True).click()


def slide(where, name, value):
    where.get_by_label(name).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def promise(text):
    return float(re.search(r"promises (−?[\d.]+) points", text)[1].replace("−", "-"))


def test_ring(browser):
    game = part(browser("16-double"), "Game: a ring where nothing can be earned")
    slide(game, "Your guess for the promise after 500 sweeps", 2)
    click(game, "500 sweeps")
    # 0.1 (m - 1)/(m + 1) (1 - 0.99^500)/0.01; the average of 12 rooms scatters by less than 0.1 around it, far less than 0.5
    assert promise(game.inner_text()) == pytest.approx(5.96, abs=0.5) and "You had guessed 2." in game.inner_text()
    for doors, want in ((1, 0), (10, 8.13)):
        slide(game, "Actions in every room", doors)
        assert "Nothing can be earned here." in game.inner_text()
        click(game, "500 sweeps")
        assert promise(game.inner_text()) == pytest.approx(want, abs=0.5)
    game.get_by_role("checkbox").check()
    click(game, "50 sweeps")
    click(game, "1 sweep")
    assert "After 51 sweeps" in game.inner_text() and abs(promise(game.inner_text())) < 0.7
    game.get_by_role("checkbox").uncheck()
    click(game, "Start again")
    assert game.get_by_label("Your guess").is_enabled()


def test_targets(browser):
    drill = part(browser("16-double"), "Work out both targets")
    drill.get_by_label("DQN target", exact=True).first.fill("6")
    drill.get_by_label("Double DQN target").fill("3")
    click(drill, "Check")
    assert "Both are right." in drill.inner_text() and "1 of 1 solved" in drill.inner_text() and "1 + 0.5 × 4 = 3" in drill.inner_text()
    for _ in range(12):
        click(drill, "Next one")
        task = drill.evaluate("e => e.task")
        single = task["reward"] + (0 if task["end"] else 0.5 * max(task["copy"]))
        double = task["reward"] + (0 if task["end"] else 0.5 * task["copy"][task["net"].index(max(task["net"]))])
        drill.get_by_label("DQN target", exact=True).first.fill(str(single))
        drill.get_by_label("Double DQN target").fill(str(double + 1))
        click(drill, "Check")
        assert "The DQN target is right, the other one is not." in drill.inner_text()
    assert "1 of 13 solved" in drill.inner_text()


def test_lessons(browser):
    lab = part(browser("16-double"), "One lesson for every action")
    click(lab, "Action 1")
    text = lab.inner_text()                                      # 10 x 0.3 x (2 - 1/5) and 10 x 0.3 x (1 - 1/5)
    assert "moved by 5.4 and each other one by 2.4" in text and "Plain: 5.4, 0, 0, 0, 0." in text and "Dueling: 5.4, 2.4, 2.4, 2.4, 2.4, made of V = 3" in text
    click(lab, "Start again")
    for _ in range(3):
        click(lab, "One lesson each")
    assert "plain after 15 lessons, dueling after 11 lessons" in lab.inner_text()
    slide(lab, "Right value of action 5", 0)
    for _ in range(5):
        click(lab, "One lesson each")
    assert "plain after 14 lessons, dueling after 25 lessons" in lab.inner_text()
