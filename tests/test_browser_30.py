"""The interactive parts of chapter 30. The expected numbers are hand calculations or come from the tables of the text."""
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


def numbers(text):
    return [float(x.replace("−", "-")) for x in re.findall(r"−?\d+(?:\.\d+)?", text)]


def test_shares(browser):
    game = part(browser("30-sac"), "Game: three doors")
    for _ in range(3):
        text = game.inner_text()
        *pays, alpha = numbers(re.search(r"The doors pay (.*) times the entropy", text)[1])
        powers = [math.exp(p / alpha) for p in pays]
        best, value = [x / sum(powers) for x in powers], alpha * math.log(sum(powers))
        # a third each: the average pay plus the temperature times 1.10
        slide(game, "Door 1, %", 50)
        slide(game, "Door 2, %", 50)
        half = (pays[0] + pays[1]) / 2 + alpha * math.log(2)
        assert numbers(re.search(r"together (−?[\d.]+)", game.inner_text())[1])[0] == pytest.approx(half, abs=0.006)
        if value - half > 0.03:                                    # closer than 0.02 ends the round at once
            click(game, "Hand in")
            assert numbers(re.search(r"you are ([\d.]+) below", game.inner_text())[1])[0] == pytest.approx(value - half, abs=0.006)
        slide(game, "Door 2, %", 0)
        slide(game, "Door 1, %", round(100 * best[0]))
        slide(game, "Door 2, %", round(100 * best[1]))
        click(game, "Hand in")
        shown = numbers(re.search(r"The best shares are (.*) You got", game.inner_text())[1])
        assert shown == pytest.approx([*(100 * x for x in best), value], abs=0.6)
        assert shown[-1] == pytest.approx(value, abs=0.006)
        click(game, "New round")
    assert len(numbers(re.search(r"in your rounds: (.*)", game.inner_text())[1])) == 3


def test_flat(browser):
    lab = part(browser("30-sac"), "The flat with a temperature")
    for heat, reward, surprise, moves, down in ((0.3, 3.62, 2.18, 6.8, 91), (0.1, 4.12, 0.02, 6.3, 100), (0.6, -1.70, 13.23, 12.1, 51), (0.7, -11.62, 28.21, 22.1, 38)):      # the table of the text
        slide(lab, "Temperature", heat)
        text = lab.inner_text()
        assert numbers(re.search(r"From A a run brings (.*) moves", text)[1]) == pytest.approx([reward, moves], abs=0.011)
        found = numbers(re.search(r"add up to (.*)", text)[1])
        assert found == pytest.approx([surprise, reward, heat, surprise, reward + heat * surprise, down], abs=0.02)
    click(lab, "Start again", "Walk once")
    lab.get_by_text("This run took").wait_for(timeout=60_000)
    moves, got, runs, average = numbers(re.search(r"This run took (.*)", lab.inner_text())[1])
    assert runs == 1 and got == average and got + moves - 1 in (3, -10, 10)           # a move costs 1, the last one brings 3, -10 or 10


def test_two_peaks(browser):
    lab = part(browser("30-sac"), "Two peaks")
    value = lambda: numbers(re.search(r"the policy is worth (−?[\d.]+)\. The best density is worth (−?[\d.]+)", lab.inner_text())[0])
    assert value()[-1] == pytest.approx(0.80, abs=0.006)                      # table of the text
    assert "left peak 36 %" in lab.inner_text()
    click(lab, "One step")
    assert "After 1 step " in lab.inner_text()
    for start, heat, want in (("-0.55", 0.2, 0.59), ("0.5", 0.2, 0.71), ("-0.55", 1, 1.16)):
        lab.get_by_label("Start").select_option(start)
        slide(lab, "Temperature", heat)
        click(lab, "Run")
        lab.get_by_text("After 3000 steps").wait_for(timeout=90_000)
        assert value()[-2] == pytest.approx(want, abs=0.015)
    assert value()[-1] == pytest.approx(1.20, abs=0.006)
    # exercise 5: from the left peak at 0.2, over the single hill at 0.5, back to 0.2. It ends on the right, with the mean 0.43 of the optimiser
    lab.get_by_label("Start").select_option("-0.55")
    for heat, steps in ((0.2, 3000), (0.5, 6000), (0.2, 9000)):
        slide(lab, "Temperature", heat)
        click(lab, "Run")
        lab.get_by_text(f"After {steps} steps").wait_for(timeout=90_000)
    assert value()[-2] == pytest.approx(0.71, abs=0.015)
    assert numbers(re.search(r"mean before squashing is (−?[\d.]+)", lab.inner_text())[1])[0] == pytest.approx(0.43, abs=0.05)
