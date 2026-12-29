"""The interactive parts of chapter 43. The expected numbers are hand calculations or come from the text."""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "chapters/43-offline-actors/data/actors.json"


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def numbers(text):
    return [float(x.replace("−", "-")) for x in re.findall(r"[−-]?\d+(?:\.\d+)?", text)]


def test_follow(browser):
    game, page = part(browser("43-offline-actors"), "Game: follow the critic or the log?"), json.loads(DATA.read_text())
    push, onward = (game.get_by_role("button", name=name) for name in ("Push", "Next state"))
    lost = []
    for k, state in enumerate(page["states"]):
        nearest = min(page["torques"], key=lambda a: abs(a - state["logged"]))
        slide(game, "Trust in the critic", 0)                                     # without trust the robot repeats the driver
        assert f"State {k + 1} of {len(page['states'])}" in game.inner_text()
        assert abs(numbers(game.locator("p.big").inner_text())[0] - nearest) < 0.051
        push.click()
        torque, promise, truth, best = numbers(game.locator("p.big").inner_text())
        i = page["torques"].index(torque)
        assert abs(truth - state["truth"][i]) <= 0.51 and abs(best - max(state["truth"])) <= 0.51 and abs(promise - state["critic"][i]) <= 0.51
        lost.append(max(state["truth"]) - state["truth"][i])
        said = numbers(re.search(r"Your pushes.*", game.inner_text())[0])
        assert said[0] == said[1] and abs(said[0] - sum(lost) / len(lost)) < 0.006
        if k + 1 < len(page["states"]):
            onward.click()
    game.get_by_role("button", name="Start again").click()
    assert "State 1 of" in game.inner_text() and "Points lost" not in game.inner_text()


def test_balance(browser):
    lab = part(browser("43-offline-actors"), "Where the pulls balance")
    assert "The balance is at 2.25. The average is 2.25 and the largest value 6." in lab.inner_text()       # (0 + 1 + 2 + 6) / 4
    slide(lab, "τ", 0.9)
    # only 6 is above: 0.9 (6 - m) = 0.1 (3 m - 3), so m = 5.7 / 1.2
    assert "The balance is at 4.75." in lab.inner_text() and "Both sides pull with 1.13." in lab.inner_text()
    slide(lab, "Value of the best action", 2)
    slide(lab, "τ", 0.5)
    assert "The balance is at 1.25." in lab.inner_text()
