"""The interactive parts of chapter 61. The expected numbers are computed here from the stored runs, not read from the page."""
import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "chapters/61-project"
DATA = json.loads((HERE / "data/page.json").read_text())
FULL = json.loads((HERE / "results.json").read_text())


@pytest.fixture(scope="module")
def page(browser):
    return browser("61-project")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_stop_game(page):
    box = part(page, "Game: which run ends badly")
    press = lambda name: box.get_by_role("button", name=name).click()
    press("Start again")
    right = 0
    for k in range(10):
        four = box.evaluate("e => e.four")
        ends = [DATA["runs"][r][-1] for r in four]
        bad = [i for i, v in enumerate(ends) if v < 0.5]
        assert len(set(four)) == 4 and len(bad) == 1
        assert f"Round {k + 1} of 10" in box.locator(".big").inner_text()
        assert "At the end" not in box.inner_text()                    # the answer is not on the page before the choice
        pick = bad[0] if k % 2 else (bad[0] + 1) % 4
        press(f"Stop run {pick + 1}")
        said = box.locator(".big").inner_text()
        assert said == ("Right, this run ends badly." if k % 2 else f"Run {pick + 1} ends well. Run {bad[0] + 1} ends badly.")
        shown = [float(v.replace("−", "-")) for v in re.search(r"At the end: (.*)\.$", box.locator("p").nth(1).inner_text())[1].split(", ")]
        assert all(abs(a - b) < 0.006 for a, b in zip(shown, ends))
        right += k % 2
        if k < 9:
            press("Next four runs")
    assert f"You stopped the bad run in {right} rounds of 10" in box.inner_text()
    assert box.get_by_role("button", name="Next four runs").is_disabled()
    press("Start again")
    assert "Round 1 of 10" in box.locator(".big").inner_text()


def test_six_tasks(page):
    box = part(page, "One setting for six tasks")
    slider = box.locator("input[type=range]")
    for learner, name in (("last", "Last table"), ("averaged", "Mean table"), ("cooled", "Cooled step"), ("falling", "Falling step")):
        box.get_by_role("button", name=name).click()
        assert box.get_by_role("button", name=name).get_attribute("aria-pressed") == "true"
        means = []
        for place in range(1, 9):
            slider.fill(str(place))
            said = box.locator(".big").inner_text()
            setting, mean = re.search(r"= ([\d.]+): mean over the six tasks ([\d.]+)\.$", said).groups()
            cell = DATA["tuning"][learner][setting]
            assert abs(float(mean) - sum(cell["mean"]) / 6) < 0.0006
            means.append((float(mean), float(setting)))
            assert box.locator("rect").count() == 6
        assert max(means)[1] == FULL["chosen"][learner]               # the best place of the slider is the setting that the tuning chose
