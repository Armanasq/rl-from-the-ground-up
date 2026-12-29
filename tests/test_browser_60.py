"""The interactive parts of chapter 60. Expected numbers come from the 1000 studies of validate.py and from the plan's rule applied here once more."""
import json
import math
import re
from pathlib import Path

import pytest

DATA = json.loads((Path(__file__).resolve().parents[1] / "chapters/60-reproduction/data/studies.json").read_text())
FULL = json.loads((Path(__file__).resolve().parents[1] / "chapters/60-reproduction/results.json").read_text())["summary"]


@pytest.fixture(scope="module")
def page(browser):
    return browser("60-reproduction")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_study_again(page):
    box = part(page, "The study of 1988")
    press = lambda name: box.get_by_role("button", name=name).click()
    press("Start again")
    assert box.locator("circle.printed").count() == 7
    press("Run one study")
    said = box.locator(".big").inner_text()
    assert said.startswith("Study 1: 0.1")
    press("Run 50 studies")
    ours = box.evaluate("e => e.ours")
    assert len(ours) == 51
    for i, lam in enumerate(DATA["lambda3"]):                        # the program in JavaScript against the one in Python
        mean, spread = sum(y[i] for y in ours) / 51, (DATA["rows"]["10 walks"]["3"][i][2] - DATA["rows"]["10 walks"]["3"][i][1]) / 3.92
        assert abs(mean - DATA["rows"]["10 walks"]["3"][i][0]) < 4 * spread / math.sqrt(51), lam
    detail = box.locator("p").last.inner_text()
    assert "Printed: 0.189 and 0.24" in detail and "In 0 of 51 studies" in detail and detail.endswith("in 0.")
    press("Start again")
    assert "seven printed dots" in box.locator(".big").inner_text()


def test_one_change(page):
    box = part(page, "One change")
    big, slider = box.locator(".big"), box.locator("input[type=range]")
    assert big.inner_text() == "Figure 3 does not agree, figure 5 does not agree."
    for walks in range(3, 11):
        slider.fill(str(walks))
        fits = [FULL[f"{walks} walks"]["fits"][k] for k in "35"]
        want = [low[0] - r <= x <= low[1] + r for f, x, y, r in ((fits[0], DATA["published"]["3"][0], DATA["published"]["3"][-1], 0.0003), (fits[1], DATA["published"]["5"][3], DATA["published"]["5"][-1], 0.0005))
                for low, x in ((f["level"], x), (f["gap"], y - x))]
        both = [want[0] and want[1], want[2] and want[3]]
        text = big.inner_text()
        assert text == ("Both figures agree." if all(both) else f"Figure 3 {'agrees' if both[0] else 'does not agree'}, figure 5 {'agrees' if both[1] else 'does not agree'}."), walks
        assert (walks == 5) == all(both)
    box.get_by_role("button", name="Trace set to 1").click()
    assert slider.input_value() == "10" and "Figure 3 does not agree, figure 5 does not agree." == big.inner_text()
    assert "Changed: trace set to 1" in box.inner_text()
    box.get_by_role("button", name="Change after each move").click()
    assert big.inner_text() == "Figure 3 is not touched, figure 5 does not agree."
    assert float(re.search(r"Figure 5 at λ = 0.3: ([\d.]+),", box.inner_text())[1]) == pytest.approx(DATA["rows"]["weights change after each move"]["5"][3][0], abs=6e-4)
    box.get_by_role("button", name="Change after each move").click()
    assert "as the paper describes it" in box.inner_text()
