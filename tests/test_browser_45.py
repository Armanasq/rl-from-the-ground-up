"""The interactive parts of chapter 45. The expected numbers are hand calculations, or come from scratch.py on the same runs."""
import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest
from test_browser_41 import click, part, slide

CHAPTER = Path(__file__).resolve().parents[1] / "chapters/45-judging"
DATA = json.loads((CHAPTER / "data/judging.json").read_text())


def rows(node):
    return [[c.replace("−", "-") for c in node.locator("tbody tr").nth(i).locator("td").all_inner_texts()] for i in range(node.locator("tbody tr").count())]


def test_weigh(browser):
    lab = part(browser("45-judging"), "Four estimates from one log")
    assert "The log is empty." in lab.inner_text()
    for name in ("One more run", "Ten more runs", "100 more runs"):
        click(lab, name)
    text = lab.inner_text()
    assert "111 runs in the log" in text and 0 <= int(re.search(r"(\d+) with a weight above 0", text)[1]) <= 20
    assert "has the weight 0" in text or re.search(r"all like the expert. Its weight is [\d.]+", text)
    click(lab, "Show the true value")
    assert ["true value", "1.23"] in rows(lab)
    click(lab, "1000 more runs")
    assert abs(float(rows(lab)[1][1]) - 1.23) < 0.5                              # fitted values are close after 1111 runs
    click(lab, "Empty the log")
    assert "0 runs in the log" in lab.inner_text()


@pytest.mark.filterwarnings("ignore:The pynvml:FutureWarning")                 # PyTorch says this on import when an old package is installed
def test_same_numbers_as_python(browser):
    """The same 200 runs go through judging.js and through scratch.py."""
    s = runpy.run_path(str(CHAPTER / "scratch.py"))
    log, judged, columns = s["drive"](s["careless"](0.6), 200, np.random.default_rng(3)), s["careless"](0), np.array([0, 1, 2, 0, 2, 0, 1, 2, 3])
    ratio = (judged / s["careless"](0.6))[log["room"], log["action"]]
    runs = [[dict(room=int(a), action=int(b), reward=float(c), to=int(d), ratio=float(r)) for a, b, c, d, r in zip(*(log[k][i] for k in ("room", "action", "reward", "to")), ratio[i]) if a < 8] for i in range(200)]
    got = browser("45-judging").evaluate("async ([page, runs]) => (await import('./judging.js')).estimates(page, runs)", [DATA, runs])
    good, poor = s["fitted_values"](log, judged, rounds=100), s["fitted_values"](log, judged, columns, rounds=100)
    want = [s["one_weight"](log["reward"], ratio).mean(), judged[0] @ good[0], judged[0] @ poor[0], s["doubly_robust"](log, ratio, poor, judged).mean()]
    assert np.allclose(got, want, atol=2e-3)                                     # the page has its ratios with four digits


def test_two_mistakes(browser):
    lab = part(browser("45-judging"), "Two mistakes")
    assert all(row[2] == "0" for row in rows(lab))
    slide(lab, "Mistake in the values, %", 100)
    assert [row[2] == "0" for row in rows(lab)] == [False, True, True]
    slide(lab, "Mistake in the driver's probabilities, %", 100)
    values, weights, both = (float(row[1]) for row in rows(lab))
    assert abs(values + 0.68) < 0.01 and both > 15 and weights > both            # the numbers of the text
    slide(lab, "Mistake in the values, %", 0)
    assert rows(lab)[2][2] == "0"
