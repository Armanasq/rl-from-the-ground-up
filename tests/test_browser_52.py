"""The interactive parts of chapter 52. The pushes are typed from a calculation by hand, the probabilities come from a separate loop, the ratios from the data file."""
import json
import math
import re

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def page(browser):
    return browser("52-variants")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def words(game):
    return game.inner_text().replace("−", "-")


def test_five(page):
    game = part(page, "Five programs")
    # rewards of the hard sum 1 and seven 0: average 1/8, scatter root(7)/8, weights root(7) and -1/root(7). The strongest push is always that of 7634
    long, root = 1 / 5, math.sqrt(7)
    by_length = [1 / 4, 1 / 12, -1 / 4, -1 / 8, root * long, -long / root]
    want = {"GRPO": by_length, "GSPO": by_length, "Dr. GRPO": [1 / 2, 1 / 2, -1 / 2, -1 / 2, 7 / 8, -1 / 8], "RLOO": [4 / 7, 4 / 7, -4 / 7, -4 / 7, 1, -1 / 7], "DAPO": [1, 1, -1, -1, root, -1 / root]}
    game.get_by_role("button", name="3 different pictures", exact=True).click()
    for i, (name, push) in enumerate(want.items()):
        game.get_by_role("button", name=name, exact=True).click()
        numbers = [float(x) for x in re.findall(r"(?:634|500,620,634|524|634,524|7634|7624) (-?\d+)[,.](?= |$)", words(game).split("the strongest is 100.")[1].split("\n")[0])]
        assert len(numbers) == 6 and all(abs(a - 100 * b / push[4]) < 0.51 for a, b in zip(numbers, push)), (name, numbers)
    assert "There are three, as you said" in words(game)
    game.get_by_label("Right answers to the hard sum").fill("0")
    assert "nobody pushes them" in words(game)
    game.get_by_text("Start again").click()
    assert "Seen 1 of 5" in words(game) and page.problems == []


def follow(start, tokens, by_length, steps=2000):
    p, z, path = list(start), [0.0, 0.0, 0.0], [list(start)]
    for _ in range(steps):
        push = [((i == 0) - p[0]) / (tokens[i] if by_length else sum(a * b for a, b in zip(start, tokens))) for i in range(3)]
        z = [z[i] + p[i] * (push[i] - sum(a * b for a, b in zip(p, push))) for i in range(3)]
        total = sum(q * math.exp(v) for q, v in zip(start, z))
        p = [q * math.exp(v) / total for q, v in zip(start, z)]
        path.append(p)
    return path


def test_three(page):
    game = part(page, "A right answer and two wrong ones")
    for share, tokens in ((20, (20, 2, 50)), (1, (50, 2, 50)), (30, (10, 40, 5))):
        for label, value in zip(("Right answer, tokens", "First wrong answer, tokens", "Second wrong answer, tokens", "Right at the start in %"), (*tokens, share)):
            game.get_by_label(label).fill(str(value))
        for name, by_length in (("Each by its own length", True), ("All by the same number", False)):
            game.get_by_role("button", name=name, exact=True).click()
            page.wait_for_function("() => document.querySelector(\".gridworld[aria-label^='A right answer and two']\").innerText.includes('Step 2000.') && /right answer (reached|has not)/.test(document.querySelector(\".gridworld[aria-label^='A right answer and two']\").innerText)")
            path = follow((share / 100, (1 - share / 100) / 2, (1 - share / 100) / 2), tokens, by_length)
            now = [float(x) for x in re.search(r"Right ([\d.]+) %, first wrong ([\d.]+) %, second wrong ([\d.]+) %", words(game)).groups()]
            assert all(abs(a - 100 * b) < 0.051 for a, b in zip(now, path[-1])), (share, tokens, name, now, path[-1])
            top = max(max(p[1], p[2]) for p in path)
            rose = re.search(r"to ([\d.]+) %, although", words(game))
            assert (rose is None) == (top < path[0][1] + 5e-4) and (rose is None or abs(float(rose.group(1)) - 100 * top) < 0.051)
    game.get_by_text("Start again").click()
    assert "Step 0. Right 20 %, first wrong 40 %, second wrong 40 %" in words(game).replace(".0 %", " %") and page.problems == []


def test_ratios(page):
    data, game = json.loads((ROOT / "chapters/52-variants/data/ratios.json").read_text()), part(page, "Three kinds of ratio")
    for steps, clip in (("4", 20), ("32", 3), ("1", 10)):
        game.get_by_role("button", name=f"after {steps} steps", exact=True).click()
        game.get_by_label("Clip range in %").fill(str(clip))
        got = [float(x) for x in re.search(r"([\d.]+) % of the tokens, ([\d.]+) % of the geometric means, ([\d.]+) % of the products", words(game)).groups()]
        want = [100 * sum(not 1 - clip / 100 <= x <= 1 + clip / 100 for x in data[steps][k]) / len(data[steps][k]) for k in ("token", "mean", "product")]
        assert all(abs(a - b) < 0.051 for a, b in zip(got, want)), (steps, clip, got, want)
    assert page.problems == []
