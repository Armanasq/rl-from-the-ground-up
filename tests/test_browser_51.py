"""The interactive parts of chapter 51. Counts are compared with the exact shares, the pull with a sum over all groups in Python."""
import json
import math
import re

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def page(browser):
    return browser("51-grpo")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_spend(page):
    data = json.loads((ROOT / "chapters/51-grpo/data/groups.json").read_text())
    game = part(page, "How to spend 128 answers")
    assert "16 sums with 8 answers each" in game.inner_text()
    for kind, name in (("three", "Three digits"), ("mixed", "Three and four digits")):
        game.get_by_role("button", name=name, exact=True).click()
        shares = [x["p"] for x in data[kind]["sums"]]
        for size in (2, 16):
            game.get_by_role("button", name=f"{size} answers for each sum", exact=True).click()
            groups, seen = 128 // size, []
            for _ in range(6):
                game.get_by_text("Write 128 answers").click()
                page.wait_for_function("n => document.querySelector(\".gridworld[aria-label^='How to spend']\").innerText.includes(`of ${n} sums have right and wrong`)", arg=groups)
                seen.append(int(re.search(r"(\d+) of \d+ sums have right and wrong", game.inner_text()).group(1)))
                game.get_by_role("button", name=f"{size} answers for each sum", exact=True).click()          # clears the board
                assert f"{groups} sums with {size} answers each" in game.inner_text()
            mixed = [1 - p ** size - (1 - p) ** size for p in shares]
            want, chance = groups * sum(mixed) / len(mixed), sum(mixed) / len(mixed)
            assert abs(sum(seen) / 6 - want) < 4.5 * math.sqrt(groups * chance * (1 - chance) / 6) + 1e-9, (kind, size, seen, want)
        game.get_by_text("Show the noise").click()
        words = game.inner_text()
        assert all(re.search(rf"^{size}\s+{round(data[kind]['noise'][str(size)])}$", words, re.M) for size in (2, 4, 8, 16, 32))
    assert page.problems == []


def test_scatter(page):
    game = part(page, "What the scatter does to the pull")
    for share, group in ((50, 8), (1, 64), (90, 2), (25, 4)):
        game.get_by_label("Share of right answers in %").fill(str(share))
        game.get_by_label("Answers for each question").fill(str(group))
        p = share / 100
        pull = sum(math.comb(group, k) * p ** k * (1 - p) ** (group - k) * math.sqrt(k * (group - k)) for k in range(group + 1)) / (group * p * (1 - p))
        words = game.inner_text().replace("−", "-")
        assert abs(float(re.search(r"Pull (\d+(?:\.\d+)?)", words).group(1)) - pull) < 0.0051 and abs(float(re.search(r"without the scatter (\d+(?:\.\d+)?)", words).group(1)) - (1 - 1 / group)) < 0.0051
        k, up, down = re.search(rf"With (\d+) right of {group}, a right answer has the weight (\d+(?:\.\d+)?) and a wrong one (-\d+(?:\.\d+)?)", words).groups()
        k, up, down = int(k), float(up), float(down)
        assert abs(k * up + (group - k) * down) < 0.006 * group and abs(k * up ** 2 + (group - k) * down ** 2 - group) < 0.06 * group              # average 0, scatter 1
        assert abs(float(re.search(r"in ([\d.]+) % of the groups", words).group(1)) - 100 * (p ** group + (1 - p) ** group)) < 0.051
    game.get_by_text("Start again").click()
    assert "With 4 right of 8" in game.inner_text()
    assert page.problems == []
