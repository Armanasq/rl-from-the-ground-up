"""The interactive parts of chapter 62. Expected numbers are worked out by hand from a hum that is right in 70 % of the cases."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("62-memory")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_two_doors(page):
    game = part(page, "Game: two doors")
    chance = {0: "50 %", 1: "70 %", 2: "84 %", 3: "93 %", 4: "97 %"}           # 0.7^d / (0.7^d + 0.3^d)
    game.get_by_text("Show the chances").click()
    for _ in range(6):
        game.get_by_text("Listen", exact=True).click()
        heard = re.search(r"Heard so far: (.*)\.", game.inner_text()).group(1).split(", ")
        lead = heard.count("left") - heard.count("right")
        if abs(lead) in chance:
            side = "behind the left door" if lead >= 0 else "Behind the right door"
            assert f"{side}: {chance[abs(lead)]}" in game.inner_text()
    left = game.evaluate("e => e.left")
    game.get_by_text("Open the left door" if left else "Open the right door").click()
    assert "The charger. This round brought 7." in game.locator(".big").inner_text()          # 10 - 6 x 0.5
    game.get_by_text("Next round").click()
    left = game.evaluate("e => e.left")
    game.get_by_text("Open the right door" if left else "Open the left door").click()
    assert "The stairs. This round brought −20." in game.locator(".big").inner_text()
    assert "2 rounds, −6.5 per round on average." in game.inner_text()


def test_ring(page):
    game = part(page, "Game: where is the robot")
    lamps, belief = (0, 1, 4), [1 / 8] * 8

    def weigh(belief):
        lamp = "reports a lamp" in game.locator(".big").inner_text()
        belief = [b * (0.9 if (r in lamps) == lamp else 0.1) for r, b in enumerate(belief)]
        return [b / sum(belief) for b in belief]

    belief = weigh(belief)
    for step in range(12):
        if step % 4 == 3:
            game.get_by_text("Stay and look again").click()
        else:
            game.get_by_text("Drive on").click()
            belief = [0.2 * belief[r] + 0.8 * belief[r - 1] for r in range(8)]
        belief = weigh(belief)
        assert game.evaluate("e => e.belief") == pytest.approx(belief, abs=1e-9)
    room = game.evaluate("e => e.room")
    game.locator("select").select_option(str(room))
    game.get_by_text("This is where it is").click()
    assert f"Right, the robot is in room {room}." in game.inner_text() and "right after 12 moves" in game.inner_text()


def test_rules(page):
    tester = part(page, "How sure")
    lead, right, cost = tester.locator("input").all()
    move = lambda box, value: box.evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", value)
    said = tester.locator(".big")
    assert "earns 0.5 per round" in said.inner_text() and "Another lead earns more" in tester.inner_text()
    move(lead, 3)
    assert "right in 93 % of the rounds, takes 6.4 hums and earns 4.61" in said.inner_text() and "No other lead earns more" in tester.inner_text()
    tester.get_by_text("Run 1000 rounds").click()
    mean = float(re.search(r"1000 rounds gave ([−\d.]+)", tester.inner_text()).group(1).replace("−", "-"))
    assert abs(mean - 4.61) < 1.6                                              # five standard errors: 8.2 / sqrt(1000) x 5 = 1.3
    move(right, 95), move(lead, 2)
    assert "earns 8.81" in said.inner_text() and "No other lead earns more" in tester.inner_text()
    move(cost, 0)
    assert "Another lead earns more" in tester.inner_text()
