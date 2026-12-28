"""The interactive parts of the rendered pages. Needs `quarto render` first and playwright; skipped without them.

The expected numbers are the ones done by hand in the text, not read from the page's own code.
The browser is Chrome; ENGINE=webkit or ENGINE=firefox takes another one, after `playwright install` has fetched it.
"""
import functools
import http.server
import os
import re
import threading
from pathlib import Path

import pytest

sync = pytest.importorskip("playwright.sync_api")
BOOK = Path(__file__).resolve().parents[1] / "_book"
PARTS = {"00-the-problem": 4, "01-probability": 3, "02-descent": 3, "03-bandits": 2, "04-markov": 2, "05-decisions": 3, "06-values": 3, "07-solving": 2,
         "08-runs": 3, "09-errors": 2, "10-sarsa": 2, "11-q-learning": 3, "12-traces": 2, "13-features": 2}       # interactive parts per chapter
if not all((BOOK / f"chapters/{name}/index.html").exists() for name in PARTS):
    pytest.skip("run `quarto render` first", allow_module_level=True)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def browser():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(BOOK)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync.sync_playwright() as p:
        engine = os.environ.get("ENGINE")
        browser = getattr(p, engine).launch() if engine else p.chromium.launch(channel="chrome")

        def visit(name):
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.problems = []
            page.on("pageerror", lambda e: page.problems.append(str(e)))
            page.on("console", lambda m: page.problems.append(m.text) if m.type == "error" and not m.location["url"].endswith("favicon.ico") else None)
            page.goto(f"http://127.0.0.1:{server.server_port}/chapters/{name}/index.html")
            page.wait_for_function(f"document.querySelectorAll('.gridworld').length === {PARTS[name]}", timeout=30000)
            return page

        yield functools.lru_cache(None)(visit)
        browser.close()
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def page(browser):
    return browser("00-the-problem")


@pytest.fixture(scope="module")
def luck(browser):
    return browser("01-probability")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_blind_game(page):
    game = part(page, "Game")
    sign = {v: k for k, v in game.evaluate("e => e.meaning").items()}
    assert sorted(sign) == ["down", "left", "right", "up"]
    press = lambda route: [game.get_by_text(sign[move], exact=True).first.click() for move in route.split()]
    said = game.locator(".big[aria-live]")
    unknown = game.locator(".unknown:visible")
    assert unknown.count() == 11                                  # everything but room A
    press("up")
    assert "still in room A" in said.inner_text() and unknown.count() == 11
    press("right")
    assert "from room A to room B" in said.inner_text() and unknown.count() == 10
    press("down")                                                 # the dark cell shows itself when it is hit
    assert "still in room B" in said.inner_text() and unknown.count() == 9
    game.get_by_text("Start again").click()                       # an attempt can be left, and does not count
    assert "Finished attempts: none" in game.inner_text()
    for route, total in (("right right right", "+1"), ("down down right right right", "+6"), ("right right down right", "−13"), ("up right right right", "0")):
        press(route)
        assert f"total of {total}." in said.inner_text()
        assert game.get_by_text(sign["up"], exact=True).first.is_disabled()
        page.wait_for_timeout(450)                                # the robot glides for 0.35 s
        assert not game.evaluate("""e => { const r = e.querySelector('.robot').getBoundingClientRect();
            return [...e.querySelectorAll('svg text')].filter(t => t.checkVisibility({visibilityProperty: true})).some(t => { const b = t.getBoundingClientRect();
                return b.left < r.right && b.right > r.left && b.top + 3 < r.bottom && b.bottom - 3 > r.top; }); }"""), "the robot covers a label"
        game.get_by_text("Start again").click()
    assert "Finished attempts: +1, +6, −13, 0" in game.inner_text()
    assert unknown.count() == 0
    game.get_by_text("Show me the answer").click()
    assert f"{sign['up']} is up" in game.inner_text() and "5 moves and brings +6" in game.inner_text()
    press("right")                                                # the game goes on with the answer in view
    assert "from room A to room B" in said.inner_text()


def test_loop(page):
    loop = part(page, "The agent-environment loop")
    for _ in range(10):
        loop.get_by_text("Next message").click()
    text = loop.inner_text()
    assert "add up to +6" in text and "A₀ = down,  R₁ = −1,  S₁ = D" in text.replace("\xa0", " ") or "A₀ = down, R₁ = −1, S₁ = D" in " ".join(text.split())
    assert loop.get_by_text("Next message").is_disabled()


def test_policy_editor(page):
    editor = part(page, "Policy editor")
    assert "total +1." in editor.inner_text()

    def turn(room, times):
        cell = editor.locator(f"[aria-label^='Room {room},']")
        cell.focus()
        for _ in range(times):
            cell.press("Enter")
    turn("A", 1), turn("D", 2), turn("F", 1), turn("G", 2), turn("H", 1)      # down, down, right, right, right
    assert "A → D → F → G → H → charger, total +6." in editor.inner_text()
    turn("C", 1), turn("E", 1)                                                # down, down
    assert editor.locator("[aria-label='Room C, arrow down, total from here +8']").count() == 1
    turn("B", 2), turn("A", 3)                                                # A right, B left
    assert "never reaches an end. After 50 moves it has collected −50" in editor.inner_text()


def test_learner(page):
    player = part(page, "A recorded learner")
    slider = player.locator("input[type=range]")
    route = player.locator("polyline.path")
    assert "nothing is remembered" in player.inner_text() and not route.get_attribute("points")
    slider.fill("60")
    assert route.get_attribute("points")
    assert "leads to the charger" in player.inner_text()
    player.get_by_text("Never explores").click()
    slider.fill("60")
    assert "leads to the socket" in player.inner_text()
    player.get_by_text("Play", exact=True).click()
    page.wait_for_timeout(1200)
    player.get_by_text("Pause").click()
    assert 1 <= int(slider.input_value()) < 60


def test_bet(luck):
    game = part(luck, "Game")
    click = lambda text: game.get_by_text(text, exact=True).click()
    bet = game.get_by_text("Bet on blue", exact=True)
    assert bet.is_disabled()                                      # nothing seen yet
    click("Run blue once")
    assert "The blue robot brought" in game.inner_text() and "Blue: 1 run, average" in game.inner_text()
    assert game.locator("circle").count() == 1 and bet.is_disabled()
    for _ in range(20):
        click("Run both 10 times")
    west = next(c for c, route in game.evaluate("e => e.hides").items() if route == "west")
    averages = {c: float(v.replace("−", "-").replace("+", "")) for c, v in re.findall(r"(blue|orange): \d+ runs, average ([+−]?[\d.]*\d)", game.inner_text().lower())}
    assert averages[west] > max(v for c, v in averages.items() if c != west)          # wrong once in 2000 at 200 runs each
    click(f"Bet on {west}")
    text = game.inner_text()
    assert f"Right, {west} is the better route" in text and "4.12 on average" in text and "2.57" in text and "Bets that were right: 1 of 1" in text
    assert game.locator("polyline.path").count() == 2 and bet.is_disabled()
    click("New round")
    assert "no runs yet" in game.inner_text() and game.locator("circle").count() == 0
    click("Show me the answer")
    assert "Bets that were right: 1 of 1" in game.inner_text()    # looking is not a bet


def test_sampler(luck):
    part_ = part(luck, "From a random number")
    part_.get_by_text("E, down", exact=True).click()
    part_.get_by_text("Move once", exact=True).click()
    text = part_.inner_text()
    u = float(re.search(r"random number is (\d\.\d+)", text)[1])
    assert ("in room H" if u < 0.8 else "in room E" if u < 0.9 else "on the stairs") in text
    part_.get_by_text("Move 1000 times", exact=True).click()
    seen = [float(v) for v in re.findall(r"([\d.]+) %, expected", part_.inner_text())]
    assert len(seen) == 3 and abs(seen[0] - 80) < 6.4 and abs(seen[2] - 10) < 4.8     # 5 standard errors


def test_running_averages(luck):
    part_ = part(luck, "Running averages")
    for name, mean, error in (("West route", 4.12, 3.46 / 2000 ** 0.5), ("North route", 2.57, 5.82 / 2000 ** 0.5)):
        part_.get_by_text(name, exact=True).click()
        part_.get_by_text("Draw a series", exact=True).click()
        last = float(re.search(r"\+([\d.]+) after 2000 runs", part_.inner_text())[1])
        assert abs(last - mean) < 5 * error + 0.01


def click(place, *texts):
    for text in texts:
        place.get_by_text(text, exact=True).first.click()


def slide(place, name, value):
    place.get_by_label(name, exact=True).fill(str(value))


def test_dial(browser):
    game = part(browser("02-descent"), "Game")
    click(game, "Reading and direction")
    best, low, high = game.evaluate("e => e.best"), 0, 100
    for tests in range(1, 8):
        x = (low + high) // 2
        slide(game, "Dial", x)
        click(game, "Test this setting")
        if f"The best setting is {best}." in game.inner_text():
            break
        low, high = (x, high) if "A little higher" in game.inner_text() else (low, x)
    assert tests <= 6 and f"Your finished rounds: {tests} with direction" in game.inner_text()


def test_step_size(browser):
    steps = part(browser("02-descent"), "The size of a step")
    slide(steps, "Step size", 0.5)
    click(steps, "One step", "One step")
    assert "2 steps, w = 3.088." in steps.inner_text()            # 4.1177 times 1 - 0.5 squared
    slide(steps, "Step size", 2.1)
    click(steps, "Ten steps", "Ten steps", "Ten steps")
    assert "has left the picture" in steps.inner_text()


def test_sockets(browser):
    game = part(browser("03-bandits"), "Game")
    best = game.evaluate("e => e.chances").index(0.8) + 1
    click(game, f"Socket {best}")
    assert "Visit 1 of 60" in game.inner_text()
    for _ in range(12):
        click(game, "The same socket 5 more times")
    text = game.inner_text()
    assert "Visit 60 of 60" in text and "brings 48 charges on average" in text and "Regret of your finished days: 0" in text


def test_method_view(browser):
    view = part(browser("03-bandits"), "Inside a method")
    for name in ("Greedy", "UCB, c = 0.5", "Thompson sampling"):
        click(view, name, "200 visits")
        assert sum(int(n) for n in re.findall(r"(\d+) to socket", view.inner_text())) == 200


def test_where(browser):
    game = part(browser("04-markov"), "Game")
    truth = game.evaluate("e => e.truth")
    game.locator(f"[aria-label='Guess {dict(s='the socket', x='the stairs', c='the charger').get(truth, 'room ' + truth)}']").click()
    assert "Found. It is" in game.inner_text() and "Found 1 of 1" in game.inner_text()


def test_flow(browser):
    flow = part(browser("04-markov"), "Probability on the move")
    click(flow, "One move", "One move")
    assert "24 %" in flow.inner_text() and "64 %" in flow.inner_text()        # D and F after two moves on the west route


def test_rewards(browser):
    game = part(browser("05-decisions"), "Game")
    for k, answer in enumerate(("To the charger", "To the socket", "Round in circles", "To the charger", "Round in circles", "To the socket"), 1):
        click(game, answer)
        assert "Right." in game.inner_text() and f"{k} right so far" in game.inner_text()
        if k < 6:
            click(game, "Next")
    assert game.get_by_text("Play again", exact=True).is_enabled()


def test_clock_and_designer(browser):
    clock, own = part(browser("05-decisions"), "The clock"), part(browser("05-decisions"), "Your own rewards")
    slide(clock, "Moves left", 5)
    assert "With 5 moves left, the best action in A is right and brings 0.17" in clock.inner_text()
    slide(clock, "Moves left", 6)
    assert "the best action in A is down and brings 1.34" in clock.inner_text()
    slide(own, "Every move", 1)
    assert "goes round and round, for ever" in own.inner_text()


def test_prices(browser):
    game = part(browser("06-values"), "Game")
    for fair in ("4.12", "−0.2", "−24.62", "2.22"):
        click(game, "Watch one run")
        assert "Totals so far" in game.inner_text()
        click(game, "Buy 1000 runs")
        text = game.inner_text()
        mean = float(re.search(r"brought ([−\d.]+) each", text)[1].replace("−", "-"))
        assert f"The fair price is {fair}," in text and abs(mean - float(fair.replace("−", "-"))) < 5 * 24.1 / 1000 ** 0.5
        if fair != "2.22":
            click(game, "Next robot")
    assert "All four robots priced" in game.inner_text()


def test_patience_and_inspector(browser):
    patience, inside = part(browser("06-values"), "Patience"), part(browser("06-values"), "Inside a value")
    for g, action in ((0.78, "right"), (0.8, "down")):            # the change is at 0.79
        slide(patience, "Discount γ", g)
        assert f"The best action in A is {action}." in patience.inner_text()
    assert "v(E) = 6.21" in inside.inner_text() and [c.inner_text() for c in inside.locator("td:nth-child(3)").all()] == ["2.49", "6.21", "5.37", "−6.79"]
    click(inside, "Die")
    assert "v(E) = −9.75" in inside.inner_text()


def test_news(browser):
    game = part(browser("07-solving"), "Game")
    update = lambda rooms: [game.locator(f"[aria-label='Update room {r}']").click() for r in rooms]
    update("H")
    assert "H goes from 0 to 7.8." in game.inner_text()
    update("GFEDCB")
    assert "All 8 arrows are right after 7 updates." in game.inner_text()
    click(game, "Start again")
    update("ABHGE")
    assert "All 8 arrows are right after 5 updates." in game.inner_text()


def test_own_floor(browser):
    floor = part(browser("07-solving"), "Your own floor")
    click(floor, "Solve")
    assert "Solved after 37 sweeps." in floor.inner_text()        # the same map in scratch.py
    cell = floor.locator("[data-at='0,0']")
    cell.focus()
    cell.press("Enter")
    assert cell.get_attribute("aria-label").endswith("wall. Change it") and "Then solve" in floor.inner_text()


def number(text):
    return float(text.replace("−", "-").replace("+", ""))


def hand(cards):
    """The sum of a hand: an ace counts 11 if that is not too much."""
    total = sum(1 if c == "ace" else int(c) for c in cards)
    return total + 10 if "ace" in cards and total <= 11 else total


def test_cards(browser):
    game = part(browser("08-runs"), "Game")
    for k in range(12):
        mine = hand(re.search(r"Your cards: ([^.]+)\.", game.inner_text())[1].split(", "))
        assert f"Your sum is {mine}" in game.inner_text()
        click(game, "Stop")
        text = game.inner_text()
        dealer = hand(re.search(r"The dealer has (.+?), which makes", text)[1].split(", "))
        assert dealer >= 17 and ("You win" in text) == (dealer > 21 or mine > dealer) and ("You lose" in text) == (mine < dealer <= 21)
        click(game, "Next hand")
    assert "12 hands finished" in game.inner_text()
    click(game, "How well did I choose?")
    assert "12 choices" in game.inner_text()


def test_threshold_and_loop(browser):
    rule, loop = part(browser("08-runs"), "One number"), part(browser("08-runs"), "An average")
    slide(rule, "Stop from a sum of", 16)
    assert "brings −0.075 per hand. The best rule brings −0.047." in rule.inner_text()
    click(loop, "1000 runs")
    good = int(re.search(r"1000 runs, (\d+) with a weight", loop.inner_text())[1])
    assert abs(good - 1000 / 11) < 5 * 9.1                        # 0.05 / (1 - 0.45) of the runs get through


def test_worth_of_a(browser):
    game = part(browser("09-errors"), "Game")
    slide(game, "B is worth", 0.75), slide(game, "A is worth", 0.75)
    click(game, "These are my numbers", "Continue in the first world")
    assert float(re.search(r"it is ([\d.]+) off", game.inner_text())[1]) < 0.07
    click(game, "Continue in the second world")
    assert "it is 0.75 off" in game.inner_text()


def test_two_learners(browser):
    race = part(browser("09-errors"), "Two learners")
    td, mc, path = [0, .5, .5, .5, .5, .5, 0], [0, .5, .5, .5, .5, .5, 0], []
    for _ in range(60):
        click(race, "One step")
        a, b = re.search(r"From (\d) to (the left exit|the right exit|\d)", race.inner_text()).groups()
        a, b = int(a), {"the left exit": 0, "the right exit": 6}.get(b) if len(b) > 1 else int(b)
        path.append(a)
        td[a] += 0.1 * ((b == 6 if b in (0, 6) else td[b]) - td[a])
        if b in (0, 6):
            for room in path:
                mc[room] += 0.1 * ((b == 6) - mc[room])
            path = []
        seen = race.evaluate("e => e.values")
        assert seen["td"] == pytest.approx(td) and seen["mc"] == pytest.approx(mc)


def test_cliff(browser):
    game, routes = part(browser("10-sarsa"), "Game"), part(browser("10-sarsa"), "Which route")
    click(game, "1000 drives along the middle row")
    mean, exact = [number(x) for x in re.search(r"Average total ([−\d.]*\d)\. The exact value is ([−\d.]*\d)", game.inner_text()).groups()]
    assert abs(mean - exact) < 5 and exact < -13
    slide(routes, "Share of random moves ε", 0)
    assert "along the edge" in routes.inner_text() and "gets −13" in routes.inner_text()
    slide(routes, "Share of random moves ε", 0.1)
    assert "along the middle row" in routes.inner_text() and "gets −20.7" in routes.inner_text()


def test_q_update(browser):
    lab = part(browser("11-q-learning"), "One update")
    assert "= 5.5." in lab.inner_text() and "= 3.05." in lab.inner_text()
    lab.get_by_role("checkbox").check()
    assert "= 1.7." in lab.inner_text()


def test_stumbling_and_machines(browser):
    game, machines = part(browser("11-q-learning"), "Game"), part(browser("11-q-learning"), "The best of ten")
    for _ in range(10):
        click(game, "10000 random moves")
    assert "All 8 arrows were right for the first time" in game.inner_text()
    for _ in range(4):
        click(machines, "Play 100 rounds, always the highest")
    shown, second, paid = [number(x) for x in re.search(r"had shown ([−\d.]*\d), a second look gave ([−\d.]*\d), and they really paid ([−\d.]*\d)", machines.inner_text()).groups()]
    assert abs(shown - 0.69) < 0.07 and abs(second) < 0.12 and abs(paid) < 0.03


def test_tuning(browser):
    game = part(browser("12-traces"), "Game")
    game.get_by_label("Steps n").select_option("4")
    slide(game, "Step size α", 0.35)
    click(game, "Test with 200 learners", "Show me the best pair")
    assert "Your best error is 0.272" in game.inner_text() and "n = 4 with α = 0.35" in game.inner_text() and "Yours is 0 % above it" in game.inner_text()


def test_traces(browser):
    view = part(browser("12-traces"), "The traces")
    trace, value = [0.0] * 11, [0.0] * 11
    for _ in range(60):
        if view.get_by_text("One step", exact=True).is_disabled():
            click(view, "Next walk")
            trace = [0.0] * 11
        click(view, "One step")
        a, b = re.search(r"(\d) → (left exit|right exit|\d)", view.inner_text()).groups()
        trace[int(a)] += 1
        error = (b == "right exit") + (0 if "exit" in b else value[int(b)]) - value[int(a)]
        last = view.evaluate("e => e.last")
        assert last["z"] == pytest.approx(trace) and last["error"] == pytest.approx(error)
        value = [v + 0.5 * error * z for v, z in zip(value, trace)]
        trace = [0.8 * z for z in trace]


def test_lessons(browser):
    game = part(browser("13-features"), "Game")
    game.get_by_label("Length of a piece").select_option("0.2")
    click(game, "Until it is good")
    assert "Not good enough after 1000 lessons" in game.inner_text()
    game.get_by_label("Number of grids").select_option("8")
    click(game, "Until it is good", "Show typical numbers")
    assert "Good enough after" in game.inner_text() and "never" in game.inner_text()


def test_two_rooms(browser):
    lab = part(browser("13-features"), "Two rooms")
    click(lab, "One round")
    assert "the weight is 1.51." in lab.inner_text() and "It is growing." in lab.inner_text()     # 1.08 ** 12 * 0.6
    click(lab, "Start again")
    slide(lab, "Updates in room 1 per round", 6)
    click(lab, "One round")
    assert "the weight is 0.95." in lab.inner_text() and "It is shrinking." in lab.inner_text()


@pytest.mark.parametrize("name", PARTS)
def test_page_is_clean(browser, name):
    page = browser(name)
    for film in page.locator("video source, video[src]").all():
        assert page.evaluate("src => fetch(src).then(r => r.ok)", film.get_attribute("src"))
    assert page.locator("figure img, .quarto-figure img").evaluate_all("all => all.every(i => i.complete && i.naturalWidth > 0 || i.loading === 'lazy')")
    assert page.problems == []
    for width in (1440, 768, 390):
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"scrolls sideways at {width} px"
