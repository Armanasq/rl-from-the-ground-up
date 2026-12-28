"""Checks of chapter 08.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  published  exact values against Sutton and Barto: 0.27726 lost in example 5.4 (p. 106), and the best rule read off figure 5.2 (p. 100)
  game       results of simulated hands against a second simulator written here with another way of counting aces, 4 rules
  deals      probabilities of the first state against hands dealt here
  predict    averages over all visits against the exact values
  control    the rule found by control loses little against the best rule
  weights    ordinary and weighted estimates from the coin's hands against the exact value; average weight 1
  loop       mean and growth of the second moment of the loop, summed here; the weighted estimate is 1
  visits     first and every visit in the flat against the equation of chapter 06
  notch      ace and seven against an ace from one deck: simulated here against notch.py
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/cards.json against a table computed here by sampling
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before they were computed
  P1         after 10 runs of the random robot, averaging every visit gives a smaller error in room A than first visits
  P2         from 13 with an ace, between 25 % and 45 % of the coin's hands count for the careless rule (guess: 35 %)
"""
import json
import random
import runpy
import sys
from math import sqrt
from pathlib import Path

import numpy as np

import exercise
import notch
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
HANDS = 20_000 if smoke else 200_000
results = {"hands": HANDS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"08-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the published answers
best, theirs, start = s.exact(), s.exact(s.careless), s.deals()
# the lowest sum on which the book sticks, for the dealer's ace, 2, ..., 10
STICK = {True: [19, 18, 18, 18, 18, 18, 18, 18, 19, 19], False: [17, 13, 13, 12, 12, 12, 17, 17, 17, 17]}
book = lambda state: "stick" if state[0] >= STICK[state[2]][state[1] - 1] else "hit"
wrong = [x for x in s.STATES if s.greedy(best)(x) != book(x)]
value = theirs[(13, 2, True), "hit"]
check("correctness", "published", not wrong and abs(value + 0.27726) < 3e-4, f"value {value:.5f} against -0.27726, {len(wrong)} of 200 decisions differ")

# ---------------------------------------------------------------- a second simulator: keep the cards, count the aces at the end
rng = random.Random(80)
card = lambda: min(rng.randint(1, 13), 10)


def count(cards):
    low = sum(cards)
    return (low + 10, True) if 1 in cards and low <= 11 else (low, False)


def hand(rule, cards=None, dealer=None):
    cards, dealer = cards or [card()], dealer or card()
    while count(cards)[0] < 12:
        cards = cards + [card()]
    first = (count(cards)[0], dealer, count(cards)[1])
    while rule((count(cards)[0], dealer, count(cards)[1])) == "hit":
        cards = cards + [card()]
        if count(cards)[0] > 21:
            return first, -1
    theirs = [dealer]
    while count(theirs)[0] < 17:
        theirs.append(card())
    a, b = count(cards)[0], count(theirs)[0]
    return first, 1 if b > 21 or a > b else -1 if a < b else 0


ok, told = True, []
for name, rule in (("careless", s.careless), ("best", book), ("from 15", lambda x: "stick" if x[0] >= 15 else "hit"), ("from 12", lambda x: "stick")):
    sample = np.array([hand(rule)[1] for _ in range(HANDS)])
    mean, error, real = sample.mean(), sample.std() / sqrt(HANDS), s.worth(s.exact(rule), rule, start)
    ok &= abs(mean - real) < 4 * error
    told.append(f"{name} {mean:.4f} ± {error:.4f} ({real:.4f})")
check("correctness", "game", ok, ", ".join(told))
seen = {}
for _ in range(HANDS):
    x = hand(lambda _: "stick")[0]
    seen[x] = seen.get(x, 0) + 1
z = max(abs(seen.get(x, 0) - HANDS * p) / sqrt(HANDS * p * (1 - p)) for x, p in start.items() if p)
check("correctness", "deals", abs(sum(start.values()) - 1) < 1e-12 and z < 5, f"200 states, largest deviation {z:.1f} standard errors")

# ---------------------------------------------------------------- averages
v, n = s.predict(s.Cards(81), s.careless, HANDS)
z = [abs(v[x] - theirs[x, s.careless(x)]) * sqrt(n[x]) for x in v if n[x] >= 100]       # one result has a spread below 1
check("correctness", "predict", max(z) < 4.5, f"{len(z)} states, largest deviation {max(z):.1f} standard errors")
v10, n10 = s.predict(s.Cards(1), s.careless, 10_000)
gaps = [float(np.mean([abs(v10.get(x, 0) - theirs[x, s.careless(x)]) for x in s.STATES if x[2] == soft])) for soft in (True, False)]
optimum = s.worth(best, s.greedy(best), start)
found, lost, misses = [], [], []
for seed in range(1 if smoke else 5):
    q, _ = s.control(s.Cards(seed), 500_000 if not smoke else 100_000)
    rule = s.greedy(q)
    lost.append(optimum - s.worth(s.exact(rule), rule, start))
    misses.append(sum(rule(x) != book(x) for x in s.STATES))
check("correctness", "control", max(lost) < (0.02 if smoke else 0.01), f"loss per hand {[round(x, 4) for x in lost]}, wrong states {misses}")

# ---------------------------------------------------------------- somebody else's hands
env, m = s.Cards(82), HANDS // 2
W, G = np.zeros(m), np.zeros(m)
for k in range(m):
    steps, G[k] = s.play(env, s.coin(env), (13, 2, True))
    W[k] = s.weigh(steps, s.careless)
error = (W * G).std() / sqrt(m)
o, w = (W * G).mean(), (W * G).sum() / W.sum()
check("correctness", "weights", abs(o - value) < 4 * error and abs(w - value) < 4 * error and abs(W.mean() - 1) < 4 * W.std() / sqrt(m), f"ordinary {o:.3f}, weighted {w:.3f} ± {error:.3f}, exact {value:.3f}, mean weight {W.mean():.3f}")
share, size = float((W > 0).mean()), float(W.sum() ** 2 / (W ** 2).sum() / m)

terms = lambda power, n: sum(0.5 ** k * 0.9 ** (k - 1) * 0.1 * 2 ** (k * power) for k in range(1, n + 1))
r = random.Random(83)
L = np.array([s.loop(r) for _ in range(HANDS)])
tail = float((L >= 1024).mean())
check("correctness", "loop", abs(terms(1, 400) - 1) < 1e-12 and terms(2, 30) > 1e6 and set(np.log2(L[L > 0]) % 1) == {0.0} and abs((L > 0).mean() - 1 / 11) < 4 * sqrt(1 / 11 / HANDS),
      f"mean 1 by the sum, second moment of the first 30 terms {terms(2, 30):.1e}, {100 * (L > 0).mean():.1f} % of the runs end left, sample mean {L.mean():.2f}")

# ---------------------------------------------------------------- first and every visit
six = runpy.run_path(str(here / "../06-values/scratch.py"))
flat = six["Flat"]()
flat.reset(seed=84)
truth = six["values"](flat, six["RANDOM"], 1)


def walk(limit=None):
    room, _ = flat.reset()
    rooms, rewards = [], []
    while room in six["ROOMS"] and (limit is None or len(rooms) < limit):
        rooms.append(room)
        room, reward, *_ = flat.step(flat.rng.choice(list(six["MOVES"])))
        rewards.append(reward)
    return rooms, rewards


repeats = 100 if smoke else 3000
table = {}
for size_ in (1, 10, 100) if not smoke else (1, 10):
    est = {True: [], False: []}
    for _ in range(repeats if size_ < 100 else repeats // 5):
        runs = [walk() for _ in range(size_)]
        for first in est:
            est[first].append(np.mean([x for run in runs for x in s.room_returns(*run, first)["A"]]))
    table[size_] = {("first" if f else "every"): (float(np.mean(e) - truth["A"]), float(np.std(e) / sqrt(len(e))), float(sqrt(np.mean((np.array(e) - truth["A"]) ** 2)))) for f, e in est.items()}
check("correctness", "visits", all(abs(t["first"][0]) < 4 * t["first"][1] for t in table.values()) and s.room_returns("ABAC", [-1, -1, -1, 3], True) == {"C": [3], "A": [0], "B": [1]},
      "; ".join(f"{k} runs: first {t['first'][0]:.2f} ± {t['first'][1]:.2f} rms {t['first'][2]:.1f}, every {t['every'][0]:.2f} ± {t['every'][1]:.2f} rms {t['every'][2]:.1f}" for k, t in table.items()))
cut = {limit: float(np.mean([sum(walk(limit)[1]) for _ in range(repeats * 3)])) for limit in (10, 50)}


# ---------------------------------------------------------------- the notch, by dealing real decks
def decks(checked, action, n):
    got = []
    for _ in range(n):
        deck = [c for c in range(1, 10) for _ in range(4)] + [10] * 16
        for c in (1, 1, 7):
            deck.remove(c)
        rng.shuffle(deck)
        hidden = deck.pop()
        if checked and hidden == 10:
            continue
        cards = [1, 7]
        while action == "hit" and (len(cards) == 2 or count(cards)[0] < 17 or (count(cards)[0] == 17 and count(cards)[1])):
            cards.append(deck.pop())
        a, dealer = count(cards)[0], [1, hidden]
        while a <= 21 and count(dealer)[0] < 17:
            dealer.append(deck.pop())
        b = count(dealer)[0]
        got.append(-1 if a > 21 else 1 if b > 21 or a > b else -1 if a < b else 0)
    return np.mean(got), np.std(got) / sqrt(len(got))


ok, told = True, []
exactly = {c: notch.decide(c) for c in (False, True)}
for checked, (stick, hit) in exactly.items():
    mean, error = decks(checked, "stick", HANDS)
    ok &= abs(mean - stick) < 4 * error
    mean2, error2 = decks(checked, "hit", HANDS)                # a simple rule after the first card: never better than the exact play
    ok &= mean2 < hit + 4 * error2 and mean2 > hit - 0.03
    told.append(f"{'check' if checked else 'no check'}: stick {mean:.3f} ± {error:.3f} ({stick:.4f}), hit {mean2:.3f} ({hit:.4f})")
check("correctness", "notch", ok, "; ".join(told))
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

page = json.loads((here / "data/cards.json").read_text())
ok = [x for i, x in enumerate(s.STATES) if (page["stick"][i] > page["hit"][i]) != (book(x) == "stick")] == []
z = []
for k, r_ in page["rules"].items():
    rule = lambda x: "stick" if x[0] >= int(k) else "hit"
    sample = np.array([hand(rule)[1] for _ in range(HANDS // 4)])
    z.append(abs(sample.mean() - r_["worth"]) / (sample.std() / sqrt(len(sample))))
check("correctness", "page", ok and max(z) < 4, f"200 decisions; 10 rules simulated, largest deviation {max(z):.1f} standard errors")

results.update(visits=table, cut=cut, share=share, size=size, gaps=gaps, lost=lost, misses=misses, optimum=optimum, careless=s.worth(theirs, s.careless, start), notch={str(k): v for k, v in exactly.items()}, rules={k: r["worth"] for k, r in page["rules"].items()}, tail=tail)
print(json.dumps({k: v for k, v in results.items() if k != "checks"}))
square = lambda push, n: sum(push ** k * 0.9 ** (k - 1) * 0.1 / push ** (2 * k) for k in range(1, n + 1))
want = {"careless": -0.354, "best": -0.047, "from 16": -0.075, "best threshold": "16", "12 against 4": 0.0025, "notch": [-0.395, -0.360, -0.101, -0.108], "random A": -24.62, "door at 0.9": [11.1, 111.1], "door at 0.95 converges": True}
real = {"careless": round(results["careless"], 3), "best": round(optimum, 3), "from 16": round(results["rules"]["16"], 3), "best threshold": max(results["rules"], key=results["rules"].get),
        "12 against 4": round(best[(12, 4, False), "stick"] - best[(12, 4, False), "hit"], 4), "notch": [round(x, 3) for c in (False, True) for x in exactly[c]], "random A": round(truth["A"], 2),
        "door at 0.9": [round(square(0.9, n), 1) for n in (100, 1000)], "door at 0.95 converges": square(0.95, 2000) - square(0.95, 1000) < 1e-9}
if not smoke:                                                    # simulated numbers of the text, with the digits it gives
    want |= {"table": [[-0.3, 25.0, 8.6, 17.8], [0.1, 7.6, 1.5, 9.0], [-0.1, 2.4, 0.0, 3.3]], "cut": [-8.8, -21.8], "share": 14, "worth of 1000": 96, "wrong": [7, 12], "loss": [0.002, 0.004]}
    real |= {"table": [[round(table[k][f][i], 1) + 0.0 for f in ("first", "every") for i in (0, 2)] for k in (1, 10, 100)], "cut": [round(cut[k], 1) for k in (10, 50)], "share": round(100 * share), "worth of 1000": round(1000 * size),
             "wrong": [min(misses), max(misses)], "loss": [round(min(lost), 3), round(max(lost), 3)]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
if 10 in table:
    check("prediction", "P1", table[10]["every"][2] < table[10]["first"][2], f"error of every visit {table[10]['every'][2]:.2f}, of first visits {table[10]['first'][2]:.2f}")
check("prediction", "P2", 0.25 <= share <= 0.45, f"{100 * share:.1f} % of the hands count")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
