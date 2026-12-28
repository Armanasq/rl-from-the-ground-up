"""Checks of chapter 05.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  table      all 32 rows of p(next, reward | room, action) against a map typed again here; expected rewards by hand for E and H
  sampled    frequencies of step against the table, every row; largest deviation within 4.5 standard errors
  runs       mean total of the west route against the exact value; without a limit no episode is truncated
  limit      stopped after 6 moves: mean total and share of truncated episodes against the chain of chapter 04
  plan       best totals with 1 to 6 moves left against a recursion written here; from 40 moves on the west route of chapter 01
  shaping    potential minus the distance: same best actions, every total higher by the distance of the start
  detour     3 points for every move that gets closer: the best robot goes back and forth
  offers     the six rounds of the game: where the best robot ends, from its chain; compared with the answers typed here
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/decisions.json holds the moves typed here and the six rounds
  text       numbers typed in the text against the values here
guesses      written down on 2026-12-28 before anything was computed, kept as they were; shown on the page
"""
import json
import sys
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
RUNS, TRIES = (500, 400) if smoke else (6000, 4000)
results = {"runs": RUNS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"05-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the flat typed again: up, down, left, right
NEXT = {"A": "ADAB", "B": "BBAC", "C": "CEBs", "D": "AFDD", "E": "CHEx", "F": "DFFG", "G": "GGFH", "H": "EHGc"}
CHANCE = {"up": [.8, 0, .1, .1], "down": [0, .8, .1, .1], "left": [.1, .1, .8, 0], "right": [.1, .1, 0, .8]}
ROOMS, PLACES = "ABCDEFGH", "ABCDEFGHsxc"


def row(room, action, pay=lambda old, new: {"s": 3, "x": -10, "c": 10}.get(new, -1)):
    out = {}
    for p, n in zip(CHANCE[action], NEXT[room]):
        if p:
            out[n, pay(room, n)] = out.get((n, pay(room, n)), 0) + p
    return out


env = s.Flat()
same = lambda a, b: set(a) == set(b) and all(abs(a[k] - b[k]) < 1e-12 for k in a)
check("correctness", "table", all(same(env.table(r, a), row(r, a)) for r in ROOMS for a in CHANCE) and abs(s.expected_reward(env, "E", "down") + 1.9) < 1e-12
      and abs(s.expected_reward(env, "H", "right") - 7.8) < 1e-12 and same(s.next_room(env, "B", "right"), {"C": 0.8, "B": 0.2}), "32 rows")

env.reset(seed=5)
worst = 0
for r in ROOMS:
    for a in CHANCE:
        seen = {}
        for _ in range(TRIES):
            env.room, env.moves = r, 0
            new, reward, ended, cut, _ = env.step(a)
            assert ended == (new in "sxc") and not cut
            seen[new, reward] = seen.get((new, reward), 0) + 1
        assert set(seen) <= set(row(r, a))
        for k, p in row(r, a).items():
            if p < 1 - 1e-12:
                worst = max(worst, abs(seen.get(k, 0) / TRIES - p) / sqrt(p * (1 - p) / TRIES))
check("correctness", "sampled", worst < 4.5, f"32 rows, {TRIES} moves each, largest deviation {worst:.1f} standard errors")


# ---------------------------------------------------------------- chains of fixed or planned routes
def chain(way, pay=None):
    M, r = np.zeros((8, 11)), np.zeros(8)
    for i, room in enumerate(ROOMS):
        for (n, reward), p in (row(room, way[room], pay) if pay else row(room, way[room])).items():
            M[i, PLACES.index(n)] += p
            r[i] += p * reward
    return M, r


M, r = chain(s.WEST)
value = np.linalg.solve(np.eye(8) - M[:, :8], r)
out = [s.run(env, s.WEST) for _ in range(RUNS)]
totals = np.array([t for t, _ in out])
check("correctness", "runs", abs(totals.mean() - value[0]) < 4 * totals.std() / sqrt(RUNS) and all(e for _, e in out), f"{totals.mean():.2f}, exact {value[0]:.2f}")


def stopped(way, limit):
    """Expected total and share of unfinished runs when the clock stops after `limit` moves, and where they stand."""
    M, r = chain(way)
    where, total = np.eye(8)[0], 0.0
    for _ in range(limit):
        total += where @ r
        where = where @ M[:, :8]
    return total, where


cut = s.Flat(limit=6)
cut.reset(seed=6)
out = [s.run(cut, s.WEST) for _ in range(RUNS)]
t6, where = stopped(s.WEST, 6)
totals, open_ = np.array([t for t, _ in out]), np.mean([not e for _, e in out])
q = where.sum()
check("correctness", "limit", abs(totals.mean() - t6) < 4 * totals.std() / sqrt(RUNS) and abs(open_ - q) < 4 * sqrt(q * (1 - q) / RUNS) and abs(t6 + where @ value - value[0]) < 1e-9,
      f"mean {totals.mean():.2f}, exact {t6:.2f}; {100 * q:.0f} % unfinished; with the value of the rooms they stand in {t6 + where @ value:.2f}")


@lru_cache(None)
def best(room, left):
    if room in "sxc" or left == 0:
        return 0.0
    return max(sum(p * (reward + best(n, left - 1)) for (n, reward), p in row(room, a).items()) for a in CHANCE)


plans = s.plan(s.Flat(), 60)
gap = max(abs(plans[k - 1][1][room] - best(room, k)) for k in range(1, 7) for room in ROOMS)
check("correctness", "plan", gap < 1e-9 and all(p[0] == s.WEST for p in plans[39:]), f"48 totals, largest difference {gap:.0e}")
results["clock"] = [{"left": k, "best": "".join(b[room][0] for room in ROOMS), "worth": {room: round(w[room], 2) for room in ROOMS}} for k, (b, w) in enumerate(plans[:12], start=1)]
results["first move down from"] = next(k for k in range(1, 60) if all(p[0]["A"] == "down" for p in plans[k - 1:]))

# ---------------------------------------------------------------- shaping, right and wrong
potential = {k: -d for k, d in s.DISTANCE.items()}
shaped, plain = s.plan(s.Shaped(potential), 400)[-1], s.plan(s.Flat(), 400)[-1]
check("correctness", "shaping", shaped[0] == plain[0] and all(abs(shaped[1][room] - plain[1][room] - s.DISTANCE[room]) < 1e-9 for room in ROOMS), "same actions, totals higher by the distance")


class Closer(s.Flat):
    def table(self, room, action):
        return {(new, reward + (3 if s.DISTANCE[new] < s.DISTANCE[room] else 0)): p for (new, reward), p in super().table(room, action).items()}


def outcome(env, moves=300):
    """Shares of the three ends and mean number of moves (at most 5000) of the robot that plans far ahead."""
    way = s.plan(env, moves)[-1][0]
    M = np.zeros((8, 11))
    for i, room in enumerate(ROOMS):
        for n, p in s.next_room(env, room, way[room]).items():
            M[i, PLACES.index(n)] += p
    where, ends, length = np.eye(8)[0], np.zeros(3), 0.0
    for _ in range(5000):
        length += where.sum()
        ends += where @ M[:, 8:]
        where = where @ M[:, :8]
    return "".join(way[room][0] for room in ROOMS), dict(zip("sxc", ends.round(3).tolist())), round(float(length), 1)


way, ends, length = outcome(Closer())
results["closer"] = {"way": way, "ends": ends, "moves": length}
check("correctness", "detour", length > 50, f"{way}, {length} moves on average, ends {ends}")

ANSWERS = ["c", "s", "o", "c", "o", "s"]                                          # o: round in circles
found = []
results["offers"] = []
for offer in s.OFFERS:
    way, ends, length = outcome(s.offer(*offer[1:]))
    found.append("o" if length > 40 else max(ends, key=ends.get))
    results["offers"].append({"way": way, "ends": ends, "moves": length, "answer": found[-1]})
    print("  ", offer[0], results["offers"][-1])
check("correctness", "offers", found == ANSWERS, " ".join(found))

MINE = {"usual": ("c", (-1, 3, -10, 10, 0)), "move earns 1": ("o", (1, 3, -10, 10, 0)), "move costs 8": ("s", (-8, 3, -10, 10, 0)), "stairs cost nothing": ("c", (-1, 3, 0, 10, 0)),
        "2 for entering C": ("o", (-1, 3, -10, 10, 2)), "move costs 3": ("c", (-3, 3, -10, 10, 0))}
results["guesses"] = {}
for name, (guess, numbers) in MINE.items():
    way, ends, length = outcome(s.offer(*numbers))
    results["guesses"][name] = {"guess": guess, "answer": "o" if length > 40 else max(ends, key=ends.get), "ends": ends}
results["guesses"]["4 moves"] = {"guess": "right", "answer": plans[3][0]["A"]}
results["guesses"]["5 moves"] = {"guess": "down", "answer": plans[4][0]["A"]}
wrong = [k for k, v in results["guesses"].items() if v["guess"] != v["answer"]]
print("guesses that were wrong:", wrong)

check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
page = json.loads((here / "data/decisions.json").read_text())
moves = lambda r, a: {n: sum(p for (m, _), p in row(r, a).items() if m == n) for n, _ in row(r, a)}
check("correctness", "page", all(same({n: p for p, n in page["next"][r][a]}, moves(r, a)) for r in ROOMS for a in CHANCE) and len(page["offers"]) == 6, "32 rows, 6 rounds")

# ---------------------------------------------------------------- numbers typed in index.qmd, against the values here
detour3, bonus2 = outcome(s.offer(-3, 3, -10, 10, 0)), outcome(s.offer(-1, 3, -10, 10, 2))
stay = dict(zip(ROOMS, value))
shift = lambda phi: phi - potential["A"]
want = {"west exact": 4.12, "cut at 6": 1.13, "unfinished %": 35, "H": 9.36, "G": 8.11, "target": 7.11, "socket at -3 %": 79, "wrong guesses": 3, "guesses": 8, "ways": 65536,
        "down from": 6, "best A 5 left": "right", "best E 1 left": "left", "E down": -1.9, "H up": 0.1, "shaping A": 5, "stairs at -1": 4, "bonus 2 goes": "c"}
real = {"west exact": round(value[0], 2), "cut at 6": round(t6, 2), "unfinished %": round(100 * q), "H": round(stay["H"], 2), "G": round(stay["G"], 2), "target": round(stay["G"] - 1, 2),
        "socket at -3 %": round(100 * detour3[1]["s"]), "wrong guesses": len(wrong), "guesses": len(results["guesses"]), "ways": 4 ** 8, "down from": results["first move down from"],
        "best A 5 left": plans[4][0]["A"], "best E 1 left": plans[0][0]["E"], "E down": round(s.expected_reward(env, "E", "down"), 9), "H up": round(s.expected_reward(env, "H", "up"), 9),
        "shaping A": shift(0), "stairs at -1": shift(-1), "bonus 2 goes": max(bonus2[1], key=bonus2[1].get)}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
