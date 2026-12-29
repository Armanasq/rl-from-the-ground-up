"""Checks of chapter 69.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  flats      5940 arrangements by hand, 4320 of them open according to powers of the matrix of neighbours
  worlds     chances and rewards of 40 random flats against the table of chapter 05 on the same maps
  best plan  value iteration against all 4^8 plans of three flats
  totals     the total of a random policy against simulated runs of chapter 05's flat, and equal chances against another solver
  apart      training flats are different from each other, and no training flat is counted as new
  mirrors    the mirror images of one flat against reversed rows and columns of its map
  slip       with a battery that never fails the plan for a slip of 0.2 is worth 3.46, and -0.72 at 0.4, as printed in chapter 68; with the weak battery it is worth 2.44, as in chapter 67; plans against value iteration
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot with 4 copies, other seeds and 1500 steps, before the full run with 10 copies and 1000 steps. Totals are exact averages over all flats of a kind
  P1         trained on 10 flats, the total in new flats is between -7 and -4.5 (pilot -5.7, standard error 0.24). Trained on 1 flat it is below that of equal chances, -6.85 (pilot -10.0, 0.46)
  P2         with 100 flats the total in known flats is at least 2 above that in new ones, with 3000 less than 0.2 (pilot 2.6 and 0.1)
  P3         a wallpaper that belongs to the flat costs at least 2 in new flats at 100 training flats and at least 1 at 300. One that is drawn anew every time costs less than 0.4 (pilot 2.8, 1.5, 0.10 and 0.04)
  P4         known flats with another wallpaper lose at least 1 (no pilot, seen in a smoke run with 2 copies)
  P5         in new flats the network's own chances earn at least 0.1 more than its likeliest moves, at 30, 100 and 300 flats (pilot 0.5, 0.3 and 0.2)
  P6         if the charger was never in the last column in training, flats with the charger there earn less than with equal chances (pilot -16.4)
  P7         100 flats with their mirror images earn at least 3.3 in new flats (no pilot; without mirrors the pilot had 2.6 at 100 flats and 4.1 at 300)
  P8         with mirror images the flats of P6 earn at least 4 (no pilot; at most 5.4 is possible)
"""
import json
import runpy
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

warnings.simplefilter("error")
torch.set_num_threads(1)
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"69-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(690)
N, PLACES = len(s.FLATS), s.PLACES

# ---------------------------------------------------------------- the flats
near = np.array([[abs(a // 4 - b // 4) + abs(a % 4 - b % 4) == 1 for b in range(12)] for a in range(12)])
open_flats, total = set(), 0
for c in range(12):
    for x in range(12):
        for w1 in range(12):
            for w2 in range(w1 + 1, 12):
                if len({c, x, w1, w2}) == 4:
                    total += 1
                    closed = [x, w1, w2]
                    step = (near | np.eye(12, dtype=bool)).astype(float)
                    step[closed] = step[:, closed] = 0
                    if (np.linalg.matrix_power(step, 11)[c] > 0).sum() == 9:
                        open_flats.add((c, x, w1, w2))
check("correctness", "flats", total == 5940 and open_flats == set(map(tuple, s.FLATS.tolist())) and len(s.FLATS) == len(open_flats), f"{total} arrangements, {len(open_flats)} open")

five = runpy.run_path(str(here / "../05-decisions/scratch.py"))
inner = five["Flat"].table.__globals__


def as_map(flat):
    """The flat as three strings, with letters for the 8 free places."""
    marks, letters = [""] * 12, iter("ABCDEFGH")
    marks[flat[0]], marks[flat[1]], marks[flat[2]], marks[flat[3]] = "c", "x", "#", "#"
    text = "".join(m or next(letters) for m in marks)
    return [text[:4], text[4:8], text[8:]]


def other_flat(flat):
    """The environment of chapter 05 on this map."""
    rows = as_map(flat)
    inner["MAP"] = rows
    inner["PLACE"].clear()
    inner["PLACE"].update({m: (r, c) for r, row in enumerate(rows) for c, m in enumerate(row) if m != "#"})
    return five["Flat"](ends={"x": -10, "c": 10}), "".join(rows)


worst = 0
for f in rng.choice(N, 6 if smoke else 40, replace=False):
    env, text = other_flat(s.FLATS[f])
    for room in "ABCDEFGH":
        for a, move in enumerate(("up", "down", "left", "right") if "up" in five["MOVES"] else list(five["MOVES"])):
            table, chances, pay = env.table(room, move), np.zeros(12), 0
            for (new, reward), p in table.items():
                pay += p * reward
                if new not in "xc":
                    chances[text.index(new)] += 0.95 * p
            here_ = text.index(room)
            worst = max(worst, np.abs(chances - s.P[f, here_, a]).max(), abs(pay - s.R[f, here_, a]))
check("correctness", "worlds", worst < 1e-12, f"largest difference {worst:.0e}, moves in the order {list(five['MOVES'])}")

moves, v = s.best(s.P, s.R)
top = (v * s.FREE).sum(axis=1) / 8
worst = 0
for f in rng.choice(N, 1 if smoke else 3, replace=False):
    free = np.flatnonzero(s.FREE[f])
    A = np.eye(8) - s.P[f][free][:, :, free][np.arange(8), s.PLANS]
    every = np.linalg.solve(A, s.R[f][free][np.arange(8), s.PLANS][:, :, None])[:, :, 0]
    worst = max(worst, np.abs(every.max(axis=0) - v[f][free]).max())
check("correctness", "best plan", worst < 1e-8, f"largest difference to the best of {len(s.PLANS)} plans {worst:.0e}")

f = int(rng.integers(N))
mixed = rng.dirichlet(np.ones(4), 12)
torch.set_default_dtype(torch.float64)
value = s.totals(torch.tensor(mixed)[None], *(torch.tensor(np.asarray(x[f:f + 1], float)) for x in (s.P, s.R, s.FREE)))[0].item()
torch.set_default_dtype(torch.float32)
env, text = other_flat(s.FLATS[f])
env.reset(seed=1)
sums, names = [], list(five["MOVES"])
for i in range(400 if smoke else 6000):
    env.room, pay, over = "ABCDEFGH"[i % 8], 0, False
    while not over:
        _, reward, over, _, _ = env.step(names[rng.choice(4, p=mixed[text.index(env.room)])])
        pay += reward
        over = over or rng.random() < 0.05
    sums.append(pay)
se = np.std(sums, ddof=1) / len(sums) ** 0.5
equal = s.score(torch.full((N, PLACES, 4), 0.25))
sweep = np.zeros((N, PLACES))
for _ in range(400):
    sweep = s.R.mean(axis=2) + np.einsum("fsn,fn->fs", s.P.mean(axis=2), sweep)
gap = np.abs(equal - (sweep * s.FREE).sum(axis=1) / 8).max()
check("correctness", "totals", abs(np.mean(sums) - value) < 4 * se and gap < 1e-3, f"random policy {value:.3f}, {len(sums)} runs {np.mean(sums):.3f} +- {se:.3f}; equal chances {equal.mean():.3f}, largest difference to sweeps {gap:.0e}")

# ---------------------------------------------------------------- the slip
table = np.array([s.worth(slip) for slip in s.SLIPS])
plan = s.PLANS[table[4].argmax()]
weak = table[4].max()
P5, R5 = s.twenty["flat"](slip=0.35)
v5 = np.zeros(8)
for _ in range(2000):
    v5 = ((P5 * R5).sum(axis=2) + 0.95 * P5[:, :, :8] @ v5).max(axis=1)
every, s.PLANS, s.EMPTY = s.PLANS, plan[None], 0
strong = [s.worth(slip)[0] for slip in (0.2, 0.4)]
s.PLANS, s.EMPTY = every, 0.05
check("correctness", "slip", np.allclose(strong, [3.46, -0.72], atol=0.005) and abs(weak - 2.438) < 6e-4 and abs(v5[1] - table[7].max()) < 1e-9, f"strong battery {np.round(strong, 3).tolist()}, weak {weak:.3f}, largest total at a slip of 0.35 {table[7].max():.3f}, by value iteration {v5[1]:.3f}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- how many flats?
COPIES, STEPS = (2, 200) if smoke else (10, 1000)
apart, table_n, kept = True, {}, {}


def exam(name, known, wallpaper=None, strangers=None):
    """Train, then the exact totals in known and new flats. Returns means and standard errors over the copies."""
    global apart
    weights, fixed = s.train(known, STEPS, wallpaper=wallpaper, seed=69)
    rows = []
    for copy in range(len(known)):
        old = np.zeros(N, bool)
        old[known[copy]] = True
        apart &= old.sum() == known.shape[1] or "mirrors" in name
        new = ~old if strangers is None else ~old & ~strangers
        paper = None if wallpaper is None else fixed
        chances = s.chances_everywhere(weights, copy, paper)
        got, sure = s.score(chances), s.score(chances, True)
        row = [got[old].mean(), top[old].mean(), got[new].mean() if new.any() else np.nan, sure[new].mean() if new.any() else np.nan]
        if wallpaper:                                                  # the training flats with another wallpaper
            row.append(s.score(s.chances_everywhere(weights, copy, s.papers([N], np.random.default_rng([copy, 1]))))[old].mean())
        if strangers is not None:
            far = strangers & ~old
            row += [got[far].mean(), top[far].mean(), top[new].mean(), equal[far].mean()]
        rows.append(row)
        if copy == 0:
            kept[name] = (known[0], chances.numpy(), got)
    rows = np.array(rows)
    out = rows.mean(axis=0), rows.std(axis=0, ddof=1) / len(rows) ** 0.5
    paired = rows[:, 2] - rows[:, 3]
    results.setdefault("runs", {})[name] = {"mean": out[0].round(3).tolist(), "se": out[1].round(3).tolist(), "own chances minus likeliest": [round(float(paired.mean()), 3), round(float(paired.std(ddof=1) / len(rows) ** 0.5), 3)]}
    print(f"      {name:28s} known {out[0][0]:.2f} of {out[0][1]:.2f}, new {out[0][2]:.2f} +- {out[1][2]:.2f}, new and always the likeliest move {out[0][3]:.2f}, more {np.round(out[0][4:], 2).tolist()} +- {np.round(out[1][4:], 2).tolist()}", flush=True)
    return out


draws = [rng.permutation(N) for _ in range(COPIES)]
pick = lambda n, pool=None: np.array([d[:n] if pool is None else d[np.isin(d, pool)][:n] for d in draws])
sizes = (3, 100) if smoke else (1, 3, 10, 30, 100, 300, 1000, 3000)
for n in sizes:
    table_n[n] = exam(f"{n} flats", pick(n))
paper = {(n, w): exam(f"{n} flats, paper {w}", pick(n), w) for n in ((100,) if smoke else (100, 300)) for w in ("fixed", "new every time")}
last = np.isin(s.FLATS[:, 0] % 4, 3)                                   # the charger is in the last column
lopsided = pick(100 if smoke else 2000, np.flatnonzero(~last))
column = exam("charger never in last column", lopsided, strangers=last)
mirrors = exam("100 flats with mirrors", s.with_mirrors(pick(100)))
column_mirrors = exam("never in last column, mirrors", s.with_mirrors(lopsided), strangers=last)
three = [as_map(s.FLATS[f]) for f in s.with_mirrors(np.array([[17]]))[0]]
marks = lambda rows: ["".join(m if m in "cx#" else "." for m in row) for row in rows]
a, b, c, d = map(marks, three)
check("correctness", "mirrors", b == [row[::-1] for row in a] and c == a[::-1] and d == [row[::-1] for row in a[::-1]], f"{a} gives {b}, {c} and {d}")
check("correctness", "apart", apart, f"{len(results['runs'])} settings, {COPIES} copies each")
new = lambda n: table_n[n][0][2]
if not smoke:
    m, runs = lambda x: x[0], results["runs"]
    check("prediction", "P1", -7 <= new(10) <= -4.5 and new(1) < equal.mean(), f"{new(10):.2f} with 10 flats, {new(1):.2f} with 1, equal chances {equal.mean():.2f}")
    check("prediction", "P2", m(table_n[100])[0] - new(100) >= 2 and m(table_n[3000])[0] - new(3000) < 0.2, f"differences {m(table_n[100])[0] - new(100):.2f} and {m(table_n[3000])[0] - new(3000):.2f}")
    cost = {k: new(k[0]) - m(v)[2] for k, v in paper.items()}
    check("prediction", "P3", cost[100, "fixed"] >= 2 and cost[300, "fixed"] >= 1 and max(cost[100, "new every time"], cost[300, "new every time"]) < 0.4, str({f"{n} {w}": round(float(c), 2) for (n, w), c in cost.items()}))
    other = m(paper[100, "fixed"])
    check("prediction", "P4", other[0] - other[4] >= 1, f"{other[0]:.2f} with the known wallpaper, {other[4]:.2f} with another one")
    lead = [runs[f"{n} flats"]["own chances minus likeliest"] for n in (30, 100, 300)]
    check("prediction", "P5", min(x[0] for x in lead) >= 0.1, f"ahead by {lead}")
    check("prediction", "P6", m(column)[4] < m(column)[7], f"{m(column)[4]:.2f}, equal chances {m(column)[7]:.2f}, best {m(column)[5]:.2f}")
    check("prediction", "P7", m(mirrors)[2] >= 3.3, f"{m(mirrors)[2]:.2f} with mirrors, {new(100):.2f} without, {new(300):.2f} with 300 flats")
    check("prediction", "P8", m(column_mirrors)[4] >= 4, f"{m(column_mirrors)[4]:.2f} with mirrors, best {m(column_mirrors)[5]:.2f}")

# ---------------------------------------------------------------- what the page and the figures read
if not smoke:
    choose = np.random.default_rng(7)
    rooms = lambda f: np.flatnonzero(s.FREE[f])
    drawn = lambda f, chances: {"map": as_map(s.FLATS[f]), "chances": chances[f][rooms(f)].reshape(-1).round(2).tolist()}
    game = {}
    for n in (10, 100, 1000):
        known, chances, got = kept[f"{n} flats"]
        cards = [(f, True) for f in choose.choice(known, 5, replace=False)] + [(f, False) for f in choose.choice(np.setdiff1d(np.arange(N), known), 5, replace=False)]
        game[n] = [{**drawn(f, chances), "known": old, "total": round(float(got[f]), 2), "best": round(float(top[f]), 2)} for f, old in (cards[i] for i in choose.permutation(10))]
    never = np.setdiff1d(np.arange(N), draws[0][:3000])
    growth = [{"map": as_map(s.FLATS[f]), "best": round(float(top[f]), 2), "rows": [{"n": n, "chances": drawn(f, kept[f"{n} flats"][1])["chances"], "total": round(float(kept[f"{n} flats"][2][f]), 2)} for n in sizes]} for f in choose.choice(never, 3, replace=False)]
    chosen, choice = [], {}
    for a in range(13):
        for b in range(a, 13):
            k = int(s.simulator_plan(table, s.SLIPS[a], s.SLIPS[b]))
            chosen += [k] if k not in chosen else []
            choice[f"{a} {b}"] = chosen.index(k)
    slip = {"map": ["ABCs", "D#Ex", "FGHc"], "best": table.max(axis=1).round(5).tolist(), "plans": [{"m": s.PLANS[k].tolist(), "v": table[:, k].round(5).tolist()} for k in chosen], "choice": choice}
    (here / "data/flats.json").write_text(json.dumps({"game": game, "growth": growth, "slip": slip}) + "\n")
    results["slip"] = {"plans": len(chosen), "choice": choice}
mean = lambda name, column: round(float(results["runs"][name]["mean"][column]), 2)
typed = {"best and random": [6.00, -6.85], "slip": [5.72, -0.22, 0.79], "ranges": [1.54, -1.11, 0.90, 0.38, 1.96, 0.38]}
part, told = table[2:9], table[2:9].max(axis=1)
average, careful = part[:, part.mean(axis=0).argmax()], part[:, part.min(axis=0).argmax()]
found = {"best and random": [top.mean(), equal.mean()], "slip": [table[0].max(), table[7, table[0].argmax()], table[7].max()], "ranges": [average.mean(), average[-1], careful.mean(), careful[-1], told.mean(), told[-1]]}
if not smoke:
    typed |= {"known": [5.18, 5.29], "new": [-8.68, -5.61, 2.59, 4.03, 5.19], "paper": [5.09, -0.08, 1.84, 2.59], "mirrors": [4.23], "far": [5.55, 6.20, -16.09, -8.25, 5.39, 4.18]}
    far, back = "charger never in last column", "never in last column, mirrors"
    found |= {"known": [mean("100 flats", 0), mean("3000 flats", 0)], "new": [mean(f"{n} flats", 2) for n in (1, 10, 100, 300, 3000)], "paper": [*(mean("100 flats, paper fixed", k) for k in (0, 2, 4)), mean("300 flats, paper fixed", 2)],
              "mirrors": [mean("100 flats with mirrors", 2)], "far": [mean(far, k) for k in (2, 6, 4, 7, 5)] + [mean(back, 4)]}
wrong = {k: (np.round(found[k], 3).tolist(), typed[k]) for k in typed if np.abs(np.array(found[k]) - typed[k]).max() > 0.0051}
check("correctness", "text", not wrong, str(wrong or f"{len(typed)} entries agree"))
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
