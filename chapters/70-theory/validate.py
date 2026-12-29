"""Checks of chapter 70.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  coins      the exact chance of a wrong choice against simulated visits; below the upper and above the lower bound for 1 to 400 visits and many chances
  hoeffding  the exact chances of a coin against e^(-2 n b^2), and the step ln(...) <= x^2 / 8 of its proof, on fine grids
  ucb        the measured average regret of chapter 03's UCB against the bound, for six lists of sockets
  lemma      errors times visits against the difference of two solved worlds, for random plans and slips; and the bound max error / (1 - gamma)
  promise    all 4^8 plans: what a move can bring lies between -10 and 10; with the tries the proof asks for, no measured world loses more than 0.5
  lock       the best value against simulated runs; the wait without a bonus against the chance to open a lock at random, from another calculation
  optimism   with the bonus of the proof, the hoped-for value is never below the best one, in any run of any seed
  decompose  hoped-for value minus true value is at most the expected sum of bonuses and model errors, all computed exactly
  counting   the sum of 1/sqrt(n) over all tries of random visit counts against 2 sqrt(buttons x tries)
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot of 6 other seeds with 4 to 16 doors, before the full run, which adds 20 doors
  P1         the bonus of the proof: with 20 doors fewer than 40 000 runs until the plan is good (pilot 11 400 with 8 doors and 19 800 with 16; random presses would need 718 735)
  P2         with 16 doors the bonus of the proof needs fewer runs than are expected without a bonus, with 12 doors more
  P3         a tenth of the bonus needs at most a twentieth of the runs of the full bonus, for every number of doors
  P4         a drawn world needs at most a third of the runs of a tenth of the bonus, for every number of doors
  P5         in the flat, 100 tries per move are enough for 95 of 100 measured plans to lose at most 0.5 (pilot 20 to 50; the proof asks for 5.4 million)
  The scatter between seeds was at most a third of the mean in the pilot, so 20 seeds show factors of 1.3 and more.
  An earlier version of explore() chose between equal buttons by lot when it planned. Then a lucky draw counted as a good plan, and its counts were
  lower by up to a factor of 60. They were discarded, together with two predictions about them.
"""
import itertools
import json
import runpy
import sys
import warnings
from math import exp, log, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

import exercise
import scratch as s
import solutions

warnings.simplefilter("error")
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
rng = np.random.default_rng(700)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"70-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- two sockets
many, worst = 100_000, 0
for n, bad, good in ((5, 0.5, 0.6), (29, 0.5, 0.6), (100, 0.5, 0.6), (40, 0.1, 0.2), (60, 0.8, 0.9)):
    b, g = (rng.random((many, n)) < bad).sum(axis=1), (rng.random((many, n)) < good).sum(axis=1)
    rate, truth = ((b > g) + 0.5 * (b == g)).mean(), s.wrong(n, bad, good)
    worst = max(worst, abs(rate - truth) / sqrt(truth * (1 - truth) / many))
inside = all(s.wrong_at_least(n, bad, good) <= s.wrong(n, bad, good) + 1e-15 and s.wrong(n, bad, good) <= s.wrong_at_most(n, bad, good) + 1e-15
             for bad, good in itertools.combinations((0.05, 0.2, 0.4, 0.5, 0.6, 0.8, 0.95), 2) for n in (1, 2, 5, 20, 60, 150, 400))
check("correctness", "coins", worst < 4 and inside, f"largest of 5 differences {worst:.1f} standard errors; between the bounds in all 147 cases: {inside}")
profit = [500 * (1 - s.wrong(n, 0.5, 0.6)) - 2 * n for n in range(1, 150)]
first = lambda f, level: next(n for n in range(1, 2000) if f(n) <= level)

ok, x = True, np.linspace(-12, 12, 481)
for p in np.linspace(0.02, 0.98, 25):
    ok &= bool((np.log(p * np.exp(x * (1 - p)) + (1 - p) * np.exp(-x * p)) <= x**2 / 8 + 1e-12).all())
    for n in (1, 3, 10, 50, 200):
        tail = s.successes(n, p)[::-1].cumsum()[::-1]
        over = np.arange(n + 1) / n - p
        ok &= bool((tail[over > 0] <= np.exp(-2 * n * over[over > 0]**2) + 1e-12).all())
check("correctness", "hoeffding", ok, f"holds on both grids; for 100 visits, chance 0.5 and 0.1 too much: exactly {s.successes(100, 0.5)[60:].sum():.4f}, bound {exp(-2):.4f}")

three = runpy.run_path(str(here / "../03-bandits/scratch.py"))
seeds, visits, ucb = 5 if smoke else 100, 1000, {}
for chances in ([0.8, 0.55, 0.35, 0.2], [0.5, 0.6], [0.5, 0.52], [0.9, 0.1], [0.3, 0.3, 0.3, 0.4], [0.95, 0.9, 0.85, 0.8]):
    lists = np.array(chances)
    ucb[str(chances)] = (np.mean([three["regret"](lists, three["play"](lists, three["ucb"](sqrt(2)), visits, np.random.default_rng(seed))[0])[-1] for seed in range(seeds)]), s.ucb_at_most(chances, visits))
check("correctness", "ucb", all(a <= b for a, b in ucb.values()), "regret and bound after 1000 visits: " + ", ".join(f"{a:.0f} < {b:.0f}" for a, b in ucb.values()))

# ---------------------------------------------------------------- the flat, right and wrong
P, R = s.flat()
plan = s.best_plan(P, R)
gap = slack = 0
for _ in range(200):
    (one, _), (two, _), moves = s.flat(slip=rng.uniform(0, 0.4)), s.flat(slip=rng.uniform(0, 0.4)), rng.integers(4, size=8)
    errors, visits_ = s.explain(one, two, R, moves)
    difference = s.judge(two, R, moves) - s.judge(one, R, moves)
    gap, slack = max(gap, np.abs(visits_ @ errors - difference).max()), max(slack, np.abs(difference).max() - np.abs(errors).max() / (1 - s.GAMMA))
check("correctness", "lemma", gap < 1e-9 and slack < 1e-9, f"largest difference {gap:.0e} in 200 cases, and never above the bound")
wrong_world = s.flat(slip=0.3)[0]
errors, often = s.explain(P, wrong_world, R, plan)
values = s.judge(P, R, plan), s.judge(wrong_world, R, plan)

plans, rooms = np.array(list(itertools.product(range(4), repeat=8))), np.arange(8)
PR, V, sd, low, high = (P * R).sum(axis=2), np.zeros((4**8, 8)), np.zeros((4**8, 8)), 0, 0
ahead, spread_ = np.zeros((4**8, 8, 8)), np.zeros((4**8, 8))
for i in range(0, 4**8, 4096):
    p = plans[i:i + 4096]
    step = P[rooms, p]
    ahead[i:i + 4096] = np.linalg.inv(np.eye(8) - s.GAMMA * step[:, :, :8])
    V[i:i + 4096] = np.einsum("ksx,kx->ks", ahead[i:i + 4096], PR[rooms, p])
    after = R[rooms, p] + s.GAMMA * np.pad(V[i:i + 4096], ((0, 0), (0, 3)))[:, None]
    low, high = min(low, after[step > 0].min()), max(high, after[step > 0].max())
    mean = (step * after).sum(axis=2)
    spread_[i:i + 4096] = (step * (after - mean[..., None])**2).sum(axis=2)
    sd[i:i + 4096] = np.sqrt(np.einsum("ksx,kx->ks", ahead[i:i + 4096]**2, spread_[i:i + 4096]))
best = int(V.sum(axis=1).argmax())
loss = (V[best] - V).max(axis=1)
index = plans @ 4**np.arange(7, -1, -1)
assert (index == np.arange(4**8)).all()
code = lambda moves: int(moves @ 4**np.arange(7, -1, -1))
asked = s.tries_needed(0.5, 0.05)
losses = lambda tries, times: np.array([loss[code(s.best_plan(s.measured(P, tries, rng), R))] for _ in range(times)])
at_asked = losses(asked, 20 if smoke else 200)
check("correctness", "promise", low >= -10 - 1e-9 and high <= 10 + 1e-9 and (plans[best] == plan).all() and at_asked.max() <= 0.5, f"a move brings {low:.2f} to {high:.2f}; {asked:,} tries per move asked for, largest loss {at_asked.max():.3f} in {len(at_asked)} worlds")

# where the factor goes. Normal approximation, not a proof
z = NormalDist().inv_cdf(1 - 0.05 / (2 * 8 * 4**8))
real_spread = (z * sd.max() / 0.25)**2
bad = np.flatnonzero(loss > 0.5)
worst_room, both_sd = (V[best] - V).argmax(axis=1), np.zeros(4**8)
padded = np.pad(V, ((0, 0), (0, 3)))
for k in bad:
    room, var = worst_room[k], 0.0
    for x_ in range(8):
        a, b, p1, p2 = ahead[k, room, x_], ahead[best, room, x_], P[x_, plans[k, x_]], P[x_, plans[best, x_]]
        one, two = a * (R[x_, plans[k, x_]] + s.GAMMA * padded[k]), b * (R[x_, plans[best, x_]] + s.GAMMA * padded[best])
        var += p1 @ (one - two)**2 - (p1 @ (one - two))**2 if plans[k, x_] == plans[best, x_] else p1 @ one**2 - (p1 @ one)**2 + p2 @ two**2 - (p2 @ two)**2
    both_sd[k] = sqrt(max(var, 1e-18))
tails = np.vectorize(NormalDist().cdf)
compared = next(n for n in range(5, 500) if tails(-loss[bad] * sqrt(n) / both_sd[bad]).sum() <= 0.05)
grid = (10, 20, 50, 100) if smoke else (5, 10, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300, 500, 1000)
curve = [losses(n, 40 if smoke else 1000) for n in grid]
q95 = [float(np.quantile(c, 0.95)) for c in curve]
enough = next(n for n, q in zip(grid, q95) if q <= 0.5)
print(f"      asked for {asked:,}; with the real spread {real_spread:,.0f}; compared with the best plan only {compared}; measured {enough}. Plans that lose more than 0.5: {len(bad)}")
check("prediction", "P5", enough <= 100, f"95 % of the plans lose at most {dict(zip(grid, np.round(q95, 2).tolist()))}")

# ---------------------------------------------------------------- the lock
def by_chance(doors, slip=0.1):
    """The chance that random presses open the lock, by following the chance of every door."""
    at = [1.0] + [0.0] * doors
    for _ in range(2 * doors):
        on = [p * (1 - slip) / 2 for p in at[:doors]]
        at = [sum(at[:doors]) - sum(on)] + on[:-1] + [at[doors] + on[-1]]
    return at[doors]


full = s.lock(rng.integers(2, size=8))
tried_runs, opened = 20_000, 0
at, code8 = np.zeros(tried_runs, int), full[np.arange(8), :, np.arange(1, 9)].argmax(axis=1)
for _ in range(16):
    on = at < 8
    at[on] = np.where(rng.random(on.sum()) < 0.9, at[on] + 1, 0)
truth = s.value(full)
off = abs((at == 8).mean() - truth) / sqrt(truth * (1 - truth) / tried_runs)

KINDS = {"no bonus": 0, "bonus of the proof": 1, "a tenth of it": 0.1, "a drawn world": "draw"}
DOORS = (4, 6) if smoke else (4, 6, 8, 10, 12, 16, 20)
SEEDS = 5 if smoke else 20
RUNS = 200_000
needed, hopes = {k: {} for k in KINDS}, []
for doors in DOORS:
    for name, how in KINDS.items():
        if name == "no bonus" and doors > 12:                       # the calculation takes over
            continue
        lengths = []
        for seed in range(4 * SEEDS if name == "no bonus" else SEEDS):
            r = np.random.default_rng([seed, doors])
            world = s.lock(r.integers(2, size=doors))
            best_value = s.value(world)
            watch = (lambda k, tried, hope, value_: hopes.append(hope - best_value)) if name == "bonus of the proof" else None
            starts, reached = s.explore(world, RUNS, how, r, watch)
            assert reached[-1] >= 0.9 * best_value
            lengths.append(int(starts[-1]))
        needed[name][doors] = (float(np.mean(lengths)), float(np.std(lengths, ddof=1) / len(lengths)**0.5), len(lengths))
    print(f"      {doors} doors, runs before the first good plan:", {k: tuple(round(x, 1) for x in v[doors]) for k, v in needed.items() if doors in v}, f"at random {1 / by_chance(doors):.1f}", flush=True)
off2 = max(abs(m - 1 / by_chance(d)) / (sqrt(1 - by_chance(d)) / by_chance(d) / sqrt(n)) for d, (m, _, n) in needed["no bonus"].items())
check("correctness", "lock", off < 4 and off2 < 4, f"best value {truth:.4f}, simulated {(at == 8).mean():.4f}, {off:.1f} standard errors; waits without a bonus at most {off2:.1f} standard errors from the calculation")
check("correctness", "optimism", min(hopes) >= -1e-9, f"{len(hopes)} plans, smallest surplus of hope {min(hopes):.3f}")

# hope minus truth against the sum of bonuses and model errors along the plan
gap = -9.0
for seed in range(5):
    r = np.random.default_rng(seed)
    world, counts = s.lock(r.integers(2, size=5)), np.zeros((6, 2, 6))
    for k in range(60):
        tried = counts.sum(axis=2)
        seen, bonus = counts / np.maximum(tried, 1)[:, :, None], np.where(tried > 0, np.sqrt(3 / np.maximum(tried, 1)), 1)
        chosen, hope = s.hopeful(seen, bonus)
        hoped, later = np.eye(6)[5], [np.eye(6)[5]]
        for h in reversed(range(10)):
            q = np.minimum(1, seen @ hoped + bonus)
            q[5] = 1
            hoped = q.max(axis=1)
            later.append(hoped)
        later, place, total = later[::-1], np.eye(6)[0], 0.0
        for h in range(10):
            pressed = place[:, None] * chosen[h]
            total += (pressed * (bonus + (seen - world) @ later[h + 1]))[:5].sum()
            place = np.einsum("sa,sax->x", pressed, world)
        gap = max(gap, hope - s.value(world, chosen) - total)
        s.walk(world, chosen, 1, counts, r)
check("correctness", "decompose", gap <= 1e-9, f"300 plans, hope minus truth exceeds the sum by at most {gap:.0e}")
ok = all(sum((1 / np.sqrt(np.arange(1, n + 1))).sum() for n in c) <= 2 * sqrt(len(c) * sum(c)) for c in (rng.integers(1, 3000, size=16) for _ in range(200)))
check("correctness", "counting", ok, "holds for 200 lists of 16 counts")
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == 6, f"problems found: {problems}")

top = DOORS[-1]
if not smoke:
    m = {k: {d: v[0] for d, v in row.items()} for k, row in needed.items()}
    proof, tenth, drawn = m["bonus of the proof"], m["a tenth of it"], m["a drawn world"]
    check("prediction", "P1", proof[20] < 40_000, f"{proof[8]:.0f} runs with 8 doors, {proof[16]:.0f} with 16, {proof[20]:.0f} with 20; at random {1 / by_chance(20):.0f}")
    check("prediction", "P2", proof[16] < 1 / by_chance(16) and proof[12] > 1 / by_chance(12), f"16 doors {proof[16]:.0f} against {1 / by_chance(16):.0f}, 12 doors {proof[12]:.0f} against {1 / by_chance(12):.0f}")
    check("prediction", "P3", all(tenth[d] <= proof[d] / 20 for d in DOORS), "factors " + ", ".join(f"{proof[d] / tenth[d]:.0f}" for d in DOORS))
    check("prediction", "P4", all(drawn[d] <= tenth[d] / 3 for d in DOORS), "factors " + ", ".join(f"{tenth[d] / drawn[d]:.1f}" for d in DOORS))

# ---------------------------------------------------------------- 8 doors, 20 000 runs: runs lost, and one learner of each kind for the page
long, shown, lost = 300 if smoke else 20_000, {}, {}
all_runs = np.arange(long)
for name, how in KINDS.items():
    curves = []
    for seed in range(2 if smoke else 20):
        r, seen_frames = np.random.default_rng([seed, 88]), []
        world = s.lock(np.array([0, 1, 1, 0, 1, 0, 0, 1]) if seed == 0 else r.integers(2, size=8))
        watch = (lambda k, tried, hope, value_: seen_frames.append([k, tried[:8].astype(int).ravel().tolist(), round(float(hope), 5), round(float(value_), 5)]) if k < 30 or k >= 1.06 * seen_frames[-1][0] else None) if seed == 0 else None
        starts, reached = s.explore(world, long, how, r, watch, stop=None)
        curves.append(reached[np.searchsorted(starts, all_runs, side="right") - 1] / truth)          # the value of the plan in use at every run
        if seed == 0:
            shown[name] = seen_frames
    lost[name] = (float((1 - np.array(curves)).sum(axis=1).mean()), float((1 - np.array(curves)).sum(axis=1).std(ddof=1) / len(curves)**0.5))
    shown[name + " curve"] = np.mean(curves, axis=0)
print("      runs lost:", {k: tuple(round(x, 1) for x in v) for k, v in lost.items()})
log_term = lambda runs: log(16 * 16 * runs * 16 / 0.05)
half_bound = lambda runs: sqrt(log_term(runs) / 2) * 2 * sqrt(16 * 16 * runs)
useful = next(k for k in range(1000, 100_000, 100) if half_bound(k) < truth * k)
if not smoke:
    curves = {k: shown.pop(k + " curve") for k in KINDS}
    page = {"code": [0, 1, 1, 0, 1, 0, 0, 1], "best": round(float(truth), 5), "log": round(log_term(long), 3), "frames": shown}
    (here / "data/theory.json").write_text(json.dumps(page) + "\n")
    np.savez_compressed(here / "data/figures.npz", grid=grid, q95=q95, **{f"curve {k}": v.astype(np.float32) for k, v in curves.items()}, **{f"needed {k}": np.array([[d, *v[:2]] for d, v in row.items()]) for k, row in needed.items()},
                        chance=np.array([[d, 1 / by_chance(d)] for d in range(4, 21)]), asked=asked, real=real_spread, compared=compared)

once = [int(s.explore(s.lock(np.random.default_rng([i, 8]).integers(2, size=8)), 3000, 1e-9, np.random.default_rng(i))[0][-1]) for i in range(10 if smoke else 100)]
real = {"game": [int(np.argmax(profit)) + 1, round(max(profit)), round(s.wrong(29, 0.5, 0.6), 2)], "hundred": [round(f(100, 0.5, 0.6), 3) for f in (s.wrong_at_least, s.wrong, s.wrong_at_most)],
        "five": [first(lambda n: f(n, 0.5, 0.6), 0.05) for f in (s.wrong_at_least, s.wrong, s.wrong_at_most)], "ucb": round(s.ucb_at_most([0.8, 0.55, 0.35, 0.2], 1000)), "values": [round(float(v[0]), 2) for v in values],
        "asked": asked, "log": round(log(2 * 8 * 4**8 / 0.05), 1), "bad": len(bad), "truth": round(float(truth), 2), "waits": [round(1 / by_chance(d)) for d in (4, 8, 12, 16, 20)], "useful": useful, "compared": compared, "spread": round(real_spread, -3)}
print("      numbers:", real, "after one try each:", np.mean(once), "ucb", {k: (round(float(a), 1), round(b)) for k, (a, b) in ucb.items()}, "errors", errors.round(3).tolist(), "visits", often[0].round(3).tolist(), "room A", [round(float(v[0]), 3) for v in values], "enough", enough)
want = {"game": [29, 331, 0.22], "hundred": [0.033, 0.077, 0.368], "five": [80, 134, 300], "ucb": 440, "values": [1.23, -0.09], "asked": 5394777, "log": 16.9, "truth": 0.77, "waits": [8, 110, 1908, 36089, 718734], "useful": 18100, "compared": 53, "spread": 134000}
if not smoke:                                                     # numbers that need the full run
    want |= {"table": [[5896, 53, 4], [11244, 107, 10], [16150, 155, 23], [19752, 205, 38], [24781, 239, 70]], "ucb table": [[58, 440], [14, 72], [25, 553], [8, 2763]], "enough": 40, "once": 7, "per door": 1180, "L": 21.2, "after 1000": 0.59, "hope": 1.0}
    real |= {"table": [[int(needed[k][d][0] + 0.5) for k in list(KINDS)[1:]] for d in (4, 8, 12, 16, 20)], "ucb table": [[round(float(ucb[k][0])), round(ucb[k][1])] for k in ("[0.8, 0.55, 0.35, 0.2]", "[0.9, 0.1]", "[0.5, 0.6]", "[0.5, 0.52]")],
             "enough": enough, "once": round(float(np.mean(once))), "per door": round((proof[20] - proof[4]) / 16), "L": round(log_term(20_000), 1), "after 1000": round(float(curves["bonus of the proof"][1000]), 2), "hope": round(shown["bonus of the proof"][-1][2], 2)}
wrong = {k: (real.get(k), want[k]) for k in want if real.get(k) != want[k]}
check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))
results.update(needed=needed, lost=lost, ucb={k: [float(a), b] for k, (a, b) in ucb.items()}, quantiles=dict(zip(map(str, grid), q95)), numbers=real, once=float(np.mean(once)))
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
