"""Checks of chapter 67.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  dial       the best starts 2, 8 and 5 by hand, and the first two against a search over a fine grid
  counts     with a battery that never fails the usual prices give 3.46, the value printed in chapters 07 and 68; expected counts against simulated runs
  best plan  value iteration against all 4^8 plans, solved one by one, for several lists of prices
  combined   for random prices and random old plans the combined plan is in no room worse than any old plan and in no room better than the best plan
  totals     the average totals and their slopes against another solution of the equations and numerical derivatives
  told       the best single policy found by gradient ascent against the plan for the average of the three price lists
  through    the slope of the total after one step, for the start, against numerical derivatives; without the second derivatives it is wrong
  slope      the slope measured from runs against the exact one, in standard errors of independent batches
  learner    the best learner for two runs against all 4^8 plans for the first run; followed in simulated runs; one run by hand
  guesser    against simulated runs
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  sliders    the two counts that the text gives for the slider part
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot with 20 other seeds and 4 starts of each kind (seeds 1000 and up), before the full run with 40 seeds and 8 starts.
             All are about the average total over the three jobs, exact for the policy reached, with 20 runs for a step
  P1         after 1 step the start made for one step is at least 3 above equal chances (pilot 4.2, standard error 0.35)
  P2         after 3 steps the start made for three steps is at least 2 above equal chances and at least 0.3 above the start for one step (pilot 2.7 and 0.63, standard errors 0.24 and 0.15)
  P3         after 30 steps equal chances are at least 0.5 above the start made for one step (pilot 1.0, standard error 0.14)
  P4         the best single policy gains less than 0.1 in 30 steps (pilot 0.00)
  P5         with 5 runs for a step the start for three steps is still at least 1 above equal chances after 3 steps (no pilot)
  P6         with 3 old plans, made for random prices, the combined plan is the best plan for at least 80 % of new prices (no pilot in this world; exact, 40 x 200 draws)
"""
import itertools
import json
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
    results["checks"].append({"id": f"67-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(670)
rooms = np.arange(8)

# ---------------------------------------------------------------- the dial
jobs = ((0, 1.6), (10, 0.4))
places = np.linspace(0, 10, 10_001)
before = sum(a / 2 * (places - c) ** 2 for c, a in jobs)
stepped = sum(a / 2 * (places - 0.5 * a * (places - c) - c) ** 2 for c, a in jobs)
starts = [s.best_start(jobs, w) for w in (lambda a: a, lambda a: a * (1 - a / 2) ** 2, lambda a: a * (1 - a / 2))]
check("correctness", "dial", np.allclose(starts, [2, 8, 5]) and abs(places[before.argmin()] - 2) < 1e-9 and abs(places[stepped.argmin()] - 8) < 1e-9 and np.allclose([sum(s.after_step(x, jobs)) for x in (2, 8, 5)], [8.32, 2.56, 4.0]) and abs(before.min() - 16) < 1e-9,
      f"best starts {np.round(starts, 6).tolist()}, losses after a step {[round(sum(s.after_step(x, jobs)), 3) for x in (2, 8, 5)]}, smallest loss without a step {before.min():.3f}")

# ---------------------------------------------------------------- counts and plans
usual, COUNTS, P = s.plan(s.PRICES)[0], s.COUNTS, s.P
strong = s.weak_flat(0)
s.P, s.COUNTS = strong, np.stack([strong[:, :, :8].sum(axis=2), *np.moveaxis(strong[:, :, 8:11], 2, 0)], axis=2)
known = s.plan(s.PRICES)[1][s.START]
s.P, s.COUNTS = P, COUNTS
n = 4000 if smoke else 60_000
policy = np.eye(4)[usual]
room, move, reward, going = s.runs_of(policy, s.PRICES, n, rng)
ordinary = ((reward == -1) & going).sum(axis=0)
measured = [ordinary.mean(), *[((reward == r) & going).sum(axis=0).mean() for r in (3, -10, 10)]]
expected = s.future_counts(usual)[s.START, usual[s.START]]
error = (np.array(measured) - expected) / np.sqrt([ordinary.var() / n, *[p * (1 - p) / n for p in expected[1:]]])
check("correctness", "counts", abs(known - 3.46) < 0.005 and np.abs(error).max() < 4, f"usual prices with a strong battery {known:.3f}; events per run {np.round(expected, 3).tolist()}, {n} simulated runs differ by {np.round(error, 1).tolist()} standard errors")

plans = np.array(list(itertools.product(range(4), repeat=8)))
system, pays = np.eye(8) - P[rooms, plans][:, :, :8], COUNTS[rooms, plans]
draw = lambda: np.array([-1, rng.uniform(0, 10), rng.uniform(-10, 10), rng.uniform(0, 10)])
worst = 0
for prices in (s.PRICES, *s.JOBS, *(draw() for _ in range(1 if smoke else 6))):
    everything = np.linalg.solve(system, (pays @ prices)[:, :, None])[:, :, 0]
    worst = max(worst, np.abs(everything.max(axis=0) - s.plan(prices)[1]).max())
check("correctness", "best plan", worst < 1e-9, f"largest difference to the best of {len(plans)} plans {worst:.0e}")

below, above, exact, gains, losses, olds = 0, 0, {}, {}, {}, {}
for size in (1, 2, 3, 5, 10):
    exact[size], gains[size], losses[size] = [], [], []
    for _ in range(4 if smoke else 40):
        old = [s.plan(draw())[0] for _ in range(size)]
        library = [s.future_counts(m) for m in old]
        for _ in range(20 if smoke else 200):
            prices = draw()
            mixed, top = s.worth(s.best_of_old(library, prices), prices), s.plan(prices)[1]
            singles = np.array([s.worth(m, prices) for m in old])
            below, above = min(below, (mixed - singles.max(axis=0)).min()), max(above, (mixed - top).max())
            exact[size].append(top[s.START] - mixed[s.START] < 1e-9)
            gains[size].append(mixed[s.START] - singles[:, s.START].max())
            losses[size].append((top[s.START] - mixed[s.START], top[s.START] - singles[:, s.START].max()))
table = {k: [float(np.mean(exact[k])), *np.mean(losses[k], axis=0).tolist()] for k in exact}
check("correctness", "combined", below > -1e-9 and above < 1e-9, f"never more than {-below:.0e} below an old plan and {above:.0e} above the best one")
print("      old plans: [share where the combined plan is best, what it loses, what the best old plan loses]", {k: np.round(v, 3).tolist() for k, v in table.items()}, flush=True)

# ---------------------------------------------------------------- three jobs
h = rng.normal(size=(3, 8, 4))


def by_hand(preferences, job):
    p = s.softmax(preferences)
    chain, pay = np.einsum("sa,san->sn", p, P[:, :, :8]), (p * (COUNTS @ s.JOBS[job])).sum(axis=1)
    v = np.zeros(8)
    for _ in range(600):                                               # sweeps, no equation solver
        v = pay + chain @ v
    return v[s.START]


def numerical(f, x, e=1e-5):
    out = np.zeros_like(x)
    for k in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[k] += e
        down[k] -= e
        out[k] = (f(up) - f(down)) / (2 * e)
    return out


t = torch.tensor(h, requires_grad=True)
value = s.totals(t)
slope = torch.autograd.grad(value.sum(), t)[0].numpy()
gap = max(abs(value[j].item() - by_hand(h[j], j)) for j in range(3))
gap_slope = max(np.abs(slope[j] - numerical(lambda x: by_hand(x, j), h[j])).max() for j in range(3))
check("correctness", "totals", gap < 1e-9 and gap_slope < 1e-6, f"largest difference of a total {gap:.0e}, of a slope {gap_slope:.0e}")

kinds = {"0 steps": 0, "1 step": 1, "3 steps": 3}
learners = 2 if smoke else 8
begin = {"equal chances": np.zeros((learners, 8, 4)), **{name: s.find_start(k, learners, seed=67, rounds=300 if smoke else 1500) for name, k in kinds.items()}}
single = s.plan(s.JOBS.mean(axis=0))[1][s.START]
found = s.totals(torch.tensor(begin["0 steps"])[:, None].expand(-1, 3, -1, -1)).mean(dim=1).numpy()
check("correctness", "told", found.max() < single + 1e-9 and found.min() > single - (0.1 if smoke else 0.02), f"best single policy {single:.3f}, found {np.round(found, 3).tolist()}")

start = begin["1 step"][0] if not smoke else h[0]


def stepped_total(x):
    return sum(by_hand(x + 0.5 * numerical(lambda y: by_hand(y, j), x), j) for j in range(1 if smoke else 3)) / 3


x = torch.tensor(start, requires_grad=True)
full = torch.autograd.grad(s.totals(s.adapt(x.expand(3, 8, 4), 0.5, 1))[:1 if smoke else 3].sum() / 3, x)[0].numpy()
some = [(0, 0), (1, 2), (1, 3), (2, 1), (4, 1), (7, 3)]
quick = {k: (stepped_total(start + 1e-4 * np.eye(32)[4 * k[0] + k[1]].reshape(8, 4)) - stepped_total(start - 1e-4 * np.eye(32)[4 * k[0] + k[1]].reshape(8, 4))) / 2e-4 for k in some[:3 if smoke else 6]}
moved = s.adapt(x.expand(3, 8, 4), 0.5, 1).detach().requires_grad_()
short = torch.autograd.grad(s.totals(moved)[:1 if smoke else 3].sum() / 3, moved)[0].sum(dim=0).numpy()
gap, gap_short = max(abs(full[k] - quick[k]) for k in quick), max(abs(short[k] - quick[k]) for k in quick)
check("correctness", "through", gap < 1e-4 and gap_short > 100 * gap, f"largest difference to numerical derivatives {gap:.0e}, without second derivatives {gap_short:.2f}")

p = s.softmax(h[0])
batches = np.array([s.slope_of(*s.runs_of(p, s.JOBS[0], 1000, rng)) for _ in range(20 if smoke else 200)])
z = (batches.mean(axis=0) - slope[0]) / (batches.std(axis=0, ddof=1) / len(batches) ** 0.5)
check("correctness", "slope", np.abs(z).max() < (6 if smoke else 4.5), f"largest of 32 differences {np.abs(z).max():.1f} standard errors, {len(batches)} batches of 1000 runs")

# ---------------------------------------------------------------- the best learner
known_job = np.mean([s.plan(job)[1][s.START] for job in s.JOBS])
later = {end: (s.plan(s.JOBS[end])[1][s.START], np.mean([s.plan((s.JOBS[a] + s.JOBS[b]) / 2)[1][s.START]])) for end, a, b in ((0, 1, 2), (1, 0, 2), (2, 0, 1))}
nothing = s.plan(s.JOBS.mean(axis=0))[1][s.START]
total = np.linalg.solve(system, pays[:, :, :])[:, s.START]             # events per run from B for every plan
chance_empty = 1 - total[:, 1:].sum(axis=1)
two_runs = -total[:, 0] + sum(total[:, 1 + e] * (10 / 3 + later[e][0] / 3 + later[e][1] * 2 / 3) for e in range(3)) + chance_empty * nothing
gap = abs(two_runs.max() - s.best_learner((0, 1, 2), 2)[0])


def follow(choose, runs_left, n):
    """The mean and standard error of the total of several runs. choose(open jobs, runs left) gives a plan."""
    sums = np.zeros(n)
    for i in range(n):
        job, open_jobs = rng.integers(3), (0, 1, 2)
        for left in range(runs_left, 0, -1):
            pay = s.runs_of(np.eye(4)[choose(open_jobs, left)], s.JOBS[job], 1, rng)
            ended = pay[2][-1, 0]
            sums[i] += pay[2].sum()
            room, move = pay[0][-1, 0], pay[1][-1, 0]
            if ended == 10:
                open_jobs = (job,)
            elif ended == 0:                                           # which end was it? the neighbour of the last room
                ends = np.flatnonzero(P[room, move, 8:11] > 0)
                ends = [e for e in ends if e != job]
                assert len(ends) == 1
                open_jobs = tuple(j for j in open_jobs if j != ends[0])
    return sums.mean(), sums.std(ddof=1) / n ** 0.5


n = 300 if smoke else 6000
mean, se = follow(lambda o, left: s.best_learner(o, left)[1], 3, n)
mean2, se2 = follow(lambda o, left: s.plan(s.JOBS[rng.choice(o)])[0], 3, n)
want3, want3g = s.best_learner((0, 1, 2), 3)[0], s.guesser((0, 1, 2), 3)
check("correctness", "learner", gap < 1e-9 and abs(s.best_learner((0, 1, 2), 1)[0] - nothing) < 1e-9 and abs(mean - want3) < 4 * se, f"two runs {s.best_learner((0, 1, 2), 2)[0]:.3f}, best of all first plans differs by {gap:.0e}; three runs {want3:.3f}, simulated {mean:.3f} +- {se:.3f}")
check("correctness", "guesser", abs(mean2 - want3g) < 4 * se2, f"three runs {want3g:.3f}, simulated {mean2:.3f} +- {se2:.3f}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- the experiment
STEPS, SEEDS = 30, 2 if smoke else 40
exact_curves, noisy, moves_used, few = {}, {}, {}, {}
for name, H in begin.items():
    x = torch.tensor(H)[:, None].expand(-1, 3, -1, -1).clone()
    curve = []
    for k in range(101):
        curve.append(s.totals(x).detach().mean(dim=1).numpy())
        x = s.adapt(x.requires_grad_(), 0.5, 1).detach()
    exact_curves[name] = np.array(curve)
    both = [[s.practise(H[seed % learners], job, STEPS, np.random.default_rng([seed, job])) for job in range(3)] for seed in range(SEEDS)]
    noisy[name] = np.array([[r[0] for r in row] for row in both]).mean(axis=1)
    moves_used[name] = np.array([[r[1] for r in row] for row in both]).mean(axis=(0, 1))
    few[name] = np.array([[s.practise(H[seed % learners], job, 3, np.random.default_rng([seed, job, 5]), runs=5)[0] for job in range(3)] for seed in range(SEEDS)]).mean(axis=1)
    show = [0, 1, 3, 10, 30]
    print(f"      {name:14s} exact {exact_curves[name].mean(axis=1)[show + [100]].round(2).tolist()}  from runs {noisy[name].mean(axis=0)[show].round(2).tolist()} +- {(noisy[name].std(axis=0, ddof=1) / SEEDS ** 0.5)[show].round(2).tolist()}  moves {moves_used[name][show].round().tolist()}  5 runs {few[name].mean(axis=0)[[1, 3]].round(2).tolist()}", flush=True)
at = lambda name, k: noisy[name].mean(axis=0)[k]
if not smoke:
    check("prediction", "P1", at("1 step", 1) - at("equal chances", 1) >= 3, f"{at('1 step', 1):.2f} against {at('equal chances', 1):.2f}")
    check("prediction", "P2", at("3 steps", 3) - at("equal chances", 3) >= 2 and at("3 steps", 3) - at("1 step", 3) >= 0.3, f"{at('3 steps', 3):.2f} against {at('equal chances', 3):.2f} and {at('1 step', 3):.2f}")
    check("prediction", "P3", at("equal chances", 30) - at("1 step", 30) >= 0.5, f"{at('equal chances', 30):.2f} against {at('1 step', 30):.2f}")
    check("prediction", "P4", abs(at("0 steps", 30) - at("0 steps", 0)) < 0.1, f"{at('0 steps', 0):.3f} at the start, {at('0 steps', 30):.3f} at the end")
    gain = few["3 steps"].mean(axis=0)[3] - few["equal chances"].mean(axis=0)[3]
    check("prediction", "P5", gain >= 1, f"{few['3 steps'].mean(axis=0)[3]:.2f} against {few['equal chances'].mean(axis=0)[3]:.2f}")
    check("prediction", "P6", table[3][0] >= 0.8, f"{100 * table[3][0]:.1f} % of 8000 cases")

# ---------------------------------------------------------------- what the page and the figures read
if not smoke:
    grid = {"socket": list(range(0, 11, 2)), "stairs": list(range(-10, 11, 5)), "charger": list(range(0, 11, 2))}
    old = [s.plan(job)[0] for job in s.JOBS]
    library, cells = [s.future_counts(m) for m in old], {}
    for a, b, c in itertools.product(*grid.values()):
        prices = np.array([-1., a, b, c])
        q = np.array([psi @ prices for psi in library])
        mixed = s.best_of_old(library, prices)
        cells[f"{a} {b} {c}"] = {"m": mixed.tolist(), "from": q[:, rooms, mixed].argmax(axis=0).tolist(), "v": [round(float(w[s.START]), 5) + 0.0 for w in (*(s.worth(m, prices) for m in old), s.worth(mixed, prices), s.plan(prices)[1])]}
    best_everywhere, ahead = sum(c["v"][4] - c["v"][3] < 5e-3 for c in cells.values()), sum(c["v"][3] - max(c["v"][:3]) > 5e-3 for c in cells.values())
    check("correctness", "sliders", (len(cells), best_everywhere, ahead) == (180, 180, 60), f"{len(cells)} settings, the combined plan is best in {best_everywhere} and ahead of all old plans in {ahead}")
    walks = {}
    for name, H in begin.items():
        x, frames = torch.tensor(H[0]).expand(3, 8, 4).clone(), []
        for k in range(11):
            frames.append((s.totals(x).detach().numpy(), torch.softmax(x, -1).reshape(3, 32).detach().numpy()))
            x = s.adapt(x.requires_grad_(), 0.5, 1).detach()
        walks[name] = [{"totals": [round(float(f[0][j]), 5) for f in frames], "chances": [f[1][j].round(2).tolist() for f in frames]} for j in range(3)]
    (here / "data/transfer.json").write_text(json.dumps({"map": ["ABCs", "D#Ex", "FGHc"], "dial": {"jobs": jobs, "step": 0.5, "best": [2, 8]}, "prices": {**grid, "table": cells}, "starts": walks, "told": round(float(known_job), 5)}) + "\n")
    np.savez_compressed(here / "data/figures.npz", **{f"exact {k}": v.mean(axis=1) for k, v in exact_curves.items()}, **{f"runs {k}": v.mean(axis=0) for k, v in noisy.items()}, **{f"se {k}": v.std(axis=0, ddof=1) / SEEDS ** 0.5 for k, v in noisy.items()}, told=known_job, single=single)

want = {"dial": [8.32, 2.56, 4.0, 16], "told": [5.13, 1.62], "learner": [1.62, 4.85, 9.46, 19.56], "guesser": [0.4, 17.37]}
real = {"dial": [*(round(sum(s.after_step(x, jobs)), 2) for x in (2, 8, 5)), round(float(before.min()), 2)], "told": [round(float(known_job), 2), round(float(single), 2)],
        "learner": [round(float(s.best_learner((0, 1, 2), k)[0]), 2) for k in (1, 2, 3, 5)], "guesser": [round(float(s.guesser((0, 1, 2), k)), 2) for k in (1, 5)]}
wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))
results.update(library={k: np.round(v, 4).tolist() for k, v in table.items()}, exact={k: v.mean(axis=1)[[0, 1, 2, 3, 5, 10, 30, 100]].round(3).tolist() for k, v in exact_curves.items()}, runs={k: v.mean(axis=0).round(3).tolist() for k, v in noisy.items()}, moves={k: v.round(1).tolist() for k, v in moves_used.items()})
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
