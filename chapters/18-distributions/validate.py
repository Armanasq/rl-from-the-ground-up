"""Checks of chapter 18. runs.py has to run before (about 25 minutes in 2 processes).   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  moments    averages and mean squares of the exact distributions against two systems of linear equations, both routes, gamma 1 and 0.9
  runs       20 000 simulated robots per route from room C: share of totals of at least 0, 5 and 6 within 4 standard errors of the exact share
  recording  the share of every outcome in 100 000 recorded steps within 4.5 standard errors of the table of chapter 05 (about 90 shares)
  best       "charger" is the best route of the flat with gamma 0.9 and of the flat with the better socket, by the table of chapter 11
  distance   two examples worked out by hand; the worst half of (0, 10, 20, 30) averages 5
  project    the example of the text by hand (0.1, 0.4, 0.5), a place on the grid, a place outside, and 300 random cases against a loop with floor and ceil
  printed    Algorithm 1 of the C51 paper, typed as printed, gives (0.1, 0.4, 0.2) for the same example
  bins loss  one step by hand: the slope for the scores is p - m; no slope into the target network
  pull       two numbers of the loss with rounded corner, a batch of quantile_loss by hand (2.0), and the resting place among the ten runs of the page
  implicit   the loss with levels and targets fixed against the same sum in plain Python
  table      learning a table of bins and a table of averages from the same 20 000 steps gives the same averages to 1e-9
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   see predictions.txt, written before the full run
  P1         the bins end closer to the exact distributions than the quantiles
  P2         no learner of distributions has averages better than the plain network's by more than 0.03
  P3         the implicit network ends at least 0.1 further away than the bins
  P4         with gamma 1 the lowest mark falls below -20 in all 5 networks and stays above -12 in all 5 tables
"""
import json
import subprocess
import sys
from math import ceil, floor
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
results, rng = {"checks": []}, np.random.default_rng(18)
FLAT = s.flat.Flat()


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"18-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def mean(z):
    return sum(t * p for t, p in z.items())


# ---------------------------------------------------------------- the exact distributions
def moments(world, route, gamma):
    """v = r + gamma P v, and for the mean square m = E[R^2] + 2 gamma E[R v'] + gamma^2 P m."""
    P, r, square, mixed = np.zeros((8, 8)), np.zeros(8), np.zeros(8), np.zeros((8, 8))
    for i, room in enumerate(s.ROOMS):
        for (to, reward), p in world.table(room, route[room]).items():
            r[i] += p * reward
            square[i] += p * reward ** 2
            if to in s.ROOMS:
                P[i, s.ROOMS.index(to)] += p
                mixed[i, s.ROOMS.index(to)] += p * reward
    v = np.linalg.solve(np.eye(8) - gamma * P, r)
    return v, np.linalg.solve(np.eye(8) - gamma ** 2 * P, square + 2 * gamma * mixed @ v)


exact, worst = {}, 0
for name, world, route, gamma in (("socket", s.WORLD, s.SOCKET, 1), ("charger", s.WORLD, s.CHARGER, 1), ("flat", FLAT, s.CHARGER, 0.9)):
    z = exact[name] = s.returns(world, route, gamma)
    v, m = moments(world, route, gamma)
    worst = max(worst, *(abs(mean(z[room]) - v[i]) + abs(sum(t * t * p for t, p in z[room].items()) - m[i]) for i, room in enumerate(s.ROOMS)))
check("correctness", "moments", worst < 1e-8, f"largest difference {worst:.0e}")
socket, charger = [s.as_arrays(exact[name]["C"]) for name in ("socket", "charger")]
spread = lambda x, p: ((x ** 2 * p).sum() - (x * p).sum() ** 2) ** 0.5
at_least = lambda z, b: z[1][z[0] >= b].sum()

count, off = 1000 if smoke else 20_000, 0
for route, z in ((s.SOCKET, socket), (s.CHARGER, charger)):
    s.WORLD.reset(seed=18)
    totals = np.zeros(count)
    for k in range(count):
        s.WORLD.room, over = "C", False
        while not over:
            _, reward, over, _, _ = s.WORLD.step(route[s.WORLD.room])
            totals[k] += reward
    for b in (0, 5, 6):
        p = at_least(z, b)
        off = max(off, abs((totals >= b).mean() - p) / (p * (1 - p) / count) ** 0.5)
check("correctness", "runs", off < 4, f"{count} runs per route, largest distance {off:.1f} standard errors")
best_table = s.runpy.run_path(str(here / "../11-q-learning/scratch.py"))["best_table"]
tables = [best_table(FLAT, 0.9), best_table(s.WORLD, 1.0)]
arrows = [[s.ACTIONS[a] for a in q.argmax(1)] == [s.CHARGER[room] for room in s.ROOMS] for q in tables]
check("correctness", "best", all(arrows), f"the smallest gap to the second best action is {min(np.diff(np.sort(tables[0], 1))[:, -1]):.2f} with gamma 0.9 and {min(np.diff(np.sort(tables[1], 1))[:, -1]):.3f} with the better socket")

memory, off = s.record(FLAT, 100_000, np.random.default_rng(3)), 0
state, new, over = memory.state.argmax(1), memory.next_state.argmax(1), memory.terminated > 0
for i, room in enumerate(s.ROOMS):
    for b, action in enumerate(s.ACTIONS):
        rows = (state == i) & (memory.action == b)
        for (to, reward), p in FLAT.table(room, action).items():
            hit = memory.reward[rows] == reward
            hit &= over[rows] if to in FLAT.ends else ~over[rows] & (new[rows] == s.ROOMS.index(to))
            off = max(off, abs(hit.mean() - p) / (p * (1 - p) / rows.sum()) ** 0.5)
check("correctness", "recording", off < 4.5, f"shares of all outcomes against the table of chapter 05, largest distance {off:.1f} standard errors")

# ---------------------------------------------------------------- distances and shares
a = np.array
hand = (s.distance(a([0.0, 10]), a([0.5, 0.5]), a([5.0]), a([1.0])), s.distance(a([0.0, 1]), a([0.5, 0.5]), a([0.0, 3]), a([0.75, 0.25])), s.worst_share(a([0.0, 10, 20, 30]), np.full(4, 0.25), 0.5), s.worst_share(a([-10.0, 0]), a([0.05, 0.95]), 0.1))
check("correctness", "distance", np.allclose(hand, (5, 0.75, 5, -5)), f"{np.round(hand, 6).tolist()}, by hand 5, 0.75, 5, -5")

# ---------------------------------------------------------------- back onto the grid
def loop(places, p, atoms, printed=False):
    m, width = np.zeros(len(atoms)), atoms[1] - atoms[0]
    for x, q in zip(places, p):
        b = (min(max(x, atoms[0]), atoms[-1]) - atoms[0]) / width
        b = round(b, 9)
        low, high = floor(b), ceil(b)
        if low == high and not printed:
            m[low] += q
        else:
            m[low] += q * (high - b)
            m[high] += q * (b - low)
    return m


def project(places, p, atoms):
    return s.project(torch.tensor(a(places)[None]), torch.tensor(a(p)[None]), torch.tensor(a(atoms))).numpy()[0]


three, share = a([0.0, 1, 2]), a([0.2, 0.5, 0.3])
by_hand = [project(0.5 + 0.9 * three, share, three), project([1.0, 1, 1], share, three), project([-4.0, 0.25, 9], share, three)]
gap = 0
for _ in range(300):
    atoms = np.linspace(-rng.integers(1, 12), rng.integers(1, 12), rng.integers(2, 60))
    p = rng.dirichlet(np.ones(len(atoms)))
    places = rng.normal() + rng.choice([0, 0.5, 0.9, 1]) * atoms
    gap = max(gap, np.abs(project(places, p, atoms) - loop(places, p, atoms)).max())
check("correctness", "project", np.allclose(by_hand, [[0.1, 0.4, 0.5], [0, 1, 0], [0.575, 0.125, 0.3]]) and gap < 1e-7, f"by hand {np.round(by_hand[0], 6).tolist()}; largest difference to the loop {gap:.0e}")
faulty = loop(0.5 + 0.9 * three, share, three, printed=True)
check("correctness", "printed", np.allclose(faulty, [0.1, 0.4, 0.2]), f"{faulty.round(6).tolist()}, sum {faulty.sum():.1f}")

# ---------------------------------------------------------------- the losses
class Given(torch.nn.Module):
    """A 'network' whose answers are typed in, whatever the state is. rows: (actions, N)"""

    def __init__(self, rows, atoms=None, levels=None):
        super().__init__()
        self.rows, self.atoms, self.levels = torch.nn.Parameter(torch.tensor(rows, dtype=torch.float64)), atoms, levels

    def log_p(self, state):
        return self.rows.log_softmax(1).expand(len(state), -1, -1)

    def places(self, state, levels=None):
        all_rows = self.rows.expand(len(state), -1, -1)
        return all_rows if levels is None else all_rows.transpose(1, 2)

    def forward(self, state):
        return (self.log_p(state).exp() * self.atoms).sum(2) if self.atoms is not None else self.places(state).mean(2)


step = lambda action, reward, over: [torch.zeros(1, 8), torch.tensor([action]), torch.tensor([reward], dtype=torch.float64), torch.zeros(1, 8), torch.tensor([float(over)], dtype=torch.float64)]
atoms = torch.tensor([0.0, 1, 2], dtype=torch.float64)
net, other = Given([[0.0, 0, 0], [1, 2, 3]], atoms), Given(np.log([[0.9, 0.05, 0.05], [0.2, 0.5, 0.3]]), atoms)
s.bins_loss(net, other, step(0, 0.5, False), 0.9).backward()
want = np.array([[1 / 3 - 0.1, 1 / 3 - 0.4, 1 / 3 - 0.5], [0, 0, 0]])       # the second action is the better one next, average 1.1 against 0.15
ended = s.bins_loss(net, other, step(0, 2.0, True), 0.9).item()             # all of it on the last total: -log(1/3)
check("correctness", "bins loss", np.allclose(net.rows.grad, want) and other.rows.grad is None and abs(ended - np.log(3)) < 1e-12, f"slopes {net.rows.grad[0].numpy().round(4).tolist()}, at an end {ended:.4f} = ln 3")

t = lambda x: torch.tensor(x, dtype=torch.float64)
rounded = [s.pull(t([[1.0]]), t([[y]]), t([0.25]), 1.0).item() for y in (3.0, -1.0)]
levels = t([0.25, 0.75])
batch = s.quantile_loss(Given([[0.0, 4], [7, 7]], levels=levels), Given([[0.0, 10], [1, 3]], levels=levels), step(0, 1.0, False), 0.5).item()
ten = t([[-12, 3, 4, 5, 6, 6.5, 7, 7.4, 7.7, 8]])
marks = torch.linspace(-13, 9, 2201, dtype=torch.float64)
rests = [marks[np.argmin([s.pull(m.view(1, 1), ten, t([level])).item() for m in marks])].item() for level in (0.05, 0.25, 0.95)]
check("correctness", "pull", np.allclose(rounded, (0.375, 1.125)) and abs(batch - 2) < 1e-12 and np.allclose(rests, (-12, 4, 8)), f"rounded {rounded}, the batch {batch}, resting places {np.round(rests, 2).tolist()}")

torch.manual_seed(1)
net, other = s.Implicit(8, 4).double(), s.Implicit(8, 4).double()
eye = torch.eye(8, dtype=torch.float64)
state, action, reward, new, over = eye[:3], torch.tensor([0, 3, 1]), t([1.0, -1, 0]), eye[3:6], t([0.0, 0, 1])
torch.manual_seed(2)
value = s.implicit_loss(net, other, [state, action, reward, new, over], 0.9, count=5).item()
torch.manual_seed(2)
levels, others = torch.rand(2, 3, 5)
total = 0
for i in range(3):
    choice = int(other(new)[i].argmax())
    for j in range(5):
        here_value = net.places(state[i:i + 1], levels[i:i + 1, j:j + 1])[0, 0, action[i]].item()
        for k in range(5):
            target = reward[i].item() + 0.9 * (1 - over[i].item()) * other.places(new[i:i + 1], others[i:i + 1, k:k + 1])[0, 0, choice].item()
            e, level = target - here_value, levels[i, j].item()
            total += (level if e > 0 else 1 - level) * abs(e) / 5 / 3
check("correctness", "implicit", abs(value - total) < 1e-6, f"{value:.6f} against {total:.6f}")

# ---------------------------------------------------------------- in a table the averages are the same
atoms = np.linspace(-10, 10, 51)
p, q = np.full((8, 4, 51), 1 / 51), np.zeros((8, 4))
memory = s.record(FLAT, 2000 if smoke else 20_000, np.random.default_rng(5))
state, new, gap = memory.state.argmax(1), memory.next_state.argmax(1), 0
kept = torch.tensor(atoms)
for k in range(memory.count):
    i, b, r, over = state[k], memory.action[k], float(memory.reward[k]), memory.terminated[k] > 0
    following = p[new[k], (p[new[k]] @ atoms).argmax()]
    m = s.project(torch.tensor(r + 0.9 * (not over) * atoms)[None], torch.tensor(following)[None], kept).numpy()[0]
    target = r + (0 if over else 0.9 * q[new[k]].max())
    p[i, b] += 0.05 * (m - p[i, b])
    q[i, b] += 0.05 * (target - q[i, b])
    gap = max(gap, np.abs(p[i, b] @ atoms - q[i, b]))
check("correctness", "table", gap < 1e-9, f"largest difference of the averages during {memory.count} steps {gap:.0e}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- what the two ways of writing cost, without any learning
def on_bins(z, n):
    x, p = s.as_arrays(z)
    grid = np.linspace(-10, 10, n)
    return dict(zip(grid, project(x, p, grid)))


def on_quantiles(z, n):
    x, p = s.as_arrays(z)
    level = np.searchsorted(np.cumsum(p) - 1e-12, (np.arange(n) + 0.5) / n)
    out = {}
    for t in x[np.minimum(level, len(x) - 1)]:
        out[t] = out.get(t, 0) + 1 / n
    return out


truth, costs = exact["flat"], {}
for way, name in ((on_bins, "bins"), (on_quantiles, "quantiles")):
    for n in (11, 21, 32, 51, 101) if smoke else (6, 11, 16, 21, 32, 51, 64, 101, 128, 201):
        z = {place: {0: 1.0} for place in [*s.ROOMS, *FLAT.ends]}
        for _ in range(60 if smoke else 120):                # sweep, write down, sweep, ... until nothing changes
            z = s.sweep(FLAT, s.CHARGER, z, 0.9)
            z = {place: way(d, n) if place in s.ROOMS else d for place, d in z.items()}
        costs[f"{name}|{n}"] = [float(np.mean([s.distance(*s.as_arrays(z[r]), *s.as_arrays(truth[r])) for r in s.ROOMS])), float(np.mean([abs(mean(z[r]) - mean(truth[r])) for r in s.ROOMS]))]
print("      cost of writing it down (distance, error of the average):", {k: np.round(v, 3).tolist() for k, v in costs.items()})
flip = [s.distance(*s.as_arrays(exact["socket"][r]), *s.as_arrays(exact["charger"][r])) for r in "BC"]

# ---------------------------------------------------------------- the training runs
if smoke:                                                          # the short form makes its own short runs
    subprocess.run([sys.executable, here / "runs.py", "--smoke"], check=True, stdout=subprocess.DEVNULL)
runs = json.loads((here / f"data/runs{'.smoke' if smoke else ''}.json").read_text())
runs = dict(sorted(runs.items(), key=lambda item: int(item[0].split("|")[2])))              # by seed: the learners are compared on the same recording
KINDS = ("plain", "bins", "quantiles", "implicit")
pick = lambda kind, column: a([[np.mean(np.abs(row[column] or [0])) for row in v] for k, v in runs.items() if k.startswith(f"learn|{kind}|")])       # (seeds, looks)
gaps, errors = {k: pick(k, 1) for k in KINDS}, {k: pick(k, 2) for k in KINDS}
arrows_right = {k: [v[-1][3] for name, v in runs.items() if name.startswith(f"learn|{k}|")] for k in KINDS}
low = {k: a([v for name, v in runs.items() if name.startswith(f"runaway|{k}|")]) for k in ("network", "table", "apart")}
cause = {k: a([v for name, v in runs.items() if name.startswith(f"cause|{k}|")]) for k in ("table", "shared")}
lowest = 0                                                 # the exact place of the lowest of 32 marks, over all rooms and actions, gamma 1
for room in s.ROOMS:
    for action in s.ACTIONS:
        x, p = s.as_arrays(s.sweep(FLAT, {**s.CHARGER, room: action}, s.returns(FLAT, s.CHARGER), 1)[room])
        lowest = min(lowest, x[np.searchsorted(np.cumsum(p) - 1e-12, 1 / 64)])
error = lambda x: x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else 0.0
for k in KINDS:
    print(f"      {k:10s} at the end: distance {gaps[k][:, -1].mean():.3f} ({error(gaps[k][:, -1]):.3f}), error of the average {errors[k][:, -1].mean():.3f} ({error(errors[k][:, -1]):.3f}), rooms with the best action {arrows_right[k]}")
print(f"      lowest place at the end (exact {lowest:.0f}):", {k: v[:, -1].round(1).tolist() for k, v in low.items()}, "after 5 times as many updates:", {k: v[:, -1].round(1).tolist() for k, v in cause.items()})
pairs = {k: errors[k][:, -1] - errors["plain"][:, -1] for k in KINDS[1:]}
print("      error of the average minus that of the plain network, same recordings:", {k: (round(v.mean(), 3), round(error(v), 3)) for k, v in pairs.items()})
if not smoke:
    apart = {k: gaps[k][:, -1] - gaps["bins"][:, -1] for k in ("quantiles", "implicit")}
    say = lambda x: f"{x.mean():.3f} (standard error {error(x):.3f})"
    check("prediction", "P1", apart["quantiles"].mean() > 0, f"quantiles minus bins {say(apart['quantiles'])}")
    check("prediction", "P2", all(v.mean() > -0.03 for v in pairs.values()), "error of the average minus that of the plain network: " + ", ".join(f"{k} {say(v)}" for k, v in pairs.items()))
    check("prediction", "P3", apart["implicit"].mean() >= 0.1, f"implicit minus bins {say(apart['implicit'])}")
    check("prediction", "P4", (low["network"][:, -1] < -20).all() and (low["table"][:, -1] > -12).all(), f"networks {low['network'][:, -1].round(1).tolist()}, tables {low['table'][:, -1].round(1).tolist()}")
results["costs"] = costs

# ---------------------------------------------------------------- the numbers typed in the text
r1, r2 = lambda x: round(float(x), 1), lambda x: round(float(x), 2)
want = {"averages": [4.91, 4.93], "spread": [2.12, 5.98], "at least 5": [90, 85], "at least 6": [9, 71], "below 0": [1.4, 11.0], "worst tenth": [1.77, -11.66], "apart": 3.18, "gaps": [0.26, 0.02], "lowest": -15}
real = {"averages": [r2(mean(exact[k]["C"])) for k in ("socket", "charger")], "spread": [r2(spread(*z)) for z in (socket, charger)], "at least 5": [round(100 * at_least(z, 5)) for z in (socket, charger)], "at least 6": [round(100 * at_least(z, 6)) for z in (socket, charger)],
        "below 0": [r1(100 - 100 * at_least(z, 0)) for z in (socket, charger)], "worst tenth": [r2(s.worst_share(*z, 0.1)) for z in (socket, charger)], "apart": r2(flip[1]), "gaps": [r2(min(np.diff(np.sort(q, 1))[:, -1])) for q in tables], "lowest": round(lowest)}
if not smoke:
    pm = lambda x: [r2(x.mean()), r2(error(x))]
    want |= {"price": [0.14, 0.23, 0.17], "price 21": True, "learned": [[0.24, 0.03], [0.26, 0.01], [0.45, 0.01]], "average": [[0.08, 0.02], [0.11, 0.03], [0.13, 0.02], [0.10, 0.01]], "rooms": [80, 79, 80, 80], "worst bins": 0.45, "network": [-41, -20], "table": [-10, -10], "own network": [-15, -14], "missed": -19.98, "longer": [-14, -14], "one shared": [-15, -14]}
    real |= {"price": [r2(costs["bins|51"][0]), r2(costs["quantiles|32"][0]), r2(costs["quantiles|32"][1])], "price 21": min(costs["bins|21"][0], costs["quantiles|21"][0]) > 0.28, "learned": [pm(gaps[k][:, -1]) for k in KINDS[1:]],
             "average": [pm(errors[k][:, -1]) for k in KINDS], "rooms": [sum(arrows_right[k]) for k in KINDS], "worst bins": r2(gaps["bins"][:, -1].max()), "missed": r2(low["network"][:, -1].max()),
             **{name: [round(x[:, -1].min()), round(x[:, -1].max())] for name, x in (("network", low["network"]), ("table", low["table"]), ("own network", low["apart"]), ("longer", cause["table"]), ("one shared", cause["shared"]))}}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))

# ---------------------------------------------------------------- data of the page
page = {name: {str(int(t)): round(p, 6) for t, p in sorted(exact[name]["C"].items()) if p > 1e-6} for name in ("socket", "charger")}
(here / "data/routes.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
