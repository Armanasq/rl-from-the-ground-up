"""Checks of chapter 17.   python validate.py [--smoke] [--keep]      --keep reads data/runs.json instead of training again

correctness  must pass; compared with answers that scratch.py did not produce
  memory     the steps of all runs, counted by hand: 2^(n - k) of each kind in room k, 2^(n + 1) - 2 together
  spread     replay by chance with step size 1 against the exact mean N (2 - 2^(1 - n)); the oracle against n
  tree       3, 1, 4, 2 by hand; 64 random leaves with changes against NumPy's cumulative sum
  draws      chances and weights of the prioritised memory against hand arithmetic, and the frequencies of 100 000 draws
  resting    one number learned from ten rewards through the prioritised memory against 10/(1 + 9^(1/(1 + kappa (1 - beta))))
  noisy      a noisy layer: parameters and noise numbers counted by hand, spread of the output against the exact variance, slopes against finite differences
  whole run  chance of 8 right moves in a row, simulated with one noise and with fresh noise, against the normal distribution and its 8th power
  tables     30 tables and one room against the exact mean
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before data/runs.json was made. Known then: pilots with other seeds (3 per case for networks, 5 to 40 for tables)
  P1         10 rooms, step size 1/4: urgency needs at most a quarter of the replayed steps of chance (pilot 0.16, scatter 0.3 of the mean, 20 repeats)
  P2         a network, 10 rooms: the prioritised memory needs at most 0.8 of the updates (pilot 0.65 with 2 seeds; 10 seeds can show 0.85)
  P3         noisy network, 16 rooms with the same right button: with one noise per run the median number of runs is at most half (pilot 0.17; 20 seeds can show a factor of about 2)
  P4         noisy network, 10 rooms with different right buttons: one noise per run is not better, median at least 0.8 of that with fresh noise (pilot 2; a true factor below 0.4 would be seen)
  P5         30 tables, one per run: on average at most 2 runs per room, also with 50 rooms
  P6         30 tables, a new one in each step: from 4 to 10 rooms the average grows at least by a factor of 8, which is 2^(6/2)
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here, smoke = Path(__file__).parent, "--smoke" in sys.argv
torch.set_num_threads(1)
torch.manual_seed(0)
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"17-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(170)
if "--keep" not in sys.argv:
    subprocess.run([sys.executable, here / "runs.py", *sys.argv[1:]], check=True, stdout=subprocess.DEVNULL)
runs = {tuple(k.split("|")): v for k, v in json.loads((here / ("data/runs.smoke.json" if smoke else "data/runs.json")).read_text()).items()}
mean_se = lambda x: [float(np.mean(x)), float(np.std(x, ddof=1) / len(x) ** 0.5) if len(x) > 1 else 0.0]
phi = lambda x: 0.5 * math.erfc(-x / 2 ** 0.5)

# ---------------------------------------------------------------- the memory of all runs
ok = True
for n in (1, 4, 7):
    steps = s.all_runs(n)
    ok &= len(steps) == 2 ** (n + 1) - 2 and all((steps == (k - 1, right)).all(1).sum() == 2 ** (n - k) for k in range(1, n + 1) for right in (0, 1))
check("correctness", "memory", ok, f"4 rooms: {len(s.all_runs(4))} steps; copies counted for 1, 4 and 7 rooms")

# ---------------------------------------------------------------- how often a step has to be replayed
rooms = sorted({int(k[2]) for k in runs if k[0] == "table"})
table = {f"{c} {a}": {n: mean_se(runs["table", c, str(n), a]) for n in rooms} for c in ("chance", "urgency", "oracle") for a in ("1", "0.25")}
exact = {n: (2 ** (n + 1) - 2) * (2 - 2.0 ** (1 - n)) for n in rooms}
off = {n: (table["chance 1"][n][0] - exact[n]) / table["chance 1"][n][1] for n in rooms}
check("correctness", "spread", max(map(abs, off.values())) < 4 and all(table["oracle 1"][n][0] == n for n in rooms), f"exact {({n: round(v, 1) for n, v in exact.items()})}, standard errors off {({n: round(v, 1) for n, v in off.items()})}")
for name, row in table.items():
    print(f"      {name}:", {n: [round(v) for v in e] for n, e in row.items()})

# ---------------------------------------------------------------- the tree
tree = s.SumTree(4)
for leaf, value in enumerate((3, 1, 4, 2)):
    tree.set(leaf, value)
hand = tree.node[1:].tolist() == [10, 4, 6, 3, 1, 4, 2] and [tree.find(d) for d in (0, 3, 3.9, 4, 7, 8, 9.99)] == [0, 1, 1, 2, 2, 3, 3]
big, value, wrong = s.SumTree(64), rng.random(64), 0
for leaf in range(64):
    big.set(leaf, value[leaf])
for _ in range(2000):
    leaf = int(rng.integers(64))
    value[leaf] = 0 if rng.random() < 0.2 else 10 * rng.random()
    big.set(leaf, value[leaf])
    draw = rng.random() * value.sum()
    wrong += big.find(draw) != np.searchsorted(value.cumsum(), draw, side="right")
check("correctness", "tree", hand and wrong == 0, f"3, 1, 4, 2 gives {tree.node[1:].tolist()}; {wrong} of 2000 draws differ from a cumulative sum")

# ---------------------------------------------------------------- chances and weights
buffer = s.Prioritised(4, 1, kappa=1.0, beta=0.5, floor=0.0)
for r in range(4):
    buffer.add([0], 0, r, [0], 1)
fresh = buffer.tree.node[4:].tolist()                            # nothing is known yet, all four are equal
buffer.drawn = np.arange(4)
buffer.update(np.array([3., -1, 4, 2]))
counts, want, worst = np.zeros(4), np.array([1 / 3, 1, 1 / 4, 1 / 2]) ** 0.5, 0
for _ in range(1000):
    rows = buffer.sample(100, rng)
    counts += np.bincount(buffer.drawn, minlength=4)
    worst = max(worst, np.abs(buffer.weight.numpy() - want[buffer.drawn]).max() if 1 in buffer.drawn else 0)
    worst = max(worst, np.abs(rows[2].numpy() - buffer.drawn).max())
share = counts / counts.sum()
check("correctness", "draws", fresh == [1] * 4 and np.abs(share - [.3, .1, .4, .2]).max() < 0.005 and worst < 1e-6, f"drawn {share.round(4).tolist()}, weights at most {worst:.0e} off")

# ---------------------------------------------------------------- where a prioritised learner rests
rest = lambda kappa, beta: 10 / (1 + 9 ** (1 / (1 + kappa * (1 - beta))))
resting, gap = {}, 0
for kappa, beta in ((0, 0), (0.6, 0), (0.6, 0.4), (1, 0), (1, 1)):
    buffer, v, path = s.Prioritised(10, 1, kappa=kappa, beta=beta, floor=1e-6), 0.5, []
    for reward in [0] * 9 + [10]:
        buffer.add([0], 0, reward, [0], 1)
    for t in range(500 if smoke else 5000):
        reward = buffer.sample(32, rng)[2].numpy()
        v += 0.02 * (buffer.weight.numpy() * (reward - v)).mean()
        buffer.update(reward - v)
        path.append(v)
    resting[f"{kappa} {beta}"] = [float(np.mean(path[len(path) // 5:])), rest(kappa, beta)]
    gap = max(gap, abs(resting[f"{kappa} {beta}"][0] - rest(kappa, beta)))
check("correctness", "resting", gap < (0.3 if smoke else 0.05), f"learned and exact {({k: [round(x, 2) for x in v] for k, v in resting.items()})}")

# ---------------------------------------------------------------- the noisy layer
layer = s.Noisy(512, 18)
size = [layer.mean.numel(), sum(p.numel() for p in layer.parameters()), 512 + 18]
small, x, out = s.Noisy(3, 2), torch.tensor([[1., -2, 0.5]]), []
with torch.no_grad():
    small.spread[:] = torch.tensor([[1., 2, 3, 0.5], [0.1, 0.2, 0.3, 0.4]])
    for _ in range(5000 if smoke else 50_000):
        small.new_noise()
        out.append(((small(x) - (x @ small.mean[:, :-1].T + small.mean[:, -1]))[0]).numpy())
half = (2 / math.pi) ** 0.5                                      # the mean of |a standard normal number|, which is the variance of the squashed noise
variance = np.array([(1 + 16 + 2.25) * half ** 2 + 0.25 * half, (0.01 + 0.16 + 0.0225) * half ** 2 + 0.16 * half])
ratio = np.var(out, axis=0) / variance
slope = torch.autograd.grad((small(x) ** 2).sum(), small.spread)[0]
with torch.no_grad():
    before, h = small.spread[1, 0].item(), 1e-3
    small.spread[1, 0] = before + h
    up = (small(x) ** 2).sum().item()
    small.spread[1, 0] = before - h
    down = (small(x) ** 2).sum().item()
steady = abs((up - down) / (2 * h) - slope[1, 0].item()) < 1e-3 * (1 + abs(slope[1, 0].item()))
check("correctness", "noisy", size == [9234, 18468, 530] and np.abs(ratio - 1).max() < (0.15 if smoke else 0.05) and np.abs(np.mean(out, 0)).max() < 0.1 and steady, f"512 to 18: {size}; variance over its exact value {ratio.round(3).tolist()}")

# ---------------------------------------------------------------- one noise for a whole run
many = 100_000 if smoke else 2_000_000
once, each = (rng.normal(size=many) > 0.5).mean(), (rng.normal(size=(many, 8)) > 0.5).all(1).mean()
odds = [phi(-0.5), phi(-0.5) ** 8]
z = [(a - b) / (b / many) ** 0.5 for a, b in zip((once, each), odds)]
print("      one run in", {d: [round(1 / phi(-d), 1), float(f"{1 / phi(-d) ** 8:.3g}")] for d in (0, 0.5, 1)}, "with one noise and with 8")
check("correctness", "whole run", max(map(abs, z)) < 5, f"{once:.4f} for {odds[0]:.4f} and {each:.2e} for {odds[1]:.2e}")

# ---------------------------------------------------------------- tables
binomial = [math.comb(29, k) / 2 ** 29 for k in range(30)]
first = 1 + 0.5 * sum(p * (0.75 * (30 / k if k else 0) + 0.25 * 30 / (k + 1)) for k, p in enumerate(binomial))
got = mean_se([s.with_tables(1, 30, True, rng) for _ in range(500 if smoke else 5000)])
check("correctness", "tables", abs(got[0] - first) < 4 * got[1], f"one room: {got[0]:.3f} ± {got[1]:.3f} runs, exact {first:.3f}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- the runs
network = {kind: [v for k, v in runs.items() if k[:2] == ("network", kind)] for kind in ("chance", "0.4", "1.0")}
print("      network:", network, {k: [round(x) for x in mean_se(v)] for k, v in network.items()})
noisy = {f"{'same' if b == '0' else 'different'} {'held' if h == '1' else 'fresh'}": sorted(v for k, v in runs.items() if k[0] == "noisy" and k[2:4] == (b, h)) for b in "01" for h in "10"}
median = {k: float(np.median(v)) for k, v in noisy.items()}
print("      noisy:", noisy, median)
wins = {b: float(np.mean([(x < y) + 0.5 * (x == y) for x in noisy[f"{b} held"] for y in noisy[f"{b} fresh"]])) for b in ("same", "different")}
print("      share of pairs in which one noise per run was faster:", wins)
tables = {hold: {int(k[1]): mean_se(v) for k, v in runs.items() if k[0] == "tables" and k[2] == hold} for hold in "10"}
print("      tables:", {h: {n: [round(x, 1) for x in e] for n, e in row.items()} for h, row in tables.items()})
results.update(table=table, exact=exact, resting=resting, network=network, noisy=noisy, median=median, wins=wins, tables=tables)

if not smoke:                                                    # the networks that found nothing, trained again with a list of the rooms in which their runs ended
    class Diary(s.dqn["Replay"]):
        def add(self, state, action, reward, new, terminated):
            if terminated:
                ends.append(int(state.argmax()) + 1)
            super().add(state, action, reward, new, terminated)

    plain, s.dqn["Replay"], stuck = s.dqn["Replay"], Diary, []
    for k, v in runs.items():
        if k[0] == "noisy" and v == 2000:
            ends = []
            s.explore(int(k[1]), k[2] == "1", k[3] == "1", int(k[4]))
            stuck.append((round(float(np.mean(np.array(ends[-500:]) == 1)), 2), max(ends) == int(k[1])))
    s.dqn["Replay"] = plain
    print("      found nothing: share of the last 500 runs that end in room 1, ever in the last room:", stuck)
    pick, again = np.random.default_rng(0), {}
    for b in ("same", "different"):
        draws = [np.median(pick.choice(noisy[f"{b} held"], 20)) / np.median(pick.choice(noisy[f"{b} fresh"], 20)) for _ in range(10_000)]
        again[b] = np.quantile(draws, [0.025, 0.975]).tolist()
    print("      ratio of the medians, 95 % interval:", again)
    results.update(stuck=stuck, ratio=again)
few = sum(s.with_tables(10, 3, True, np.random.default_rng(seed), limit=1000) == 1000 for seed in range(4 if smoke else 40))
want = {"weights": [.577, 1, .5, .707], "noise": [2, -3]}
real = {"weights": [round(w, 3) for w in (np.array([1 / 3, 1, 1 / 4, 1 / 2]) ** 0.5).tolist()], "noise": [math.copysign(abs(v) ** 0.5, v) for v in (4, -9)]}
want |= {"wait": [56.25, 24.5], "best": [4088, 11], "rest": [2.02, 1.66, 2.5, 1.46], "one run in": [3.2, 12200, 10.5, 25.6]}
real |= {"wait": [30 * 1.875, 14 * 1.75], "best": [round(2046 * (2 - 2 ** -9)), next(k for k in range(99) if 0.75 ** k < 0.05)], "rest": [round(x, 2) for x in (rest(.6, 0), rest(.6, .4), rest(1, 0), 4 / (1 + 3 ** 0.5))],
         "one run in": [round(1 / phi(-0.5), 1), round(1 / phi(-0.5) ** 8, -2), round(1 / phi(-0.5) ** 2, 1), round(0.05 ** -8 / 1e9, 1)]}
if not smoke:
    middle = {h: {int(k[1]): float(np.median(v)) for k, v in runs.items() if k[0] == "tables" and k[2] == h} for h in "10"}
    chance = lambda n: math.log(0.5) / math.log(1 - 0.5 ** n)
    want |= {"table": [3100, 4200, 4800, 30600], "learned": [1.0, 2.02, 1.66, 2.5, 1.0], "network": [1015, 54, 705, 37, 750, 20], "noisy": [22.5, 102.5, 136, 118], "chance": [45426, 709], "pairs": [86, 35], "stopped": [0, 3, 2, 0], "tables": [14, 83, 740, True, 1], "few": 29, "nine in ten": True, "last room": 2, "ratio": [0.22, 1.15, 0.06, 0.43, 0.7, 2.7]}
    real |= {"table": [round(table[k][10][0], -2) for k in ("urgency 1", "chance 1", "urgency 0.25", "chance 0.25")], "learned": [round(v[0], 2) for v in resting.values()], "network": [round(x) for k in ("chance", "0.4", "1.0") for x in mean_se(network[k])],
             "noisy": list(median.values()), "chance": [round(chance(16)), round(chance(10))], "pairs": [round(100 * v) for v in wins.values()], "stopped": [v.count(2000) for v in noisy.values()],
             "tables": [middle["1"][10], middle["1"][50], round(middle["0"][10], -1), tables["0"][10][0] > 2300, runs["tables", "10", "0"].count(20_000)], "few": few,
             "nine in ten": all(0.87 < a < 0.97 for a, _ in stuck) and len(stuck) == 5, "last room": sum(b for _, b in stuck), "ratio": [round(median["same held"] / median["same fresh"], 2), round(median["different held"] / median["different fresh"], 2), *[round(x, 2) for x in again["same"]], *[round(x, 1) for x in again["different"]]]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
n = max(rooms)
check("prediction", "P1", table["urgency 0.25"][n][0] <= table["chance 0.25"][n][0] / 4, f"{table['urgency 0.25'][n][0]:.0f} against {table['chance 0.25'][n][0]:.0f}")
check("prediction", "P2", np.mean(network["0.4"]) <= 0.8 * np.mean(network["chance"]), f"{np.mean(network['0.4']):.0f} against {np.mean(network['chance']):.0f}")
check("prediction", "P3", median["same held"] <= median["same fresh"] / 2, f"{median['same held']:.0f} against {median['same fresh']:.0f}")
check("prediction", "P4", median["different held"] >= 0.8 * median["different fresh"], f"{median['different held']:.0f} against {median['different fresh']:.0f}")
check("prediction", "P5", all(e[0] <= 2 * n for n, e in tables["1"].items()), f"{({n: round(e[0], 1) for n, e in tables['1'].items()})}")
low, high = (2, 4) if smoke else (4, 10)
check("prediction", "P6", tables["0"][high][0] >= 2 ** ((high - low) / 2) * tables["0"][low][0], f"{({n: round(e[0], 1) for n, e in tables['0'].items()})}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
