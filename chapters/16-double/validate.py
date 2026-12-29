"""Checks of chapter 16.   python validate.py [--smoke] [--keep]      --keep reads data/runs.json instead of training again

correctness  must pass; compared with answers that scratch.py did not produce
  highest    the mean of the highest of m errors, (m - 1)/(m + 1), against 10^6 draws; the bound of Double DQN's theorem 1 (p. 2) against 10^5 random error vectors and its own extreme case
  ring       the promise after k sweeps against error * b * (1 - gamma^k)/(1 - gamma), b = (m - 1)/(m + 1); with a second opinion against 0
  curves     the ten polynomials against a separate least squares solution
  targets    Double DQN targets of a network with typed weights against hand arithmetic; equal to DQN's right after a copy; no slope reaches the copy
  memory     DQN and Double DQN on a fixed memory both settle at the best values of the average rewards, computed by value iteration
  corridor   the exact value of the best policy against 0.9^k, and of another policy against 4000 simulated runs
  returns    promise_and_return with a network that promises 7 and always pushes right: the returns against sums over separately counted falls
  dueling    the head against hand arithmetic, one gradient step against alpha (2 - 1/m) and alpha (1 - 1/m), and the mistake with the batch mean
  judge      both networks reach the exact values of the policy when every action is tried often enough
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before data/runs.json was made. Known then: pilots with other seeds (corridor 4, pole 1, judge 10)
  P1         corridor with 10 actions: the promise of DQN is too high by at least twice as much as that of Double DQN (pilot 0.15 and 0.04, scatter 0.05 per seed, so 10 seeds show differences of 0.06)
  P2         pole, copy every 100 steps: the highest average promise of DQN is above 100, which no return can reach, in at least 4 of 5 seeds
  P3         pole: the peak of Double DQN is lower by at least 10 on average (5 seeds show differences of 1.8 standard deviations)
  P4         judge with epsilon 0.001, better of two step sizes, after 1000 updates: with 20 actions the error of the dueling network is at least 25 % lower
  P5         judge: with 4 actions the two differ by less than 25 %
  P6         judge with epsilon 0.1: with the batch mean, rooms asked alone, the error after 3000 updates is at least twice that of the right head
"""
import json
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
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"16-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(160)

# ---------------------------------------------------------------- the highest of m errors
share = lambda m: (m - 1) / (m + 1)
draws, z = 100_000 if smoke else 1_000_000, {}
for m in (2, 4, 10):
    top = rng.uniform(-1, 1, (draws, m)).max(1)
    z[m] = (top.mean() - share(m)) / (top.std() / draws ** 0.5)
low = np.inf
for _ in range(100):
    e = rng.normal(size=(1000, int(rng.integers(2, 12)))) ** int(rng.choice([1, 3]))
    e -= e.mean(1, keepdims=True)
    low = min(low, (e.max(1) / np.sqrt((e ** 2).mean(1) / (e.shape[1] - 1))).min())
extreme = np.array([1, 1, -2])
check("correctness", "highest", max(map(abs, z.values())) < 4 and low > 1 - 1e-9 and np.isclose(extreme.max(), np.sqrt((extreme ** 2).mean() / 2)), f"standard errors off: {({m: round(v, 1) for m, v in z.items()})}; smallest ratio to the bound {low:.3f}")

# ---------------------------------------------------------------- the ring
ring, worst = {}, 0
for m in (1, 2, 4, 10):
    for second in (False, True):
        got = []
        for _ in range(4 if smoke else 40):
            q = np.zeros((2, 12, m))
            for _ in range(500):
                q = s.sweep(q, 0.1, 0.99, second, rng)
            got.append(s.promised(q, second))
        want = 0 if second else 0.1 * share(m) * (1 - 0.99 ** 500) / 0.01
        ring[f"{m} {'two' if second else 'one'}"] = [float(np.mean(got)), want, float(np.std(got, ddof=1))]
        worst = max(worst, abs(np.mean(got) - want) / (np.std(got, ddof=1) / len(got) ** 0.5))
dead, own = np.zeros((400, 12)), np.random.default_rng(161)       # exercise 2, four doors of which one is worth 0
for _ in range(1500):
    e = own.uniform(-0.1, 0.1, (400, 12, 4))
    dead = np.maximum((0.99 * np.roll(dead, -1, 1)[..., None] + e[..., :3]).max(2), e[..., 3])
print(f"      ring with a dead end: {dead.mean():.2f}")
worst = max(worst, abs(dead.mean() - 5) / (dead.mean(1).std() / 20))
check("correctness", "ring", worst < (6 if smoke else 4), f"largest difference {worst:.1f} standard errors; " + "; ".join(f"{k}: {v[0]:.2f} for {v[1]:.2f}" for k, v in ring.items()))

# ---------------------------------------------------------------- the ten curves
x = np.linspace(0, 12, 601)
curves, gap = s.ten_curves(x), 0
for a in range(10):
    tried = [i for i in range(13) if i not in (a + 1, a + 2)]
    powers = lambda t: np.stack([(np.asarray(t, float) / 6 - 1) ** k for k in range(7)], 1)
    c = np.linalg.solve(powers(tried).T @ powers(tried), powers(tried).T @ np.sin(np.array(tried) - 6.0))
    gap = max(gap, np.abs(powers(x) @ c - curves[a]).max())
truth = np.sin(x - 6)
second = curves[(curves.argmax(0) + 5) % 10, np.arange(601)]
excess = {"highest": float((curves.max(0) - truth).mean()), "largest": float((curves.max(0) - truth).max()), "second": float((second - truth).mean()), "all": float((curves - truth).mean())}
check("correctness", "curves", gap < 1e-9, f"largest difference {gap:.0e}; {({k: round(v, 3) for k, v in excess.items()})}")

# ---------------------------------------------------------------- targets
def table_net(rows):
    net = torch.nn.Linear(len(rows), len(rows[0]), bias=False)
    net.weight.data = torch.tensor(rows, dtype=torch.float32).T
    return net


net, copy = table_net([[2., 6, 4], [1, 3, 0]]), table_net([[10., 4, 8], [5, 2, 9]])
batch = [torch.tensor([[1., 0], [1, 0], [0, 1]]), torch.tensor([0, 1, 2]), torch.tensor([1., 1, 0]), torch.tensor([[1., 0], [1, 0], [0, 1]]), torch.tensor([0., 1, 0])]
double, single = s.double_targets(net, copy, *batch[2:], 0.5), s.dqn.targets(copy, *batch[2:], 0.5)
s.double_loss(net, copy, batch, 0.5).backward()
# errors 3 - 2, 1 - 6, 1 - 0; the slope of the mean square is -2/3 of each error, at the entry of its action
slope = torch.zeros(3, 2)
slope[0, 0], slope[1, 0], slope[2, 1] = -2 / 3, 10 / 3, -2 / 3
same = torch.equal(s.double_targets(net, net, *batch[2:], 0.5), s.dqn.targets(net, *batch[2:], 0.5))
check("correctness", "targets", double.tolist() == [3, 1, 1] and single.tolist() == [6, 1, 4.5] and torch.allclose(net.weight.grad, slope) and copy.weight.grad is None and same, f"Double DQN {double.tolist()}, DQN {single.tolist()}, equal after a copy: {same}")

# ---------------------------------------------------------------- the exact corridor
best = s.worth(np.ones(8, int), 0.9)
policy, got = [1, 1, 0, 1, 5, 1, 1, 1], []
env = s.Corridor(waits=8, noise=0.7, limit=100)
env.reset(seed=1)
for _ in range(400 if smoke else 4000):
    env.reset()
    env.room, total, weight, over = 5, 0.0, 1.0, False
    while not over:
        _, reward, terminated, truncated, _ = env.step(policy[env.room])
        total, weight, over = total + weight * reward, weight * 0.9, terminated or truncated
    got.append(total)
off = (np.mean(got) - s.worth(policy, 0.9)[5]) / (np.std(got) / len(got) ** 0.5)
check("correctness", "corridor", np.allclose(best, 0.9 ** np.arange(7, -1, -1)) and np.allclose(s.worth(policy, 0.9), [0, 0, 0, 0, 0, .81, .9, 1]) and abs(off) < 4, f"best values {best.round(3).tolist()}; simulated policy {off:.1f} standard errors off")

# ---------------------------------------------------------------- a fixed memory
memory, gap = {}, 0
for m in (2, 4, 10, 20):
    rows = {"dqn": [], "double": [], "two": []}
    for _ in range(10 if smoke else 100):
        seen = rng.normal(0, 0.5 / 20 ** 0.5, (2, 8, m))
        seen[:, 7, 1] += 1
        v, r = np.zeros(9), seen.mean(0)                        # value iteration, room 8 is the outside
        for _ in range(400):
            v[:8] = [max(r[i, a] + 0.9 * v[max(0, i - 1) if a == 0 else i + 1 if a == 1 else i] for a in range(m)) for i in range(8)]
        for rule in rows:
            values, _ = s.settle(seen, rule)
            rows[rule].append((values - best).mean())
            if rule != "two":
                gap = max(gap, np.abs(values - v[:8]).max())
    memory[m] = {k: [float(np.mean(e)), float(np.std(e, ddof=1) / len(e) ** 0.5)] for k, e in rows.items()}
check("correctness", "memory", gap < 1e-4, f"largest difference to value iteration {gap:.0e}; too high by {({m: {k: round(e[0], 2) for k, e in row.items()} for m, row in memory.items()})}")

# ---------------------------------------------------------------- promise and return
class Seven(torch.nn.Module):
    def forward(self, state):
        return torch.tensor([[6., 7.]]).expand(len(state), 2)


import gymnasium as gym                                          # the falls are counted with Gymnasium's own CartPole
start, falls = np.random.default_rng(7).uniform(-0.05, 0.05, (20, 4)), []
cart = gym.make("CartPole-v1").unwrapped
for row in start:
    cart.reset(seed=0)
    cart.state, n, over = row.copy(), 0, False
    while not over:
        _, _, over, _, _ = cart.step(1)
        n += 1
    falls.append(n)
want = np.concatenate([[(1 - 0.9 ** (n - t)) / 0.1 for t in range(n)] for n in falls]).mean()
promise, kept, moves = s.promise_and_return(Seven(), 0.9)
check("correctness", "returns", np.isclose(promise, 7) and np.isclose(kept, want) and np.isclose(moves, np.mean(falls)), f"promise {promise}, return {kept:.4f} for {want:.4f}, moves {moves}")

# ---------------------------------------------------------------- the dueling head
head = s.Dueling(2, 3)
for p in head.parameters():
    p.data.zero_()
head.value[2].bias.data[:] = 3
head.advantage[2].bias.data[:] = torch.tensor([1., -1, 3])
plain = head(torch.zeros(1, 2))[0].tolist()
head.value[2].bias.data += 5
head.advantage[2].bias.data -= 5
moved = head(torch.zeros(1, 2))[0].tolist()                      # the head removes what is added to all advantages, so 5 is visible
moves_of = {}
for m in (2, 5, 20):
    V, A = torch.zeros(1, requires_grad=True), torch.zeros(m, requires_grad=True)
    ((10 - (V + A - A.mean())[0]) ** 2 / 2).backward()
    after = (V - 0.3 * V.grad) + (A - 0.3 * A.grad) - (A - 0.3 * A.grad).mean()
    moves_of[m] = [round(v, 4) for v in after.detach()[:2].tolist()]
right = all(np.allclose(moves_of[m], [3 * (2 - 1 / m), 3 * (1 - 1 / m)], atol=1e-4) for m in moves_of)
A = torch.tensor([[1., -1], [3, 5]])
wrong, good = (A - A.mean()).tolist(), (A - A.mean(1, keepdim=True)).tolist()
check("correctness", "dueling", plain == [3, 1, 5] and moved == [8, 6, 10] and right and wrong == [[-1, -3], [1, 3]] and good == [[1, -1], [-1, 1]], f"Q {plain}, one step moves the tried action and the others by {moves_of}; batch mean {wrong}, right {good}")


def lessons(last, m=5, alpha=0.3):
    """Lessons one action after the other until every value is within 1 of the right one: a plain table, a dueling table."""
    truth, plain, V, A, n = np.r_[np.full(m - 1, 10.0), last], np.zeros(m), 0.0, np.zeros(m), [0, 0]
    for t in range(1000):
        a, q = t % m, V + A - A.mean()
        n = [n[i] or (t if np.abs(v - truth).max() < 1 else 0) for i, v in enumerate((plain, q))]
        plain[a] += alpha * (2 - 1 / m) * (truth[a] - plain[a])
        V, A = V + alpha * (truth[a] - q[a]), A + alpha * (truth[a] - q[a]) * (np.eye(m)[a] - 1 / m)
    return n


play = {str(w): lessons(w) for w in (10, 0)}

# ---------------------------------------------------------------- the training runs
if "--keep" not in sys.argv:
    subprocess.run([sys.executable, here / "runs.py", *sys.argv[1:]], check=True, stdout=subprocess.DEVNULL)
runs = {tuple(k.split("|")): v for k, v in json.loads((here / ("data/runs.smoke.json" if smoke else "data/runs.json")).read_text()).items()}
corridor = {}
for learner in ("dqn", "double"):
    r = np.array([v for k, v in runs.items() if k[:2] == ("corridor", learner)])       # seeds, looks, (promise, worth), rooms
    late = r[:, -8:]
    corridor[learner] = {"excess": (late[:, :, 0] - best).mean((1, 2)), "earned": late[:, :, 1].mean((1, 2)) / best.mean()}
summary = {k: {n: [float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5) if len(v) > 1 else 0.0] for n, v in d.items()} for k, d in corridor.items()}
print("      corridor:", {k: {n: np.round(v, 3).tolist() for n, v in d.items()} for k, d in summary.items()})
pole = {learner: np.array([v for k, v in runs.items() if k[:2] == ("pole", learner)]) for learner in ("dqn", "double")}   # seeds, looks, (promise, return, moves)
peak = {k: v[:, :, 0].max(1) for k, v in pole.items()}
print("      pole, highest promise per seed:", {k: v.round(0).tolist() for k, v in peak.items()}, "return at that time", {k: v[np.arange(len(v)), v[:, :, 0].argmax(1), 1].round(0).tolist() for k, v in pole.items()},
      "last promise and return", {k: v[:, -1, :2].mean(0).round(1).tolist() for k, v in pole.items()}, "moves, last 5 looks", {k: v[:, -5:, 2].mean(1).round(0).tolist() for k, v in pole.items()})
judge = {k[1:]: np.array(v)[:, :-1] for k, v in runs.items() if k[0] == "judge"}
half = {k[1:]: float(np.array(v)[:, -1].mean()) for k, v in runs.items() if k[0] == "judge"}
at = 0 if smoke else 9                                           # after 1000 updates
size = {(kind, m): min(("0.001", "0.003"), key=lambda lr: judge[kind, m, "0.001", lr][:, at].mean()) for kind in ("plain", "dueling") for m in ("4", "20")}
better = {k: judge[(*k, "0.001", lr)] for k, lr in size.items()}
half = {" ".join(k): half[(*k, "0.001", lr)] for k, lr in size.items()}
table = {f"{kind} {m}": [[float(e[:, i].mean()), float(e[:, i].std(ddof=1) / len(e) ** 0.5)] for i in (at, -1)] for (kind, m), e in better.items()}
mix = {kind: float(np.median(judge[kind, "4", "0.1", "0.001"][:, -1])) for kind in ("dueling", "batch mean")}
print("      judge after 1000 and 3000 updates:", {k: np.round(v, 3).tolist() for k, v in table.items()}, "median with epsilon 0.1", mix, "useless actions, share of the right value", {k: round(v, 2) for k, v in half.items()})
if not smoke:
    check("correctness", "judge", mix["dueling"] < 0.01, f"typical error {mix['dueling']:.4f} for values up to 1")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

results.update(ring=ring, excess=excess, memory=memory, corridor=summary, peak={k: v.tolist() for k, v in peak.items()}, judge=table, mix=mix, play=play)
want = {"ring": [5.96, 8.13], "curves": [0.61, 2.57, 0.0], "best": 0.71, "steps": [5.4, 2.4], "batch mean": [[-1, -3], [1, 3]], "lessons": {"10": [15, 11], "0": [14, 25]}, "copies": 45}
real = {"ring": [round(0.1 * share(m) * (1 - 0.99 ** 500) / 0.01, 2) for m in (4, 10)], "curves": [round(excess[k], 2) for k in ("highest", "largest", "all")], "best": round(float(best.mean()), 2), "steps": np.round(moves_of[5], 2).tolist(), "batch mean": wrong, "lessons": play, "copies": round((1 - 0.99 ** 60) / 0.01)}
if not smoke:
    excess_late = {k: (v[:, 6:, 0] - v[:, 6:, 1]).mean(1) for k, v in pole.items()}
    pairs = {"late": excess_late["dqn"] - excess_late["double"], "peak": peak["dqn"] - peak["double"]}
    earned = pole["dqn"][np.arange(5), pole["dqn"][:, :, 0].argmax(1), 1]
    path = {k: (np.array([v for n, v in runs.items() if n[:2] == ("corridor", k)])[:, :, 0].mean(0) - best).mean(1) for k in ("dqn", "double")}
    want |= {"memory": {2: [.11, .11, -.10], 4: [.44, .44, .09], 10: [.84, .84, .19], 20: [1.04, 1.04, .24]}, "memory error": 0.05, "corridor": [.11, .02, .16, .05, -.04, .03, .35, .02], "film": [3, 6, True], "pole": [4, 134, 65, 78], "too high": [32.5, 26.3], "pairs": [6.2, 2.3, 10.8, 7.6],
             "moves": [265, 248], "judge": [.33, .49, .29, .20], "share": [.50, .51, .88, .41], "mix": [.0037, .0005]}
    real |= {"memory": {m: [round(row[k][0], 2) for k in ("dqn", "double", "two")] for m, row in memory.items()}, "memory error": round(max(e[1] for row in memory.values() for e in row.values()), 2),
             "corridor": [round(x, 2) for k in ("dqn", "double") for n in ("excess", "earned") for x in summary[k][n]], "film": [int((path["dqn"] > 0).argmax()), int(path["dqn"].argmax()), bool(path["double"].max() < path["dqn"].max() / 2)],
             "pole": [int((peak["dqn"] > 100).sum()), round(peak["dqn"].max()), round(earned.min()), round(earned.max())], "too high": [round(float(e.mean()), 1) for e in excess_late.values()], "pairs": [round(float(f), 1) for d in pairs.values() for f in (d.mean(), d.std(ddof=1) / 5 ** 0.5)],
             "moves": [round(v[:, -5:, 2].mean()) for v in pole.values()], "judge": [round(table[k][0][0], 2) for k in ("dueling 20", "plain 20", "dueling 4", "plain 4")], "share": [round(half[k], 2) for k in ("dueling 4", "dueling 20", "plain 4", "plain 20")], "mix": [round(mix["batch mean"], 4), round(mix["dueling"], 4)]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", summary["dqn"]["excess"][0] >= 2 * summary["double"]["excess"][0], f"{summary['dqn']['excess'][0]:.3f} against {summary['double']['excess'][0]:.3f}")
check("prediction", "P2", (peak["dqn"] > 100).sum() >= 4, f"peaks {peak['dqn'].round(0).tolist()}")
check("prediction", "P3", peak["dqn"].mean() - peak["double"].mean() >= 10, f"{peak['dqn'].mean():.0f} against {peak['double'].mean():.0f}")
check("prediction", "P4", table["dueling 20"][0][0] <= 0.75 * table["plain 20"][0][0], f"{table['dueling 20'][0][0]:.3f} against {table['plain 20'][0][0]:.3f}")
check("prediction", "P5", abs(table["dueling 4"][0][0] / table["plain 4"][0][0] - 1) < 0.25, f"{table['dueling 4'][0][0]:.3f} against {table['plain 4'][0][0]:.3f}")
check("prediction", "P6", mix["batch mean"] >= 2 * mix["dueling"], f"{mix['batch mean']:.4f} against {mix['dueling']:.4f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
