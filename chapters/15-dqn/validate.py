"""Checks of chapter 15. runs.py has to run before (about 50 minutes in 3 processes).   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  target     reward 1, next values 3 and 8, value 5: targets 8.92 and 1, losses and slopes worked out by hand
  no slope   the target network gets no gradient, and if one network plays both parts its slope is the one with the target held fixed (central differences)
  memory     Replay against a plain Python list, 2000 random steps; what is drawn is spread evenly
  poles      Poles against Gymnasium's CartPole-v1, move for move
  flat       a network trained with dqn_loss on 40 000 recorded steps from the slippery flat against the exact table for this recording (its counts put into value iteration), at most 0.2 off, 1 % of the range.
             The table of chapter 11 for the true probabilities is up to 0.39 away from that (seen in 3 recordings), which no learner can know from the recording
  horizon    in a room that pays 1 for ever, exact learning between the copies gives (1 - 0.99^k) / 0.01 after k copies
  cut        the same room with runs that are cut after n moves: storing the cut as an end gives 1 / (1 - 0.99 (1 - 1/n))
  tug        one weight and two losses: the squared loss rests at (k + 1.1) / (1.21 - 0.089 k), the clipped one climbs by 0.079 per round for k = 9
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   see predictions.txt, written before runs.py was started
  P1         the mean score of "both" is at least twice that of "neither"
  P2         "no copy" scores lower than "no memory"
  P3         "one by one" has a median score below 100 moves
"""
import json
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"15-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(15)

# ---------------------------------------------------------------- the target by hand
class Fixed(torch.nn.Module):
    """A 'network' whose answers are typed in: one row of values, whatever the state is."""

    def __init__(self, *values):
        super().__init__()
        self.values = torch.nn.Parameter(torch.tensor([values], dtype=torch.float32))

    def forward(self, state):
        return self.values.expand(len(state), -1)


def one_step(loss, terminated):
    net, other = Fixed(5, 0), Fixed(3, 8)
    batch = [torch.zeros(1, 4), torch.tensor([0]), torch.tensor([1.0]), torch.zeros(1, 4), torch.tensor([float(terminated)])]
    value = loss(net, other, batch, 0.99)
    value.backward()
    return round(value.item(), 4), round(net.values.grad[0, 0].item(), 4), other.values.grad


seen = [one_step(loss, t) for loss in (s.dqn_loss, s.clipped_loss) for t in (0, 1)]
goal = [s.targets(Fixed(3, 8), torch.tensor([1.0]), torch.zeros(1, 4), torch.tensor([t]), 0.99).item() for t in (0.0, 1.0)]
check("correctness", "target", np.allclose(goal, [8.92, 1]) and [x[:2] for x in seen] == [(15.3664, -7.84), (16, 8), (3.42, -1), (3.5, 1)], f"targets {np.round(goal, 4)}, loss and slope {[x[:2] for x in seen]}")

torch.manual_seed(3)
net = s.make_q(4, 2, 8).double()
batch = [torch.randn(16, 4, dtype=torch.float64), torch.randint(2, (16,)), torch.randn(16, dtype=torch.float64), torch.randn(16, 4, dtype=torch.float64), (torch.rand(16) < 0.3).double()]
s.dqn_loss(net, net, batch, 0.99).backward()
frozen = s.make_like(net)
worst = 0
for p in net.parameters():
    for i in range(p.numel()):
        flat, h, sides = p.data.view(-1), 1e-6, []
        for d in (h, -h):
            flat[i] += d
            sides.append(s.dqn_loss(net, frozen, batch, 0.99).item())
            flat[i] -= d
        worst = max(worst, abs((sides[0] - sides[1]) / (2 * h) - p.grad.view(-1)[i].item()))
check("correctness", "no slope", worst < 1e-6 and all(x[2] is None for x in seen) and all(p.grad is None for p in frozen.parameters()), f"largest difference to central differences with a fixed target {worst:.0e}")

# ---------------------------------------------------------------- the memory
buffer, plain, same = s.Replay(50, 2), [], True
for i in range(2000):
    row = (rng.normal(size=2).astype(np.float32), int(rng.integers(2)), float(i), rng.normal(size=2).astype(np.float32), bool(rng.random() < 0.1))
    buffer.add(*row)
    plain = (plain + [row])[-50:]
    if i % 37 == 0:
        same &= sorted(buffer.rows(np.arange(len(buffer)))[2].tolist()) == [r[2] for r in plain]
        n = min(len(plain), 7)
        same &= all(np.array_equal(np.array([r[k] for r in plain[-n:]], np.float32), buffer.latest(n)[k].numpy().astype(np.float32)) for k in range(5))
drawn = np.bincount(np.concatenate([buffer.sample(100, rng)[2].numpy() for _ in range(500)]).astype(int) - 1950, minlength=50)
check("correctness", "memory", same and np.abs(drawn - 1000).max() < 5 * 31.3, f"holds the same rows as the list; 50 000 draws hit each of 50 rows {drawn.min()} to {drawn.max()} times")

# ---------------------------------------------------------------- the poles
env, gap, agree, moves = gym.make("CartPole-v1").unwrapped, 0, True, 0
for seed in range(40):
    state, _ = env.reset(seed=seed)
    ours = s.Poles(1, 0)
    ours.state = np.array(env.state, float)[None]
    over = False
    while not over:
        a = int(rng.integers(2))
        _, _, over, _, _ = env.step(a)
        agree &= bool(ours.step(np.array([a]))[0]) == over
        gap = max(gap, np.abs(ours.state[0] - np.array(env.state)).max())
        moves += 1
check("correctness", "poles", gap < 1e-12 and agree, f"largest difference {gap:.0e} in {moves} moves, ends agree: {agree}")


def lasts(rule, count=5000):
    poles, up, moves, r = s.Poles(count, 0), np.ones(count, bool), np.zeros(count), np.random.default_rng(1)
    for _ in range(500):
        a = rule(poles.state, r)
        moves += up
        up &= ~poles.step(a)
    return moves


by_chance = lasts(lambda x, r: r.integers(0, 2, len(x))).mean()
by_hand = lasts(lambda x, r: (x @ [0.05, 0.1, 1, 1] > 0).astype(int))
print(f"      random pushing lasts {by_chance:.1f} moves, the rule with four numbers {by_hand.mean():.0f}, at least {by_hand.min():.0f}")

# ---------------------------------------------------------------- the flat, where the right values are known
old = s.runpy.run_path(str(here / "../11-q-learning/scratch.py"))
ROOMS, ACTIONS, world = old["ROOMS"], old["ACTIONS"], old["Flat"]()
exact = old["best_table"](world)
table = [[list(world.table(room, a).items()) for a in ACTIONS] for room in ROOMS]
N, UPDATES = 40_000, 8000 if smoke else 20_000
rows = s.Replay(N, len(ROOMS))
one_hot = np.eye(len(ROOMS), dtype=np.float32)
counts = np.zeros((len(ROOMS), len(ACTIONS), len(ROOMS) + 1))           # the last column stands for every end
earned = np.zeros((len(ROOMS), len(ACTIONS)))
for _ in range(N):
    i, a = int(rng.integers(len(ROOMS))), int(rng.integers(len(ACTIONS)))
    j = rng.choice(len(table[i][a]), p=[p for _, p in table[i][a]])
    new, reward = table[i][a][j][0]
    counts[i, a, ROOMS.index(new) if new in ROOMS else -1] += 1
    earned[i, a] += reward
    rows.add(one_hot[i], a, reward, one_hot[ROOMS.index(new)] if new in ROOMS else 0 * one_hot[0], new not in ROOMS)
tries, recorded = counts.sum(2), np.zeros((len(ROOMS), len(ACTIONS)))
for _ in range(500):
    recorded = (earned + counts @ np.append(recorded.max(1), 0)) / tries
torch.manual_seed(0)
net = s.make_q(len(ROOMS), len(ACTIONS))
other, optimiser = s.make_like(net), torch.optim.Adam(net.parameters(), lr=1e-3)
fall = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda t: max(0.01, 1 - t / UPDATES))
for t in range(1, UPDATES + 1):
    loss = s.dqn_loss(net, other, rows.sample(128, rng), 1.0)
    optimiser.zero_grad(); loss.backward(); optimiser.step(); fall.step()
    if t % 200 == 0:
        other.load_state_dict(net.state_dict())
learned = net(torch.from_numpy(one_hot)).detach().numpy()
flat_gap = np.abs(learned - recorded).max()
check("correctness", "flat", flat_gap < 0.2, f"{exact.size} values between {exact.min():.2f} and {exact.max():.2f}: network against recording {flat_gap:.3f}, recording against truth {np.abs(recorded - exact).max():.3f}, best actions agree with the truth in {(learned.argmax(1) == exact.argmax(1)).sum()} of {len(ROOMS)} rooms")

# ---------------------------------------------------------------- copies, cuts, one weight
value, path = 0.0, []
for _ in range(200):
    value = 1 + 0.99 * value                             # learning is exact between two copies
    path.append(value)
bound = lambda k: (1 - 0.99 ** k) / 0.01
check("correctness", "horizon", np.allclose(path, [bound(k) for k in range(1, 201)]), f"after 10, 50 and 200 copies {path[9]:.1f}, {path[49]:.1f}, {path[199]:.1f}")

cut = {}
for n in (20, 500):
    v, w = 0.0, 0.0
    for _ in range(20_000):                              # one run of n moves in every round, updated on the average of its targets
        v += 0.1 * (np.mean([1 + 0.99 * v] * (n - 1) + [1.0]) - v)
        w += 0.1 * (np.mean([1 + 0.99 * w] * n) - w)
    cut[n] = (v, w)
check("correctness", "cut", all(abs(v - 1 / (1 - 0.99 * (1 - 1 / n))) < 1e-6 and abs(w - 100) < 1e-6 for n, (v, w) in cut.items()), f"stored as an end: {cut[20][0]:.1f} for runs of 20, {cut[500][0]:.1f} for runs of 500; stored as a cut: {cut[20][1]:.1f}")

rest = s.tug_of_war(1.0, 5000, 0.1, False)
climb = s.tug_of_war(1.0, 5000, 0.1, True)
check("correctness", "tug", abs(rest[-1] - (9 + 1.1) / (1.21 - 0.089 * 9)) < 1e-6 and np.allclose(np.diff(climb)[-1000:], 0.079), f"squared rests at {rest[-1]:.2f}, clipped climbs {np.diff(climb)[-1]:.3f} per round")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- the training runs
if smoke:                                                          # the short form makes its own short runs
    subprocess.run([sys.executable, here / "runs.py", "--smoke"], check=True, stdout=subprocess.DEVNULL)
runs = {k: np.array([v[seed] for seed in sorted(v, key=int)]) for k, v in json.loads((here / ("data/runs.smoke.json" if smoke else "data/runs.json")).read_text()).items()}
score = {k: v[:, -5:, 1].mean(1) for k, v in runs.items()}
believed = {k: v[:, -1, 2] for k, v in runs.items()}
for k in runs:
    spread = score[k].std(ddof=1) / len(score[k]) ** 0.5 if len(score[k]) > 1 else 0
    print(f"      {k:17s} score mean {score[k].mean():.0f} (standard error {spread:.0f}), median {np.median(score[k]):.0f}, range {score[k].min():.0f} to {score[k].max():.0f}; last Q median {np.median(believed[k]):.3g}, largest {runs[k][:, :, 2].max():.3g}")
if not smoke:
    check("prediction", "P1", score["both"].mean() >= 2 * score["neither"].mean(), f"{score['both'].mean():.0f} against {score['neither'].mean():.0f} moves")
    check("prediction", "P2", score["no copy"].mean() < score["no memory"].mean(), f"{score['no copy'].mean():.0f} without the copy, {score['no memory'].mean():.0f} without the memory")
    check("prediction", "P3", np.median(score["one by one"]) < 100, f"median {np.median(score['one by one']):.0f} moves")
early = {k: v[:, 3:8, 1].mean(1) for k, v in runs.items()}                # tests after 20 000 to 40 000 moves, the last ones that all learners have
highest = {k: v[:, :, 2].max(1) for k, v in runs.items()}
error = lambda x: x.std(ddof=1) / len(x) ** 0.5
print("      after 20 000 to 40 000 moves:", {k: f"{v.mean():.0f} ({error(v) if len(v) > 1 else 0:.0f})" for k, v in early.items()}, "highest Q, median:", {k: float(f"{np.median(v):.3g}") for k, v in highest.items()}, "runs above 100:", {k: int((v > 100).sum()) for k, v in highest.items()})
last = json.loads((here / "data/nets.json").read_text())
ends, middle = [], []
for row in last:
    net = s.make_q(4, 2)
    with torch.no_grad():
        for w, x in zip(net.parameters(), row["weights"]):
            w.copy_(torch.tensor(x))
    middle.append(net(torch.zeros(1, 4)).max().item())
    poles, up, edge, fell = s.Poles(1000, 7), np.ones(1000, bool), 0, 0
    for _ in range(500):
        with torch.no_grad():
            over = poles.step(net(torch.from_numpy(poles.state.astype(np.float32))).argmax(1).numpy()) & up
        edge += int((np.abs(poles.state[over, 0]) > 2.4).sum())
        fell += int((np.abs(poles.state[over, 0]) <= 2.4).sum())
        up &= ~over
    ends.append((edge, fell, int(up.sum())))
print("      the five networks of the page, 1000 poles each: left the track, fell, stood for 500 moves", ends, "value in the middle", np.round(middle, 1))
results["score"] = {k: v.tolist() for k, v in score.items()}
want = {"random": 22, "by hand": 500, "copies": [9.6, 39.5, 86.6], "cut": [16.8, 83.5], "rest": 24.7}
real = {"random": round(by_chance), "by hand": round(by_hand.min()), "copies": [round(path[k - 1], 1) for k in (10, 50, 200)], "cut": [round(cut[n][0], 1) for n in (20, 500)], "rest": round(rest[-1], 1)}
if not smoke:
    pm = lambda x: [round(x.mean()), round(error(x))]
    want |= {"early": [[267, 9], [251, 17], [191, 11], [242, 25], [169, 19], [211, 8]], "late": [[348, 24], [412, 21], [312, 32], [389, 27]], "highest": [79, 251, 87, 120, 73], "above 100": [0, 10, 10], "obvious": [92, 283], "clipped": [2.5e6, 9], "flat": [0.15, 0.32],
             "ends": [98.9, 99.8, 99.4, 0], "middle": [7.9, 36, 88]}
    names = ["both", "no copy", "no memory", "neither", "one by one", "both, clipped"]
    real |= {"early": [pm(early[k]) for k in names], "late": [pm(score[k]) for k in names[:4]], "highest": [round(float(np.median(highest[k]))) for k in names[:5]], "above 100": [int((highest[k] > 100).sum()) for k in ("both", "no copy", "neither")], "obvious": [round(early["one by one"].min()), round(early["one by one"].max())],
             "clipped": [round(float(np.median(believed["no copy, clipped"])), -5), round(score["no copy, clipped"].mean())], "flat": [round(float(flat_gap), 2), round(float(np.abs(recorded - exact).max()), 2)],
             "ends": [*(round(100 * e[0] / 1000, 1) for e in ends[1:4]), sum(e[1] for e in ends[1:4])], "middle": [round(middle[0], 1), round(middle[1]), round(middle[4])]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
