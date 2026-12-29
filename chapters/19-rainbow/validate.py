"""Checks of chapter 19. runs.py has to run before (graphics card).   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  plan       the table of the best player against the game itself: from each of the 20 000 states and with each of the 3 actions one move of `Catch`.
             The reward is right in all of them, and reward + 0.95 * value of the next state is the entry of the table (as a mean over new balls)
  share      200 000 simulated balls: the best players, with and without the directions, catch their computed share within 4 standard errors
  random     a paddle that moves at random is equally often in every column (the moves are symmetric), so it catches exactly 1 ball in 10
  filters    the first layer of the network against plain loops, the function of the exercise against the same layer; the filter of the page finds the ball that moves right, not the other one
  sizes      sizes and numbers of weights against the hand count of the text; the sizes for Atari
  memory     600 moves written down in plain lists: every draw gives the pictures, actions and rewards of the list, and none that is no longer stored
  losses     the plain loss by hand, with and without Double; with bins the loss of chapter 18 minus the part that does not depend on the network
  parts      Dueling: the advantages average to 0 in the scores; noisy: no noise in a test, and noise that changes during training
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   see predictions.txt, written before the full run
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

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
torch.manual_seed(19)
results, rng = {"checks": []}, np.random.default_rng(19)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"19-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the game and its best player
q, _ = s.perfect(gamma=0.95)
v = q.max(2)                                               # phase, paddle, upper, lower
grid = np.stack(np.meshgrid(range(5), range(10), range(3), range(20), range(20), indexing="ij"), -1).reshape(-1, 5)
total, repeats = np.zeros(len(grid)), 100 if smoke else 400
for k in range(repeats + 1):
    rows = grid if k == 0 else grid[-12000:]               # only phase 4 has luck in it, where a ball starts again
    phase, paddle, action, upper, lower = rows.T
    game = s.Catch(len(rows))
    game.paddle, game.y = torch.tensor(paddle), torch.tensor(np.stack([phase, phase + 5], 1))
    game.x, game.way = torch.tensor(np.stack([upper // 2, lower // 2], 1)), torch.tensor(np.stack([upper % 2, lower % 2], 1) * 2 - 1)
    reward = game.step(torch.tensor(action)).numpy()
    ball, first = (2 * game.x + (game.way + 1) // 2).numpy(), game.y.numpy().argmin(1)
    row = np.arange(len(rows))
    seen = reward + 0.95 * v[game.y.numpy().min(1), game.paddle.numpy(), ball[row, first], ball[row, 1 - first]]
    if k == 0:
        exact = q[tuple(grid[:, i] for i in range(5))]
        gap = np.abs(seen - exact)[:-12000].max()
    else:
        total[-12000:] += seen
off = total[-12000:] / repeats - exact[-12000:]
check("correctness", "plan", gap < 1e-6 and abs(off.mean()) < 1e-3 and off.std() < 0.2 / repeats ** 0.5, f"phases without luck: largest difference {gap:.0e}; phase 4, means over {repeats} new balls: mean {off.mean():.1e}, scatter {off.std():.4f}")

shares, played = {}, {}
for name, blind in (("told", False), ("pictures", True)):
    table, shares[name] = s.perfect(blind)
    if not blind:                                          # the plan of the page: one digit per paddle, upper and lower ball, one string per phase
        plan = ["".join(map(str, phase.argmax(1).flatten())) for phase in (table + 1e-7 * np.array([0, 1, 0])[:, None, None])]     # stay if nothing is gained by moving
    table, game = torch.tensor(table), s.Catch(200 if smoke else 2000)
    choose = lambda _: s.look_up(table, game).argmax(1)
    s.play(game, choose, 50)                               # forget the start
    played[name] = s.play(game, choose, 500).numpy()
errors = {k: (x.mean() - shares[k]) / (x.std(ddof=1) / len(x) ** 0.5) for k, x in played.items()}
check("correctness", "share", all(abs(e) < 4 for e in errors.values()), ", ".join(f"{k}: computed {shares[k]:.4f}, played {played[k].mean():.4f} ({errors[k]:+.1f} standard errors)" for k in shares))
patient = s.Catch(200 if smoke else 2000)
table = torch.tensor(q)
s.play(patient, lambda _: s.look_up(table, patient).argmax(1), 50)
x = s.play(patient, lambda _: s.look_up(table, patient).argmax(1), 500).numpy()
worth = s.look_up(table, patient).max(1).values.mean().item()    # the mean value of a state for the best player, gamma 0.95
print(f"      the best player for gamma 0.95 catches {x.mean():.4f} ({x.std(ddof=1) / len(x) ** 0.5:.4f})")
print(f"      mean value of its states {worth:.3f}; a target of one step and 30 copies misses the part {0.95 ** 30:.3f} of it, {0.95 ** 30 * worth:.3f}")
results["perfect"], results["perfect 0.95"] = float(shares["pictures"]), float(x.mean())
x = s.play(s.Catch(200 if smoke else 2000), lambda x: torch.randint(3, (len(x),)), 500).numpy()
check("correctness", "random", abs(x.mean() - 0.1) < 4 * x.std(ddof=1) / len(x) ** 0.5, f"{x.mean():.4f}, exactly 0.1")

# ---------------------------------------------------------------- the network
net = s.Eyes()
pictures = torch.rand(1, 2, 10, 10)
conv, gap = net.look[0], 0
for f in range(3):
    raw = [[sum(conv.weight[f, p, i, j].item() * pictures[0, p, r + i, c + j].item() for p in (0, 1) for i in range(3) for j in range(3)) + conv.bias[f].item() for c in range(8)] for r in range(8)]
    gap = max(gap, np.abs(np.maximum(raw, 0) - net.look[1](conv(pictures))[0, f].detach().numpy()).max())
single = torch.nn.Conv2d(1, 1, 3)
gap = max(gap, np.abs(np.array(solutions.slide(pictures[0, 0].tolist(), single.weight[0, 0].tolist(), single.bias.item())) - torch.relu(single(pictures[:, :1]))[0, 0].detach().numpy()).max())
hand = torch.nn.Conv2d(2, 1, 3)
with torch.no_grad():
    hand.weight.zero_()
    hand.weight[0, 0, 0, 0] = hand.weight[0, 1, 1, 1] = 1
    hand.bias.fill_(-1)
two = torch.zeros(1, 2, 10, 10)
two[0, 0, 2, 2] = two[0, 0, 7, 6] = two[0, 1, 3, 3] = two[0, 1, 8, 5] = 1    # one ball goes right, one goes left
answers = torch.relu(hand(two))[0, 0]
check("correctness", "filters", gap < 1e-5 and answers.nonzero().tolist() == [[2, 2]] and answers.max() == 1, f"largest difference to the loops {gap:.0e}; the filter answers at {answers.nonzero().tolist()}")
sizes = [tuple(net.look[:k](pictures).shape[1:]) for k in (1, 3)]
count = [sum(p.numel() for p in layer.parameters()) for layer in (net.look[0], net.look[2], net.think[0], net.advantage)]
atari = torch.zeros(1, 4, 84, 84)
steps = []
for a, b, k, m in ((4, 32, 8, 4), (32, 64, 4, 2), (64, 64, 3, 1)):
    atari = torch.nn.Conv2d(a, b, k, m)(atari)
    steps.append(atari.shape[2])
check("correctness", "sizes", sizes == [(16, 8, 8), (32, 6, 6)] and count == [304, 4640, 147584, 387] and steps == [20, 9, 7], f"{sizes}, weights {count}, sum {sum(count)}, Atari {steps}")

# ---------------------------------------------------------------- the memory
bad = drawn = 0
for n, seen in ((1, 1), (1, 2), (3, 2)):
    game = s.Catch(2 * 3)
    look = lambda: game.picture().view(2, 3, 10, 10)
    memory, log = s.Memory(look(), 50, n, seen), [(look(), None, None)]
    for move in range(600):
        action = torch.randint(3, (2, 3))
        reward = game.step(action.flatten()).view(2, 3)
        memory.add(action, reward, look())
        log[-1] = (log[-1][0], action, reward)
        log.append((look(), None, None))
        if move > 10 and move % 7 == 0:
            now, later, acted, paid, p = memory.draw(16, 0.5, True)
            _, t, g = memory.drawn
            for net_, i in ((net_, i) for net_ in (0, 1) for i in range(16)):
                place = int(t[net_, i])
                time_ = move + 1 - (move + 1 - place) % 50  # the only time in the last 50 moves that is stored there
                k = int(g[net_, i])
                drawn += 1
                fine = time_ - seen + 1 > move + 1 - 50 and time_ + n <= move + 1
                fine = fine and all(torch.equal(now[net_, i, -1 - j], log[time_ - j][0][net_, k]) and torch.equal(later[net_, i, -1 - j], log[time_ + n - j][0][net_, k]) for j in range(seen))
                fine = fine and acted[net_, i] == log[time_][1][net_, k] and abs(paid[net_, i] - sum(0.5 ** j * log[time_ + j][2][net_, k] for j in range(n))) < 1e-6
                bad += not fine
            memory.urgency[memory.drawn] = torch.rand(2, 16) + 0.1
check("correctness", "memory", bad == 0, f"{drawn} draws, {bad} of them wrong")

# ---------------------------------------------------------------- losses and parts
scores = lambda *rows: torch.tensor(rows, dtype=torch.float64)
now, new, copy = scores([1.0, 2, 3])[..., None], scores([5.0, 1, 0])[..., None], scores([2.0, 7, 1])[..., None]
action, paid = torch.tensor([1]), scores(1.0)
plain, double = s.losses(now, copy, copy, action, paid, 0.5, None), s.losses(now, new, copy, action, paid, 0.5, None)     # 1 + 3.5 - 2 and 1 + 1 - 2
atoms = torch.linspace(0, 5, 6, dtype=torch.float64)
now, copy = torch.randn(4, 3, 6, dtype=torch.float64), torch.randn(4, 3, 6, dtype=torch.float64)


class Given(torch.nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x, self.atoms = x, atoms

    def log_p(self, state):
        return self.x.log_softmax(2)

    def forward(self, state):
        return (self.log_p(state).exp() * atoms).sum(2)


action, paid = torch.tensor([0, 2, 1, 1]), torch.rand(4, dtype=torch.float64)
theirs = s.dist.bins_loss(Given(now), Given(copy), [torch.zeros(4), action, paid, torch.zeros(4), torch.zeros(4, dtype=torch.float64)], 0.9)
ours = s.losses(now, copy, copy, action, paid, 0.9, atoms)
best = s.averages(copy, atoms).argmax(1)
fixed = 0
for i in range(4):                                         # the entropy of the wanted probabilities, with the loop of chapter 18's check
    wanted = np.zeros(6)
    for z, p in zip(atoms.tolist(), copy[i, best[i]].softmax(0).tolist()):
        b = min(max(paid[i].item() + 0.9 * z, 0), 5)
        low = min(int(b), 4)
        wanted[low] += p * (low + 1 - b)
        wanted[low + 1] += p * (b - low)
    fixed += -(wanted[wanted > 0] * np.log(wanted[wanted > 0])).sum() / 4
gap = abs(ours.mean().item() - (theirs.item() - fixed))
check("correctness", "losses", plain.item() == 6.25 and double.item() == 0 and gap < 1e-9 and (ours >= 0).all(), f"plain {plain.item()}, Double {double.item()}, bins against chapter 18 {gap:.0e}")

torch.manual_seed(4)
net, x = s.Eyes(atoms=51, dueling=True, noisy=True), torch.rand(5, 2, 10, 10)
changes = (net(x) - net(x)).abs().max().item()
net.eval()
same = (net(x) - net(x)).abs().max().item()
h = net.think(net.look(x))
split = (net(x).mean(1) - net.value(h)).abs().max().item()
check("correctness", "parts", changes > 1e-3 and same == 0 and split < 1e-5, f"two calls differ by {changes:.3f} in training and by {same} in a test; mean over the actions minus value {split:.0e}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- the training runs
if smoke:                                                          # the short form makes its own short runs
    subprocess.run([sys.executable, here / "runs.py", "--smoke"], check=True, stdout=subprocess.DEVNULL)
runs = json.loads((here / f"data/runs{'.smoke' if smoke else ''}.json").read_text())
PARTS = s.PARTS
learners = [k for k in runs if k != "film"]
tests = {k: np.array(runs[k]["tests"]) for k in learners}   # (tests, networks)
whole, last = {k: v.mean(0) for k, v in tests.items()}, {k: v[-1] for k, v in tests.items()}
error = lambda x: x.std(ddof=1) / len(x) ** 0.5
apart = lambda x, y: (x.mean() - y.mean(), (error(x) ** 2 + error(y) ** 2) ** 0.5)
for k in learners:
    print(f"      {k:22s} during training {whole[k].mean():.3f} ({error(whole[k]):.3f}), last test {last[k].mean():.3f} ({error(last[k]):.3f}), best moves {np.mean(runs[k]['best moves']):.3f}, error of the values {np.mean(runs[k]['error']):.3f}, {runs[k]['seconds']} s, {runs[k]['MB']} MB")
effect = {part: apart(whole["all"], whole[f"all without {part}"]) for part in PARTS}
print("      lost during training without:", {k: f"{d:+.3f} ({e:.3f})" for k, (d, e) in effect.items()})
print("      lost in the last test without:", {k: "{:+.3f} ({:.3f})".format(*apart(last["all"], last[f"all without {k}"])) for k in PARTS})
print("      all minus plain: during training {:+.3f} ({:.3f}), last test {:+.3f} ({:.3f})".format(*apart(whole["all"], whole["plain"]), *apart(last["all"], last["plain"])))
if not smoke:
    visible = (3 + 0.84) * 0.025 * (2 / 10) ** 0.5            # written in predictions.txt before the run
    lost = lambda part: f"{-effect[part][0]:+.3f} (standard error {effect[part][1]:.3f})"
    better = apart(whole["plain"], whole["all"])
    ends = {k: v.mean() for k, v in last.items() if k != "one picture"}
    moved = {part: ends[f"all without {part}"] - ends["all"] for part in PARTS}
    hidden = apart(last["one picture"], last["plain"])
    check("prediction", "P1", effect["steps"][0] >= visible, f"without steps, during training {lost('steps')}, predicted at most -{visible:.3f}")
    check("prediction", "P2", effect["priority"][0] >= visible, f"without priority, during training {lost('priority')}, predicted at most -{visible:.3f}")
    check("prediction", "P3", better[0] >= 0, "plain minus all six, during training {:+.3f} (standard error {:.3f})".format(*better))
    check("prediction", "P4", min(ends.values()) > 0.8 and max(map(abs, moved.values())) <= 0.02, f"lowest mean in the last test {min(ends.values()):.3f}, largest change by a removal {max(moved.values(), key=abs):+.3f}")
    check("prediction", "P5", hidden[0] <= -0.1, "one picture minus two, last test {:+.3f} (standard error {:.3f})".format(*hidden))
    added = apart(whole["plain with priority"], whole["plain"])
    check("prediction", "P6", abs(added[0]) < visible, "plain with priority minus plain, during training {:+.3f} (standard error {:.3f}); written after P1 to P5 were known".format(*added))
    results["effects"] = {k: [round(d, 4), round(e, 4)] for k, (d, e) in effect.items()}

# ---------------------------------------------------------------- the numbers typed in the text, the data of the page
r1, r2, r3 = lambda x: round(float(x), 1), lambda x: round(float(x), 2), lambda x: round(float(x), 3)
want = {"best": [84.7, 84.7], "visible": [0.011, 0.043, 0.068]}
real = {"best": [r1(100 * x) for x in shares.values()], "visible": [r3(0.025 * 0.2 ** 0.5), r3(3.84 * 0.025 * 0.2 ** 0.5), r3(3.84 * 0.025 * 0.5 ** 0.5)]}
if not smoke:
    row = lambda k: [r3(whole[k].mean()), r3(error(whole[k])), r3(last[k].mean()), r3(error(last[k]))]
    want |= {"all": [0.632, 0.006, 0.830, 0.002], "plain": [0.659, 0.011, 0.836, 0.002], "double": [0.649, 0.007, 0.831, 0.002], "priority": [0.516, 0.009, 0.817, 0.004], "dueling": [0.641, 0.009, 0.827, 0.004],
             "steps": [0.660, 0.008, 0.837, 0.002], "bins": [0.633, 0.025, 0.798, 0.027], "noisy": [0.620, 0.008, 0.830, 0.002], "removals": [[0.017, 0.010], [-0.116, 0.011], [0.009, 0.011], [0.028, 0.010], [0.0, 0.026], [-0.012, 0.010]],
             "one picture": [38, 84], "best moves": 99.8, "error": 0.78, "worth": 3.39, "missing": [0.21, 0.73], "film": 2.62, "slow": 55, "visible without bins": 0.10, "added": [0.041, 0.014], "removed or added": [0.075, 0.017], "priority alone": [0.700, 0.068, 0.010]}
    real |= {"all": row("all"), "plain": row("plain"), **{k: row(f"all without {k}") for k in PARTS}, "removals": [[r3(-effect[k][0]) + 0.0, r3(effect[k][1])] for k in PARTS],
             "one picture": [round(100 * last[k].mean()) for k in ("one picture", "plain")], "best moves": r1(100 * np.mean(runs["plain"]["best moves"])), "error": r2(np.mean(runs["plain"]["error"])), "worth": r2(worth),
             "missing": [r2(0.95 ** 30), r2(0.95 ** 30 * worth)], "film": r2(np.mean([max(q) for _, q in runs["film"]["frames"][2]])), "slow": round(100 * last["all without bins"].min()), "visible without bins": r2(3.84 * effect["bins"][1]),
             "added": [r3(x) for x in added],
             "removed or added": [r3(effect["priority"][0] - added[0]), r3((effect["priority"][1] ** 2 + added[1] ** 2) ** 0.5)], "priority alone": [r3(x) for x in (whole["plain with priority"].mean(), *apart(whole["plain with priority"], whole["all"]))]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
(here / "data/best.json").write_text(json.dumps({"plan": plan, "share": round(float(shares["told"]), 4)}, separators=(",", ":")) + "\n")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
