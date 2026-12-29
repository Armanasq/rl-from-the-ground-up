"""Checks of chapter 44.   python validate.py [--smoke | --text]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    the table of two doors (50 of 400 gambles won) and the attention of three places, worked out on the page
  asked      200 random streets without gambles, random logs: whoever asks the table for a total that a run of the log reached gets exactly this
             total, by listing every way the policy can go. Planning on the same log gets the best of all routes made of logged moves, by trying them
  published  the gambling example of Paster et al. (2022, p. 3): the averages after asking for -15, -6, 1 and 5
  luck       street with gambles: shares of moves for every wish from 400,000 random runs against exact probabilities, and the points
             that the policy then gets, by simulation and by adding up all ways
  same       both streets have the same expected points for every move at every tile
  torch      a block against TransformerEncoderLayer of PyTorch with the same weights
  no leak    a later token, and the action itself, do not change the scores of a state; an earlier one does
  stacked    many readers trained side by side have the losses and gradients of single ones
  floor      on new runs no reader has a loss below the entropy of the moves given the wish, computed exactly
  drive      the loop of the pendulum against returns() of chapter 41 with the same policy
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before the full run. Pilot runs with 5 other seeds for the street and 2 for the pendulum had been seen,
             and they had shown P1, P5 and P6 already. The scatter between logs was at most 1.6 points on the street, so with 20 logs a
             difference of 1.4 points between two learners can be seen (two standard errors on each side); on the pendulum it was
             up to 20 score points, so with 5 logs a difference of 35 can be seen. In the first full run a reader that looks back one step had
             one label per piece and one with eight steps had eight. This unequal comparison was found and repaired; the predictions stayed
  P1         good drivers in the log: the reader, asked for the best total of the log, gets it within 0.5 points
  P2         halves: a reader that looks back over the whole run gets at least 0.5 points less than one that sees only the present step
  P3         eight times as many random runs, 4000: asked for 17, the reader gets more than 16
  P4         gambles, 4000 random runs: whatever the wish, the reader gets less than 12 on average
  P5         pendulum, mixed log: the reader scores above 90. The copy of chapter 41 got 73
  P6         pendulum, random log: the reader scores below 20, where Q-learning got 100
  P7         pendulum: a reader that sees only the present step differs by less than 10 score points from the one with 8 steps, on every log
"""
import copy
import itertools
import json
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap
from torch.nn.functional import cross_entropy

import exercise
import scratch as s
import solutions

torch.set_num_threads(1)
smoke, here, began = "--smoke" in sys.argv, Path(__file__).parent, time.time()
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1, 3e9 / torch.cuda.get_device_properties(0).total_memory))
LOGS, SWINGS, STEPS, SWING_STEPS, RUNS, ASKED = (2, 1, 60, 40, 500, 200) if smoke else (20, 5, 1500, 2500, 500, 500)
COLUMNS = len(s.STREET[0])
LABELS = 512                                                      # every training step sees this many actions, whatever the reader looks back
SWUNG = 100                                                       # runs of the pendulum for every test
results = {"logs": LOGS, "checks": []}


def check(kind, name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {kind}  {name}: {detail}", flush=True)
    results["checks"].append({"id": f"44-{name}", "kind": kind, "pass": bool(ok), "detail": detail})


# ---------------------------------------------------------------- exact answers, without scratch.py
def outcomes(tile):
    return [(8, 1 / 8), (0, 7 / 8)] if tile == "?" else [(int(tile), 1.0)]


def to(lane, move):
    return min(max(lane + move - 1, 0), 2)


def plan(street):
    """Expected points of every move if the best ones follow."""
    q = np.zeros((len(street[0]) + 1, 3, 3))
    for t in reversed(range(len(street[0]))):
        for l, m in itertools.product(range(3), range(3)):
            n = to(l, m)
            q[t, l, m] = sum(p * r for r, p in outcomes(street[n][t])) + (q[t + 1, n].max() if t + 1 < len(street[0]) else 0)
    return q[:-1]


def chances(street, most=70):
    """joint[column, lane, points to come, move] for a driver who moves at random."""
    T = len(street[0])
    rest, joint = np.zeros((T + 1, 3, most)), np.zeros((T, 3, most, 3))
    rest[T, :, 0] = 1
    for t in reversed(range(T)):
        for l, m in itertools.product(range(3), range(3)):
            for r, p in outcomes(street[to(l, m)][t]):
                joint[t, l, r:, m] += p / 3 * rest[t + 1, to(l, m), :most - r]
        rest[t] = joint[t].sum(2)
    return joint


def follow(street, joint, wish):
    """All ways that the policy of the table can go: the chance of every total."""
    ways = {(1, 0): 1.0}
    for t in range(len(street[0])):
        new = {}
        for (l, total), w in ways.items():
            seen = np.flatnonzero(joint[t, l].sum(1) > 1e-15)
            n = joint[t, l, seen[np.abs(seen - (wish - total)).argmin()]]
            for m in np.flatnonzero(n):
                for r, p in outcomes(street[to(l, m)][t]):
                    key = to(l, m), total + r
                    new[key] = new.get(key, 0) + w * p * n[m] / n.sum()
        ways = new
    totals = {}
    for (_, total), w in ways.items():
        totals[total] = totals.get(total, 0) + w
    return totals


expected = lambda totals: sum(r * w for r, w in totals.items())
Q = plan(s.STREET)


# ---------------------------------------------------------------- the drivers of the logs
def driver(kind, runs, rng):
    """good: every run has its own share of best moves, from 0 to 1. halves: one half of the street with the best moves, the other with
    the worst, and one move in ten at random. random: every move at random."""
    share, early = rng.random(runs), rng.random(runs) < 0.5

    def policy(column, lane, total):
        best, worst, any_move = Q[column, lane].argmax(1), Q[column, lane].argmin(1), rng.integers(3, size=runs)
        if kind == "halves":
            return np.where(rng.random(runs) < 0.1, any_move, np.where((column < COLUMNS / 2) == early, best, worst))
        return np.where(rng.random(runs) < share, best, any_move) if kind == "good" else any_move
    return policy


def make_log(street, kind, runs, seed):
    rng = np.random.default_rng([44, seed])
    return s.walk(street, driver(kind, runs, rng), runs, rng)


totals = lambda log: log["points"].sum(axis=1)


def best_tenth(log, rng):
    """Copy the runs with the highest totals, and do not look at the rest of the log."""
    top = np.argsort(-totals(log), kind="stable")[:len(log["rest"]) // 10]
    counts = np.zeros((COLUMNS, 3, 3))
    np.add.at(counts, (np.broadcast_to(np.arange(COLUMNS), (len(top), COLUMNS)), log["lane"][top], log["move"][top]), 1)
    share = np.where(counts.sum(2, keepdims=True) > 0, counts / np.maximum(counts.sum(2, keepdims=True), 1), 1 / 3)
    return lambda column, lane, total: (rng.random((len(lane), 1)) > share[column, lane].cumsum(1)).sum(1).clip(0, 2)


# ---------------------------------------------------------------- many readers side by side
class Together:
    """Readers of the same shape. Called like one reader, with their rows one after the other."""

    def __init__(self, models):
        self.count, self.base = len(models), copy.deepcopy(models[0]).to(device)
        self.weights = {k: v.detach().to(device).requires_grad_() for k, v in stack_module_state(models)[0].items()}
        self.each = vmap(lambda weights, *x: functional_call(self.base, weights, x))

    def __call__(self, *x):
        x = [y.reshape(self.count, -1, *y.shape[1:]).split(200, 1) for y in x]          # in pieces, or the memory of the card is not enough
        return torch.cat([self.each(self.weights, *(y.to(device) for y in piece)).cpu() for piece in zip(*x)], 1).flatten(0, 1)

    def some(self, rows):
        """Only these readers, with the weights that they have now."""
        few = copy.copy(self)
        few.weights = {k: w[rows].detach() for k, w in self.weights.items()}
        few.count = len(next(iter(few.weights.values())))
        return few

    def loss(self, *x):
        """One loss for each reader."""
        return cross_entropy(self.each(self.weights, *x).flatten(0, 2), x[2].flatten(), reduction="none").view(self.count, -1).mean(1)


def new_readers(runs, seeds, **kind):
    models = []
    for r, seed in zip(runs, seeds):
        torch.manual_seed(seed)
        models.append(s.Reader(r["state"].shape[2], int(r["action"].max()) + 1, r["action"].shape[1], **kind))
    return Together(models)


def learn_together(runs, steps, seeds, look_back, rate=1e-3, **kind):
    """learn_runs of scratch.py for a list of logs."""
    batch = LABELS // look_back
    readers, longest = new_readers(runs, seeds, **kind), runs[0]["action"].shape[1]
    rng, optimiser = torch.Generator(device).manual_seed(seeds[0]), torch.optim.Adam(readers.weights.values(), lr=rate)
    most = max(len(r["action"]) for r in runs)
    data = [torch.stack([torch.tensor(np.resize(r[k], (most, *r[k].shape[1:]))) for r in runs]).to(device) for k in ("wish", "state", "action")]
    size, which = torch.tensor([[[len(r["action"])]] for r in runs], device=device), torch.arange(len(runs), device=device)[:, None, None]
    for _ in range(steps):
        rows = (torch.rand((len(runs), batch, 1), device=device, generator=rng) * size).long()
        at = torch.randint(longest - look_back + 1, (len(runs), batch, 1), device=device, generator=rng) + torch.arange(look_back, device=device)
        optimiser.zero_grad()
        readers.loss(*(x[which, rows, at] for x in data), at).sum().backward()
        optimiser.step()
    return readers


def ask(readers, street, wish, runs, look_back, seed):
    """Average points of every reader. wish is one number, or one for each reader. Also the moves they made, for the pictures."""
    wishes = np.repeat(np.broadcast_to(wish, readers.count), runs)
    asker = s.Asker(readers, wishes, look_back, torch.Generator().manual_seed(seed))
    log = s.walk(street, s.on_street(asker), len(wishes), np.random.default_rng(seed))
    return totals(log).reshape(readers.count, runs).mean(1), log


def mean_error(x):
    x = np.asarray(x, float)
    return [round(float(x.mean()), 3), round(float(x.std(ddof=1) / len(x) ** 0.5), 3)] if len(x) > 1 else [round(float(x.mean()), 3), 0.0]


def rounded(x, digits=3):
    return [round(float(v), digits) for v in x]


def page_check():
    problems = exercise.grade(solutions)
    check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == len(exercise.TESTS), f"problems found: {problems}")
    if smoke:
        return
    text = " ".join((here / "index.qmd").read_text().split())
    pieces = sentences(json.loads(json.dumps(results)))
    missing = [words for words in pieces if words not in text]
    check("correctness", "text", pieces and not missing, f"{len(pieces)} pieces of the text built from the results, not on the page: {missing}")


def sentences(r):
    """Pieces of the text with their numbers filled in from the results."""
    f = lambda x, digits=1: str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)).replace("-", "−")
    t, luck, right, gap = r["table"], r["exact"]["gamble"], np.array(r["signs"]["8"]), r["halves, one step minus all"]
    row = lambda way: "| " + " | ".join(f(t[k][way][0]) for k in ("good", "random", "halves", "gambles")) + " |"
    swing = lambda look: "| " + " | ".join(f(round(float(np.mean(r["pendulum"][f"{k}, {look}"])), 1), 0) for k in ("random", "medium", "expert", "mixed")) + " |"
    return [f"has {f(t['halves']['best run'][0])} points on average", f"a wish of 12 points brings {f(max(luck))}", f"If you ask for 24 you get {f(luck[24])}",
            f"right door in {f(100 * float(right.mean()), 0)} % of new runs", f"{(right > 0.95).sum()} of them were right",
            *(row(way) for way in ("average", "best run", "best tenth", "table", "reader 8", "planned")), f"get {f(r['curves']['random, 8']['32'][0])}. No training run",
            f"It got {f(r['curves']['random x8, 8']['17'][0])}.", f"the networks got {f(r['longer'][0])}", f"The difference was {f(abs(gap[0]))} ± {f(gap[1])} points",
            " and ".join([", ".join(f(t[k]["reader 1"][0]) for k in ("good", "random", "halves")), f(t["gambles"]["reader 1"][0])]), swing(8), swing(1),
            f"the networks got {f(float(np.mean(r['sweep']['mixed, 8, -600'])), 0)}."]


def store():
    results["seconds"] = results.get("seconds") or round(time.time() - began)
    (here / f"results{'.smoke' if smoke else ''}.json").write_text(json.dumps(results, indent=1) + "\n")
    sys.exit(any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]))


if "--text" in sys.argv:
    results = json.loads((here / "results.json").read_text())
    results["checks"] = [c for c in results["checks"] if c["id"] not in ("44-solutions", "44-text")]
    page_check()
    store()

rng = np.random.default_rng(44)

# ---------------------------------------------------------------- by hand
doors = dict(lane=np.ones((800, 1), int), move=np.repeat([0, 1], 400)[:, None], points=np.r_[np.full(400, 2), np.full(50, 8), np.zeros(350, int)][:, None])
doors["rest"] = s.to_come(doors["points"])
table = s.wish_table(doors)[0, 1]
q, k, v = torch.tensor([[0.0, 0], [0, 0], [2, 0]]), torch.tensor([[1.0, 0], [0, 1], [0, 1]]), torch.tensor([[1.0], [0], [0]])
last = float(s.attention(q, k, v)[2, 0])
steps = s.to_come(np.array([[1, 3, 0, 2]]))[0].tolist()
ok = table[8].tolist() == [0, 50, 0] and table[2].tolist() == [400, 0, 0] and table[0].tolist() == [0, 350, 0] and np.allclose(s.best_moves(doors)[0, 1, :2], [2, 1])
check("correctness", "by hand", ok and abs(last - 0.673) < 5e-4 and steps == [6, 5, 2, 2], f"runs with 8 points {table[8].tolist()}, values {s.best_moves(doors)[0, 1].tolist()}, attention {last:.4f}, points to come {steps}")

# ---------------------------------------------------------------- what is asked for is what one gets
wrong, better, worse = 0, 0, 0
for _ in range(20 if smoke else 200):
    street = ["".join(rng.choice(list("01234"), 6)) for _ in range(3)]
    log = s.walk(street, lambda column, lane, total: rng.integers(3, size=len(lane)), int(rng.integers(1, 30)), rng)
    counts, best = s.wish_table(log), totals(log).max()
    for wish in np.unique(totals(log)):
        wrong += abs(follow(street, counts, wish).get(int(wish), 0) - 1) > 1e-9
    logged, tries = set(zip(np.tile(np.arange(6), len(log["lane"])), log["lane"].ravel(), log["move"].ravel())), []
    for moves in itertools.product(range(3), repeat=6):
        lane, points = 1, 0
        for t, m in enumerate(moves):
            if (t, lane, m) not in logged:
                break
            lane = to(lane, m)
            points += int(street[lane][t])
        else:
            tries.append(points)
    planned = s.best_moves(log)[0, 1].max()
    wrong += planned != max(tries)
    better += planned > best
    worse += planned < best
check("correctness", "asked", wrong == 0 and worse == 0, f"{wrong} differences; planning beats the best run of the log in {better} logs and loses in {worse}")

# ---------------------------------------------------------------- a published example, all rewards shifted by 15
move = np.repeat([0, 0, 1, 1, 2, 2], 100)
paster = dict(lane=np.ones((600, 1), int), move=move[:, None], points=np.repeat([5, -15, 1, -6, 1, 1], 100)[:, None] + 15)
paster["rest"] = s.to_come(paster["points"])
table, mean = s.wish_table(paster)[0, 1], np.array([-5.0, -2.5, 1.0])
after = {g: float(table[g + 15] / table[g + 15].sum() @ mean) for g in (-15, -6, 1, 5)}
check("correctness", "published", all(abs(after[g] - w) < 0.005 for g, w in ((-15, -5), (-6, -2.5), (1, -0.17), (5, -5))), str({g: round(x, 3) for g, x in after.items()}))

# ---------------------------------------------------------------- luck
same = np.abs(plan(s.STREET) - plan(s.GAMBLE)).max()
check("correctness", "same", same < 1e-12 and plan(s.STREET)[0, 1].max() == 17, f"largest difference {same:.0e}, best {plan(s.STREET)[0, 1].max():.2f}")
joint = chances(s.GAMBLE)
many = 40_000 if smoke else 400_000
big = s.walk(s.GAMBLE, lambda column, lane, total: rng.integers(3, size=len(lane)), many, rng)
counts = s.wish_table(big)
z, forced, broken = [], 0, 0
for t, l, g in itertools.product(range(COLUMNS), range(3), range(counts.shape[2])):
    n, share = counts[t, l, g], joint[t, l, g] / max(joint[t, l, g].sum(), 1e-300)
    if n.sum() >= 200:
        for m in range(3):
            if 1e-12 < share[m] < 1 - 1e-12:
                z.append((n[m] / n.sum() - share[m]) / np.sqrt(share[m] * (1 - share[m]) / n.sum()))
            else:                                                 # only one kind of run gets this total: no scatter, so it has to be exact
                forced, broken = forced + 1, broken + (n[m] != n.sum() * round(share[m]))
z = np.array(z)
exact = {g: expected(follow(s.GAMBLE, joint, g)) for g in range(0, 41)}
sure = {g: expected(follow(s.STREET, chances(s.STREET), g)) for g in range(0, 41)}
gaps = []
for g in (4, 12, 24):
    got = totals(s.walk(s.GAMBLE, s.fulfil(np.where(joint > 1e-15, joint, 0), g, rng), 4000, rng))
    gaps.append((got.mean() - exact[g]) / (got.std() / len(got) ** 0.5))
check("correctness", "luck", broken == 0 and np.abs(z).max() < 5 and 0.9 < z.std() < 1.1 and np.abs(gaps).max() < 4, f"{forced} shares that must be 0 or 1, {broken} are not; {len(z)} others, spread {z.std():.2f} and largest {np.abs(z).max():.1f} standard errors; points {gaps[0]:.1f}, {gaps[1]:.1f}, {gaps[2]:.1f} standard errors off")
results["exact"] = {"gamble": rounded(exact.values()), "street": rounded(sure.values())}
chance_best = {}
for name, street in (("one", s.STREET), ("two", [row * 2 for row in s.STREET])):
    j = chances(street)[0, 1].sum(1)
    chance_best[name] = [int(np.flatnonzero(j).max()), float(j[np.flatnonzero(j).max()])]
print("      highest total and its chance in a random run:", chance_best)
results["best"] = chance_best

# ---------------------------------------------------------------- how many runs does it take
sizes, tries, lost = (10, 30, 100) if smoke else (10, 30, 100, 300, 1000, 3000), 10 if smoke else 200, {}
for name, street in (("one", s.STREET), ("two", [row * 2 for row in s.STREET])):
    for n in sizes:
        log = [s.walk(street, lambda column, lane, total: rng.integers(3, size=len(lane)), n, rng) for _ in range(tries)]
        lost[f"{name} {n}"] = [mean_error([chance_best[name][0] - totals(x).max() for x in log]), mean_error([chance_best[name][0] - s.best_moves(x)[0, 1].max() for x in log])]
results["lost"] = lost
print("      points below the best (best run of the log, planning on the log):", lost)

# ---------------------------------------------------------------- the transformer
block, ready = s.Block(32, 4), torch.nn.TransformerEncoderLayer(32, 4, 128, dropout=0, norm_first=True, batch_first=True)
pairs = {"self_attn.in_proj": block.qkv, "self_attn.out_proj": block.mix, "linear1": block.up, "linear2": block.down, "norm1": block.norm1, "norm2": block.norm2}
order = torch.arange(96).view(3, 4, 8).flatten()                  # both store queries, keys, values as three groups of 32
with torch.no_grad():
    for name, own in pairs.items():
        for part in ("weight", "bias"):
            ready.get_parameter(f"{name}_{part}" if "in_proj" in name else f"{name}.{part}").copy_(getattr(own, part)[order] if "in_proj" in name else getattr(own, part))
    x = torch.randn(5, 9, 32)
    far = float((block(x) - ready(x, src_mask=torch.nn.Transformer.generate_square_subsequent_mask(9))).abs().max())
check("correctness", "torch", far < 2e-6, f"largest difference {far:.0e}")

torch.manual_seed(0)
model, at = s.Reader(3, 3, 8), torch.arange(8).expand(4, 8)
x = [torch.rand(4, 8) * 10, torch.rand(4, 8, 3), torch.randint(3, (4, 8))]
before, change = model(*x, at), []
for part, first in ((0, 5), (1, 5), (2, 4), (2, 3)):              # wish and state from step 5 on, action from step 4 on, action from step 3 on
    y = [a.clone() for a in x]
    y[part][:, first:] = (y[part][:, first:] + 1) % 3 if part == 2 else y[part][:, first:] + 1
    change.append(float((model(*y, at) - before)[:, 4].abs().max().detach()))
check("correctness", "no leak", max(change[:3]) == 0 and change[3] > 1e-3, f"change of the scores in step 4: later wishes {change[0]:.0e}, later states {change[1]:.0e}, its own and later actions {change[2]:.0e}, an earlier action {change[3]:.0e}")

some = [s.as_runs(make_log(s.STREET, "random", 100, i)) for i in range(3)]
readers, far = new_readers(some, (0, 1, 2)), 0
batch = [torch.stack([torch.tensor(r[key][:16]) for r in some]).to(device) for key in ("wish", "state", "action")]
losses = readers.loss(*batch, torch.arange(8, device=device).expand(3, 16, 8))
losses.sum().backward()
for i in range(3):
    torch.manual_seed(i)
    single = s.Reader(3, 3, 8)
    x = [b[i].cpu() for b in batch]
    loss = cross_entropy(single(*x, torch.arange(8).expand(16, 8)).flatten(0, 1), x[2].flatten())
    loss.backward()
    far = max(far, abs(float(loss.detach()) - float(losses[i].detach())), *(float((readers.weights[name].grad[i].cpu() - weight.grad).abs().max()) for name, weight in single.named_parameters()))
check("correctness", "stacked", far < 1e-5, f"largest difference of a loss or a gradient {far:.0e}")

# ---------------------------------------------------------------- readers on the street
KINDS = {"good": (s.STREET, "good", RUNS), "random": (s.STREET, "random", RUNS), "halves": (s.STREET, "halves", RUNS), "random x8": (s.STREET, "random", 8 * RUNS),
         "gambles": (s.GAMBLE, "random", RUNS), "gambles x8": (s.GAMBLE, "random", 8 * RUNS)}
logs = {name: [make_log(*args, 100 * i + j) for j in range(LOGS)] for i, (name, args) in enumerate(KINDS.items())}
runs = [s.as_runs(log) for name in KINDS for log in logs[name]]
trained = {look: learn_together(runs, STEPS, list(range(len(runs))), look) for look in (COLUMNS, 1)}
print(f"      {len(runs)} readers twice, {time.time() - began:.0f} s", flush=True)
WISHES, curves, flows, scores = list(range(2, 33, 2)) + [17], {}, {}, {}
part = lambda x, i: x[i * LOGS:(i + 1) * LOGS]
GROUPS = ((s.STREET, list(KINDS)[:4], slice(0, 4 * LOGS)), (s.GAMBLE, list(KINDS)[4:], slice(4 * LOGS, None)))
for look, readers in trained.items():
    for wish in sorted(WISHES) if look == COLUMNS else [17]:
        for street, names, rows in GROUPS:
            got, log = ask(readers.some(rows), street, wish, ASKED, look, 1000 + wish)
            for i, name in enumerate(names):
                curves.setdefault(f"{name}, {look}", {})[wish] = mean_error(part(got, i))
                if look == COLUMNS:
                    lane, move = (part(x.reshape(-1, ASKED, COLUMNS), i).reshape(-1, COLUMNS) for x in (log["lane"], log["move"]))
                    flows[f"{name} {wish}"] = [[[round(float(((lane[:, t] == l) & (move[:, t] == m)).mean()), 3) for m in range(3)] for l in range(3)] for t in range(COLUMNS)]
wish = np.array([totals(log).max() for name in KINDS for log in logs[name]])
for look, readers in trained.items():
    for street, names, rows in GROUPS:
        got, _ = ask(readers.some(rows), street, wish[rows], ASKED, look, 5)
        for i, name in enumerate(names):
            scores.setdefault(name, {})[f"reader {look}"] = rounded(part(got, i))
for name, (street, _, _) in KINDS.items():
    r = np.random.default_rng(6)
    play = lambda policy: totals(s.walk(street, policy, 2000, r)).mean()
    scores[name].update({"average": rounded(totals(x).mean() for x in logs[name]), "best run": rounded(totals(x).max() for x in logs[name]),
                         "best tenth": rounded(play(best_tenth(x, r)) for x in logs[name]), "table": rounded(play(s.fulfil(s.wish_table(x), totals(x).max(), r)) for x in logs[name]),
                         "planned": rounded((lambda q: play(lambda column, lane, total: q[column, lane].argmax(1)))(s.best_moves(x)) for x in logs[name])})
results.update(curves=curves, scores=scores, table={name: {way: mean_error(x) for way, x in row.items()} for name, row in scores.items()})
for name, row in results["table"].items():
    print(f"      {name}: {row}")
for name, row in curves.items():
    print(f"      {name}: asked and got", {w: x[0] for w, x in row.items()})
own = slice(2 * LOGS, 3 * LOGS)
results["halves, one step minus all"] = mean_error(ask(trained[1].some(own), s.STREET, 17, ASKED, 1, 7)[0] - ask(trained[COLUMNS].some(own), s.STREET, 17, ASKED, COLUMNS, 7)[0])
some = range(LOGS // 2)                                           # after P3 had failed: does more training help?
longer = learn_together([s.as_runs(logs["random x8"][j]) for j in some], 4 * STEPS, [4 * LOGS + j for j in some], COLUMNS)
results["longer"] = mean_error(ask(longer, s.STREET, 17, ASKED, COLUMNS, 1017)[0])
print("      random x8, asked for 17 after four times as many steps:", results["longer"], f"{time.time() - began:.0f} s", flush=True)

fresh, floors = {}, {}
for i, name in ((1, "random"), (3, "random x8"), (4, "gambles"), (5, "gambles x8")):
    test = s.as_runs(make_log(KINDS[name][0], "random", 4000, 999))
    j = chances(KINDS[name][0])
    floors[name] = float(-(j * np.log(np.where(j > 0, j, 1) / np.where(j.sum(3, keepdims=True) > 0, j.sum(3, keepdims=True), 1)) * visit[:, :, None, None]).sum() / COLUMNS) if (visit := np.stack([np.linalg.matrix_power(np.array([[2, 1, 0], [1, 1, 1], [0, 1, 2]]) / 3, t)[1] for t in range(COLUMNS)])) is not None else 0
    x = [torch.tensor(test[key]).to(device).expand(LOGS, *test[key].shape) for key in ("wish", "state", "action")] + [torch.arange(COLUMNS, device=device).expand(LOGS, 4000, COLUMNS)]
    with torch.no_grad():
        readers = trained[COLUMNS]
        weights = {key: w[i * LOGS:(i + 1) * LOGS] for key, w in readers.weights.items()}
        out = torch.cat([readers.each(weights, *piece) for piece in zip(*(y.split(1000, 1) for y in x))], 1)
        fresh[name] = cross_entropy(out.flatten(0, 2), x[2].flatten(), reduction="none").view(LOGS, -1).mean(1).tolist()
check("correctness", "floor", all(min(fresh[name]) > floors[name] - 0.01 for name in fresh), ", ".join(f"{name}: lowest possible {floors[name]:.3f}, readers {min(fresh[name]):.3f} to {max(fresh[name]):.3f}" for name in fresh))
results["loss"] = {name: [round(floors[name], 4), mean_error(fresh[name])] for name in fresh}

# ---------------------------------------------------------------- a sign that has to be remembered
sign_logs, signs = [s.signs(RUNS, np.random.default_rng([45, i])) for i in range(LOGS)], {}
test = s.signs(1000, np.random.default_rng(46))
for look in (8, 4):
    readers = learn_together(sign_logs, 60 if smoke else 4000, list(range(LOGS)), look)
    asker = s.Asker(readers, np.ones(1000 * LOGS), look)
    for t in range(8):
        action = asker(np.tile(test["state"][:, t], (LOGS, 1)), np.zeros(1000 * LOGS))
        asker.past[-1][2] = torch.tensor(np.tile(test["action"][:, t], LOGS))         # before the door anything goes
    signs[str(look)] = rounded((action.reshape(LOGS, -1) == test["state"][:, 0].argmax(1)).mean(1))
    if look == 8:                                                 # the first reader that has learned it: what the last state looks at, block by block and head by head
        reader = copy.deepcopy(readers.base).cpu()
        reader.load_state_dict({key: w[int(np.argmax(np.array(signs['8']) > 0.95))].detach().cpu() for key, w in readers.weights.items()})
        x, seen = [torch.tensor(test[key][:200]) for key in ("wish", "state", "action")], []
        x[0] = torch.ones_like(x[0])
        def look_at(q, k, v, own=s.attention):
            seen.append(own(q, k, torch.eye(k.shape[-2]).expand(*k.shape[:-1], -1))[:, :, -2].mean(0).detach().numpy())
            return own(q, k, v)
        keep, s.attention = s.attention, look_at
        reader(*x, torch.arange(8).expand(200, 8))
        s.attention = keep
        results["looks at"] = [[rounded(head) for head in b] for b in seen]
results["signs"] = signs
print("      share of right doors:", {k: mean_error(v) for k, v in signs.items()}, f"{time.time() - began:.0f} s", flush=True)

# ---------------------------------------------------------------- the pendulum
quarter = np.random.default_rng(3).normal(size=3)
policy = lambda seen: (seen @ quarter > 0) * 4
alike = np.abs(s.drive(lambda seen, total: policy(seen), 50, 7) - s.offline["returns"](lambda angle, speed: s.TORQUES[policy(s.see(angle, speed))], 50, 7)[0]).max()
check("correctness", "drive", alike < 1e-9, f"largest difference {alike:.0e}")
names = ("random", "medium", "expert", "mixed")
data = [s.offline["make_data"](name, 20_000, 1000 + seed) for name in names for seed in range(1, SWINGS + 1)]         # the logs of chapter 41
wishes, pendulum, sweep = (s.offline["EXPERT"], -600)[:1 if smoke else None], {}, {}
for look in (8, 1):
    readers = learn_together([s.pendulum_runs(d) for d in data], SWING_STEPS, list(range(len(data))), look, scale=300)
    for wish in wishes if look > 1 else wishes[:1]:
        total = s.drive(s.Asker(readers, np.full(SWUNG * len(data), float(wish)), look), SWUNG * len(data), 9).reshape(len(data), SWUNG)
        for i, name in enumerate(names):
            sweep[f"{name}, {look}, {wish:.0f}"] = rounded([s.offline["score"](x) for x in total[i * SWINGS:(i + 1) * SWINGS]], 1)
for look, name in itertools.product((8, 1), names):
    pendulum[f"{name}, {look}"] = sweep[f"{name}, {look}, {wishes[0]:.0f}"]
results.update(pendulum=pendulum, sweep=sweep)
for key, row in sweep.items():
    print(f"      pendulum {key}: {row}")

# ---------------------------------------------------------------- the rest
if not smoke:                                                     # the predictions are about full runs
    t = results["table"]
    check("prediction", "P1", abs(t["good"][f"reader {COLUMNS}"][0] - t["good"]["best run"][0]) < 0.5, f"best run {t['good']['best run'][0]:.2f}, reader {t['good'][f'reader {COLUMNS}'][0]:.2f}")
    gap = results["halves, one step minus all"]
    check("prediction", "P2", gap[0] >= 0.5, f"asked for 17, one step minus whole run: {gap[0]:.2f} ± {gap[1]:.2f}")
    check("prediction", "P3", curves[f"random x8, {COLUMNS}"][17][0] > 16, f"{curves[f'random x8, {COLUMNS}'][17][0]:.2f}; with 500 runs {curves[f'random, {COLUMNS}'][17][0]:.2f}")
    top = max(x[0] for x in curves[f"gambles x8, {COLUMNS}"].values())
    check("prediction", "P4", top < 12, f"highest {top:.2f}")
    p = {key: float(np.mean(x)) for key, x in pendulum.items()}
    check("prediction", "P5", p["mixed, 8"] > 90, f"{p['mixed, 8']:.0f}")
    check("prediction", "P6", p["random, 8"] < 20, f"{p['random, 8']:.0f}")
    check("prediction", "P7", max(abs(p[f"{name}, 8"] - p[f"{name}, 1"]) for name in names) < 10, ", ".join(f"{name} {p[f'{name}, 8']:.0f} and {p[f'{name}, 1']:.0f}" for name in names))
    shown = [make_log(s.STREET, "halves", 8, 7000 + j) for j in range(200)]
    shown = [x for x in shown if s.best_moves(x)[0, 1].max() >= totals(x).max() + 3][:4]                  # diaries that can be beaten
    page = {"street": s.STREET, "gamble": s.GAMBLE, "planned": {k: t[k]["planned"][0] for k in t}, "tops": {k: t[k]["best run"][0] for k in t},
            "diaries": [[[to(l, m) for l, m in zip(*way)] for way in zip(x["lane"].tolist(), x["move"].tolist())] for x in shown], "flows": {k: v for k, v in flows.items() if "x8" not in k}, "curves": {k: v for k, v in curves.items() if k.endswith(str(COLUMNS)) and "x8" not in k}}
    (here / "data/sequences.json").write_text(json.dumps(page, separators=(",", ":")))
page_check()
store()
