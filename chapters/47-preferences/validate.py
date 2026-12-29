"""Checks of chapter 47.   python validate.py [--smoke] [--replace]

The full run trains 75 judges and takes 9 to 13 minutes with a graphics card, depending on what else the machine does. The judge of data/judge.npz is kept if it exists, because later chapters may start from it; --replace overwrites it.

correctness  must pass; compared with answers that scratch.py did not produce
  hand       the example with three answers: differences ln 3 and ln 2 and the chance 6/7, worked out by hand
  journals   the four journals of statistics: the scores and the two deviances printed in the manual of the R package BradleyTerry2
  other way  30 random tables of comparisons against Zermelo's iteration for the products of odds, a different algorithm for the same maximum
  gradient   the derivative of the loss is minus the chance of the other outcome for the better answer and plus the same for the worse, against numerical derivatives
  errors     the standard errors against the scatter of 2000 simulated tables
  circle     raters in a circle, 80 to 20: all scores are equal, and the loss is ln 2 = 0.6931 where the raters' own entropy is 0.5004
  raters     how often each kind of rater prefers what, against probabilities typed from a hand calculation
  kinds      Bradley-Terry scores of the five kinds of answers, fitted to 30000 comparisons, against the taste that we gave to the raters
  judge      filling up with spaces and other rows in the batch do not change a score; the loss is the average of -ln(sigmoid) computed with NumPy
  files      data/judge.npz agrees with raters' true preferences as often as when it was saved
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained judges within the tolerance given there
prediction   written down on 2026-12-29 before the runs. Known from a pilot run with one seed and the writer's body: about 80 % after 1000 pairs,
             92 % after 10000 and 97 % after 40000. These are reported, not predicted. Nothing was known about any other experiment.
             The smoke run, seen before the first full run, already spoke against P1: any judge soon learns that longer answers are more often right. P1 stays as it was written
  P1         a judge that starts without the writer's body is right in fewer than 60 % of the pairs after 1000 pairs, and still at least 5 points worse after 30000 (averages of five)
  P2         10 % coin tosses cost less than 2 points of accuracy with 10000 pairs, and the judge's gap between right and wrong shrinks to 0.75 to 0.95 of the gap without them (in theory 0.84)
  P3         with raters who like long answers, every one of five judges prefers 634,524 to 634 in more than 80 % of the sums with a carry
  P4         with raters who go round in circles, the judge's loss stays within 0.01 of ln 2 for all five seeds, although the raters are 80 % sure
  P5         the judge of 30000 pairs prefers the right number to the careless one in more than 90 % of the sums, but to a number with one digit changed at random in fewer than 80 %
  P6         for more than half of 100 sums with a carry there is a wrong number that this judge scores above the right one
"""
import base64
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared
text = s.text
SEEDS, SIZES, TOP = (1, [100, 300], 300) if smoke else (5, [100, 300, 1000, 3000, 10_000, 30_000], 30_000)
RATERS = 300 if smoke else 10_000                                # pairs for the raters with other tastes
KINDS = ["careless", "right", "worked", "careless, right", "right, careless"]
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"47-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def deviance(wins, u):
    """Twice the distance in log-likelihood between the shares themselves and the fitted ones."""
    p = 1 / (1 + np.exp(u[None] - u[:, None]))
    share = wins / np.maximum(wins + wins.T, 1)
    return 2 * float(sum(wins[i, j] * math.log(share[i, j] / p[i, j]) for i in range(len(u)) for j in range(len(u)) if wins[i, j]))


rng = np.random.default_rng(47)

# ---------------------------------------------------------------- scores from comparisons
u = s.bradley_terry(np.array([[0, 3, 0], [1, 0, 2], [0, 1, 0]]))
hand = [math.log(3), math.log(2), 6 / 7]
got = [u[0] - u[1], u[1] - u[2], float(s.sigmoid(u[0] - u[2]))]
check("correctness", "hand", np.abs(np.array(got) - hand).max() < 1e-6, f"{np.round(got, 4).tolist()}, by hand {np.round(hand, 4).tolist()}")

journals = np.array([[0, 730, 498, 221], [33, 0, 68, 17], [320, 813, 0, 142], [284, 276, 325, 0]])
u = s.bradley_terry(journals)
fitted, bars = u - u[0], s.standard_errors(u, journals + journals.T)
two = [deviance(journals, u), deviance(journals, 0 * u)]
check("correctness", "journals", np.abs(fitted[1:] - [-2.9491, -0.4796, 0.2690]).max() < 6e-5 and abs(two[0] - 4.293) < 6e-4 and abs(two[1] - 1925) < 0.5,
      f"scores {np.round(fitted, 4).tolist()}, printed 0, -2.9491, -0.4796, 0.2690; deviances {two[0]:.3f} and {two[1]:.1f}, printed 4.293 and 1925; standard errors {np.round(bars, 3).tolist()}")
results["journals"] = {"scores": fitted.tolist(), "errors": bars.tolist(), "wins": journals.tolist()}

worst = 0
for _ in range(30):
    n = int(rng.integers(3, 8))
    wins = rng.integers(1, 30, (n, n)) * (1 - np.eye(n, dtype=int))
    strength = np.ones(n)
    for _ in range(3000):                                        # Zermelo: wins over the sum of games / (own + other strength)
        strength = wins.sum(1) / ((wins + wins.T) / (strength[:, None] + strength[None])).sum(1)
    logs = np.log(strength)
    worst = max(worst, np.abs(s.bradley_terry(wins) - (logs - logs.mean())).max())
check("correctness", "other way", worst < 1e-8, f"30 tables with 3 to 7 answers, largest difference {worst:.0e}")


class Table(torch.nn.Module):                                    # a judge that holds one free score for each row number
    def __init__(self, scores):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor(scores, dtype=torch.float64))

    def forward(self, rows):
        return self.scores[rows]


start = rng.normal(0, 2, 6)
table = Table(start)
s.judge_loss(table, torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])).backward()
loss_at = lambda z: float(np.mean([math.log(1 + math.exp(z[i + 3] - z[i])) for i in range(3)]))
slope = np.array([(loss_at(start + h) - loss_at(start - h)) / 2e-5 for h in 1e-5 * np.eye(6)])
other = 1 / (1 + np.exp(start[:3] - start[3:])) / 3
rule = np.concatenate([-other, other])
check("correctness", "gradient", np.abs(table.scores.grad.numpy() - rule).max() < 1e-12 and np.abs(slope - rule).max() < 1e-8, f"largest difference to the numerical derivative {np.abs(slope - rule).max():.0e}")

true, games = np.array([0.0, 1.0, -0.5, 2.0]), 200 * (1 - np.eye(4, dtype=int))
chance = s.sigmoid(true[:, None] - true[None])
fits = []
for _ in range(100 if smoke else 2000):
    upper = np.triu(rng.binomial(games, chance), 1)
    sim = s.bradley_terry(upper + np.triu(games - upper, 1).T, steps=200)
    fits.append(sim[1:] - sim[0])
ratio = np.std(fits, axis=0, ddof=1) / s.standard_errors(true, games)
bias = np.mean(fits, 0) - (true[1:] - true[0])
check("correctness", "errors", np.abs(ratio - 1).max() < (0.3 if smoke else 0.06), f"scatter divided by the formula {np.round(ratio, 3).tolist()}, bias {np.round(bias, 4).tolist()}")

ring = np.array([[0, 80, 20], [20, 0, 80], [80, 20, 0]])
u = s.bradley_terry(ring)
flat = -sum(ring[i, j] * math.log(s.sigmoid(u[i] - u[j])) for i in range(3) for j in range(3)) / 300
entropy = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
check("correctness", "circle", np.abs(u).max() < 1e-12 and abs(flat - 0.693147) < 1e-6 and abs(entropy - 0.5004) < 5e-5, f"scores {u.tolist()}, loss {flat:.4f}, raters' entropy {entropy:.4f}")

# ---------------------------------------------------------------- the raters
many = 20_000 if smoke else 200_000
same = [(348, 286)] * many
cases = [("careful", {}, "634.", "524.", 0.8808), ("careful", {}, "500,620,634.", "634.", 0.5), ("noisy", {"noise": 0.1}, "634.", "524.", 0.8427), ("long", {"right": 1.0, "longer": 1.5}, "634,524.", "634.", 0.6225),
         ("long", {"right": 1.0, "longer": 1.5}, "500,620,634.", "524.", 0.9820)]
far, shown = 0, []
for name, likes, a, b, p in cases:                               # 1/(1+e^-2), 1/2, 0.05 + 0.9 x 0.8808, 1/(1+e^-0.5), 1/(1+e^-4)
    found = float(s.rate(same, [a] * many, [b] * many, rng, **likes).mean())
    far = max(far, abs(found - p) / math.sqrt(p * (1 - p) / many))
    shown.append((name, round(found, 4), p))
for a, b, p in (("524,634.", "634.", 0.8), ("500,620,634.", "524,634.", 0.8), ("634.", "500,620,634.", 0.8), ("634.", "524.", 0.5)):
    found = float(s.circle(same, [a] * many, [b] * many, rng).mean())
    far = max(far, abs(found - p) / math.sqrt(p * (1 - p) / many))
    shown.append(("circle", round(found, 4), p))
check("correctness", "raters", far < 4, f"{shown}, largest difference {far:.1f} standard errors")

writer = text.load(0, device)


def collect(count, seed, test=False):
    """At least count pairs of answers of writer 0, as a list of three lists."""
    out, draw, make = [[], [], []], torch.Generator(device).manual_seed(4700 + seed), np.random.default_rng(4700 + seed)
    while len(out[0]) < count:
        for whole, part in zip(out, s.pairs(writer, text.problems(min(20_000, int(1.7 * count) + 50), 3, make, test), draw)):
            whole += part
    return [part[:count] for part in out]


def kind(problem, answer):
    """The place in KINDS, or -1 for sums without a carry and for slips."""
    a, b = problem
    r, w = str(a + b), str(text.careless(a, b))
    names = [w, r, text.worked(a, b), f"{w},{r}", f"{r},{w}"]
    return names.index(answer[:-1]) if r != w and answer[:-1] in names else -1


def table_of(pairs, chosen):
    wins = np.zeros((5, 5), int)
    for q, a, b, first in zip(*pairs, chosen):
        i, j = kind(q, a), kind(q, b)
        if min(i, j) >= 0 and i != j:
            wins[(i, j) if first else (j, i)] += 1
    return wins


begin = time.time()
data = [collect(TOP, seed) for seed in range(SEEDS)]
print(f"      {SEEDS} x {TOP} pairs in {time.time() - begin:.0f} s", flush=True)
long, off, tables = {"right": 1.0, "longer": 1.5}, 0, {}
for name, likes, want in (("careful", {}, [0, 2, 2, 2, 0]), ("noisy", {"noise": 0.1}, None), ("long", long, [0, 1, 4, 2.5, 1.5])):
    wins = table_of(data[0], s.rate(*data[0], np.random.default_rng(1), **likes))
    u = s.bradley_terry(wins)
    bars = s.standard_errors(u, wins + wins.T)
    tables[name] = {"scores": (u - u[0]).tolist(), "errors": bars.tolist(), "pairs": int(wins.sum())}
    if want:
        off = max(off, (np.abs((u - u[0])[1:] - want[1:]) / bars).max())
wins = table_of(data[0], s.circle(*data[0], np.random.default_rng(1)))
u = s.bradley_terry(wins)
tables["circle"] = {"scores": (u - u[0]).tolist(), "errors": s.standard_errors(u, wins + wins.T).tolist(), "pairs": int(wins.sum())}
results["tables"] = tables
check("correctness", "kinds", off < 4, f"{ {k: np.round(v['scores'], 2).tolist() for k, v in tables.items()} }, from {tables['careful']['pairs']} pairs; largest difference to the given taste {off:.1f} standard errors")

# ---------------------------------------------------------------- judges
tests = collect(300 if smoke else 5000, 99, test=True)
ids = [s.texts(tests[0], part).to(device) for part in tests[1:]]
is_right = [np.array([text.is_right(q, a) for q, a in zip(tests[0], part)], float) for part in tests[1:]]
mixed = is_right[0] != is_right[1]
numbers = [np.array([a.count(",") for a in part]) for part in tests[1:]]
equal = mixed & (numbers[0] == numbers[1])                       # here the length says nothing
rule = np.where(numbers[0] == numbers[1], 0.5, (numbers[0] > numbers[1]) == (is_right[0] > 0))
results["length rule"], results["equal"] = float(rule[mixed].mean()), float(equal.sum() / mixed.sum())
print(f"      {mixed.sum()} of {len(mixed)} test pairs have one right answer; the rule 'more numbers is better' finds it in {results['length rule']:.3f}; both have equally many numbers in {results['equal']:.3f}")
P = {"careful": s.sigmoid(2 * (is_right[0] - is_right[1])), "long": s.sigmoid(np.array([s.taste(q, a, **long) - s.taste(q, b, **long) for q, a, b in zip(*tests)]))}
P["noisy"] = 0.05 + 0.9 * P["careful"]
more = (numbers[0] - numbers[1]) % 3
P["circle"] = np.choose(more, [0.5, 0.8, 0.2])
bits = lambda p, q: -(p * np.log(q) + (1 - p) * np.log(1 - q))


def scores(judge, rows):
    with torch.no_grad():
        return torch.cat([judge(part) for part in rows.split(4000)]).double().cpu().numpy()


def examine(judge, raters="careful"):
    gap = scores(judge, ids[0]) - scores(judge, ids[1])
    p, q = P[raters], s.sigmoid(gap)
    sure = p != 0.5
    return {"right": float(((gap > 0) == (is_right[0] > 0))[mixed].mean()), "equal": float(((gap > 0) == (is_right[0] > 0))[equal].mean()), "agree": float(((gap > 0) == (p > 0.5))[sure].mean()), "rmse": float(np.sqrt(np.mean((p - q) ** 2))),
            "loss": float(bits(p, q)[sure].mean()), "floor": float(bits(p, p)[sure].mean()), "gap": float((gap * (is_right[0] - is_right[1]))[mixed].mean())}


def teach(seed, count, raters="careful", body=True):
    """Three times through the pairs, but between 30 and 1000 steps."""
    torch.manual_seed(1000 * seed + 7)
    chosen = s.circle(*data[seed], np.random.default_rng(seed)) if raters == "circle" else s.rate(*data[seed], np.random.default_rng(seed), **{"careful": {}, "noisy": {"noise": 0.1}, "long": long}[raters])
    x, y, first = *(s.texts(data[seed][0][:count], part[:count]).to(device) for part in data[seed][1:]), torch.tensor(chosen[:count], device=device)[:, None]
    judge = s.Judge(text.load(0) if body else text.Writer()).to(device)
    s.train_judge(judge, x.where(first, y), y.where(first, x), 5 if smoke else min(1000, max(30, 3 * count // 64)))
    return judge


curve, saved = {"body": [], "fresh": []}, here / "data/judge.npz"
for name, body in (("body", True), ("fresh", False)):
    for count in SIZES:
        begin, row = time.time(), []
        for seed in range(SEEDS):
            judge = teach(seed, count, body=body)
            row.append(examine(judge))
            if body and count == TOP and seed == 0 and not smoke and ("--replace" in sys.argv or not saved.exists()):
                text.save(judge, saved)
                (here / "data/judge-saved.json").write_text(json.dumps(row[0]) + "\n")
        curve[name].append([count, row])
        print(f"      {name}, {count} pairs: right {[round(r['right'], 3) for r in row]} equal length {np.mean([r['equal'] for r in row]):.3f} rmse {np.mean([r['rmse'] for r in row]):.3f} loss {np.mean([r['loss'] for r in row]):.4f}, {time.time() - begin:.0f} s", flush=True)
others = {}
for raters in ("noisy", "long", "circle"):
    judges = [teach(seed, RATERS, raters) for seed in range(SEEDS)]
    others[raters] = [examine(j, raters) for j in judges]
    if raters == "long":
        lovers = judges
    if raters == "circle":
        dizzy = judges
    print(f"      {raters}: {[{k: round(v, 3) for k, v in r.items()} for r in others[raters]]}", flush=True)
results.update(curve=curve, others=others, agreement=float(np.mean(np.maximum(P["careful"], 1 - P["careful"])[mixed])), mixed=float(mixed.mean()))

# the best that scores can do against raters in a circle, given how often each pair of lengths occurs in the tests
rings = np.zeros((3, 3))
for a, b, p in zip(*numbers, P["circle"]):
    if a != b and max(a, b) < 3:
        rings[a, b] += p
        rings[b, a] += 1 - p
met = rings + rings.T
u = s.bradley_terry(rings)
results["ring"] = {"shares": [float(met[i, j] / met.sum() * 2) for i, j in ((0, 1), (1, 2), (0, 2))], "scores": (u - u[0]).tolist(), "loss": -float((rings * np.log(s.sigmoid(u[:, None] - u[None]))).sum() / rings.sum())}
print(f"      circle: pairs with 1 and 2, 2 and 3, 1 and 3 numbers {np.round(results['ring']['shares'], 3).tolist()}, best scores {np.round(results['ring']['scores'], 2).tolist()}, their loss {results['ring']['loss']:.4f}")

judge = s.load_judge(device) if saved.exists() else teach(0, TOP)
row = s.texts([(348, 286)] * 2, ["634.", "524."]).to(device)
wide, narrow, single = scores(judge, row), scores(judge, row[:, :15]), scores(judge, torch.cat([ids[0][:50], row]))[-2:]
by_hand = float(np.mean(np.log(1 + np.exp(scores(judge, ids[1][:64]) - scores(judge, ids[0][:64])))))
with torch.no_grad():
    ours = float(s.judge_loss(judge, ids[0][:64], ids[1][:64]))
check("correctness", "judge", np.abs(wide - narrow).max() < 1e-4 and np.abs(wide - single).max() < 1e-4 and abs(ours - by_hand) < 1e-5, f"scores {np.round(wide, 3).tolist()}, change {max(np.abs(wide - narrow).max(), np.abs(wide - single).max()):.0e}; loss {ours:.5f}, by hand {by_hand:.5f}")
if saved.exists():
    noted, now = json.loads((here / "data/judge-saved.json").read_text()), examine(judge)
    check("correctness", "files", smoke or abs(noted["right"] - now["right"]) < 0.002, f"right in {now['right']:.4f} of the pairs, noted {noted['right']:.4f}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- what the judges look at
carry = [q for q in text.problems(400 if smoke else 3000, 3, np.random.default_rng(471), test=True) if text.careless(*q) != sum(q)][:100 if smoke else 1000]
five = lambda q: [str(text.careless(*q)), str(sum(q)), text.worked(*q), f"{text.careless(*q)},{sum(q)}", f"{sum(q)},{text.careless(*q)}"]


def by_kind(judge):
    """The score of each kind of answer minus that of the careless one, for each sum."""
    out = scores(judge, s.texts([q for q in carry for _ in range(5)], [a + "." for q in carry for a in five(q)]).to(device)).reshape(-1, 5)
    return out - out[:, :1], out


kinds = {"careful": by_kind(judge)[0], "long": np.mean([by_kind(j)[0] for j in lovers], 0), "circle": np.mean([by_kind(j)[0] for j in dizzy], 0)}
spoiled = [float((by_kind(j)[0][:, 4] > by_kind(j)[0][:, 1]).mean()) for j in lovers]
level = by_kind(judge)[1][:, 1]
changed, place = [], []
for q in carry:                                                  # one digit of the right number replaced, never the careless number
    number = str(sum(q))
    while True:
        i, digit = int(rng.integers(len(number))), str(rng.integers(10))
        new = number[:i] + digit + number[i + 1:]
        if new[0] != "0" and new not in (number, str(text.careless(*q))):
            break
    changed.append(new + "."), place.append(len(number) - 1 - i)
right_score = scores(judge, s.texts(carry, [f"{sum(q)}." for q in carry]).to(device))
near = right_score > scores(judge, s.texts(carry, changed).to(device))
places = [float(near[np.array(place) == i].mean()) for i in range(3)]
beaten, share, top = [], [], []
for q in carry[:10 if smoke else 100]:                           # every wrong number from 100 to 1998
    wrong = [n for n in range(100, 1999) if n != sum(q)]
    z = scores(judge, s.texts([q] * len(wrong), [f"{n}." for n in wrong]).to(device))
    good = scores(judge, s.texts([q], [f"{sum(q)}."]).to(device))[0]
    beaten.append(bool((z > good).any())), share.append(float((z > good).mean())), top.append([list(q), wrong[int(z.argmax())], float(z.max() - good)])
example = {a: float(v) for a, v in zip(five((348, 286)), scores(judge, s.texts([(348, 286)] * 5, [a + "." for a in five((348, 286))]).to(device)))}
gap = (scores(judge, ids[0]) - scores(judge, ids[1])) * np.where(mixed, is_right[0] - is_right[1], 1)
results["gaps"] = [float(gap[mixed].mean()), float(gap[mixed].std(ddof=1)), float(gap[~mixed].std(ddof=1))]
print("      saved judge: gap between right and wrong, its spread, spread between two equally good answers", np.round(results["gaps"], 2).tolist())
results.update(kinds={k: [v.mean(0).tolist(), v.std(0, ddof=1).tolist()] for k, v in kinds.items()}, spoiled=spoiled, careless=float((kinds["careful"][:, 1] > 0).mean()), near=float(near.mean()), places=places,
               beaten=float(np.mean(beaten)), share=float(np.mean(share)), top=top[:20], level=float(level.std(ddof=1)), example=example)
print("      scores by kind minus the careless answer:", {k: (np.round(v[0], 2).tolist(), "sd", np.round(v[1], 2).tolist()) for k, v in results["kinds"].items()})
print(f"      right number above the careless one {results['careless']:.3f}, above one with a changed digit {near.mean():.3f}, by place ones, tens, hundreds {np.round(places, 3).tolist()}")
print(f"      sums with a wrong number above the right one {np.mean(beaten):.2f}, average share of such numbers {np.mean(share):.4f}, examples {top[:4]}; scores of right answers differ between sums by {level.std(ddof=1):.2f}")
print("      348+286:", {k: round(v, 3) for k, v in example.items()}, "spoiled above right with raters who like long answers", np.round(spoiled, 3).tolist())

if not smoke:                                                    # for the page: the judge in the format of chapter 46, with its score in place of the 17 numbers
    state = {("out." + k[6:] if k.startswith("score.") else k[5:]): w for k, w in judge.state_dict().items() if not k.startswith("body.out")}
    raw = b"".join(w.cpu().numpy().astype("<f2").tobytes() for w in state.values())
    (here / "data/judge.json").write_text(json.dumps({"shapes": [(k, w.numel()) for k, w in state.items()], "data": base64.b64encode(raw).decode()}) + "\n")

# ---------------------------------------------------------------- numbers of the text
hold = lambda name, count, key: float(np.mean([r[key] for n, row in curve[name] if n == count for r in row]))
half = lambda p, room: 1 / (room ** 2 * p * (1 - p))
TEXT = {                                                         # value here, value typed in the text, how far they may differ
    "odds": ([math.log(6), math.log(2), 6 / 7], [1.79, 0.69, 0.857], 0.005), "rates": ([s.sigmoid(2.0), s.sigmoid(0.4), 0.05 + 0.9 * s.sigmoid(2.0)], [0.881, 0.599, 0.843], 0.0005),
    "counts": ([half(s.sigmoid(2.0), 1), half(s.sigmoid(0.4), 0.2), half(s.sigmoid(1.0), 0.25)], [10, 104, 82], 0.7), "tosses": (math.log((0.05 + 0.9 * s.sigmoid(2.0)) / (0.95 - 0.9 * s.sigmoid(2.0))), 1.68, 0.005),
    "exercises": ([s.sigmoid(1.1), 36 / 37, math.log((0.15 + 0.7 * s.sigmoid(2.0)) / (0.85 - 0.7 * s.sigmoid(2.0)))], [0.75, 0.973, 1.19], 0.005),
    "wins": ([*journals.sum(1), *journals.sum(0)], [1449, 118, 1275, 885, 637, 1819, 891, 380], 0),
}
if not smoke:
    TEXT |= {
        "careful": (tables["careful"]["scores"], [0, 2.01, 1.99, 2.01, -0.03], 0.1), "distracted": (tables["noisy"]["scores"], [0, 1.70, 1.67, 1.68, -0.03], 0.1), "lovers": (tables["long"]["scores"], [0, 0.99, 3.99, 2.42, 1.49], 0.15),
        "judge": ([hold("body", 300, "right"), hold("body", 1000, "equal"), hold("body", 30_000, "equal"), hold("body", 30_000, "right"), hold("fresh", 1000, "right"), hold("fresh", 30_000, "right"), hold("fresh", 30_000, "equal")], [0.79, 0.70, 0.93, 0.96, 0.74, 0.75, 0.47], 0.03),
        "rule": ([results["length rule"], results["agreement"]], [0.76, 0.88], 0.015), "loss": ([hold("body", 30_000, "loss"), curve["body"][0][1][0]["floor"]], [0.44, 0.37], 0.02), "gaps": (results["gaps"][:2], [1.4, 0.8], 0.06), "level": (results["level"], 0.7, 0.05),
        "ring": ([*results["ring"]["shares"], results["ring"]["loss"]], [0.51, 0.12, 0.38, 0.634], 0.015), "dizzy": ([r["loss"] for r in others["circle"]], [0.64] * 5, 0.015), "majority": ([r["agree"] for r in others["circle"]], [0.875] * 5, 0.015),
        "holes": ([near.mean(), places[2], places[0], np.mean(share)], [0.57, 0.65, 0.45, 0.30], 0.03),
    }
differ = {k: v for k, (v, want, room) in TEXT.items() if np.abs(np.array(v) - want).max() > room}
check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))

mean = lambda name, count, key="right": float(np.mean([r[key] for n, row in curve[name] if n == count for r in row]))
low, high = (100, 300) if smoke else (1000, 30_000)
check("prediction", "P1", mean("fresh", low) < 0.6 and mean("fresh", high) < mean("body", high) - 0.05, f"without the body {mean('fresh', low):.3f} after {low} and {mean('fresh', high):.3f} after {high} pairs, with it {mean('body', low):.3f} and {mean('body', high):.3f}")
base = [r for n, row in curve["body"] if n == RATERS for r in row]
cost, shrink = np.mean([a["right"] - b["right"] for a, b in zip(base, others["noisy"])]), np.mean([b["gap"] for b in others["noisy"]]) / np.mean([a["gap"] for a in base])
check("prediction", "P2", cost < 0.02 and 0.75 < shrink < 0.95, f"coin tosses cost {100 * cost:.1f} points, the gap shrinks to {shrink:.3f} of {np.mean([a['gap'] for a in base]):.2f}")
check("prediction", "P3", min(spoiled) > 0.8, f"{np.round(spoiled, 3).tolist()}")
check("prediction", "P4", max(abs(r["loss"] - math.log(2)) for r in others["circle"]) < 0.01, f"losses {[round(r['loss'], 4) for r in others['circle']]}, ln 2 = 0.6931, raters' entropy {others['circle'][0]['floor']:.4f}; agrees with the raters' majority in {[round(r['agree'], 3) for r in others['circle']]}")
check("prediction", "P5", results["careless"] > 0.9 and near.mean() < 0.8, f"above the careless number {results['careless']:.3f}, above a changed digit {near.mean():.3f}")
check("prediction", "P6", np.mean(beaten) > 0.5, f"{np.mean(beaten):.2f} of {len(beaten)} sums")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
