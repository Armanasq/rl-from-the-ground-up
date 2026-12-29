"""Checks of chapter 46.   python validate.py [--smoke]

The full run takes about 4 minutes with a graphics card. It reads the saved writers of data/ and does not train them; pretrain.py did.

correctness  must pass; compared with answers that scratch.py did not produce
  homework   careless and worked against sums made column by column from the digits as text; the share of right answers against 0.4 + 0.6 x 0.55^2
  attention  the example of the text, worked out by hand, and PyTorch's own scaled_dot_product_attention
  block      a block with the weights copied into torch.nn.TransformerEncoderLayer gives the same numbers
  no peeking changing a later token changes no earlier prediction, and it does if the mask is left out
  cache      token by token with a cache gives the same numbers as all at once, also with questions of different length
  sampling   how often each answer is written against the probability from log_probs, at temperature 1 and 0.5, 200000 answers to one problem
  gradient   the gradient of the loss for the last layer's numbers is probability minus 1 for the chosen token, against numerical derivatives
  floor      the loss of the saved writer on fresh homework is the entropy of the pupils plus the exact distance; an untrained writer has a loss near ln 17
  files      the five files hold 342929 weights each and give the distances that pretrain.py recorded before rounding
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, sampled ones within 1.5 points
prediction   written down on 2026-12-29 before they were computed. Known by then from pretrain.py and pilot runs: the exact shares
             with two to four digits, and that the first writer is right less often at temperature 0. These are reported, not predicted
  P1         on problems of the homework and on held-out ones the distance to the pupils is the same within 0.01 nats, for all five writers
  P2         more copying does not help: from step 3000 to 4000 the share of right answers changes by less than 2 points in all five
  P3         of eight temperatures, 1.25 or 1.5 gives most right answers (the wrong favourite loses more than the arithmetic does), and at 2 fewer than 40 % are right
  P4         without the mask the loss falls below half of the floor, and fewer than 5 % of the written answers are right
  P5         no writer solves more than 1 % of the problems with five digits
"""
import base64
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import exercise
import pretrain
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared
MANY, REPEATS, WRITERS = (300, 5_000, 2) if smoke else (10_000, 200_000, 5)
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"46-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(46)
draw = torch.Generator(device).manual_seed(46)
writer = s.load(0, device)
ask = lambda problems: [s.question(p) for p in problems]

# ---------------------------------------------------------------- the homework
bad = 0
for a, b in [*rng.integers(1, 10_000, (3000, 2)).tolist(), (9, 9), (99, 99), (5, 123), (999, 1)]:
    n = max(len(str(a)), len(str(b)))
    x, y = str(a).zfill(n), str(b).zfill(n)
    columns = [int(i) + int(j) for i, j in zip(x, y)]
    bad += str(s.careless(a, b)) != str(columns[0]) + "".join(str(c)[-1] for c in columns[1:])
    steps = [int(x[:k].ljust(n, "0")) + int(y[:k].ljust(n, "0")) for k in range(1, n + 1)]
    bad += s.worked(a, b) != ",".join(map(str, steps)) or abs(sum(s.pupils(a, b).values()) - 1) > 1e-12
share = {}
for d in (2, 3):
    numbers = range(10 ** (d - 1), 10 ** d)
    plain = np.mean([s.careless(a, b) == a + b for a in numbers for b in numbers[:: 1 if d == 2 else 7]]) if d == 2 or smoke else np.mean([s.careless(a, b) == a + b for a in numbers for b in numbers])
    share[d] = 0.4 + 0.6 * plain
formula = {2: 0.4 + 0.6 * 0.55, 3: 0.4 + 0.6 * 0.55 ** 2}
check("correctness", "homework", bad == 0 and all(abs(share[d] - formula[d]) < (0.01 if smoke else 1e-9) for d in share), f"3004 problems, {bad} differences; share of right answers {share}, by hand {formula}")

# ---------------------------------------------------------------- the transformer
keys, values, query = torch.tensor([[1., 0], [0, 1], [1, 1]]), torch.tensor([[4.], [0], [6]]), torch.tensor([[0., 0], [0, 0], [2, 0]])
seen = s.attention(query, keys, values)
e = math.exp(2 / math.sqrt(2))
hand = [4.0, 2.0, (4 * e + 6 * e) / (2 * e + 1)]                 # place 1 sees itself, place 2 (query 0) takes the mean of 4 and 0
q, k, v = (torch.randn(2, 4, 11, 24, generator=torch.Generator().manual_seed(i)) for i in range(3))
gap = float((s.attention(q, k, v) - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max())
check("correctness", "attention", np.abs(seen[:, 0].numpy() - hand).max() < 1e-6 and gap < 1e-5, f"example {np.round(seen[:, 0].numpy(), 3).tolist()}, by hand {np.round(hand, 3).tolist()}; against PyTorch {gap:.0e}")

block, layer = writer.blocks[1].cpu(), torch.nn.TransformerEncoderLayer(96, 4, 384, dropout=0, activation="relu", batch_first=True, norm_first=True)
pairs = {"self_attn.in_proj_": block.qkv, "self_attn.out_proj.": block.mix, "linear1.": block.up, "linear2.": block.down, "norm1.": block.norm1, "norm2.": block.norm2}
layer.load_state_dict({name + part: getattr(module, part) for name, module in pairs.items() for part in ("weight", "bias")})
x = torch.randn(3, 17, 96, generator=torch.Generator().manual_seed(0))
with torch.no_grad():
    ours = block(x)
    gap = float((ours - layer(x, src_mask=torch.nn.Transformer.generate_square_subsequent_mask(17))).abs().max())
writer.to(device)
check("correctness", "block", gap < 1e-4, f"largest difference {gap:.0e} of numbers up to {float(ours.abs().max()):.0f}")


def open_attention(q, k, v, past=0):                             # the same without the mask
    return (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1) @ v


def moved(model):
    """How much the first ten predictions change when token 12 changes."""
    ids = s.encode(["348+286=524,634."]).to(device)
    other = ids.clone()
    other[0, 12] = 9
    with torch.no_grad():
        return float((model(ids)[0, :12] - model(other)[0, :12]).abs().max())


masked, closed = s.attention, moved(writer)
s.attention = open_attention
opened = moved(writer)
s.attention = masked
check("correctness", "no peeking", closed == 0 and opened > 0.1, f"earlier predictions change by {closed}, without the mask by {opened:.1f}")

mixed = ask([(7, 8), (348, 286), (1234, 5678), (99, 1)])
ids = s.write(writer, mixed, 1.0, draw)
with torch.no_grad():
    whole, cache = writer(ids), [[] for _ in writer.blocks]
    steps = torch.cat([writer(ids[:, :5], cache), *[writer(ids[:, t:t + 1], cache) for t in range(5, s.WIDTH)]], 1)
used = ids != s.PAD
kept = all(text.startswith(q) for text, q in zip(s.decode(ids), mixed))
check("correctness", "cache", float((whole - steps)[used].abs().max()) < 1e-3 and kept, f"largest difference {float((whole - steps)[used].abs().max()):.0e}; questions kept: {kept}")

# ---------------------------------------------------------------- sampling against probabilities
worst, tested = 0, 0
for heat in (1.0, 0.5):
    found = {}
    for _ in range(REPEATS // 5000):
        for text in s.decode(s.write(writer, ["348+286="] * 5000, heat, draw)):
            found[text] = found.get(text, 0) + 1
    texts = [t for t in found if t.endswith(".")]
    rows = s.encode(texts).to(device)
    with torch.no_grad():
        logs = (writer(rows[:, :-1]) / heat).double().log_softmax(-1)              # by hand from the numbers of the last layer
        picked = logs.gather(2, rows[:, 1:, None].clamp(max=16))[..., 0]
        chance = torch.stack([picked[i, 7:len(t) - 1].sum() for i, t in enumerate(texts)]).exp().cpu().numpy()
        if heat == 1:
            same = float((s.log_probs(writer, rows).sum(1).exp().cpu() - torch.tensor(chance)).abs().max())
            table = {t: float(p) for t, p in zip(texts, chance) if t[8:] in s.pupils(348, 286)}
    n = sum(found.values())
    for t, p in zip(texts, chance):
        if n * p > 20:
            worst, tested = max(worst, abs(found[t] / n - p) / math.sqrt(p * (1 - p) / n)), tested + 1
check("correctness", "sampling", worst < 4 and same < 1e-5 and tested >= 8, f"{tested} answers with their frequencies, largest difference {worst:.1f} standard errors")

numbers, chosen = torch.randn(17, dtype=torch.float64, generator=torch.Generator().manual_seed(1)), 5
loss_at = lambda z: float(-(z[chosen] - z.exp().sum().log()))
slope = np.array([(loss_at(numbers + h) - loss_at(numbers - h)) / 2e-5 for h in 1e-5 * torch.eye(17, dtype=torch.float64)])
rule = (numbers.softmax(0) - torch.eye(17)[chosen]).numpy()
leaf = numbers.clone().requires_grad_()
F.cross_entropy(leaf[None], torch.tensor([chosen])).backward()
check("correctness", "gradient", np.abs(slope - rule).max() < 1e-8 and np.abs(leaf.grad.numpy() - rule).max() < 1e-12, f"largest difference {np.abs(slope - rule).max():.0e}")

# ---------------------------------------------------------------- loss, floor and distance
tests = {d: s.problems(MANY, d, np.random.default_rng(700 + d), test=True) for d in (2, 3, 4)}
entropy = np.array([-sum(p * math.log(p) for p in s.pupils(*t).values()) for t in tests[3]])
drawn = [s.question(t) + str(rng.choice(list(z), p=list(z.values()))) for t in tests[3] for z in [s.pupils(*t)]]
rows = s.encode(drawn).to(device)
with torch.no_grad():
    each = -torch.cat([s.log_probs(writer, part).sum(1) for part in rows.split(2000)]).double().cpu().numpy()
    torch.manual_seed(0)
    fresh = s.Writer()
    untrained = float(s.copy_loss(fresh, rows[:200].cpu()))
now = pretrain.exact(writer, tests[3])
own_entropy = np.array([-math.log(s.pupils(*t)[text.split("=")[1]]) for t, text in zip(tests[3], drawn)])
extra = each - own_entropy                                       # its mean is the distance; far less noise than each alone
z = abs(extra.mean() - now["distance"]) / (extra.std(ddof=1) / len(extra) ** 0.5)
length = float(s.own(rows).sum()) / len(rows)
floor = float(entropy.mean())
check("correctness", "floor", z < 4 and abs(untrained - math.log(17)) < 0.15, f"entropy {floor:.4f} nats per answer, {floor / length:.4f} per token; loss minus that {extra.mean():.4f}, exact distance {now['distance']:.4f}, {z:.1f} standard errors; untrained {untrained:.2f}, ln 17 = {math.log(17):.2f}")

record = json.loads((here / "data/pretraining.json").read_text())
writers, count, off = [s.load(i, device) for i in range(WRITERS)], [], 0
for i, model in enumerate(writers):
    count.append(sum(w.numel() for w in model.parameters()))
    for d in (3,) if smoke else (2, 3, 4):
        again = pretrain.exact(model, s.problems(1000, d, np.random.default_rng(4600 + d), test=True))
        off = max(off, abs(again["right"] - record["seeds"][i][-1][str(d)]["right"]))
check("correctness", "files", set(count) == {342929} and off < 0.002, f"weights {set(count)}, the shares of right answers differ by at most {off:.4f} from the recorded ones")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")


# ---------------------------------------------------------------- the five writers
def measure(model, problems, heat=1.0):
    out = []
    for i in range(0, len(problems), 2500):
        part = problems[i:i + 2500]
        out += [(t, a) for t, a in zip(part, s.answers(s.write(model, ask(part), heat, draw)))]
    return out


right = lambda out: float(np.mean([s.is_right(t, a) for t, a in out]))
seen_problems = s.problems(MANY, 3, np.random.default_rng(703))
five = {d: [right(measure(m, tests[d])) for m in writers] for d in tests}
long = s.problems(MANY // 5, 5, np.random.default_rng(705), test=True)
five[5] = [right(measure(m, long)) for m in writers]
exact = {"held out": [pretrain.exact(m, tests[3]) for m in writers], "seen": [pretrain.exact(m, seen_problems) for m in writers]}
spread = {d: [float(np.mean(v)), float(np.std(v, ddof=1))] for d, v in five.items()}
pupils_right = {d: float(np.mean([sum(p for a, p in s.pupils(*t).items() if s.is_right(t, a)) for t in tests[d]])) for d in tests}
print("      right, by digits:", {d: np.round(v, 4).tolist() for d, v in five.items()}, "pupils", {d: round(v, 4) for d, v in pupils_right.items()})
print("      mean and standard deviation over the writers:", {d: np.round(v, 4).tolist() for d, v in spread.items()})
print("      distance:", {k: [round(e["distance"], 4) for e in v] for k, v in exact.items()}, "known answers", [round(e["known"], 4) for e in exact["held out"]])

heats = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4]
warm = [[t, right(measure(writer, tests[3], t))] for t in heats]
print("      right, by temperature:", [[t, round(r, 4)] for t, r in warm])


def kind(problem, answer):
    a, b = problem
    r, w = str(a + b), str(s.careless(a, b))
    return {r: 0, w: 1, s.worked(a, b): 2, f"{w},{r}": 3, f"{r},{w}": 4}.get(answer[:-1], 5) if r != w else {r: 0, s.worked(a, b): 2, f"{r},{r}": 3}.get(answer[:-1], 5)


kinds = [np.bincount([kind(t, a) for t, a in measure(writer, tests[3], h)], minlength=6) / MANY for h in (1, 0, 2)]
theirs = np.zeros(6)
for t in tests[3]:
    for a, p in s.pupils(*t).items():
        theirs[kind(t, a)] += p / MANY
print("      kinds: pupils", np.round(theirs, 3).tolist(), "writer", np.round(kinds[0], 3).tolist(), "at temperature 0", np.round(kinds[1], 3).tolist(), "at 2", np.round(kinds[2], 3).tolist())

# where the writers differ from the pupils: problems with a carry, exact probabilities of the five answers
fives = []
for a, b in tests[3]:
    r, w = str(a + b), str(s.careless(a, b))
    if r != w:
        fives += [f"{a}+{b}={x}." for x in (w, r, s.worked(a, b), f"{w},{r}", f"{r},{w}")]
fives = s.encode(fives).to(device)
with torch.no_grad():
    carry = np.array([torch.cat([s.log_probs(m, part).sum(1).exp() for part in fives.split(5000)]).view(-1, 5).mean(0).tolist() for m in writers])
stops = {"after a careless number": (carry[:, 0] / (carry[:, 0] + carry[:, 3])).tolist(), "after the right number": (carry[:, 1] / (carry[:, 1] + carry[:, 4])).tolist()}
print("      problems with a carry: careless, right, worked, careless then right, right then careless", np.round(carry.mean(0), 3).tolist(), "share that stops", {k: np.round(v, 3).tolist() for k, v in stops.items()})

# ---------------------------------------------------------------- without the mask
s.attention = open_attention
start = time.time()
blind, log, _ = pretrain.run(0, steps=60 if smoke else 1500, texts=2_000 if smoke else 100_000, device=device, every=60 if smoke else 250)
with torch.no_grad():
    leak = float(s.copy_loss(blind, rows[:2000]))
leak_right = right(measure(blind, tests[3][:2000]))
leak_text = s.answers(s.write(blind, ["348+286="], 0))[0]
s.attention = masked
print(f"      without the mask: loss {leak:.4f} per token, floor {floor / length:.4f}, right when writing {leak_right:.4f}; {time.time() - start:.0f} s")

if not smoke:
    names = [(name, w.numel()) for name, w in writer.state_dict().items()]
    raw = b"".join(w.cpu().numpy().astype("<f2").tobytes() for w in writer.state_dict().values())
    (here / "data/writer.json").write_text(json.dumps({"shapes": names, "data": base64.b64encode(raw).decode()}) + "\n")
    with torch.no_grad():
        proof = writer(s.encode(["348+286=500,620,634."]).to(device))[0, 7].tolist()
    (here / "data/text.json").write_text(json.dumps({"shares": np.round(theirs, 4).tolist(), "temperature": [[t, round(r, 4)] for t, r in warm], "test": proof}) + "\n")
halves = [[0.0, 0.0], *[np.mean([[-sum(p * math.log(p) for p in z.values()), sum(p * len(a) for a, p in z.items())] for t in s.problems(300 if smoke else 5000, d, np.random.default_rng(710 + d)) for z in [s.pupils(*t)]], 0) for d in s.SHARES]]
whole_floor = sum(share * halves[d][0] for d, share in s.SHARES.items()) / sum(share * halves[d][1] for d, share in s.SHARES.items())
print(f"      lowest loss per token for the whole homework {whole_floor:.4f}; last loss in pretraining {[round(seed[-1]['loss'], 4) for seed in record['seeds']]}")
results["floor all"] = whole_floor
results.update(five=five, spread=spread, pupils=pupils_right, exact=exact, temperature=warm, kinds=[k.tolist() for k in kinds], theirs=theirs.tolist(), floor=[floor, floor / length, length], untrained=untrained,
               leak=[leak, leak_right, leak_text], carry=carry.tolist(), stops=stops, example={k[8:]: v for k, v in table.items()})
print("      348+286:", {k[8:]: round(v, 3) for k, v in table.items()}, "written without the mask:", leak_text, "tokens per answer", round(length, 2))

# ---------------------------------------------------------------- numbers of the text
tree = s.pupils(348, 286)
first = {c: sum(p for a, p in tree.items() if a.startswith(c)) for c in ("5", "6", "52", "50", "524", "524.", "524,")}
want = {"tree": [0.75, 0.25, 0.8, 0.2, 0.833, 0.167], "softmax": [0.665, 0.245, 0.09], "cold": [0.867, 0.117, 0.016], "hot": [0.506, 0.307, 0.186], "nats": 1.376, "weights": [0.446, 0.108, 0.446], "mix": 4.46, "formula": [0.73, 0.5815], "ln17": 2.83}
soft = lambda heat: np.round(torch.tensor([2., 1, 0]).div(heat).softmax(0).tolist(), 3).tolist()
real = {"tree": [round(first["5"], 3), round(first["6"], 3), round(first["52"] / first["5"], 3), round(first["50"] / first["5"], 3), round(first["524."] / first["524"], 3), round(first["524,"] / first["524"], 3)], "softmax": soft(1), "cold": soft(0.5), "hot": soft(2),
        "nats": round(-sum(p * math.log(p) for p in tree.values()), 3), "weights": np.round([e / (2 * e + 1), 1 / (2 * e + 1), e / (2 * e + 1)], 3).tolist(), "mix": round(hand[2], 2), "formula": [round(formula[2], 4), round(formula[3], 4)], "ln17": round(math.log(17), 2)}
differ = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
near = {}
if not smoke:                                                    # sampled numbers may move with the machine: 1.5 points, about 3 standard errors
    near = {"two": ([0.7492, 0.7347, 0.736, 0.75, 0.736], five[2]), "three": ([0.598, 0.6, 0.596, 0.598, 0.601], five[3]), "four": ([0.04, 0.438, 0.434, 0.43, 0.035], five[4]), "pupils": ([0.736, 0.582, 0.502], list(pupils_right.values())),
            "temperature": ([0.304, 0.431, 0.594, 0.64, 0.636, 0.569, 0.222, 0.058], [dict(map(tuple, warm))[h] for h in (0, 0.5, 1, 1.25, 1.5, 2, 3, 4)]), "strange": ([0.21], [kinds[2][5]]), "stops": ([0.81, 0.65], [np.mean(v) for v in stops.values()]),
            "copies": ([0.996, 0.999], [min(e["known"] for e in exact["held out"]), max(e["known"] for e in exact["held out"])]), "floor": ([1.23 / 10, 0.18], [floor / 10, floor / length]), "distance": ([0.013, 0.013], [exact[k][0]["distance"] for k in exact])}
    differ |= {k: (np.round(b, 3).tolist(), a) for k, (a, b) in near.items() if np.abs(np.array(a) - b).max() > 0.015}
check("correctness", "text", not differ, str(differ or f"{len(want) + len(near)} entries agree"))

late = [[seed[-1]["3"]["right"], min(seed, key=lambda r: abs(r["step"] - 3000))["3"]["right"]] for seed in record["seeds"]]
gaps = [a["distance"] - b["distance"] for a, b in zip(exact["held out"], exact["seen"])]
warm = warm[:8]
best = max(warm, key=lambda x: x[1])
check("prediction", "P1", max(map(abs, gaps)) < 0.01, f"held out minus seen {np.round(gaps, 4).tolist()}")
check("prediction", "P2", all(abs(a - b) < 0.02 for a, b in late), f"changes {[round(a - b, 4) for a, b in late]}")
check("prediction", "P3", best[0] in (1.25, 1.5) and warm[-1][1] < 0.4, f"best {best}, at 2 {warm[-1][1]:.3f}")
check("prediction", "P4", leak < 0.5 * floor / length and leak_right < 0.05, f"loss {leak:.3f} against a floor of {floor / length:.3f}; {leak_right:.3f} right")
check("prediction", "P5", max(five[5]) <= 0.01, f"{np.round(five[5], 4).tolist()}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
