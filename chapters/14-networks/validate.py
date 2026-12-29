"""Checks of chapter 14.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  forward    the network written with NumPy against PyTorch with the same weights, 200 random networks
  linear     two layers without ReLU are one layer, whose matrix is the product
  pieces     a zigzag folded k times has 2^k straight pieces and 2k units, counted on a fine grid
  chain      the example of the text, worked out by hand; with w1 = -0.5 both slopes are 0
  book       example 5.14 of Deisenroth, Faisal and Ong (p. 162) at x = 1, whose slope follows from their equation (5.110)
  graphs     500 random expressions with forks: Value against PyTorch, and against central differences
  adam       Adam written out against torch.optim.Adam, 200 steps; its first move has the length of the step size
  shapes     a (B, 1) prediction minus a (B,) target: the example by hand, and the network ends at the mean of the targets, as the algebra says
  no reset   without zero_grad on w^2 / 2: with step size 1 the weight repeats every 6 steps, with 0.1 the swing never shrinks
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before they were computed. A pilot run with 3 seeds had shown the results for 64 bends, so none is about them
  P1         with 8 inputs, 1024 fixed bends still leave more than 10 % of the variation unexplained
  P2         with a step size of 0.1 instead of 0.01, more than half of the 32 units are dead after 3000 steps (mean of the seeds)
  P3         training on the right half after the left half multiplies the squared error on the left half by at least 10 (median of the seeds)
"""
import json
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
SEEDS, STEPS = (2, 1000) if smoke else (10, 4000)
results = {"seeds": SEEDS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"14-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(14)
tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)

# ---------------------------------------------------------------- the forward pass
gap = 0
for _ in range(200):
    n = int(rng.integers(1, 20))
    w, b, a, c, x = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n), rng.normal(), rng.normal()
    net = s.make_net(1, n, 1).double()
    with torch.no_grad():
        for p, v in zip(net.parameters(), (w[:, None], b, a[None], np.array([c]))):
            p.copy_(torch.tensor(v))
        gap = max(gap, abs(net(torch.tensor([[x]], dtype=torch.float64)).item() - s.forward(x, w, b, a, c)))
check("correctness", "forward", gap < 1e-12, f"largest difference {gap:.0e}")

A, B, x = rng.normal(size=(5, 3)), rng.normal(size=(2, 5)), rng.normal(size=3)
check("correctness", "linear", np.allclose(B @ (A @ x), (B @ A) @ x), f"one matrix of shape {(B @ A).shape}")

fold = lambda x: 2 * s.relu(x) - 4 * s.relu(x - 0.5)
pieces = []
for k in range(1, 11):
    y = np.linspace(0, 1, 2 ** 14 + 1)
    for _ in range(k):
        y = fold(y)
    pieces.append(1 + int(np.count_nonzero(np.diff(np.sign(np.diff(y))))))
check("correctness", "pieces", pieces == [2 ** k for k in range(1, 11)], f"after 1 to 10 folds {pieces}")

# ---------------------------------------------------------------- slopes
V = s.Value


def example(w1):
    x, w1, w2, t = V(2.0), V(w1), V(3.0), V(-1.0)
    error = w2 * (w1 * x).relu() + t
    loss = error * error
    loss.backward()
    return loss.data, w2.grad, w1.grad


check("correctness", "chain", example(0.5) == (4, 4, 24) and example(-0.5) == (1, 0, 0), f"loss and slopes {example(0.5)}, dead unit {example(-0.5)}")

x = V(1.0)
square = x * x
c = square + square.apply(np.exp(square.data), np.exp(square.data))
f = c.apply(c.data ** 0.5, 0.5 / c.data ** 0.5) + c.apply(np.cos(c.data), -np.sin(c.data))
f.backward()
z = 1 + np.e
by_formula = 2 * (0.5 / z ** 0.5 - np.sin(z)) * (1 + np.e)
check("correctness", "book", abs(x.grad - by_formula) < 1e-12 and round(x.grad, 6) == 5.983083, f"f = {f.data:.6f}, slope {x.grad:.6f}")


def program(leaves, moves):
    """Run a random list of operations on Values, tensors or plain numbers."""
    have = list(leaves)
    for kind, i, j in moves:
        p, q = have[i % len(have)], have[j % len(have)]
        have.append(p + q if kind == 0 else p * q if kind == 1 else p.relu() if hasattr(p, "relu") else max(p, 0.0))
    total = have[-1]
    for h in have[-4:-1]:
        total = total + h
    return total


worst_torch = worst_numeric = 0
tested = 0
while tested < 500:
    start = rng.uniform(-1.5, 1.5, 4)
    moves = [(int(rng.integers(3)), int(rng.integers(100)), int(rng.integers(100))) for _ in range(12)]
    leaves = [V(float(v)) for v in start]
    out = program(leaves, moves)
    if not abs(out.data) < 1e3:
        continue
    out.backward()
    mine = np.array([v.grad for v in leaves])
    ts = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in start]
    program(ts, moves).backward()
    theirs = np.array([0.0 if t.grad is None else t.grad.item() for t in ts])
    worst_torch = max(worst_torch, np.abs(mine - theirs).max() / (1 + np.abs(theirs).max()))
    h = 1e-6
    sides = [[(program([float(v) for v in start + d], moves) - program([float(v) for v in start], moves)) / h for d in (e, -e)] for e in h * np.eye(4)]
    smooth = all(abs(p + m) < 1e-3 * (1 + abs(p)) for p, m in sides)       # skip the few points that sit on a bend
    if smooth:
        numeric = np.array([(p - m) / 2 for p, m in sides])
        worst_numeric = max(worst_numeric, np.abs(mine - numeric).max() / (1 + np.abs(numeric).max()))
    tested += 1
check("correctness", "graphs", worst_torch < 1e-12 and worst_numeric < 1e-5, f"largest relative difference {worst_torch:.0e} to PyTorch, {worst_numeric:.0e} to central differences")

# ---------------------------------------------------------------- Adam
torch.manual_seed(1)
one, two = s.make_net(3, 16, 2), s.make_net(3, 16, 2)
two.load_state_dict(one.state_dict())
first = [p.detach().clone() for p in one.parameters()]
ours, theirs = s.Adam(one.parameters(), lr=0.01), torch.optim.Adam(two.parameters(), lr=0.01)
for t in range(200):
    X, Y = torch.randn(8, 3), torch.randn(8, 2)
    for net, opt in ((one, ours), (two, theirs)):
        net.zero_grad()
        ((net(X) - Y) ** 2).mean().backward()
        opt.step()
    if t == 0:
        move = torch.cat([(p - q).abs().flatten() for p, q in zip(one.parameters(), first)])
        slope = torch.cat([p.grad.abs().flatten() for p in one.parameters()])
        lengths = move[slope > 1e-4]
adam_gap = max((p - q).abs().max().item() for p, q in zip(one.parameters(), two.parameters()))
check("correctness", "adam", adam_gap < 1e-4 and (lengths - 0.01).abs().max() < 1e-5, f"largest difference after 200 steps {adam_gap:.0e}; first moves between {lengths.min():.5f} and {lengths.max():.5f}")

# ---------------------------------------------------------------- fitting the curve, inputs from 0 to 1 and from -1 to 1
X, Y = s.curve_data()
alive = lambda net, X: int((net[0](X) > 0).any(0).sum())
curve = {"plain": [], "centred": [], "fast": []}
dead = {"start": [], "slow": [], "fast": []}
peak = []
for k in range(SEEDS):
    for name, inputs, lr in (("plain", X, 0.01), ("centred", 2 * X - 1, 0.01), ("fast", 2 * X - 1, 0.1)):
        torch.manual_seed(k)
        net = s.make_net(1, 32, 1)
        if name == "centred":
            dead["start"].append(32 - alive(net, inputs))
        s.fit(net, inputs, Y, 3000, lr=lr, seed=k)
        curve[name].append(((net(inputs) - Y) ** 2).mean().item())
        if name == "centred":
            peak.append(net(inputs).max().item())
        if name != "plain":
            dead["slow" if name == "centred" else "fast"].append(32 - alive(net, inputs))
xs, ys = np.linspace(0, 1, 512), s.dust(np.linspace(0, 1, 512))
even = float(np.mean((s.fixed_bends(xs, ys, 33) - ys) ** 2))
print(f"      curve, mean squared error, median: {({k: round(float(np.median(v)), 5) for k, v in curve.items()})}, evenly spaced bends {even:.6f}, variance {ys.var():.4f}")
print(f"      dead units of 32, mean: {({k: float(np.mean(v)) for k, v in dead.items()})}")


# ---------------------------------------------------------------- one input or many
def heap(X):
    """High where the mean of the inputs is near a half; scaled so that the heap is equally wide for any number of inputs."""
    return np.exp(-(((X.mean(1) - 0.5) * np.sqrt(X.shape[1])) / 0.15) ** 2)


def random_bends(X, Y, Xt, count, rng):
    """Bends in random directions through random points; the output weights are the exact best ones."""
    W = rng.normal(size=(count, X.shape[1]))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    b = -(W * rng.uniform(-1, 1, (count, X.shape[1]))).sum(1)
    F = lambda Z: np.column_stack([np.ones(len(Z)), Z, s.relu(Z @ W.T + b)])
    return F(Xt) @ np.linalg.lstsq(F(X), Y, rcond=None)[0]


left_over = {}
for d in (1, 2, 4, 8):
    rows = []
    for k in range(SEEDS):
        r = np.random.default_rng([k, d])
        X8, Xt = r.random((8192, d)), r.random((4096, d))
        Y8, Yt = heap(X8), heap(Xt)
        fixed = random_bends(2 * X8 - 1, Y8, 2 * Xt - 1, 64, r)
        torch.manual_seed(k)
        net = s.make_net(d, 64, 1)
        s.fit(net, tensor(2 * X8 - 1), tensor(Y8)[:, None], STEPS, lr=0.005, batch=64, seed=k)
        learned = net(tensor(2 * Xt - 1)).detach().numpy()[:, 0]
        row = [np.mean((p - Yt) ** 2) / Yt.var() for p in (fixed, learned)]
        if d == 8:
            row.append(np.mean((random_bends(2 * X8 - 1, Y8, 2 * Xt - 1, 1024, r) - Yt) ** 2) / Yt.var())
        rows.append(row)
    left_over[d] = np.array(rows)
    print(f"      {d} inputs, unexplained share: {np.round(left_over[d].mean(0), 4)}, standard errors {np.round(left_over[d].std(0, ddof=1) / SEEDS ** 0.5, 4)}", flush=True)

# ---------------------------------------------------------------- mistakes
p, t = torch.tensor([[1.0], [2.0]]), torch.tensor([1.0, 2.0])
by_hand = ((p - t) ** 2).mean().item()
torch.manual_seed(0)
net, flat = s.make_net(1, 32, 1), Y[:, 0]
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for i in range(3000):
    loss = ((net(2 * X - 1) - flat) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
wrong = net(2 * X - 1).detach()[:, 0]
off = (wrong - flat.mean()).abs().max().item()
check("correctness", "shapes", by_hand == 0.5 and off < 0.02 and abs(loss.item() - flat.var(unbiased=False).item()) < 1e-3, f"loss of a perfect prediction {by_hand}; largest distance to the mean {flat.mean():.3f} is {off:.3f}, loss {loss.item():.4f}")


def never_reset(alpha, steps):
    w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    path = [1.0]
    for _ in range(steps):
        (w ** 2 / 2).backward()
        with torch.no_grad():
            w -= alpha * w.grad
        path.append(w.item())
    return np.array(path)


six, slow = never_reset(1.0, 12), never_reset(0.1, 4000)
early, late = np.abs(slow[:200]).max(), np.abs(slow[-200:]).max()
check("correctness", "no reset", np.allclose(six[:7], [1, 0, -1, -1, 0, 1, 1]) and abs(late / early - 1) < 0.01, f"step size 1: {six[:7]}; step size 0.1: largest value {early:.3f} at first and {late:.3f} after 4000 steps")

forget = []
half = X[:, 0] < 0.5
for k in range(SEEDS):
    torch.manual_seed(k)
    net = s.make_net(1, 32, 1)
    untrained = ((net(2 * X[half] - 1) - Y[half]) ** 2).mean().item()
    s.fit(net, 2 * X[half] - 1, Y[half], 2000, seed=k)
    before = ((net(2 * X[half] - 1) - Y[half]) ** 2).mean().item()
    s.fit(net, 2 * X[~half] - 1, Y[~half], 2000, seed=k + 100)
    forget.append((before, ((net(2 * X[half] - 1) - Y[half]) ** 2).mean().item(), ((net(2 * X[~half] - 1) - Y[~half]) ** 2).mean().item(), untrained))
forget = np.array(forget)
print(f"      left half before and after training on the right half, right half: medians {np.median(forget, axis=0)}")

check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
count = lambda *sizes: sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))
want = {"output": 0.2, "weights": [97, 4610], "fork": 7}
fork = V(3.0)
(fork * fork + fork).backward()
real = {"output": round(float(s.forward(0.6, np.ones(3), np.array([0, -0.2, -0.5]), np.array([1.0, -2, 4]), 0)), 6), "weights": [count(1, 32, 1), count(4, 64, 64, 2)], "fork": fork.grad}
if not smoke:                                                    # numbers that need all repetitions
    ordered, typical = np.sort(curve["centred"]), np.sqrt(np.median(forget, axis=0))
    low = np.argsort(curve["centred"])[6:]
    want |= {"good and bad": [0.0004, 0.002, 0.007, 0.016], "peaks of the bad": [0.98, 1.05], "medians": [0.012, 0.002], "even": 0.00005, "8 inputs": [69, 0.1, 44], "dead": [8.1, 10.7, 26.2], "left half": [0.0004, 0.43, 0.24]}
    real |= {"good and bad": [round(float(ordered[i]), d) for i, d in ((0, 4), (5, 3), (6, 3), (9, 3))], "peaks of the bad": [round(min(np.array(peak)[low]), 2), round(max(np.array(peak)[low]), 2)], "medians": [round(float(np.median(curve[k])), 3) for k in ("plain", "centred")],
             "even": round(even, 5), "8 inputs": [round(100 * float(v), d) for v, d in zip(left_over[8].mean(0), (0, 1, 0))], "dead": [round(float(np.mean(dead[k])), 1) for k in ("start", "slow", "fast")], "left half": [round(float(typical[0]), 4), round(float(typical[1]), 2), round(float(typical[3]), 2)]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", left_over[8][:, 2].mean() > 0.1, f"{left_over[8][:, 2].mean():.3f} unexplained, {SEEDS} seeds")
check("prediction", "P2", np.mean(dead["fast"]) > 16, f"{np.mean(dead['fast']):.1f} of 32 dead, {np.mean(dead['slow']):.1f} with the smaller step size")
ratio = np.median(forget[:, 1] / forget[:, 0])
check("prediction", "P3", ratio >= 10, f"factor {ratio:.0f}")
results.update(curve={k: [float(x) for x in v] for k, v in curve.items()}, even=even, dead=dead, left_over={str(k): v.tolist() for k, v in left_over.items()}, forget=forget.tolist())
if not smoke:
    np.savez_compressed(here / "data/figures.npz", x=xs, y=ys, wrong=wrong.numpy(), slow=slow[:200], **{f"left_{d}": v for d, v in left_over.items()})
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
