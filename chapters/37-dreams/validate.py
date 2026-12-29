"""Checks of chapter 37.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  world      random moves in the shaft against the exact average; the best catch by backwards induction; a planner with the rules, which sees pictures only,
             reaches it; an upper limit for robots without a memory, over all maps of the tray behind the board
  bound      evidence, bound, painting and price for the light under the door against hand calculations; the gap is the divergence from Bayes' rule;
             what a note loses that knows the first of two evenings only
  paths      a tiny world model, whose evidence is added up over all 27 series of notes: the bound, its gap, and the loss of the program
  layers     networks of two robots side by side against PyTorch's own, with slopes; the memory computed number by number
  draw       slope of a drawn note against differences of the exact mean; shares of 200000 draws; the price against torch.distributions
  returns    the lambda-returns against the weighted sum of all n-step returns
  solutions  the printed solutions pass exercise.py, whose expected numbers are worked out by hand
  floor      no trained model surprises itself less than the entropy of the shaft allows
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before the full run. Pilots with five other robots had shown the direction of P1, P3, P4 and P5. After 650 runs they caught
             2.51 (dreams, scatter 0.41), 2.42 (replay, scatter 1.05, one robot at 0.56) and 0.87 (new runs, scatter 0.28), and 2.84 (free runs, after 450)
  P1         a single note: with squared errors the ball is found in less than 30 % of the pictures, with the surprise in more than 90 %, and with drawn notes
             in less than 80 %
  P2         behind the board a reader finds the ball in trained states at least 20 points more often than in untrained ones, in both rows
  P3         after 650 runs dreams catch at least one ball more than the same actor-critic with new runs (differences above 0.45 can be seen)
  P4         replay and dreams differ by less than 2 standard errors (because of the scatter of replay only differences above 1.0 could be seen)
  P5         free real runs in place of dreams are better by more than 2 standard errors: the errors of the model cost something (differences above 0.4 can be seen)
  P6         the model promises its actor more than the actor gets, by more than 2 standard errors
  P7         at least half of the dreamers catch more than any robot without a memory can
"""
import itertools
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import exercise
import scratch as s
import solutions

W = s.SIZE
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
ROBOTS, ROUNDS, TESTS, ALONE = (2, 3, 100, 20) if smoke else (10, 60, 1000, 2400)
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"37-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


mean_se = lambda x: [float(np.mean(x)), float(np.std(x, ddof=1) / len(x) ** 0.5)]


# ================================================================ the exact shaft, written without scratch.py
def fall(x, d):
    """One row further down, with a bounce at the walls."""
    if not 0 <= x + d < W:
        d = -d
    return x + d, d


def path(x, d):
    out = [x]
    for _ in range(W - 1):
        x, d = fall(x, d)
        out.append(x)
    return out


near = lambda c: sorted({min(W - 1, max(0, c + a)) for a in (-1, 0, 1)})


def most(balls):
    """The most balls that can be caught, for each column of the tray, by working backwards. The drift is unknown in the first picture."""
    after = np.zeros(W)
    for k in range(balls):
        end = np.array([max(after[c2] for c2 in near(c)) for c in range(W)])          # the move after the landing

        def later(row, x, d, c):
            if row == W - 1:
                return (x == c) + end[c]
            nx, nd = fall(x, d)
            return max(later(row + 1, nx, nd, c2) for c2 in near(c))

        first = [[max(np.mean([later(1, *fall(x, d), c2) for d in (-1, 0, 1)]) for c2 in near(c)) for x in range(W)] for c in range(W)]
        after = np.mean(first, 1)
    return after


def by_chance():
    """The average catch of random moves: the tray as a chain, and where the ball lands."""
    M = np.zeros((W, W))
    for c in range(W):
        for a in (-1, 0, 1):
            M[c, min(W - 1, max(0, c + a))] += 1 / 3
    land = np.bincount([path(x, d)[-1] for x in range(W) for d in (-1, 0, 1)], minlength=W) / (3 * W)
    tray, total = np.full(W, 1 / W), 0
    for k in range(s.BALLS):
        tray = tray @ np.linalg.matrix_power(M, W - 1)
        total += tray @ land
        tray = tray @ M
    return total


def news():
    """How much each picture of a ball can surprise somebody who knows the rules, in nats. One entry for each row."""
    second = 0
    for x in range(W):
        p = np.bincount([fall(x, d)[0] for d in (-1, 0, 1)], minlength=W) / 3
        second -= (p[p > 0] * np.log(p[p > 0])).sum() / W
    return np.array([np.log(W), second] + [0.0] * (W - 2))


def true_plan():
    """The best move for every situation, from the rules: first[k][x][tray] in row 0, later[k][row][x][drift][tray] below, end[k][tray] after the landing."""
    after, first, later, end = np.zeros(W), {}, {}, {}
    for k in range(s.BALLS):                                       # k balls follow after this one
        pick = lambda value, c: max(near(c), key=lambda c2: (value(c2), -abs(c2 - c)))
        end[k] = [pick(lambda c2: after[c2], c) for c in range(W)]
        V = {(W - 1, x, d, c): (x == c) + after[end[k][c]] for x in range(W) for d in (-1, 0, 1) for c in range(W)}
        for row in range(W - 2, 0, -1):
            for x, d, c in itertools.product(range(W), (-1, 0, 1), range(W)):
                below = lambda c2: V[(row + 1, *fall(x, d), c2)]
                later[k, row, x, d, c] = pick(below, c)
                V[row, x, d, c] = below(later[k, row, x, d, c])
        guess = lambda x, c2: np.mean([V[(1, *fall(x, d), c2)] for d in (-1, 0, 1)])
        for x, c in itertools.product(range(W), range(W)):
            first[k, x, c] = pick(lambda c2: guess(x, c2), c)
        after = np.array([np.mean([guess(x, first[k, x, c]) for x in range(W)]) for c in range(W)])
    return first, later, end


def play_true_plan(runs, rng):
    """The planner sees the camera only: the ball in the first two pictures of each fall, and the tray."""
    first, later, end = true_plan()
    world, caught = s.Shaft((1, runs), rng), np.zeros(runs)
    for t in range(s.MOVES - 1):
        k, row, image = s.BALLS - 1 - t // W, t % W, world.picture().reshape(runs, W, W)
        tray = image[:, -1].argmax(1) if row < W - 1 else tray + move
        if row == 0:
            ball = image[:, 0].argmax(1)
            goal = [first[k, x, c] for x, c in zip(ball, tray)]
        elif row < W - 1:
            if row == 1:
                ball, drift = image[:, 1].argmax(1), image[:, 1].argmax(1) - ball
            else:
                ball, drift = np.array([fall(x, d) for x, d in zip(ball, drift)]).T
            goal = [later[k, row, x, d, c] for x, d, c in zip(ball, drift, tray)]
        else:
            goal = [end[k][c] for c in tray]
        move = np.array(goal) - tray
        caught += world.step(move[None] + 1)[0]
    return caught


def without_memory():
    """At most this much can be caught by a robot whose move depends on the present picture alone.

    Behind the board such a robot sees only its tray, so its moves there are a fixed map of the columns. We try all maps. In the
    second row we even tell the robot the drift, so the result is an upper limit."""
    best = 0
    for m in itertools.product(*[near(c) for c in range(W)]):
        after = np.zeros(W)
        for _ in range(s.BALLS):
            end = [max(after[n] for n in near(c)) for c in range(W)]
            low = lambda x, d, c1: max((m[m[c2]] == path(x, d)[-1]) + end[m[m[c2]]] for c2 in near(c1))
            after = np.array([np.mean([max(np.mean([low(x, d, c1) for d in (-1, 0, 1)]) for c1 in near(c)) for x in range(W)]) for c in range(W)])
        best = max(best, after.mean())
    return best


# ================================================================ the long experiments
greedy = lambda actor: lambda x: 1e4 * actor(x)                    # always the move that the actor likes best


def score(model, actor, runs, seed):
    """Caught balls in real runs, for each robot."""
    return s.play(model, greedy(actor), runs, np.random.default_rng(seed))[2].sum(0).mean(1).numpy()


def promise(model, actor, runs):
    """What the model says that the same actor will catch in a run, dreamt from the first picture on."""
    state = model.dream(model.begin(runs), torch.ones(model.robots, runs, dtype=torch.long))
    return s.imagine(model, greedy(actor), state, s.MOVES - 1)[2].sum(0).mean(1).numpy()


def learn(practice):
    """One group of robots. Returns its curve, the final test and the weights."""
    start, curve = time.process_time(), []

    def watcher(n, model, actor, critic, record):
        if (n + 1) % (1 if smoke else 5) == 0:
            state = torch.random.get_rng_state()                    # looking must not change the run
            curve.append([record[0].shape[2], score(model, actor, 200, 5).tolist(), promise(model, actor, 200).tolist()])
            torch.random.set_rng_state(state)

    seed = ["dreams", "new runs", "free runs", "replay"].index(practice) + 11
    model, actor, _, record = s.dreamer(ROBOTS, ROUNDS, seed, practice=practice, watcher=watcher)
    seconds = time.process_time() - start
    out = {"curve": curve, "final": score(model, actor, TESTS, 6).tolist(), "seconds": seconds, "steps": record[0].shape[2] * (s.MOVES - 1)}
    if practice == "dreams":
        out |= {"model": model.state_dict(), "actor": actor.state_dict()}
    return out


def alone(_):
    curve, start = [], time.process_time()

    def watcher(n, model, actor):
        if (n + 1) % (ALONE // 12 or 1) == 0:
            curve.append([16 * (n + 1), score(model, actor, 200, 5).tolist()])

    model, actor = s.without_a_model(ROBOTS, ALONE, 15, watcher=watcher)
    return {"curve": curve, "final": score(model, actor, TESTS, 6).tolist(), "seconds": time.process_time() - start}


def notes(kind):
    """One row of five pixels with a ball, one note out of eight, no time. Is the ball kept?

    "squares" and "surprise" add up all eight notes, so that the slope is exact. "drawn" has the surprise too, but draws the note as the world model does."""
    torch.manual_seed(3)
    model, eye = s.WorldModel(ROBOTS, memory=1, groups=1, classes=8), torch.eye(W)                 # we use its rule for the chances only
    look, paint = s.layers(ROBOTS, W, 8), s.layers(ROBOTS, 8, W)
    step = torch.optim.Adam([*look.parameters(), *paint.parameters()], lr=1e-2)
    even = model.chances(torch.zeros(ROBOTS, 1, 8))

    def away(y, x):
        return ((y - x) ** 2).sum(-1) / 2 if kind == "squares" else F.binary_cross_entropy_with_logits(y, x, reduction="none").sum(-1)

    for k in range(50 if smoke else 4000):
        x = eye[torch.randint(W, (ROBOTS, 64))]
        q = model.chances(look(x))
        if kind == "drawn":
            missed = away(paint(s.draw(q)), x)
        else:
            every = paint(torch.eye(8).expand(ROBOTS, 8, 8))[:, None].expand(-1, 64, -1, -1)
            missed = (q[:, :, 0].exp() * away(every, x[:, :, None].expand(every.shape))).sum(-1)
        s.take_step(step, (missed + s.kl(q, even)).mean())
    ball = torch.randint(W, (ROBOTS, 1000))
    with torch.no_grad():
        q = model.chances(look(eye[ball]))
        right = paint(s.draw(q)).argmax(-1) == ball
    return {"ball": right.float().mean(1).tolist(), "price": s.kl(q, even).mean(1).tolist()}


# ================================================================ looking into the trained models
def recorded(model, actor, runs, seed):
    """Real runs, with the states of the model and with what the robot cannot see: ball, drift, tray."""
    rng = np.random.default_rng(seed)
    world, state = s.Shaft((model.robots, runs), rng), model.begin(runs)
    action, seen = torch.ones(model.robots, runs, dtype=torch.long), []
    with torch.no_grad():
        for _ in range(s.MOVES):
            picture = torch.from_numpy(world.picture())
            state, posterior = model.observe(state, action, picture)
            seen.append((torch.cat(state, -1), picture, action, *(torch.from_numpy(np.array(v)) for v in (world.ball, world.drift, world.tray))))
            action = s.choose(actor, seen[-1][0])
            world.step(action.numpy())
    return [torch.stack(v) for v in zip(*seen)]


def probe(x, y, new_x, new_y, classes, steps):
    """A straight-line classifier for each robot. The share of new rows that it gets right."""
    reader = s.Linear(len(x), x.shape[-1], classes)
    step = torch.optim.Adam(reader.parameters(), lr=0.03)
    for _ in range(steps):
        s.take_step(step, F.cross_entropy(reader(x).flatten(0, 1), y.flatten()))
    with torch.no_grad():
        return (reader(new_x).argmax(-1) == new_y).float().mean(1).numpy()


def look_inside(model, actor, runs):
    torch.manual_seed(4)
    out, first = {}, s.play(model, actor, runs, np.random.default_rng(21))[:3]
    with torch.no_grad():
        states, picture, reward, price = s.model_loss(model, *first)
    rows = lambda v: v.mean(2).numpy()                              # (steps, robots)
    out["loss"] = {"picture": rows(picture).sum(0).tolist(), "reward": rows(reward).sum(0).tolist(), "price": rows(price).sum(0).tolist()}
    out["price by row"] = rows(price)[W:].reshape(s.BALLS - 1, W, -1).mean(0).tolist()          # balls 2 and 3
    out["picture by row"] = rows(picture)[W:].reshape(s.BALLS - 1, W, -1).mean(0).tolist()

    a, b = recorded(model, actor, 2 * runs, 22), recorded(model, actor, runs, 23)
    blank = s.WorldModel(model.robots)                              # the same networks before training, on the same pictures
    with torch.no_grad():
        plain = [s.watch(blank, v[1], v[2])[0] for v in (a, b)]
    steps = 20 if smoke else 300
    for name, k, classes, shift in (("ball", 3, W, 0), ("drift", 4, 3, 1)):
        out[name] = {kind: [probe(x[W + r], a[k][W + r] + shift, y[W + r], b[k][W + r] + shift, classes, steps).tolist() for r in range(W)]
                     for kind, x, y in (("trained", a[0], b[0]), ("untrained", *plain))}

    state = b[0][W + 1].split([model.memory, model.note], -1)       # eyes open until the second picture of ball 2, then closed
    with torch.no_grad():
        for t in range(W + 2, 2 * W):
            state = model.dream(state, b[2][t])
        full = torch.cat(state, -1)
        bottom, pay = model.paint(full).unflatten(-1, (W, W))[:, :, -1], torch.sigmoid(model.pay(full))[..., 0]
    ball, tray = b[3][2 * W - 1], b[5][2 * W - 1]
    apart = ball != tray
    other = bottom.scatter(-1, tray[..., None], -1e9).argmax(-1)    # the brightest pixel that is not the tray
    out["landing"] = [(other == ball)[i][apart[i]].float().mean().item() for i in range(model.robots)]
    out["tray"] = [(bottom.gather(-1, tray[..., None]) > 0)[i].float().mean().item() for i in range(model.robots)]
    out["pay"] = [((pay > 0.5) == (ball == tray))[i].float().mean().item() for i in range(model.robots)]

    with torch.no_grad():                                           # where do dreamt balls begin?
        s0 = model.dream(model.begin(4 * runs), torch.ones(model.robots, 4 * runs, dtype=torch.long))
        dreamt = s.imagine(model, actor, s0, W)[0][W]
        top = torch.sigmoid(model.paint(dreamt)).unflatten(-1, (W, W))[:, :, 0]
    out["one ball"] = [((top > 0.5).sum(-1) == 1)[i].float().mean().item() for i in range(model.robots)]
    out["columns"] = [np.bincount(top[i].argmax(-1).numpy(), minlength=W).tolist() for i in range(model.robots)]
    return out


pool = Pool(2)                                                     # before any training in this process, and idle until the checks are done

# ================================================================ correctness
rng = np.random.default_rng(0)
world, caught = s.Shaft((1, 200_000), rng), 0
for _ in range(s.MOVES - 1):
    caught = caught + world.step(rng.integers(3, size=(1, 200_000)))
random_catch, reactive, planned = by_chance(), without_memory(), play_true_plan(200 if smoke else 5000, rng)
off = abs(caught.mean() - random_catch) / (caught.std() / 200_000 ** 0.5)
least = np.log(W) + s.BALLS * news().sum()
check("correctness", "world", off < 4 and np.allclose(most(s.BALLS), s.BALLS) and planned.min() == s.BALLS,
      f"random moves catch {caught.mean():.4f}, computed {random_catch:.4f}; backwards induction gives {most(s.BALLS).min():.3f}, its plan catches {planned.mean():.3f} of 3; without memory at most {reactive:.3f}")

prior, light = np.array([0.2, 0.8]), np.array([0.9, 0.3])          # somebody at home or nobody, and the chance of light
q = np.array([0.5, 0.5])
lamp = [np.log(0.42), s.bound(prior, light, q), (q * np.log(light)).sum(), (q * np.log(q / prior)).sum(), (q * np.log(q / np.array([3 / 7, 4 / 7]))).sum()]
tops = [max(np.linspace(0, 1, 7001), key=lambda v: s.bound(prior, light, np.array([v, 1 - v]))), s.bound(prior, light, np.array([3 / 7, 4 / 7]))]
twice = prior @ light ** 2                                         # light on two evenings: a note after the first cannot know the second
early, late = np.array([3 / 7, 4 / 7]), prior * light ** 2 / twice
lost = np.log(twice) - s.bound(prior, light ** 2, early)
by_hand = [-0.8675, -0.8778, -0.6547, 0.2231, 0.0103]              # worked out with a pocket calculator
check("correctness", "bound", np.abs(np.array(lamp) - by_hand).max() < 6e-5 and abs(lamp[0] - lamp[1] - lamp[4]) < 1e-12 and abs(tops[0] - 3 / 7) < 2e-4 and abs(tops[1] - lamp[0]) < 1e-12
      and abs(lost - (early * np.log(early / late)).sum()) < 1e-12, f"evidence, bound, painting, price, gap {np.round(lamp, 4).tolist()}; best q {tops[0]:.4f}; two evenings: {lost:.4f} lost by a note that knows the first only")

torch.manual_seed(1)
tiny = s.WorldModel(1, pixels=2, memory=3, groups=1, classes=3)    # small enough to add up all 27 series of three notes
with torch.no_grad():
    for w in tiny.parameters():
        w.mul_(3)
    pictures, moves, zero = torch.tensor([[1.0, 0], [0, 1], [1, 1]])[:, None, None], torch.tensor([1, 0, 2])[:, None, None], torch.zeros(3, 1, 1)
    evidence, inside, apart = 0, 0, []
    for path_ in itertools.product(range(3), repeat=3):
        state, joint, chosen = tiny.begin(1), 0, 0
        for x, a, z in zip(pictures, moves, path_):
            h = tiny.remember(state, a)
            expected, seen = torch.softmax(tiny.guess(h), -1) * 0.99 + 0.01 / 3, torch.softmax(tiny.look(torch.cat([h, x], -1)), -1) * 0.99 + 0.01 / 3
            state = h, torch.eye(3)[z][None, None]
            full = torch.cat(state, -1)
            pixels, paid = torch.sigmoid(tiny.paint(full)), torch.sigmoid(tiny.pay(full))
            joint += float(expected[0, 0, z].log() + torch.where(x > 0, pixels, 1 - pixels).log().sum() + (1 - paid).log().sum())
            chosen += float(seen[0, 0, z].log())
        evidence += np.exp(joint)
        apart.append((np.exp(chosen), joint, chosen))
    inside = sum(p * (j - c) for p, j, c in apart)
    gap = sum(p * (c - (j - np.log(evidence))) for p, j, c in apart)
    many = 20_000
    draws = -sum(s.model_loss(tiny, pictures.expand(3, 1, many, 2), moves.expand(3, 1, many), zero.expand(3, 1, many))[1:]).sum(0)[0]
error = (draws.mean().item() - inside) / (draws.std().item() / many ** 0.5)
check("correctness", "paths", abs(sum(p for p, *_ in apart) - 1) < 1e-5 and abs(np.log(evidence) - inside - gap) < 1e-6 and gap > 0 and abs(error) < 4,
      f"evidence of three pictures {np.log(evidence):.4f}, bound {inside:.4f}, gap {gap:.4f}; model_loss gives {draws.mean():.4f}, {error:.1f} standard errors away")

side = s.layers(2, 5, 4)
x, off = torch.randn(2, 6, 5), []
out = side(x)
out.pow(2).sum().backward()
for m in range(2):
    single = torch.nn.Sequential(torch.nn.Linear(5, 64), torch.nn.SiLU(), torch.nn.Linear(64, 4))
    with torch.no_grad():
        for i in (0, 2):
            single[i].weight.copy_(side[i].W[m].T)
            single[i].bias.copy_(side[i].b[m, 0])
    single(x[m]).pow(2).sum().backward()
    off += [(single(x[m]) - out[m]).abs().max().item(), (single[0].weight.grad.T - side[0].W.grad[m]).abs().max().item()]
with torch.no_grad():                                               # the memory, one number after the other
    h, z, a = torch.randn(1, 1, 3), torch.randn(1, 1, 3), torch.tensor([[2]])
    (H,), (Z,), A = h[0].tolist(), z[0].tolist(), [0, 0, 1]
    G, g, P, p = tiny.gates.W[0].tolist(), tiny.gates.b[0, 0].tolist(), tiny.proposal.W[0].tolist(), tiny.proposal.b[0, 0].tolist()
    new = []
    sig = lambda v: 1 / (1 + math.exp(-v))
    gate = [sig(g[j] + sum(v * G[i][j] for i, v in enumerate(H + Z + A))) for j in range(6)]
    for j in range(3):
        fresh = math.tanh(p[j] + sum(v * P[i][j] for i, v in enumerate([gate[i] * H[i] for i in range(3)] + Z + A)))
        new.append(gate[3 + j] * H[j] + (1 - gate[3 + j]) * fresh)
    off.append(np.abs(tiny.remember((h, z), a)[0, 0].numpy() - new).max())
check("correctness", "layers", max(off) < 1e-4, f"two robots side by side against PyTorch's own layers, and the memory number by number: largest difference {max(off):.0e}")

numbers = torch.randn(1, 1, 8, dtype=torch.float64, requires_grad=True)
two = s.WorldModel(1, memory=1, groups=2, classes=4)
worth = torch.randn(8, dtype=torch.float64)
mean_worth = lambda v: (two.chances(v).exp().flatten() * worth).sum()
(s.draw(two.chances(numbers)) * worth).sum().backward()
steps = torch.eye(8, dtype=torch.float64) * 1e-5
slope = torch.stack([(mean_worth(numbers + d) - mean_worth(numbers - d)) / 2e-5 for d in steps]).detach()
share = s.draw(two.chances(numbers.detach().expand(1, 200_000, 8))).mean(1)
a, b = two.chances(torch.randn(3, 5, 8)), two.chances(torch.randn(3, 5, 8))
C = torch.distributions.Categorical
theirs = torch.distributions.kl_divergence(C(logits=a), C(logits=b)).sum(-1)
off = [(numbers.grad[0, 0] - slope).abs().max().item(), (share - two.chances(numbers).exp().flatten()).abs().max().item(), (s.kl(a, b) - theirs).abs().max().item()]
check("correctness", "draw", off[0] < 1e-8 and off[1] < 0.005 and off[2] < 1e-5, f"slope of a draw against differences of the mean {off[0]:.0e}, shares of 200000 draws {off[1]:.4f}, price against PyTorch {off[2]:.0e}")

rewards, values = torch.randn(6, 2, 3, dtype=torch.float64), torch.randn(7, 2, 3, dtype=torch.float64)
g, lam, direct = 0.9, 0.7, torch.zeros(6, 2, 3, dtype=torch.float64)
for t in range(6):                                                 # the definition of chapter 12: a weighted sum of all n-step returns
    n_step = lambda n: sum(g ** k * rewards[t + k] for k in range(n)) + g ** n * values[t + n]
    direct[t] = sum((1 - lam) * lam ** (n - 1) * n_step(n) for n in range(1, 6 - t)) + lam ** (5 - t) * n_step(6 - t)
off = (s.mixed_returns(rewards, values, g, lam) - direct).abs().max().item()
check("correctness", "returns", off < 1e-12, f"largest difference to the sum over all n-step returns {off:.0e}")
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems, f"problems found: {problems}")

# ================================================================ the results of the experiments
jobs = {name: pool.apply_async(learn, (name,)) for name in ("free runs", "dreams")} | {"alone": pool.apply_async(alone, (0,))}
jobs |= {name: pool.apply_async(learn, (name,)) for name in ("replay", "new runs")}
jobs |= {kind: pool.apply_async(notes, (kind,)) for kind in ("squares", "surprise", "drawn")}
for kind in ("squares", "surprise", "drawn"):
    results[kind] = jobs[kind].get()
    print(f"      note with {kind}: ball right {np.round(results[kind]['ball'], 2).tolist()}, price {np.round(results[kind]['price'], 2).tolist()}", flush=True)
groups = {name: jobs[name].get() for name in ("dreams", "replay", "free runs", "new runs", "alone")}
model, actor = s.WorldModel(ROBOTS), s.layers(ROBOTS, 96, 3)
model.load_state_dict(groups["dreams"].pop("model"))
actor.load_state_dict(groups["dreams"].pop("actor"))
results |= {"groups": groups, "reactive": reactive, "news": news().tolist(), "least": least}
for name, x in groups.items():
    print(f"      {name}: caught {np.round(mean_se(x['final']), 2).tolist()}, {np.round(x['final'], 2).tolist()}, {x['seconds']:.0f} s;  curve", [(c[0], round(float(np.mean(c[1])), 2)) for c in x["curve"]], flush=True)
inside = results["inside"] = look_inside(model, actor, 100 if smoke else 500)
total = sum(np.array(v) for v in inside["loss"].values())
check("correctness", "floor", total.min() > least, f"no model may surprise itself less than {least:.3f} nats per run; the {ROBOTS} models have {total.min():.2f} to {total.max():.2f}")
for name, v in inside.items():
    print("      ", name, {k: np.round(np.mean(x, -1), 2).tolist() for k, x in v.items()} if isinstance(v, dict) else np.round(np.mean(v, 0 if name == "columns" else -1), 3).tolist())

# ---------------------------------------------------------------- one robot for the browser and the film, the one in the middle
middle = int(np.argsort(groups["dreams"]["final"])[ROBOTS // 2])
alone_, his = s.WorldModel(1), s.layers(1, 96, 3)
for one, many in ((alone_, model), (his, actor)):
    one.load_state_dict({k: v[[middle]] for k, v in many.state_dict().items()})
with torch.no_grad():                                              # what the program in the browser must reproduce
    for w in [*alone_.parameters(), *his.parameters()]:
        w.copy_(torch.round(w, decimals=3))
    pictures, moves, _, states = s.play(alone_, greedy(his), 1, np.random.default_rng(8))
    test = []
    for x, a, full in zip(pictures[:8], moves, states):
        h = full[..., :alone_.memory]
        lists = {"picture": x, "note": full[..., alone_.memory:], "seen": alone_.chances(alone_.look(torch.cat([h, x], -1))).exp(), "expected": alone_.chances(alone_.guess(h)).exp(), "paint": torch.sigmoid(alone_.paint(full))}
        test.append({"action": int(a), "pay": torch.sigmoid(alone_.pay(full)).item()} | {k: v.flatten().tolist() for k, v in lists.items()})
short = lambda w: [[round(v, 3) for v in row] for row in w.tolist()]
weights = lambda layer: {"W": short(layer.W[0]), "b": short(layer.b[0])[0]}
parts = {"gates": alone_.gates, "proposal": alone_.proposal} | {k: [getattr(alone_, k)[i] for i in (0, 2)] for k in ("look", "guess", "paint", "pay")} | {"actor": [his[0], his[2]]}
page = {"memory": 64, "groups": 4, "classes": 8, "test": test} | {k: weights(v) if isinstance(v, s.Linear) else [weights(x) for x in v] for k, v in parts.items()}
if not smoke:
    (here / "data/dream.json").write_text(json.dumps(page) + "\n")

# ---------------------------------------------------------------- the numbers of the text
two, percent = lambda x: round(float(x), 2), lambda x: round(100 * float(np.mean(x)))
final = {name: np.array(x["final"]) for name, x in groups.items()}
promised, got = np.array(groups["dreams"]["curve"][-1][2]), final["dreams"]
note = lambda a: a * math.log(5 * a) + (1 - a) * math.log(5 * (1 - a) / 4) if a < 1 else math.log(5)
pays = min(note(a) / ((a ** 2 + (1 - a) ** 2 / 4 - 0.2) / 2) for a in np.linspace(0.21, 1, 791))       # from which weight of the squares on does an unsure note pay?
real = {"exact": [two(random_catch), two(reactive), two(least), two(news()[1])], "small": [round(np.log(evidence), 3), round(gap - np.log(evidence), 3), round(lost, 3)],
        "blind": [two(-np.log(0.2) - 4 * np.log(0.8)), two(math.log(5)), round(pays, 1), two(math.log(5) / 0.4)], "size": sum(w[0].numel() for w in model.parameters())}
want = {"exact": [0.6, 2.44, 9.18, 0.91], "small": [-7.255, 9.268, 0.148], "blind": [2.5, 1.61, 3.7, 4.02], "size": 47386}
if not smoke:
    row = lambda kind, k: percent(inside["ball"][kind][k])
    real |= {"notes": [percent(results[k]["ball"]) for k in ("squares", "surprise", "drawn")], "loss": [round(float(f(total)), 1) for f in (np.mean, np.min, np.max)],
             "price": [two(np.mean(p)) for p in inside["price by row"]], "reader": [row("trained", k) for k in range(W)], "untrained": [row("untrained", k) for k in range(W)],
             "closed": [percent(inside[k]) for k in ("landing", "tray", "pay", "one ball")], "table": {name: [two(v) for v in mean_se(x)] for name, x in final.items()},
             "above": {name: int((x > reactive).sum()) for name, x in final.items()}, "promise": [two(promised.mean()), *(two(v) for v in mean_se(promised - got))]}
    widest = max(groups["dreams"]["curve"], key=lambda c: np.mean(c[2]) - np.mean(c[1]))
    apart = lambda a, b: [two(final[a].mean() - final[b].mean()), two(math.sqrt((final[a].var(ddof=1) + final[b].var(ddof=1)) / ROBOTS))]
    skilled = int(np.argmax(inside["landing"]))
    real |= {"gap": [widest[0], two(np.mean(widest[2])), two(np.mean(widest[1]))], "apart": [apart("dreams", "new runs"), apart("replay", "dreams"), apart("free runs", "dreams")], "range": [two(got.min()), two(got.max())],
             "best model": [percent(inside["landing"][skilled]), two(got[skilled])], "16000": two(np.mean(next(c[1] for c in groups["alone"]["curve"] if c[0] == 16000)))}
    want |= {"notes": [20, 99, 61], "loss": [14.5, 12.2, 19.0], "price": [2.08, 1.44, 0.02, 0.02, 0.2], "reader": [98, 99, 77, 59, 98], "untrained": [21, 24, 29, 33, 44], "closed": [87, 99, 95, 92],
             "table": {"dreams": [2.4, 0.21], "replay": [2.23, 0.27], "free runs": [2.52, 0.17], "new runs": [0.84, 0.08], "alone": [3.0, 0.0]}, "above": {"dreams": 7, "replay": 6, "free runs": 6, "new runs": 0, "alone": 10},
             "promise": [2.37, -0.03, 0.04], "gap": [250, 1.27, 1.03], "apart": [[1.56, 0.23], [-0.17, 0.35], [0.12, 0.27]], "range": [1.06, 2.95], "best model": [98, 1.78], "16000": 2.45}
    print("      for the text:", real)
off = {k: (real[k], want.get(k)) for k in real if real[k] != want.get(k)}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))

# ================================================================ predictions
share = {k: np.mean(results[k]["ball"]) for k in ("squares", "surprise", "drawn")}
check("prediction", "P1", share["squares"] < 0.3 and share["surprise"] > 0.9 and share["drawn"] < 0.8, str({k: round(float(v), 3) for k, v in share.items()}))
more = [np.array(inside["ball"]["trained"][k]) - inside["ball"]["untrained"][k] for k in s.HIDDEN]
check("prediction", "P2", min(x.mean() for x in more) >= 0.2, f"{[np.round(mean_se(x), 3).tolist() for x in more]} more in rows 3 and 4")


def apart(a, b):
    return [final[a].mean() - final[b].mean(), math.sqrt((final[a].var(ddof=1) + final[b].var(ddof=1)) / ROBOTS)]


show = lambda d: f"{d[0]:.2f} +- {d[1]:.2f}"
d = apart("dreams", "new runs")
check("prediction", "P3", d[0] >= 1, show(d))
d = apart("replay", "dreams")
check("prediction", "P4", abs(d[0]) < 2 * d[1], show(d))
d = apart("free runs", "dreams")
check("prediction", "P5", d[0] > 2 * d[1], show(d))
d = mean_se(promised - got)
check("prediction", "P6", d[0] > 2 * d[1], show(d))
check("prediction", "P7", (got > reactive).mean() >= 0.5, f"{int((got > reactive).sum())} of {ROBOTS} above {reactive:.3f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
pool.close()
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
