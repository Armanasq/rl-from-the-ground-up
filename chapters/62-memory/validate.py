"""Checks of chapter 62.   python validate.py [--smoke | --text]

correctness  must pass; compared with answers that scratch.py did not produce
  belief     belief_step on the ring against the sum over all hidden paths of 5 moves, for 200 random recordings
  doors      the best value with at most 9 hums, from the lead alone, against a search through all 1022 histories with joint probabilities
  lead       rules "open at a lead of k" for k = 1 to 5: the formula derived in the text, linear equations and 400,000 simulated runs; the best k gives the value of solve_doors
  windows    the best rules with a window of 1, 2 and 3, from linear equations for every rule, against simulation; the rule that is trapped is worth what the text says
  counter    the unit that adds up gives the belief, for 500 random recordings, to 12 digits
  gru        gru_step against PyTorch's GRU, and the slope through time of a linear unit against its formula w ** steps
  loss       sequence_loss on a run of 3 steps with targets worked out by hand, steps after the end do not count
  score      exact_score against plain simulated totals
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after pilot runs with 2 to 4 learners of each kind, before the full run
  P1         ten recurrent learners at the two doors earn more on average than 3.85, the most that a window of three allows.
             The pilot scattered by about 0.3 between learners, so the mean of ten is known to about 0.1
  P2         the recurrent learners do what the best rule does in at least 95 % of the histories that this rule can meet
  P3         with 40 steps between note and fork at least 8 of 10 GRU learners choose right and at most 3 of 10 with a plain tanh memory
             (Bakker 2001, figure 3, saw this gap between LSTM and a plain recurrent network)
  P4         if a clock cuts the runs after 30 steps and nothing says so, at least one of ten recurrent learners earns less than 3, and none does with the battery.
             A pilot with a clock at 20 steps gave 4.39, 4.49 and -12.82
  P5         added after P3 had failed: GRU learners whose keep gates start at 0.95 choose right after 40 steps in at least 8 of 10 cases. A pilot gave 3 of 3
"""
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
SEEDS, ROUNDS, NOTE_ROUNDS, LENGTHS = (2, 60, 60, (5,)) if smoke else (10, 1500, 600, (5, 20, 40))
CELLS = ("tanh", "GRU", "GRU, slow to forget")
q, LISTEN, GOOD, BAD = 0.7, -0.5, 10.0, -20.0               # typed again on purpose


def learn_doors(job):
    kind, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = s.Window(3, 3, kind) if kind in (1, 3) else s.Recurrent(3, 3)
    s.train(s.Doors(battery=kind != "clock"), net, ROUNDS, seed, scale=0.1, lr=5e-3)
    score, error = s.exact_score(net, 2000 if smoke else 50_000, 1000)
    out = {"kind": kind, "seed": seed, "score": float(score), "error": float(error)}
    if kind == "memory":                                       # what does the memory hold? recordings from a coin, not from the policy
        rng = np.random.default_rng(77)
        left = rng.random(4000) < 0.5
        see = np.where(np.where(rng.random((8, 4000)) < q, left, ~left), 1, 2)
        with torch.no_grad():
            x = s.one_hot(np.concatenate([np.zeros((1, 4000), int), see]), 3)
            best = net(x)[0].argmax(-1).numpy()[1:]
        lead = np.cumsum(np.where(see == 1, 1, -1), axis=0)
        inside = np.ones((8, 4000), bool)                      # only as far as the best rule would listen
        for t in range(1, 8):
            inside[t] = (np.abs(lead[:t]) < 3).all(0)
        y, best = lead[inside], best[inside]
        out["agree"] = float(np.mean(best == np.where(y == 3, 1, np.where(y == -3, 2, 0))))
        half = np.arange(len(y)) % 2 == 0
        torch.manual_seed(1000 + seed)
        for name, memory in (("trained", net.memory), ("untrained", s.Recurrent(3, 3).memory)):
            with torch.no_grad():
                H = np.column_stack([memory(x)[0][1:].numpy()[inside], np.ones(len(y))])
            w = np.linalg.lstsq(H[half], y[half], rcond=None)[0]
            out[name] = float(np.mean((H[~half] @ w - y[~half]) ** 2) / np.var(y[~half]))
        last = np.where(see == 1, 1, -1)[inside]
        w1 = np.linalg.lstsq(np.column_stack([last, np.ones(len(y))]), y, rcond=None)[0]
        out["last hum alone"] = float(np.mean((np.column_stack([last, np.ones(len(y))]) @ w1 - y) ** 2) / np.var(y))
        out["opens"] = {int(d): [float(np.mean(best[y == d] == a)) for a in (0, 1, 2)] for d in range(-3, 4)}
    return out


def learn_note(job):
    cell, length, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    world = s.Note(length)
    net = s.Recurrent(5, 2, cell=nn.RNN if cell == "tanh" else nn.GRU)
    if cell == "GRU, slow to forget":
        s.keep_first(net)
    s.train(world, net, NOTE_ROUNDS, seed, lr=3e-3)
    pay = s.play(world, net, 1000, 0, np.random.default_rng(5))[2]
    return {"cell": cell, "length": length, "seed": seed, "right": float((pay[-1] > 0).mean())}


def main():
    results = {"seeds": SEEDS, "checks": []}
    began = time.time()

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"62-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    rng = np.random.default_rng(62)
    # ---------------------------------------------------------------- the ring
    move, see = s.ring()
    gap = 0
    for _ in range(20 if smoke else 200):
        did, saw = rng.integers(2, size=5), rng.integers(2, size=5)
        b = np.full(8, 1 / 8)
        for a, o in zip(did, saw):
            b = s.belief_step(b, move[a], see[o])
        total = np.zeros(8)
        for start in range(8):                                 # rooms and chances written out again: lamps 0, 1, 4, moves work in 80 %, sight in 90 %
            for works in itertools.product((0, 1), repeat=5):
                room, chance = start, 1 / 8
                for a, o, w in zip(did, saw, works):
                    if a == 0:
                        chance *= 0.5                          # both branches are the same path
                    else:
                        chance *= 0.8 if w else 0.2
                        room = (room + w) % 8
                    chance *= 0.9 if (room in (0, 1, 4)) == (o == 1) else 0.1
                total[room] += chance
        gap = max(gap, np.abs(b - total / total.sum()).max())
    check("correctness", "belief", gap < 1e-12, f"largest difference {gap:.0e}")

    # ---------------------------------------------------------------- the two doors, solved
    def search(left, right, hums):
        """left and right: joint chance of the history and the side of the charger. Returns the best total times the chance."""
        value = max(left * GOOD + right * BAD, right * GOOD + left * BAD)
        if hums:
            value = max(value, LISTEN * (left + right) + search(left * q, right * (1 - q), hums - 1) + search(left * (1 - q), right * q, hums - 1))
        return value

    lead = np.arange(-9, 10)
    a = lead + 9.0                                             # a hums on the left and 9 on the right
    p = q ** a * (1 - q) ** 9 / (q ** a * (1 - q) ** 9 + (1 - q) ** a * q ** 9)
    short = s.solve_doors(sweeps=9)[2][60]
    full_lead, full_p, full_v, listen = s.solve_doors()
    battery = np.zeros(81)                                     # at most 30 steps, then the run is over without a payment
    P = q ** np.arange(-40, 41.0) / (q ** np.arange(-40, 41.0) + (1 - q) ** np.arange(-40, 41.0))
    now = np.maximum(P * GOOD + (1 - P) * BAD, (1 - P) * GOOD + P * BAD)
    for _ in range(30):
        up = P * q + (1 - P) * (1 - q)
        battery[1:-1] = np.maximum(now[1:-1], LISTEN + up[1:-1] * battery[2:] + (1 - up[1:-1]) * battery[:-2])
    best = float(full_v[60])
    check("correctness", "doors", abs(short - search(0.5, 0.5, 9)) < 1e-10 and np.allclose(full_p[51:70], p), f"at most 9 hums {short:.6f}, search {search(0.5, 0.5, 9):.6f}; no limit {best:.4f}, 30 steps {battery[40]:.4f}, opens at a lead of {int(np.argmin(listen[60:]))}")

    def rule_lead(k):
        """Linear equations for the rule "open at a lead of k", charger on the left."""
        n = 2 * k - 1
        A, b = np.eye(n), np.full(n, LISTEN)
        for i in range(n):
            for chance, j in ((q, i + 1), (1 - q, i - 1)):
                if j == n:
                    b[i] += chance * GOOD
                elif j < 0:
                    b[i] += chance * BAD
                else:
                    A[i, j] -= chance
        return np.linalg.solve(A, b)[k - 1]

    formula, equations, z = [], [], []
    for k in range(1, 6):
        right = q ** k / (q ** k + (1 - q) ** k)
        hums = k * (2 * right - 1) / (2 * q - 1)
        formula.append(GOOD * right + BAD * (1 - right) + LISTEN * hums)
        equations.append(rule_lead(k))
        n = 40_000 if smoke else 400_000
        d, total, on = np.zeros(n, int), np.zeros(n), np.ones(n, bool)
        while on.any():
            d[on] += np.where(rng.random(on.sum()) < q, 1, -1)
            total[on] += LISTEN
            on &= np.abs(d) < k
        total += np.where(d > 0, GOOD, BAD)
        z.append(abs(total.mean() - formula[-1]) / (total.std() / n ** 0.5))
    check("correctness", "lead", np.allclose(formula, equations, atol=1e-10) and max(z) < 4 and abs(max(formula) - best) < 1e-9 and np.argmax(formula) == 2, f"worth {np.round(formula, 3).tolist()}, simulation off by at most {max(z):.1f} standard errors")
    results["lead"] = formula

    # ---------------------------------------------------------------- the best rules with a window
    def rule_window(k, rule):
        """Expected total of a rule {window: action}, by linear equations for both sides. None if it may listen for ever."""
        value = 0
        for left in (True, False):
            index, rows, todo = {}, [], [(0,) * (k - 1) + (0,)]
            while todo:
                w = todo.pop()
                if w in index:
                    continue
                index[w] = len(index)
                if rule[w] == 0:
                    after = [w[1:] + (1,), w[1:] + (2,)]
                    rows.append((w, after))
                    todo += after
                else:
                    rows.append((w, GOOD if (rule[w] == 1) == left else BAD))
            A, b = np.eye(len(index)), np.zeros(len(index))
            for w, what in rows:
                if isinstance(what, list):
                    b[index[w]] = LISTEN
                    for chance, new in zip((q, 1 - q) if left else (1 - q, q), what):
                        A[index[w], index[new]] -= chance
                else:
                    b[index[w]] = what
            if abs(np.linalg.det(A)) < 1e-12:
                return None
            value += np.linalg.solve(A, b)[index[(0,) * k]] / 2
        return value

    windows = {}
    for k in (1, 2, 3):
        seen = [(0,) * k] + [(0,) * (k - n) + w for n in range(1, k + 1) for w in itertools.product((1, 2), repeat=n)]
        flip = lambda w: tuple({0: 0, 1: 2, 2: 1}[x] for x in w)
        top = (-np.inf, None)
        if k < 3:                                              # every rule
            rules = (dict(zip(seen, a)) for a in itertools.product((0, 1, 2), repeat=len(seen)))
        else:                                                  # every rule that treats left and right alike and does not open blindly
            half = [w for w in seen if w < flip(w)]
            rules = ({seen[0]: 0, **dict(zip(half, a)), **{flip(w): (0, 2, 1)[x] for w, x in zip(half, a)}} for a in itertools.product((0, 1, 2), repeat=len(half)))
        for rule in rules:
            worth = rule_window(k, rule)
            if worth is not None and worth > top[0] + 1e-12:
                top = (worth, rule)
        windows[k] = top
    trap = rule_window(1, {(0,): 0, (1,): 0, (2,): 2})         # listens on "left", opens right on "right"

    class Table:
        def __init__(self, k, rule):
            self.k, self.rule = k, rule

        def __call__(self, x, past=None):
            seen_now = x[0].argmax(-1).tolist()
            past = [(0,) * self.k] * len(seen_now) if past is None else past
            past = [w[1:] + (o,) for w, o in zip(past, seen_now)]
            return torch.eye(3)[[self.rule[w] for w in past]][None], past

    z = []
    for k in (1, 2, 3):
        score, error = s.exact_score(Table(k, windows[k][1]), 4000 if smoke else 40_000, 3)
        z.append(abs(score - windows[k][0]) / max(error, 1e-9) if error > 1e-6 else abs(score - windows[k][0]))
    check("correctness", "windows", max(z) < 4 and windows[1][0] <= windows[2][0] <= windows[3][0] <= best and abs(trap - (-5 - 0.5 * (1 / 0.7 + 1 / 0.3) / 2)) < 1e-9,
          f"worth {[round(windows[k][0], 3) for k in windows]}, rule of three {({''.join(map(str, w)): a for w, a in windows[3][1].items()})}, trap {trap:.3f}")
    results["windows"] = [windows[k][0] for k in windows]

    # ---------------------------------------------------------------- units with a memory
    gap = 0
    for _ in range(500):
        hums = rng.integers(1, 3, size=rng.integers(1, 12))
        left, right = 0.5, 0.5
        for hum in hums:
            left, right = left * (q if hum == 1 else 1 - q), right * (1 - q if hum == 1 else q)
        gap = max(gap, abs(1 / (1 + np.exp(-s.counter(hums))) - left / (left + right)))
    check("correctness", "counter", gap < 1e-12, f"largest difference {gap:.0e}")

    gap, cell = 0, nn.GRU(4, 6).double()
    for _ in range(50):
        for w in cell.parameters():
            nn.init.normal_(w)
        nn.init.zeros_(cell.bias_hh_l0)                        # PyTorch keeps two bias vectors where one is enough
        W, U, b1, b2 = (w.detach().numpy() for w in cell.parameters())
        x, h = rng.normal(size=(7, 4)), np.zeros(6)
        for row in x:
            h = s.gru_step(row, h, W.reshape(3, 6, 4), U.reshape(3, 6, 6), (b1 + b2).reshape(3, 6))
        gap = max(gap, np.abs(h - cell(torch.from_numpy(x)[:, None])[1][0, 0].detach().numpy()).max())
    slopes = []
    for w in (0.9, 1.0, 1.1):
        for steps in (1, 10, 50):
            c = np.log(q / (1 - q))
            first = (s.counter([1] + [2] * steps, w) - s.counter([2] + [2] * steps, w)) / (2 * c)
            slopes.append(abs(first / w ** steps - 1))
    check("correctness", "gru", gap < 1e-10 and max(slopes) < 1e-9, f"largest difference {gap:.0e}; slope through time, largest relative difference {max(slopes):.0e}")

    class Fixed(nn.Module):                                    # Q is the observation number times (1, 2, 3)
        def forward(self, x, past=None):
            return x.argmax(-1)[..., None] * torch.tensor([1.0, 2.0, 3.0]), None

    world = s.Doors()
    # listen (hum left), listen (hum right), open left, one step after the end.  Q of the actions: 0, 1, 4, and 1 after the end
    # targets with scale 1: -0.5 + max Q(1) = 2.5;  -0.5 + max Q(2) = 5.5;  10 at the end.  errors 2.5, 4.5, 6
    batch = [np.array([[0], [1], [2], [1], [1]]), np.array([[0], [0], [1], [0]]), np.array([[-0.5], [-0.5], [10], [-0.5]], np.float32), np.array([[0], [0], [1], [0]], np.float32), np.array([[1], [1], [1], [0]], np.float32)]
    got = float(s.sequence_loss(Fixed(), Fixed(), world, batch, 1.0, 1.0))
    check("correctness", "loss", abs(got - (2.5 ** 2 + 4.5 ** 2 + 6 ** 2) / 3) < 1e-6, f"{got:.4f}, by hand {(6.25 + 20.25 + 36) / 3:.4f}")

    table = Table(3, windows[3][1])
    n = 20_000 if smoke else 200_000
    _, _, pay, _, real = s.play(s.Doors(), table, n, 0, np.random.default_rng(8))
    plain = (pay * real).sum(0)
    score, error = s.exact_score(table, n, 9)
    off = abs(plain.mean() - score) / np.hypot(plain.std() / n ** 0.5, error)
    check("correctness", "score", off < 4, f"{score:.3f} +- {error:.3f} against {plain.mean():.3f} +- {plain.std() / n ** 0.5:.3f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ---------------------------------------------------------------- the learners
    with ProcessPoolExecutor(2) as pool:
        doors = list(pool.map(learn_doors, [(k, i) for i in range(SEEDS) for k in (1, 3, "memory", "clock")]))
        notes = list(pool.map(learn_note, [(c, n, i) for i in range(SEEDS) for n in LENGTHS[::-1] for c in CELLS]))
    by = {k: np.array([d["score"] for d in doors if d["kind"] == k]) for k in (1, 3, "memory", "clock")}
    table = {str(k): [float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5), float(x.min()), float(x.max())] for k, x in by.items()}
    held = {k: np.array([d[k] for d in doors if d["kind"] == "memory"]) for k in ("agree", "trained", "untrained", "last hum alone")}
    solved = {f"{c} {n}": int(sum(r["right"] > 0.99 for r in notes if r["cell"] == c and r["length"] == n)) for c in CELLS for n in LENGTHS}
    print("      doors: mean, standard error, worst, best", {k: np.round(x, 3).tolist() for k, x in table.items()})
    print("      every learner:", {str(k): np.round(np.sort(x), 2).tolist() for k, x in by.items()})
    print("      memory:", {k: np.round(np.sort(x), 4).tolist() for k, x in held.items()})
    print("      right at the fork:", solved)
    results.update(best=best, battery=float(battery[40]), trap=trap, doors=doors, notes=notes, table=table, solved=solved, held={k: x.tolist() for k, x in held.items()})
    check("prediction", "P1", table["memory"][0] > windows[3][0], f"{table['memory'][0]:.2f} +- {table['memory'][1]:.2f} against {windows[3][0]:.2f}, best possible {battery[40]:.2f}")
    check("prediction", "P2", held["agree"].mean() >= 0.95, f"{100 * held['agree'].mean():.1f} % on average, at least {100 * held['agree'].min():.1f} %")
    if not smoke:
        check("prediction", "P3", solved["GRU 40"] >= 8 and solved["tanh 40"] <= 3, f"GRU {solved['GRU 40']}, tanh {solved['tanh 40']} of {SEEDS}")

        check("prediction", "P5", solved["GRU, slow to forget 40"] >= 8, f"{solved['GRU, slow to forget 40']} of {SEEDS}")
        check("prediction", "P4", table["clock"][2] < 3 <= table["memory"][2], f"worst with a clock {table['clock'][2]:.2f}, with the battery {table['memory'][2]:.2f}")

    # ---------------------------------------------------------------- data for the page and the figures
    grid = np.linspace(0.005, 0.995, 100)
    curve = [float(s.solve_doors(start=np.log(b / (1 - b)) / np.log(q / (1 - q)))[2][60]) for b in grid]
    if not smoke:
        (here / "data").mkdir(exist_ok=True)
        (here / "data/memory.json").write_text(json.dumps({"right": q, "listen": LISTEN, "good": GOOD, "bad": BAD, "best": round(float(battery[40]), 4), "drive": 0.8, "sharp": 0.9, "lamps": s.LAMPS}) + "\n")
        (here / "data/figures.json").write_text(json.dumps({"grid": grid.tolist(), "curve": curve}) + "\n")
    results.update(leads=[[float(x[60 + d]) for d in range(5)] for x in (full_p, np.maximum(full_p * GOOD + (1 - full_p) * BAD, (1 - full_p) * GOOD + full_p * BAD), listening(full_p, full_v))], windows=[windows[k][0] for k in windows])
    ok, detail = text(results)
    check("correctness", "text", ok, detail)
    results["minutes"] = (time.time() - began) / 60
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def listening(p, v):
    out = np.full(len(v), np.nan)
    out[1:-1] = LISTEN + (p * q + (1 - p) * (1 - q))[1:-1] * v[2:] + (p * (1 - q) + (1 - p) * q)[1:-1] * v[:-2]
    return out


def first_slopes():
    """How much the last memory changes with the first input, 40 steps before. Median of 20 new networks, without and with keep_first."""
    out = []
    for prepare in (lambda net: net, s.keep_first):
        size = []
        for seed in range(20):
            torch.manual_seed(seed)
            net = prepare(s.Recurrent(5, 2))
            see = np.zeros((42, 1), int)
            see[0], see[-1] = 1, 3
            x = s.one_hot(see, 5).requires_grad_()
            h = net.memory(x)[1][0, 0]
            size.append(torch.stack([torch.autograd.grad(z, x, retain_graph=True)[0][0, 0] for z in h]).norm().item())
        out.append(float(np.median(size)))
    return out


def text(r):
    """Numbers typed in the text against results."""
    want = {"lead": [0.5, 3.62, 4.61, 4.35, 3.5], "best": 4.61, "battery": 4.60, "trap": -6.19, "windows": [0.5, 2.79, 3.85],
            "leads": [[0.5, 0.7, 0.845, 0.927, 0.967], [-5, 1, 5.34, 7.81, 9.02], [4.61, 5.11, 6.33, 7.64, 8.52]]}
    real = {"lead": np.round(r["lead"], 2).tolist(), "best": round(r["best"], 2), "battery": round(r["battery"], 2), "trap": round(r["trap"], 2), "windows": np.round(r["windows"], 2).tolist(),
            "leads": [np.round(x, k).tolist() for x, k in zip(r["leads"], (3, 2, 2))]}
    if not smoke:
        scores = {k: [round(d["score"], 2) for d in r["doors"] if d["kind"] == k] for k in (1, 3, "memory", "clock")}
        opens = [d["opens"] for d in r["doors"] if d["kind"] == "memory"]
        want |= {"one": {-15.0: 2, -6.19: 2, 0.5: 6}, "three": [3.74, 3.67, 3.85], "memory": [4.44, 4.24, 4.60], "clock": [-1.41, 3.96], "agree": [94, 86], "early": 0.05, "late": 5, "held": [0.0004, 0.0006, 48],
                 "slopes": [6e-9, 0.010], "solved": {"tanh": [10, 1, 0], "GRU": [10, 4, 2]}, "slow": [10, 10, 10]}
        real |= {"one": {x: scores[1].count(x) for x in sorted(set(scores[1]))}, "three": [round(r["table"]["3"][k], 2) for k in (0, 2, 3)], "memory": [round(r["table"]["memory"][k], 2) for k in (0, 2, 3)], "clock": sorted(scores["clock"])[:2],
                 "agree": [round(100 * np.mean(r["held"]["agree"])), round(100 * min(r["held"]["agree"]))],
                 "early": float(np.ceil(100 * max(1 - o[str(d)][0] for o in opens for d in range(-2, 3))) / 100) if "0" in opens[0] else float(np.ceil(100 * max(1 - o[d][0] for o in opens for d in range(-2, 3))) / 100),
                 "late": sum(max(o.get(str(d), o.get(d))[0] for d in (-3, 3)) > 0.5 for o in opens), "held": [round(max(r["held"]["trained"]), 4), round(max(r["held"]["untrained"]), 4), round(100 * r["held"]["last hum alone"][0])],
                 "slopes": [float(f"{x:.0e}") for x in first_slopes()],
                 "solved": {c: [r["solved"][f"{c} {n}"] for n in (5, 20, 40)] for c in ("tanh", "GRU")}, "slow": [r["solved"][f"GRU, slow to forget {n}"] for n in (5, 20, 40)]}
    off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    return not off, str(off or f"{len(want)} entries agree")


if __name__ == "__main__":
    if "--text" in sys.argv:                                  # only the numbers of the text, against the last full run
        ok, detail = text(json.loads((here / "results.json").read_text()))
        print("PASS" if ok else "FAIL", "text:", detail)
        raise SystemExit(not ok)
    main()
