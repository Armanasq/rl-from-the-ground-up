"""Checks of chapter 25.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  one knob   value and slope of the corridor against the equations of chapter 07 and numerical slopes
  KL         a divergence by hand, and the one of average moves against 200 000 simulated moves
  lemma      the gain summed over rooms against the difference of two values from chapter 07, for 200 random pairs of policies and two discounts
  forecast   the forecast from old visits has the same value and slope at the old policy as the return (numerical slopes)
  no fall    in a table with exact slopes no room contributes a loss and no step lowers the value, for 300 policies and steps of length 0.01 to 1000
  bound      the error of the forecast is below the bound of Schulman et al. (2015) for 1000 random pairs
  fisher     the matrix against second derivatives of the KL divergence, taken numerically
  natural    the step along the advantages against pinv(F) g from NumPy, and its length against the asked KL divergence
  units      a knob that counts in tenths changes the plain step and leaves the natural one alone
  conjugate  two steps for a 2 x 2 system by hand, and 50 random systems against numpy.linalg.solve
  product    fisher_times for a small network against J^T M J, with the Jacobian J from PyTorch
  table      trpo_step on a network that is a table against the same step from pinv in NumPy
  search     halving by hand: the first allowed step is taken, and the old weights come back if there is none
  learner    in every step of every training run with a line search the measured divergence is at most delta
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P5, word for word in predictions.txt, written before the full runs
"""
import copy
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
SIZES = {"trpo": (0.0001, 0.001, 0.01, 0.1, 1.0), "adam": (0.003, 0.01, 0.03, 0.1, 0.3)}
KLS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"25-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the flat
P, R = s.flat()
EVEN = np.full((8, 4), 0.25)
J = lambda policy, gamma=1: s.values(P, R, policy, gamma)[0][0]
length = np.linalg.norm


def policy_after(steps):
    h = np.zeros((8, 4))
    for _ in range(steps):
        h = h + 0.1 * s.gradient(P, R, s.softmax(h), 1)
    return h


def habit():
    h = np.zeros((8, 4))
    h[range(8), [s.twenty["MOVES"].index(max(c, key=c.get)) for c in s.twenty["six"]["SOCKET"].values()]] = np.log(97)
    return h


def estimates(h, runs, batches, rng):
    """Slopes and visits, estimated from `runs` runs with the exact values as the baseline, for many batches."""
    policy = s.softmax(h)
    v, _ = s.values(P, R, policy, 1)
    state, action, reward, going = s.one["many_runs"](P, R, policy, runs * batches, rng)
    g = s.one["slopes"](state, action, going, s.one["to_go"](reward) - v[state], policy)
    seen = np.zeros((runs * batches, 8))
    for here_, on in zip(state, going):
        seen[np.arange(len(seen)), here_] += on
    return g.reshape(batches, runs, 8, 4).mean(axis=1), seen.reshape(batches, runs, 8).mean(axis=1)


def noisy_steps(h, g, seen, delta):
    """The natural and the plain step from estimates, both with a quadratic forecast of the KL divergence of delta."""
    p = s.softmax(h)
    advantage = np.where(seen[..., None] > 0, g / np.maximum(seen, 1e-9)[..., None] / p, 0)      # what F-hat x = g-hat gives
    often = seen / seen.sum(axis=1, keepdims=True)
    result = []
    for x in (advantage, g):
        bend = (often * ((p * x ** 2).sum(axis=2) - (p * x).sum(axis=2) ** 2)).sum(axis=1)
        result.append(h + np.sqrt(2 * delta / bend)[:, None, None] * x)
    return result


def steps_to(h, rule, goal=4.0, limit=5000):
    path = [J(s.softmax(h))]
    while path[-1] < goal and len(path) <= limit:
        h = rule(h)
        path.append(J(s.softmax(h)))
    return path


def plain(size):
    return lambda h: h + size * s.gradient(P, R, s.softmax(h), 1)


def fixed_length(size):
    return lambda h: h + size * (g := s.gradient(P, R, s.softmax(h), 1)) / length(g)


# ---------------------------------------------------------------- CartPole
def adam(rate):
    """The same estimate, handed to Adam. One step per batch, as trpo_step."""
    memory = {}

    def step(actor, states, actions, advantage, delta):
        optimiser = memory.setdefault("adam", torch.optim.Adam(actor.parameters(), lr=rate))
        old = torch.log_softmax(actor(states), 1).detach()
        optimiser.zero_grad()
        (s.one["policy_loss"](actor, states, actions, advantage) / len(actions)).backward()
        optimiser.step()
        with torch.no_grad():
            return s.average_kl(old, torch.log_softmax(actor(states), 1)).item(), 0
    return step


def learner(job):
    kind, size, seed, moves = job
    torch.set_num_threads(1)
    start = time.time()
    options = {"step": adam(size)} if kind == "adam" else {"delta": size, "search": kind == "trpo"}
    _, _, lengths, reports = s.train(gym.make("CartPole-v1"), moves, seed, **options)
    lengths = np.array(lengths)
    end = lengths.cumsum()
    windows = [(end > a) & (end <= a + moves / 15) for a in np.arange(15) * moves / 15]
    return {"last": float(lengths[end > moves * 2 / 3].mean()), "curve": [float(lengths[w].mean()) if w.any() else np.nan for w in windows], "kl": [k for k, _ in reports], "halved": [n for _, n in reports], "seconds": time.time() - start}


def judge(actor, runs, seed):
    """Lengths of `runs` fresh runs, side by side."""
    envs, rng = gym.make_vec("CartPole-v1", num_envs=runs), np.random.default_rng(seed)
    states, _ = envs.reset(seed=seed)
    alive, total = np.ones(runs, bool), np.zeros(runs)
    while alive.any():
        with torch.no_grad():
            left = torch.softmax(actor(torch.from_numpy(states)), 1)[:, 0].numpy()
        states, _, terminated, truncated, _ = envs.step((rng.random(runs) > left).astype(int))
        total += alive
        alive &= ~(terminated | truncated)
    return total


def edge(job):
    """One learner after a part of its training, and what one step of each size makes of it."""
    seed, moves, runs = job
    torch.set_num_threads(1)
    env, rng = gym.make("CartPole-v1"), np.random.default_rng(1000 + seed)
    actor, critic, _, _ = s.train(env, moves, seed)
    states, actions, back, _ = s.gather(env, actor, critic, 1000, rng, 0.99)
    with torch.no_grad():
        advantage = back - critic(states)[:, 0]
    rows = [[0.0, float(judge(actor, runs, seed).mean())]]
    for delta in KLS:
        changed = copy.deepcopy(actor)
        kl, _ = s.trpo_step(changed, states, actions, advantage, delta, search=False)
        rows.append([kl, float(judge(changed, runs, seed).mean())])
    return rows


def main():
    rng = np.random.default_rng(250)
    # ------------------------------------------------------------ one knob
    CP, CR = s.twenty["switched"]()
    worst = 0
    for theta in (-2.944, -1, 0, 0.3466, 2, 5):
        exact = lambda t: s.values(CP, CR, np.tile([1 - s.share(t), s.share(t)], (3, 1)), 1)[0][0]
        value, slope = s.corridor(theta)
        worst = max(worst, abs(value / exact(theta) - 1), abs(slope - (exact(theta + 1e-5) - exact(theta - 1e-5)) / 2e-5) / max(1, abs(slope)))
    check("correctness", "one knob", worst < 1e-6, f"largest relative difference {worst:.0e}")
    walks = {}
    for size in (0.001, 0.003, 0.01, 0.03, 0.05, 0.1):
        theta, path = np.log(0.05 / 0.95), []
        while len(path) < 301 and abs(theta) < 30:
            value, slope = s.corridor(theta)
            path.append([float(s.share(theta)), float(value)])
            theta += size * slope
        near = [k for k, (_, v) in enumerate(path) if v > -11.76]
        walks[size] = {"path": path[:12], "near": near[0] if near else None}
    print("      corridor from 0.05, steps until within 0.1 of the best:", {k: w["near"] for k, w in walks.items()}, "first values with 0.1:", [round(v, 1) for _, v in walks[0.1]["path"][:3]])

    # ------------------------------------------------------------ behaviour
    old, new = s.softmax(policy_after(100)), s.softmax(policy_after(300))
    state, action, _, going = s.one["many_runs"](P, R, old, 2000 if smoke else 20_000, rng)
    seen = np.log(old / new)[state, action][going]
    exact, gap = s.change(P, old, new), None
    # moves of one run hang together, so the error is taken over runs: ratio of averages
    per_run = np.where(going, np.log(old / new)[state, action], 0).sum(axis=0)
    moves = going.sum(axis=0)
    error = (per_run - exact * moves).std() / moves.mean() / len(moves) ** 0.5
    gap = abs(seen.mean() - exact) / error
    by_hand = s.divergence(np.array([0.5, 0.5]), np.array([0.75, 0.25]))
    check("correctness", "KL", abs(by_hand - 0.143841) < 1e-6 and gap < 4, f"by hand 0.5 ln(4/3) = 0.1438; {exact:.4f} against {seen.mean():.4f} in {going.sum()} moves, {gap:.1f} standard errors")

    # ------------------------------------------------------------ the lemma, the forecast, the bound
    worst, share_of_bound = 0, 0
    for _ in range(50 if smoke else 200):
        a, b = [s.softmax(rng.normal(size=(8, 4)) * rng.uniform(0, 2)) for _ in range(2)]
        for gamma in (1, 0.9):
            worst = max(worst, abs(s.gain_by_room(P, R, a, b, gamma).sum() - J(b, gamma) + J(a, gamma)) / max(1, abs(J(b, gamma))))
    check("correctness", "lemma", worst < 1e-8, f"largest relative difference {worst:.0e}")
    h = rng.normal(size=(8, 4))
    a = s.softmax(h)
    slope = s.twenty["numerical"](lambda x: s.gain_by_room(P, R, a, s.softmax(x), 1, "old").sum(), h)
    truth = s.twenty["numerical"](lambda x: J(s.softmax(x)), h)
    check("correctness", "forecast", np.abs(slope - truth).max() < 1e-5 and abs(s.gain_by_room(P, R, a, a, 1, "old").sum()) < 1e-10, f"slopes differ by at most {np.abs(slope - truth).max():.0e}")
    lowest, room_loss = np.inf, 0
    for _ in range(30 if smoke else 300):
        h = rng.normal(size=(8, 4)) * rng.uniform(0, 2)
        a, g = s.softmax(h), s.gradient(P, R, s.softmax(h), 1)
        v, q = s.values(P, R, a, 1)
        for size in (0.01, 1, 10, 1000):
            b = s.softmax(h + size * g / length(g))
            room_loss = min(room_loss, (b * (q - v[:, None])).sum(axis=1).min())
            lowest = min(lowest, s.one["worth"](P, R, b, 3000) - s.one["worth"](P, R, a, 3000))
    check("correctness", "no fall", room_loss > -1e-9 and lowest > -1e-9, f"smallest gain of a room {room_loss:.0e}, of a step {lowest:.0e}")
    constant = lambda a, gamma: 4 * np.abs((lambda v, q: q - v[:, None])(*s.values(P, R, a, gamma))).max() * gamma / (1 - gamma) ** 2
    for _ in range(100 if smoke else 1000):
        a, b = [s.softmax(rng.normal(size=(8, 4)) * rng.uniform(0, 3)) for _ in range(2)]
        for gamma in (0.5, 0.9):
            apart = (np.abs(a - b).sum(axis=1) / 2).max()
            error = abs(J(b, gamma) - J(a, gamma) - s.gain_by_room(P, R, a, b, gamma, "old").sum())
            share_of_bound = max(share_of_bound, error / (constant(a, gamma) * apart ** 2))
    check("correctness", "bound", share_of_bound < 1, f"the error reaches at most {share_of_bound:.3f} of the bound")
    g = s.gradient(P, R, EVEN, 0.9)
    promise = lambda x: s.gain_by_room(P, R, EVEN, (b := s.softmax(x * g / length(g))), 0.9, "old").sum() - constant(EVEN, 0.9) * (np.abs(b - EVEN).sum(axis=1) / 2).max() ** 2
    line = np.logspace(-4, 0, 4001)
    size = line[np.argmax([promise(x) for x in line])]
    b = s.softmax(size * g / length(g))
    c = s.softmax(s.trust_step(P, R, np.zeros((8, 4)), 0.01, 0.9))
    results["promise"] = {"constant": constant(EVEN, 0.9), "largest advantage": constant(EVEN, 0.9) / 360, "kl": s.change(P, EVEN, b, 0.9), "gain": J(b, 0.9) - J(EVEN, 0.9), "with 0.01": J(c, 0.9) - J(EVEN, 0.9), "J": J(EVEN, 0.9)}
    print("      what the bound allows at a discount of 0.9:", {k: float(f"{x:.3g}") for k, x in results["promise"].items()})
    b = s.softmax(0.1 * s.gradient(P, R, EVEN, 1))
    rooms = {by: s.gain_by_room(P, R, EVEN, b, 1, by) for by in ("new", "old")}
    v, q = s.values(P, R, EVEN, 1)
    results["first step"] = {"by room": rooms["new"].tolist(), "forecast": float(rooms["old"].sum()), "gain": float(rooms["new"].sum()), "linear": float(0.1 * length(s.gradient(P, R, EVEN, 1)) ** 2), "visits": [s.visits(P, x, 1).tolist() for x in (EVEN, b)], "per visit": (b * (q - v[:, None])).sum(axis=1).tolist(), "kl": s.change(P, EVEN, b)}
    print("      first step of chapter 20:", {k: np.round(x, 3).tolist() for k, x in results["first step"].items()})

    # ------------------------------------------------------------ the natural step
    h = rng.normal(size=(8, 4))
    policy, F = s.softmax(h), s.fisher(P, s.softmax(h))
    far = lambda x: s.change(P, policy, s.softmax(h + x.reshape(8, 4)))
    bend, unit, e = np.zeros((32, 32)), np.eye(32), 1e-3
    for i in range(32):
        for j in range(i + 1):
            bend[i, j] = bend[j, i] = (far(e * (unit[i] + unit[j])) - far(e * (unit[i] - unit[j])) - far(e * (unit[j] - unit[i])) + far(-e * (unit[i] + unit[j]))) / (4 * e * e)
    check("correctness", "fisher", np.abs(bend - F).max() < 1e-5, f"largest difference to numerical second derivatives {np.abs(bend - F).max():.0e}")
    often = s.visits(P, policy, 1)
    g = s.gradient(P, R, policy, 1) / often.sum()                              # per move, like F
    x = (np.linalg.pinv(F) @ g.ravel()).reshape(8, 4)
    want = s.softmax(h + np.sqrt(2 * 1e-6 / (g * x).sum()) * x)
    got = s.softmax(s.trust_step(P, R, h, 1e-6))
    asked = [s.change(P, policy, s.softmax(s.trust_step(P, R, h, d))) / d for d in (1e-6, 0.01)]
    check("correctness", "natural", np.abs(want - got).max() < 1e-10 and abs(asked[0] - 1) < 0.01, f"largest difference to pinv {np.abs(want - got).max():.0e}; divergence / delta is {asked[0]:.4f} for a tiny step and {asked[1]:.2f} for 0.01")
    # knob k = 10 h: the slope for k is a tenth, F for k is a hundredth
    in_tenths = np.linalg.pinv(F / 100) @ (g.ravel() / 10) / 10                # the natural step for k, seen in h
    check("correctness", "units", np.abs(in_tenths - x.ravel()).max() < 1e-9 and np.allclose(g.ravel() / 10 / 10, g.ravel() / 100), "the natural step moves h by the same amount, the plain step by a hundredth")

    # ------------------------------------------------------------ conjugate gradients
    A, b = torch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=torch.float64), torch.tensor([5.0, 5.0], dtype=torch.float64)
    first, second = [s.conjugate_gradient(lambda v: A @ v, b, k).numpy() for k in (1, 2)]
    worst = 0
    for _ in range(50):
        M = rng.normal(size=(12, 12))
        M, c = M @ M.T + np.eye(12), rng.normal(size=12)
        x = s.conjugate_gradient(lambda v: torch.from_numpy(M) @ v, torch.from_numpy(c), 30, 1e-24).numpy()
        worst = max(worst, np.abs(x - np.linalg.solve(M, c)).max())
    check("correctness", "conjugate", np.allclose(first, [10 / 7, 10 / 7]) and np.allclose(second, [1, 2]) and worst < 1e-8, f"by hand 10/7, 10/7 and then 1, 2; random systems differ by at most {worst:.0e}")

    # ------------------------------------------------------------ with a network
    torch.manual_seed(0)
    net = s.two["make_net"](3, 4, hidden=5).double()
    states = torch.randn(7, 3, dtype=torch.float64)
    knobs = dict(net.named_parameters())
    jacobian = torch.autograd.functional.jacobian(lambda *w: torch.func.functional_call(net, dict(zip(knobs, w)), states), tuple(knobs.values()))
    jacobian = torch.cat([x.reshape(7, 4, -1) for x in jacobian], dim=2)
    p = torch.softmax(net(states), 1).detach()
    M = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
    F = torch.einsum("nai,nab,nbj->ij", jacobian, M, jacobian) / 7
    v = torch.randn(F.shape[0], dtype=torch.float64)
    gap = (s.fisher_times(net, states)(v) - F @ v - 0.01 * v).abs().max().item()
    check("correctness", "product", gap < 1e-12, f"{F.shape[0]} weights, largest difference {gap:.0e}")

    # a network that is a table: the switched corridor with three rooms, two buttons and a batch of 40 invented moves
    table = torch.nn.Linear(3, 2, bias=False).double()
    room, button, weight = rng.integers(3, size=40), rng.integers(2, size=40), rng.normal(size=40)
    h = table.weight.detach().numpy().T.copy()
    p = s.softmax(h)
    g, F = np.zeros((3, 2)), np.zeros((6, 6))
    for r, a, w in zip(room, button, weight):
        g[r] += w * s.twenty["log_slope"](p[r], a) / 40
        F[2 * r:2 * r + 2, 2 * r:2 * r + 2] += (np.diag(p[r]) - np.outer(p[r], p[r])) / 40
    F += 0.01 * np.eye(6)
    x = np.linalg.solve(F, g.ravel())
    want = h + (np.sqrt(2 * 0.01 / (x @ F @ x)) * x).reshape(3, 2)
    kl, _ = s.trpo_step(table, torch.eye(3, dtype=torch.float64)[room], torch.tensor(button), torch.tensor(weight), 0.01, search=False)
    got = table.weight.detach().numpy().T
    true_kl = np.mean([s.divergence(p[r], s.softmax(want)[r]) for r in room])
    check("correctness", "table", np.abs(got - want).max() < 1e-8 and abs(kl - true_kl) < 1e-10, f"largest difference {np.abs(got - want).max():.0e}, divergence {kl:.4f}")

    # line search: the same search in NumPy, for invented batches and policies that are nearly certain somewhere
    fine, found = True, {}
    for _ in range(60):
        h, delta = rng.normal(size=(3, 2)) * 3, [0.01, 0.1, 1.0][rng.integers(3)]
        room, button, weight = rng.integers(3, size=40), rng.integers(2, size=40), rng.normal(size=40)
        p, g, F = s.softmax(h), np.zeros((3, 2)), 0.01 * np.eye(6)
        for r, a, w in zip(room, button, weight):
            g[r] += w * s.twenty["log_slope"](p[r], a) / 40
            F[2 * r:2 * r + 2, 2 * r:2 * r + 2] += (np.diag(p[r]) - np.outer(p[r], p[r])) / 40
        x = np.linalg.solve(F, g.ravel())
        full = np.sqrt(2 * delta / (x @ F @ x)) * x.reshape(3, 2)
        for k in range(10):
            b = s.softmax(h + 0.5 ** k * full)
            gain, d = np.mean(weight * (b / p)[room, button]) - weight.mean(), np.mean(s.divergence(p, b)[room])
            if gain > 0 and d <= delta:
                break
        with torch.no_grad():
            table.weight.copy_(torch.tensor(h.T))
        kl, halved = s.trpo_step(table, torch.eye(3, dtype=torch.float64)[room], torch.tensor(button), torch.tensor(weight), delta)
        fine &= halved == k and np.abs(table.weight.detach().numpy().T - h - 0.5 ** k * full).max() < 1e-6 and kl <= delta
        found[k] = found.get(k, 0) + 1
    with torch.no_grad():
        table.weight.copy_(torch.tensor(h.T))
    nothing = s.trpo_step(table, torch.eye(3, dtype=torch.float64)[room], torch.tensor(button), torch.zeros(40, dtype=torch.float64), 0.01)
    fine &= len(found) >= 3 and nothing == (0.0, None) and np.array_equal(table.weight.detach().numpy().T, h)
    check("correctness", "search", fine, f"the step was halved so many times in so many cases: {dict(sorted(found.items()))}; without any advantage the old weights are back")

    # ------------------------------------------------------------ climbing
    starts = {"even": np.zeros((8, 4)), "habit": habit()}
    climbs = {}
    for name, h in starts.items():
        for rule_name, rule in {"plain 0.1": plain(0.1), "plain 0.3": plain(0.3), "length 1": fixed_length(1), "length 3": fixed_length(3), "KL 0.01": lambda h: s.trust_step(P, R, h, 0.01), "KL 0.001": lambda h: s.trust_step(P, R, h, 0.001)}.items():
            climbs[f"{name}, {rule_name}"] = steps_to(h, rule, limit=200 if smoke else 5000)
    results["climbs"] = {k: [len(x) - 1, x[-1]] for k, x in climbs.items()}
    print("      steps until a value of 4:", {k: (n, round(x, 2)) for k, (n, x) in results["climbs"].items()})
    same = {}
    for name, h in (("even", np.zeros((8, 4))), ("after 100", policy_after(100)), ("after 1000", policy_after(1000)), ("habit", habit())):
        g = s.gradient(P, R, s.softmax(h), 1)
        for size in (1, 5):
            b = s.softmax(h + size * g / length(g))
            same[f"{name}, {size}"] = [s.change(P, s.softmax(h), b), float(s.divergence(s.softmax(h), b).max()), J(b) - J(s.softmax(h))]
    results["same length"] = same
    print("      a plain step of the same length, divergence of an average move, of the worst room, gain:", {k: np.round(x, 4).tolist() for k, x in same.items()})

    # ------------------------------------------------------------ the edge, in the flat
    batches, cliff = 100 if smoke else 2000, {}
    worth = lambda h: s.one["worth"](P, R, s.softmax(h))
    for start in (0, 100, 300):
        h = policy_after(start)
        for runs in (10, 50):
            g, seen = estimates(h, runs, batches if runs == 10 else batches // 2, rng)
            for delta in KLS[:7]:
                for kind, x in zip(("natural", "plain"), noisy_steps(h, g, seen, delta)):
                    gain = worth(x) - worth(h)
                    cliff[f"{start}, {runs}, {kind}, {delta}"] = [float(gain.mean()), float(gain.std() / len(gain) ** 0.5), float((gain < -1e-9).mean()), float(gain.min())]
                    if (start, runs, delta) == (300, 50, 0.1):    # the same steps, but the rooms that are visited less than 0.2 times per run stay as they are
                        rare = s.visits(P, s.softmax(h), 1) < 0.2
                        still = worth(np.where(rare[None, :, None], h, x)) - worth(h)
                        reach = length(x - h, axis=2).mean(axis=0)
                        results[f"rare {kind}"] = {"share": float((still < -1e-9).mean()), "rooms": int(rare.sum()), "length in rare rooms": float(reach[rare].mean()), "in the others": float(reach[~rare].mean())}
                        print(f"      {kind}, 50 runs, 0.1, rare rooms held:", results[f"rare {kind}"])
        natural = [float(J(s.softmax(s.trust_step(P, R, h, d))) - J(s.softmax(h))) for d in KLS[:7]]
        cliff[f"{start}, exact"] = natural
        for runs in (10, 50):
            for kind in ("natural", "plain"):
                print(f"      flat after {start} steps, {runs} runs, {kind}: average change and share that falls", {d: (round(cliff[f'{start}, {runs}, {kind}, {d}'][0], 2), round(cliff[f'{start}, {runs}, {kind}, {d}'][2], 3)) for d in KLS[:7]})
        print("        exact slopes, natural:", np.round(natural, 2))
    results["cliff"] = cliff

    # ------------------------------------------------------------ CartPole
    start, moves = time.time(), 3000 if smoke else 30_000
    seeds = range(1) if smoke else range(5)
    with get_context("spawn").Pool(2) as pool:
        edges = pool.map(edge, [(seed, 3000 if smoke else 8000, 20 if smoke else 100) for seed in range(100, 102 if smoke else 110)], chunksize=1)
        jobs = [(kind, size, seed, moves) for kind, sizes in SIZES.items() for size in (sizes[2:3] if smoke else sizes) for seed in seeds]
        grid = dict(zip(jobs, pool.map(learner, jobs, chunksize=1)))
        jobs = [(kind, size, seed, moves) for kind, size in (("trpo", 0.01), ("adam", 0.03), ("trpo", 0.1), ("natural", 0.1), ("natural", 0.01)) for seed in range(200, 201 if smoke else 210)]
        fresh = dict(zip(jobs, pool.map(learner, jobs, chunksize=1)))
    edges = np.array(edges)
    results["edge"] = edges.tolist()
    print("      CartPole, one step: average divergence", edges[:, :, 0].mean(axis=0).round(3), "\n        length of the runs", edges[:, :, 1].mean(axis=0).round(), "\n        change", {d: f"{x.mean():.0f} +- {x.std(ddof=1) / len(x) ** 0.5:.0f}, {(x < 0).sum()} fell" for d, x in zip(KLS, (edges[:, 1:, 1] - edges[:, :1, 1]).T)})
    average = lambda runs, kind, size: np.array([x["last"] for j, x in runs.items() if j[:2] == (kind, size)])
    for kind, sizes in SIZES.items():
        print(f"      CartPole, {kind}:", {size: f"{average(grid, kind, size).mean():.0f} +- {average(grid, kind, size).std(ddof=0 if smoke else 1) / len(seeds) ** 0.5:.0f}" for size in (sizes[2:3] if smoke else sizes)})
    for kind, size in dict.fromkeys(j[:2] for j in fresh):
        x = average(fresh, kind, size)
        every = [y for j, y in fresh.items() if j[:2] == (kind, size)]
        halved = [n for y in every for n in y["halved"]]
        print(f"      new seeds, {kind} {size}: {x.mean():.0f} +- {x.std(ddof=0 if smoke else 1) / len(x) ** 0.5:.0f}", x.round().astype(int), f"largest divergence {max(max(y['kl']) for y in every):.3f}, average {np.mean([k for y in every for k in y['kl']]):.4f}, steps halved {np.mean([bool(n) for n in halved]):.0%}, given up {sum(n is None for n in halved)}, {np.mean([y['seconds'] for y in every]):.0f} s")
    print(f"      CartPole took {time.time() - start:.0f} s")
    over = max(k - j[1] for runs in (grid, fresh) for j, y in runs.items() if j[0] == "trpo" for k in y["kl"])
    check("correctness", "learner", over <= 0, f"divergence minus delta is at most {over:.1e}, over {sum(len(y['kl']) for runs in (grid, fresh) for j, y in runs.items() if j[0] == 'trpo')} steps")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ predictions, files
    results["grid"] = {f"{k}, {size}": average(grid, k, size).tolist() for k, size in dict.fromkeys(j[:2] for j in grid)}
    results["fresh"] = {f"{k}, {size}": {"last": average(fresh, k, size).tolist(), "kl": [float(f([z for j, y in fresh.items() if j[:2] == (k, size) for z in y["kl"]])) for f in (np.mean, np.max)], "halved": float(np.mean([bool(n) for j, y in fresh.items() if j[:2] == (k, size) for n in y["halved"]])), "given up": sum(n is None for j, y in fresh.items() if j[:2] == (k, size) for n in y["halved"])} for k, size in dict.fromkeys(j[:2] for j in fresh)}
    if not smoke:
        small, large = [cliff[f"300, 10, natural, {d}"] for d in (0.001, 1.0)]
        check("prediction", "P1", small[2] < 0.25 and large[2] >= 0.4 and large[0] < -1, f"{small[2]:.1%} fall with 0.001, {large[2]:.1%} with 1, average change {large[0]:.2f}")
        move = edges[:, 1:, 1] - edges[:, :1, 1]
        third = (edges[:, -1, 1] > edges[:, 0, 1] / 3).sum()
        check("prediction", "P2", move[:, 2].mean() >= 20 and move[:, 6].mean() <= -80 and third == 0, f"{move[:, 2].mean():+.0f} with 0.01, {move[:, 6].mean():+.0f} with 1, {third} keep a third with 10")
        rows = {k: np.array([results["grid"][f"{k}, {size}"] for size in SIZES[k]]) for k in SIZES}
        gap = rows["trpo"].mean() - rows["adam"].mean()
        error = sum((x.var(axis=1, ddof=1) / 5).sum() / 25 for x in rows.values()) ** 0.5
        results["over sizes"] = {k: float(x.mean()) for k, x in rows.items()} | {"error": float(error)}
        check("prediction", "P3", abs(gap) < 56, f"TRPO {rows['trpo'].mean():.0f}, Adam {rows['adam'].mean():.0f}, standard error of the difference {error:.0f}")
        two = lambda x, y: (np.mean(x) - np.mean(y), (np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y)) ** 0.5)
        gap = two(average(fresh, "trpo", 0.01), average(fresh, "adam", 0.03))
        check("prediction", "P4", abs(gap[0]) < 50, f"TRPO minus Adam {gap[0]:.0f} +- {gap[1]:.0f}")
        other = two(average(fresh, "natural", 0.1), average(fresh, "trpo", 0.1))
        check("prediction", "P5", other[0] >= 100, f"without minus with the search {other[0]:.0f} +- {other[1]:.0f}")
        results["gaps"] = {"P4": gap, "P5": other}
        np.savez_compressed(here / "data/figures.npz", edge=edges, kls=KLS, **{f"climb {k}": np.array(x) for k, x in climbs.items()}, **{f"cliff {k}": np.array(x) for k, x in cliff.items()},
                            **{f"grid {k}": x for k, x in rows.items()}, **{f"fresh {k} {size}": np.array([y["curve"] for j, y in fresh.items() if j[:2] == (k, size)]) for k, size in dict.fromkeys(j[:2] for j in fresh)})
        stages = {"even": np.zeros((8, 4)), "after 300": policy_after(300), "habit": habit()}
        noise = np.random.default_rng(7)
        moves_ = {room: {move: [[round(float(P[i, j, k]), 10), [*s.twenty["ROOMS"], "s", "x", "c"][k], float(R[i, j, k])] for k in np.flatnonzero(P[i, j])] for j, move in enumerate(s.twenty["MOVES"])} for i, room in enumerate(s.twenty["ROOMS"])}
        page = {"map": s.twenty["six"]["MAP"], "next": moves_, "stages": {k: h.round(5).tolist() for k, h in stages.items()}, "batches": {k: estimates(h, 10, 20, noise)[0].round(4).tolist() for k, h in stages.items()}}
        (here / "data/trust.json").write_text(json.dumps(page) + "\n")
    results["walks"] = {str(k): x for k, x in walks.items()}
    text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    kl = lambda p, q: float(s.divergence(np.array(p), np.array(q)))
    one, coin, theta = [], ([0.5, 0.5], [0.75, 0.25]), np.log(0.05 / 0.95)
    for before in (0.05, 0.5, 0.95):
        after = s.share(np.log(before / (1 - before)) + 1)
        one += [round(float(after), 3), round(kl([before, 1 - before], [after, 1 - after]), 3)]
    slope = s.corridor(theta)[1]
    first = r["first step"]
    visits_, per = first["visits"], first["per visit"]
    want = {"corridor": [82.1, 75.9, 7.6, 0.990, 214, 133, 38, 10, 4], "knob": [0.125, 0.032, 0.731, 0.120, 0.981, 0.018], "coin": [0.144, 0.131], "behaviour step": [0.65, 0.28, 0.649, 0.283],
            "rooms": [[6.93, 3.13, 0.73, 2.29], [4.36, 2.64, 2.10, 5.56], [1.79, 1.66, 1.98, 3.29], [5.50, 1.67, 0.06, 0.10], [1.00, 0.75, 0.02, 0.02], [4.07, 1.16, 0.63, 0.73], [2.64, 0.99, 1.61, 1.60], [1.21, 0.72, 2.12, 1.54]],
            "first step": [15.13, 27.54, -24.62, -9.49], "same length": [0.0183, 0.0006], "bound": [8.0, 2886, 0.000006, 0.025, 1.53], "bowl": [0.25, 0.0475, 0.125, 0.024], "exercise 1": [0.368, 0.511], "after 300": [3.64, 0.48],
            "weights": [4600, 21]}
    p = lambda x: x * (1 - x)
    top = s.corridor(theta + 0.1 * slope)
    late, x = [], theta
    for _ in range(9):                                                # natural steps of the robot in the corridor
        late.append(np.sqrt(0.02 / p(s.share(x))))
        x += late[-1]
    size = lambda i: 65 * 64 + (i + 1) * 64 + 65 * 2                  # two layers of 64 units and two actions, by hand
    real = {"corridor": [round(float(-s.corridor(theta)[0]), 1), round(float(slope), 1), round(float(0.1 * slope), 1), round(float(s.share(theta + 0.1 * slope)), 3), round(float(-top[0])), *(r["walks"][k]["near"] for k in ("0.003", "0.01", "0.03", "0.05"))],
            "knob": one, "coin": [round(kl(*coin), 3), round(kl(*coin[::-1]), 3)], "behaviour step": [round(float(late[0]), 2), round(float(late[-1]), 2), round(float(np.sqrt(0.02 / p(0.05))), 3), round(float(np.sqrt(0.02 / p(0.5))), 3)],
            "rooms": [[round(k, 2) for k in row] for row in zip(*visits_, per, first["by room"])], "first step": [round(first["gain"], 2), round(first["forecast"], 2), *(float(f"{x:.2f}") for x in (J(EVEN), J(s.softmax(0.1 * s.gradient(P, R, EVEN, 1)))))],
            "same length": [round(r["same length"][k][0], 4) for k in ("even, 1", "after 1000, 1")], "bound": [round(r["promise"]["largest advantage"], 1), round(r["promise"]["constant"]), round(r["promise"]["kl"], 6), round(r["promise"]["gain"], 3), round(r["promise"]["with 0.01"], 2)],
            "bowl": [p(0.5), round(p(0.95), 4), p(0.5) / 2, round(p(0.95) / 2, 3)], "exercise 1": [round(kl([0.9, 0.1], [0.5, 0.5]), 3), round(kl([0.5, 0.5], [0.9, 0.1]), 3)],
            "after 300": [round(float(J(s.softmax(policy_after(300)))), 2), round(4.118 - float(J(s.softmax(policy_after(300)))), 2)], "weights": [round(size(4), -2), round(size(4) ** 2 / 1e6)]}
    if not smoke:
        cliff, percent = r["cliff"], lambda x: round(100 * x)
        want |= {"edge": [[0.02, 19, 0.07], [-0.01, 30, 0.17], [-1.08, 43, 0.29], [-7.00, 56, 0.45]], "worst": -303, "even": 0, "climbs": [1776, 17, 24, 11, 509, 17, 39, 16], "never": [5000, 5000], "50 runs": [45, 25], "rare": [3, 31, 24],
                 "cart": [[0.0084, 51, 11, 1], [0.085, 46, 36, 2], [0.70, 26, 58, 4], [4.1, -96, 75, 7]], "single carts": [125, 480, 287, 21], "sizes": [219, 249, 24], "best": [457, 11, 465, 16], "search": [273, 40, 162, 20, 486, 4, 30, 11], "third": 4, "stored": [7, -17, -48]}
        page = json.loads((here / "data/trust.json").read_text())
        h = np.array(page["stages"]["after 300"])
        stored = [[float(s.one["worth"](P, R, s.softmax(h + size * g / length(g))) - J(s.softmax(h))) for g in np.array(page["batches"]["after 300"])] for size in (10, 30)]
        edges = np.array(r["edge"])
        move = edges[:, 1:, 1] - edges[:, :1, 1]
        mean = lambda k: [round(float(np.mean(x := r["fresh"][k]["last"]))), round(float(np.std(x, ddof=1) / len(x) ** 0.5))]
        two_digits = lambda x: float(f"{x:.2g}")
        real |= {"edge": [[round(x[0], 2), percent(x[2] + 1e-9), round(cliff["300, exact"][KLS.index(d)], 2)] for d in (0.001, 0.01, 0.1, 1.0) for x in [cliff[f"300, 10, natural, {d}"]]], "worst": round(cliff["300, 10, natural, 1.0"][3]), "even": cliff["0, 10, natural, 0.1"][2],
                 "climbs": [r["climbs"][f"{a}, {b}"][0] for a, b in (("even", "plain 0.1"), ("even", "KL 0.01"), ("even", "length 1"), ("even", "length 3"), ("even", "plain 0.3"), ("habit", "KL 0.01"), ("habit", "length 1"), ("habit", "length 3"))], "never": [r["climbs"][f"habit, plain {k}"][0] for k in (0.1, 0.3)],
                 "50 runs": [percent(cliff[f"300, 50, {k}, 0.1"][2]) for k in ("natural", "plain")], "rare": [r["rare natural"]["rooms"], *(percent(r[f"rare {k}"]["share"]) for k in ("natural", "plain"))],
                 "cart": [[two_digits(edges[:, i + 1, 0].mean()), round(move[:, i].mean()), round(move[:, i].std(ddof=1) / 10 ** 0.5), int((move[:, i] < 0).sum())] for i in (2, 4, 6, 8)], "single carts": [round(edges[i, j, 1]) for i in (8, 5) for j in (0, 7)],
                 "sizes": [round(r["over sizes"][k]) for k in ("trpo", "adam", "error")], "best": mean("trpo, 0.01") + mean("adam, 0.03"), "search": [*mean("trpo, 0.1"), *mean("natural, 0.1"), *mean("natural, 0.01"), *(percent(r["fresh"][f"trpo, {k}"]["halved"]) for k in ("0.1", "0.01"))], "third": int((edges[:, -1, 1] > edges[:, 0, 1] / 3).sum()), "stored": [sum(x < -1 for x in stored[0]), round(min(stored[0])), round(min(stored[1]))]}
    wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


if __name__ == "__main__":
    main()
