"""Checks of chapter 34.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  physics    the pendulum against Gymnasium's Pendulum-v1, states and rewards, from random states
  imagine    the promise for a plan, with the true physics as the model, is what Gymnasium pays for the same torques
  fit        three recorded steps give back the matrices of the cart; five steps of the pendulum give the physical constants, computed by hand
  growth     error of a factor that is 0.01 too high, against (f + 0.01)^k - f^k; the bound is never broken in 2000 random linear worlds
  top        two starts a hair apart: near the top their distance grows by the larger root of l^2 - 2.0375 l + 1, near the bottom it does not grow
  best plan  backward recursion for the exact best plan of the cart against one large least-squares problem; CEM comes within 0.5 % with many rounds
  slip       cost of the best plan of the friction model when the wheels slip, against a loop written out by hand
  chance     the example with two worlds: best fixed plan and best policy by listing them
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before they were computed. A pilot with 2 to 8 models had shown the learning curve, the horizons 10 to 30 with the
             true physics and the first sign of P3, so P3 uses new models and nothing is predicted about the others
  P1         a model from 3 learned runs: a new plan only every 10 moves costs at least 60 points of return compared with a new plan every move
  P2         errors of the learned model grow by more than a factor of 5 from step 5 to step 15 near the top, and by less than 5 near the bottom (medians)
  P3         the promise of a plan chosen as the best of 1000 is more above the truth than the promise of a random plan, by more than 2 standard errors
             (pilot: scatter 3 between models, so 20 models see a difference of 1.9)
  P4         with the learned model, planning 40 moves ahead gives a lower return than 20, with the same number of plans
"""
import json
import sys
from multiprocessing import Pool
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
SEEDS, RUNS, MODELS, AHEAD = (2, 2, 4, (5, 20)) if smoke else (10, 5, 20, (5, 10, 15, 20, 30, 40))
results = {"seeds": SEEDS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"34-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


mean_se = lambda x: [float(np.mean(x)), float(np.std(x, ddof=1) / len(x) ** 0.5)]
rewards = lambda run: float(s.total(run))


# ================================================================ the long experiments, each a function of one seed
def learning(seed):
    """Returns per run, for a network that sees the angle, one that sees its sine and cosine, and a linear fit to five steps."""
    out, models = {}, []
    record, model = s.learn_to_swing(RUNS, seed, watch=lambda model, record: models.append(model))
    out["plain"] = [rewards(r) for r in record]
    out["reach"] = [float(np.abs(r[0][:, 0] - np.pi).max()) for r in record[:1]]
    out["sines"] = [rewards(r) for r in s.learn_to_swing(1, seed, s.sines, 4)[0]]
    states, actions, new = (x[:5] for x in s.transitions(record[:1]))
    A, B = s.fit_linear(np.c_[np.sin(states[:, 0]), states[:, 1]], actions, new - states)
    linear = lambda state, torque: state + np.concatenate([np.sin(state[..., :1]), state[..., 1:]], -1) @ A.T + torque @ B.T
    out["A"], out["B"] = A.tolist(), B.tolist()
    rng = np.random.default_rng(1000 + seed)
    out["linear"] = rewards(s.drive(s.pendulum, linear, s.pendulum_reward, s.HANGING, 200, 20, 2, rng))
    out["true"] = rewards(s.drive(s.pendulum, s.pendulum, s.pendulum_reward, s.HANGING, 200, 20, 2, rng))
    balance = np.array([[np.arcsin(6 / 15), 0.0]])                 # here the full torque just carries the rod
    out["belief"] = [float((m(balance, np.array([[-2.0]])) - balance)[0, 1]) for m in models[:2]]
    model = models[-1] if RUNS < 4 else models[3]                  # the random run and 3 learned runs
    for every in (1, 5, 10, 20):
        for name, m in (("model", model), ("physics", s.pendulum)):
            out[f"every {every} {name}"] = rewards(s.drive(s.pendulum, m, s.pendulum_reward, s.HANGING, 200, 20, 2, np.random.default_rng(2000 + seed), every=every))
    if seed < 5:
        for name, m in (("model", model), ("physics", s.pendulum)):    # added after the first full run, to find out why rare looks cost so much
            out[f"thorough {name}"] = rewards(s.drive(s.pendulum, m, s.pendulum_reward, s.HANGING, 200, 20, 2, np.random.default_rng(6000 + seed), every=10, rounds=8, count=400, keep=40))
        for moves in AHEAD:
            for name, m in (("model", model), ("physics", s.pendulum)):
                run = s.drive(s.pendulum, m, s.pendulum_reward, s.HANGING, 200, moves, 2, np.random.default_rng(3000 + seed))
                out[f"ahead {moves} {name}"] = rewards(run)
                if moves == 5:
                    out[f"height {name}"] = float(np.degrees(np.abs(s.wrap(run[0][:, 0])).min()))     # the smallest angle from the top
    rng = np.random.default_rng(4000 + seed)
    for name, middle in (("top", 0.0), ("bottom", np.pi)):
        real = np.c_[middle + rng.uniform(-0.05, 0.05, 200), np.zeros(200)]
        guess, errors = real.copy(), []
        for _ in range(20):
            torque = rng.uniform(-0.3, 0.3, (200, 1))
            real, guess = s.pendulum(real, torque), model(guess, torque)
            errors.append(np.median(np.abs(real[:, 0] - guess[:, 0])))
        out[f"error {name}"] = [float(e) for e in errors]
    return out


def optimism(seed):
    """A model of the random run alone. Promise and truth of the plan that looks best among 1, 10, ... random plans."""
    rng = np.random.default_rng(5000 + seed)
    model = s.Model(s.plain, 3, 2, 5000 + seed).fit(*s.transitions([s.random_run(s.pendulum, s.HANGING, 200, 2, rng)]))
    rows = []
    for _ in range(12):
        state = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-3, 3)])
        plans = rng.uniform(-2, 2, (3000, 20, 1))
        promise, truth = (s.imagine(m, s.pendulum_reward, state, plans) for m in (model, s.pendulum))
        row = []
        for n in (1, 10, 100, 1000):
            chosen = [i + int(np.argmax(promise[i:i + n])) for i in range(0, 3000, n)]
            row.append([promise[chosen].mean(), truth[chosen].mean(), truth.max()])
        rows.append(row)
    return np.mean(rows, 0).tolist()


pool = Pool(2)                                                      # before any training in this process
learned, chosen = pool.map_async(learning, range(SEEDS), 1), pool.map_async(optimism, range(MODELS), 1)

# ================================================================ the physics
env, rng = gym.make("Pendulum-v1").unwrapped, np.random.default_rng(34)
gap = 0
for _ in range(2000):
    state, torque = np.array([rng.uniform(-7, 7), rng.uniform(-8, 8)]), rng.uniform(-3, 3, 1)
    env.reset()
    env.state = state.copy()
    _, pay, *_ = env.step(torque)
    mine, clipped = s.pendulum(state, torque), np.clip(torque, -2, 2)
    gap = max(gap, np.abs(mine - env.state).max(), abs(pay - s.pendulum_reward(state, clipped)))
check("correctness", "physics", gap < 1e-9, f"2000 random steps, largest difference {gap:.0e}")

gap = 0
for _ in range(20):
    state, plan = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3)]), rng.uniform(-2, 2, (20, 1))
    env.reset()
    env.state = state.copy()
    paid = sum(env.step(a)[1] for a in plan)
    gap = max(gap, abs(paid - s.imagine(s.pendulum, s.pendulum_reward, state, np.stack([plan, 0 * plan]))[0]))
check("correctness", "imagine", gap < 1e-9, f"20 plans of 20 moves, largest difference {gap:.0e}")

# ================================================================ fits
state, push = np.array([[0.0, 0.0], [1.0, 1.0], [2.9, 1.9]]), np.array([[1.0], [1.0], [1.0]])
new = np.array([[1.0, 1.0], [2.9, 1.9], [5.61, 2.71]])               # by hand: 0.9 v + 1, then the position moves by the new speed
A, B = s.fit_linear(state, push, new)
cart_ok = np.allclose(A, [[1, 0.9], [0, 0.9]]) and np.allclose(B, [[1], [1]]) and np.allclose(s.cart(state, push), new)
run = s.transitions([s.random_run(s.pendulum, s.HANGING, 5, 2, rng)])
C, D = s.fit_linear(np.c_[np.sin(run[0][:, 0]), run[0][:, 1]], run[1], run[2] - run[0])
hand = np.array([[0.05 * 0.75, 0.05, 0.05 * 0.15], [0.75, 0, 0.15]])
check("correctness", "fit", cart_ok and np.allclose(np.c_[C, D], hand, atol=1e-6), f"cart {A.round(6).tolist()}, pendulum {np.c_[C, D].round(4).tolist()}")

# ================================================================ growing errors
steps, grown = np.arange(1, 41), {}
for f in (0.9, 1.0, 1.1):
    a = b = 1.0
    path = []
    for _ in steps:
        a, b = f * a, (f + 0.01) * b
        path.append(b - a)
    grown[f] = path
ok = all(np.allclose(grown[f], (f + 0.01) ** steps - f ** steps) for f in grown)
tightest = 0
for _ in range(2000):
    n = int(rng.integers(1, 5))
    M = rng.normal(size=(n, n))
    wrong = M + 0.05 * rng.normal(size=(n, n))
    L, x = np.linalg.norm(wrong, 2), rng.normal(size=n)             # the largest stretch of the model
    y, worst = x.copy(), 0
    for k in range(1, 11):
        worst = max(worst, np.linalg.norm(wrong @ x - M @ x))       # largest one-step error along the real track
        x, y = M @ x, wrong @ y
        bound = worst * sum(L ** i for i in range(k))
        tightest = max(tightest, np.linalg.norm(x - y) / bound)
check("correctness", "growth", ok and tightest <= 1 + 1e-9, f"after 20 steps {[round(grown[f][19], 3) for f in grown]}; largest error in 2000 worlds is {tightest:.3f} of the bound")

root = 1.01875 + (1.01875 ** 2 - 1) ** 0.5
near = {}
for name, middle in (("top", 0.0), ("bottom", np.pi)):
    a, b = np.array([middle, 0.0]), np.array([middle + 1e-9, 0.0])
    path = []
    for _ in range(40):
        a, b = s.pendulum(a, np.zeros(1)), s.pendulum(b, np.zeros(1))
        path.append(float(np.linalg.norm(b - a)) / 1e-9)
    near[name] = path
rate = (near["top"][39] / near["top"][19]) ** (1 / 20)
check("correctness", "top", abs(rate - root) < 1e-3 and max(near["bottom"]) < 5, f"factor per step {rate:.4f}, by hand {root:.4f}, doubles every {np.log(2) / np.log(root):.2f} steps; bottom: never more than {max(near['bottom']):.2f} times")

# ================================================================ the best plan of the cart
START, H = np.array([-9.0, 0.0]), 12


def recursion(keep, moves, price=10.0):
    """The best push for every number of remaining moves, from the last move backwards. Returns the factors and the matrix of the cost to go."""
    A, B = np.array([[1, keep], [0, keep]]), np.array([[1.0], [1.0]])
    P, gains = np.zeros((2, 2)), []
    for _ in range(moves):
        K = np.linalg.solve(price + B.T @ P @ B, B.T @ P @ A)
        P = np.eye(2) + price * K.T @ K + (A - B @ K).T @ P @ (A - B @ K)
        gains.append(K)
    return gains[::-1], P


def big_least_squares(keep, state, moves, price=10.0):
    """All moves at once: every position and speed is linear in the pushes."""
    A, B = np.array([[1, keep], [0, keep]]), np.array([1.0, 1.0])
    G, c = np.zeros((2 * moves, moves)), np.zeros(2 * moves)
    for t in range(moves):
        c[2 * t:2 * t + 2] = np.linalg.matrix_power(A, t) @ state
        for j in range(t):
            G[2 * t:2 * t + 2, j] = np.linalg.matrix_power(A, t - 1 - j) @ B
    plan = np.linalg.solve(G.T @ G + price * np.eye(moves), -G.T @ c)
    return plan, float(((G @ plan + c) ** 2).sum() + price * (plan ** 2).sum())


def cost(plan, state, keep=0.9, slip=False):
    """What a plan costs, written out as a loop over plain numbers."""
    p, v, out = float(state[0]), float(state[1]), 0.0
    for a in np.ravel(plan):
        out += p * p + v * v + 10 * a * a
        if slip and abs(a) > 1:
            a = 0.5 if a > 0 else -0.5
        v = keep * v + a
        p += v
    return out, p


def looking(model_keep, slip=False):
    """Exact planning with a model, a new plan after every move."""
    state, out = START.copy(), 0.0
    for _ in range(H):
        a = big_least_squares(model_keep, state, H)[0][0]
        out += state @ state + 10 * a * a
        effect = 0.5 * np.sign(a) if slip and abs(a) > 1 else a
        v = 0.9 * state[1] + effect
        state = np.array([state[0] + v, v])
    return float(out), float(state[0])


plan, best = big_least_squares(0.9, START, H)
by_recursion = float(START @ recursion(0.9, H)[1] @ START)
score = lambda plans: s.imagine(s.cart, s.cart_reward, START, plans)
found = {}
for name, search in (("shoot 1000", lambda r: s.shoot(score, H, 1, 2, r)), ("shoot 10000", lambda r: s.shoot(score, H, 1, 2, r, 10_000)), ("cem 300", lambda r: s.cem(score, H, 1, 2, r)),
                     ("cem 1000", lambda r: s.cem(score, H, 1, 2, r, rounds=10)), ("cem 10000", lambda r: s.cem(score, H, 1, 2, r, rounds=10, count=1000, keep=100))):
    found[name] = float(np.mean([-score(search(np.random.default_rng(k))[None])[0] for k in range(20)]))
check("correctness", "best plan", abs(best - by_recursion) < 1e-8 and abs(cost(plan, START)[0] - best) < 1e-8 and np.abs(plan).max() < 2 and best <= min(found.values()) and found["cem 10000"] < 1.005 * best,
      f"exact {best:.2f} and {by_recursion:.2f}, plan {plan.round(2).tolist()}, found by search {({k: round(v, 1) for k, v in found.items()})}")

believed, promised = big_least_squares(1.0, START, H)
cart = {"promise": promised, "blind": cost(believed, START), "look": looking(1.0), "right model": looking(0.9), "slip blind": cost(plan, START, slip=True), "slip look": looking(0.9, True)}
gentle = np.clip(plan, -1, 1)                                        # projected descent finds the best plan with pushes up to 1
A9, G = np.array([[1, 0.9], [0, 0.9]]), None
slope = lambda a, h=1e-5: np.array([(cost(a + h * e, START)[0] - cost(a - h * e, START)[0]) / (2 * h) for e in np.eye(H)])
for _ in range(4000):
    gentle = np.clip(gentle - 5e-4 * slope(gentle), -1, 1)
cart["gentle"] = cost(gentle, START)[0]
quiet = rng.uniform(-1, 1, (40, 1))                                  # pushes up to 1 never slip, so the friction model is perfect on them
states = [START]
for a in quiet:
    states.append(s.slippery_cart(states[-1], a))
A, B = s.fit_linear(np.array(states[:-1]), quiet, np.array(states[1:]))
perfect = np.abs(np.array(states[:-1]) @ A.T + quiet @ B.T - np.array(states[1:])).max()
mine = -s.imagine(s.slippery_cart, s.cart_reward, START, plan[None, :, None])[0]
check("correctness", "slip", abs(mine - cart["slip blind"][0]) < 1e-9 and perfect < 1e-12, f"cost {mine:.1f} instead of {best:.1f}; error of the fitted model on its 40 steps {perfect:.0e}")
print("      cart:", {k: np.round(v, 2).tolist() for k, v in cart.items()})

# ================================================================ a fixed plan and chance
# one coin decides at the first step to the left whether the second room pays 30 for "up" or for "down"; the right side pays 20 for sure
pays = lambda first, second, coin: 20 if first == "right" else 30 * (second == ("up" if coin else "down"))
plans = max(np.mean([pays(a, b, coin) for coin in (0, 1)]) for a in ("left", "right") for b in ("up", "down"))
policies = max(np.mean([pays(a, (c, d)[coin], coin) for coin in (0, 1)]) for a in ("left", "right") for c in ("up", "down") for d in ("up", "down"))
check("correctness", "chance", (plans, policies) == (20, 30), f"best plan {plans}, best policy {policies}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ================================================================ the long experiments
learned, chosen = learned.get(), np.array(chosen.get())
pool.close()
curves = {k: [mean_se([d[k][i] for d in learned]) for i in range(len(learned[0][k]))] for k in ("plain", "sines")}
single = {k: mean_se([d[k] for d in learned]) for k in ("linear", "true")}
every = {k: mean_se([d[k] for d in learned]) for k in learned[0] if k.startswith("every")}
ahead = {k: mean_se([d[k] for d in learned if k in d]) for k in learned[0] if k.startswith("ahead")}
errors = {k: np.median([d[f"error {k}"] for d in learned], 0) for k in ("top", "bottom")}
print("      returns per run:", {k: np.round(v, 0).tolist() for k, v in curves.items()}, {k: np.round(v, 1).tolist() for k, v in single.items()})
print("      new plan every n moves:", {k[6:]: np.round(v, 0).tolist() for k, v in every.items()})
thorough = {k: mean_se([d[k] for d in learned if k in d]) for k in learned[0] if k.startswith("thorough")}
print("      every 10 moves with 3200 plans:", {k[9:]: np.round(v, 0).tolist() for k, v in thorough.items()})
print("      planning ahead:", {k[6:]: np.round(v, 0).tolist() for k, v in ahead.items()})
print("      errors after 1, 5, 15, 20 steps:", {k: v[[0, 4, 14, 19]].round(5).tolist() for k, v in errors.items()})
bias = chosen[:, :, 0] - chosen[:, :, 1]
extra = bias[:, 3] - bias[:, 0]
print("      extra optimism of the best of 1000: median", np.median(extra).round(1), "grew in", int((extra > 0).sum()), "models")
print("      best of 1, 10, 100, 1000: promise", chosen[:, :, 0].mean(0).round(1), "truth", chosen[:, :, 1].mean(0).round(1), "promise - truth", bias.mean(0).round(1), "scatter", bias.std(0, ddof=1).round(1), "really best of 3000", chosen[:, 0, 2].mean().round(1))
results.update(cart=cart, best=best, plan=plan.tolist(), found=found, near=near, grown={str(k): v for k, v in grown.items()}, curves=curves, single=single, every=every, thorough=thorough, ahead=ahead, errors={k: v.tolist() for k, v in errors.items()},
               optimism={"promise": chosen[:, :, 0].mean(0).tolist(), "truth": chosen[:, :, 1].mean(0).tolist(), "bias": bias.mean(0).tolist(), "extra": mean_se(extra), "all": bias.tolist()}, all={k: [d[k] for d in learned] for k in ("plain", "sines", "linear", "true", "reach")})

# the game with six pushes: all 9^6 plans
games = np.stack(np.meshgrid(*[np.arange(-4, 5) / 2] * 6, indexing="ij"), -1).reshape(-1, 6)
ends = {}
for keep in (1.0, 0.9):
    p, v = np.full(len(games), -9.0), np.zeros(len(games))
    for t in range(6):
        v = keep * v + games[:, t]
        p += v
    ends[keep] = p, v
paper = (ends[1.0][0] == 0) & (ends[1.0][1] == 0)
real_miss = (np.abs(ends[0.9][0]) + np.abs(ends[0.9][1]))[paper]
simple = np.flatnonzero((games == [1, 1, 1, -1, -1, -1]).all(1))[0]


def drift(start, steps):
    """Two pendulums without a motor, gravity 5 % wrong, as in the second play part. Difference in degrees."""
    a, w, b, u = start, 0.0, start, 0.0
    for _ in range(steps):
        w += 0.05 * 15 * np.sin(a)
        a += 0.05 * w
        u += 0.05 * 15 * 1.05 * np.sin(b)
        b += 0.05 * u
    return round(float(np.degrees(abs(a - b))), 2)


one = lambda x: round(float(x), 1)
want = {"paper plans": [375, True], "simple plan": [-2.39, -0.73], "growth": [0.030, 0.220, 1.335], "drift": [0.54, 6.87, 0.22], "doubling": [1.213, 3.6], "search": [224.9, 324.2, 284.6, 246.7, 228.9], "first push": 1.92,
        "look": [228.0, 329.4, -5.5, 228.3, -0.01, 224.9, 0.05], "more": [46, 1.5], "slip": [789.2, 370.0, 244.5], "free pushes": [5.6, -2.9]}
real = {"paper plans": [int(paper.sum()), bool(real_miss.min() > 2.5)], "simple plan": [round(float(e[simple]), 2) for e in ends[0.9]], "growth": [round(grown[f][19], 3) for f in grown], "drift": [drift(0.05, 10), drift(0.05, 20), drift(np.pi - 0.05, 20)],
        "doubling": [round(root, 3), one(np.log(2) / np.log(root))], "search": [one(x) for x in (best, found["shoot 1000"], found["shoot 10000"], found["cem 300"], found["cem 1000"])], "first push": round(float(plan[0]), 2),
        "look": [one(promised), one(cart["blind"][0]), round(cart["blind"][1], 2), one(cart["look"][0]), round(cart["look"][1], 2), one(cart["right model"][0]), round(cart["right model"][1], 2)],
        "more": [round(100 * (cart["blind"][0] / best - 1)), one(100 * (cart["look"][0] / best - 1))], "slip": [one(cart["slip blind"][0]), one(cart["slip look"][0]), one(cart["gentle"])], "free pushes": [one(x) for x in big_least_squares(0.9, START, H, 1e-6)[0][:2]]}
if not smoke:                                                       # simulated numbers of the text, with the digits it gives
    whole = lambda x: round(float(x))
    want |= {"runs": [-1739, -805, -494, -453, -380, -380], "good": [3, 9, 9, 10], "sines": [-482, 6], "linear": -380, "true": -381, "every": [-380, -378, -566, -519, -1120, -1160], "thorough": [-370, -369],
             "ahead": [-1214, -422, -395, -381, -365, -375, -1215, -423, -392, -380, -365, -370], "bias": [-130, -123, -104, -116, 12, 17], "errors": [0.007, 2.285, 0.026, 1.303], "reach": [87, 11],
             "belief": [0.46, 0.01], "height": [91, 92]}
    real |= {"runs": [whole(x[0]) for x in curves["plain"]], "good": [sum(d["plain"][i] > -400 for d in learned) for i in range(1, 5)], "sines": [whole(curves["sines"][1][0]), sum(d["sines"][1] > -400 for d in learned)], "linear": whole(single["linear"][0]), "true": whole(single["true"][0]),
             "every": [whole(every[f"every {n} {m}"][0]) for n in (1, 10, 20) for m in ("model", "physics")], "thorough": [whole(thorough[f"thorough {m}"][0]) for m in ("model", "physics")],
             "ahead": [whole(ahead[f"ahead {n} model"][0]) for n in AHEAD] + [whole(ahead[f"ahead {n} physics"][0]) for n in AHEAD], "bias": [whole(x) for x in chosen[:, :, :2].mean(0)[[0, 3]].ravel()] + [whole(np.median(extra)), int((extra > 0).sum())],
             "errors": [round(float(np.degrees(errors[k][i])), 3) for k in ("top", "bottom") for i in (0, 19)], "reach": [round(float(np.degrees(max(d["reach"][0] for d in learned)))), round(float(np.degrees(min(d["reach"][0] for d in learned))))]}
    real["belief"], real["height"] = [round(x, 2) for x in learned[0]["belief"]], [whole(min(d[f"height {m}"] for d in learned if "height model" in d)) for m in ("model", "physics")]
    print("      for the text:", real)
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", every["every 1 model"][0] - every["every 10 model"][0] >= 60, f"{every['every 1 model'][0]:.0f} with a new plan every move, {every['every 10 model'][0]:.0f} every 10 moves")
check("prediction", "P2", errors["top"][14] > 5 * errors["top"][4] and errors["bottom"][14] < 5 * errors["bottom"][4], f"factors {errors['top'][14] / errors['top'][4]:.1f} and {errors['bottom'][14] / errors['bottom'][4]:.1f}")
check("prediction", "P3", mean_se(extra)[0] > 2 * mean_se(extra)[1], f"{mean_se(extra)[0]:.1f} more, standard error {mean_se(extra)[1]:.1f}, {MODELS} models")
check("prediction", "P4", ahead["ahead 40 model"][0] < ahead["ahead 20 model"][0] if not smoke else True, "not run" if smoke else f"{ahead['ahead 40 model'][0]:.0f} against {ahead['ahead 20 model'][0]:.0f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
