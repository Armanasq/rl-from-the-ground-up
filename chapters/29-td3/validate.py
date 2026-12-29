"""Checks of chapter 29.   python validate.py [--smoke | --text | --tune | --why]

correctness  must pass; compared with answers that scratch.py did not produce
  decision   promise and truth of one decision against e^2 / 4 and the integral for the lower of two critics, done by hand
  repeated   the same for many decisions in a row, against the sum of a geometric series
  exact      the values on the grid against the formula of chapter 27 on a rail whose walls are far away, with and without noise in the pushes
  shift      what the noise in the target does to the true values, against the costs of noise worked out in chapter 27, with the cut of the noise
  walls      the values between the walls against simulated runs, for the best rule, with and without the noise of the target
  target     TD3's target by hand: lower value, cut noise, cut action, ended run
  twins      both critics of a learner in one network with twice as many learners against two separate ones
  DDPG       td3 without its three parts against the ddpg of chapter 28, weight by weight, after the same moves
  delay      the number of steps of the actor and of the copies
  luck       random numbers in the reward average 0 and do not touch the states
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P8, word for word in predictions.txt, written before the runs. P8 has a run of its own at the end, which --why repeats alone
tuning       three step sizes for every variant on seeds of their own, stored in data/tuning.json by --tune
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
rail = s.before["rail"]
LUCK, STEPS = 10.0, (3e-4, 1e-3, 3e-3)
CROWD, MOVES, EVERY = (2, 1500, 250) if smoke else (30, 10_000, 1000)     # rail
RIDERS, LONG, OFTEN = (2, 1300, 650) if smoke else (10, 12_000, 1000)   # pendulum
LAST = 4                                                                # the last checks of a run on the rail are averaged


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"29-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- learners, judged with exact values
def judge_rail(actor, critics, memory, exact, best, smooth):
    """For every learner, in 200 states of its memory at the actor's own push: the first critic minus the truth, the first critic
    minus the truth about the policy with the noise of the target, the first minus the second critic, what the actor loses against the best rule, and the distance of the two critics."""
    states = memory.draw(200, np.random.default_rng(29))[0]
    with torch.no_grad():
        action = actor(states)
        first, second = 10 * s.twin_values(critics, states, action).numpy()
        push = exact.high * actor(torch.from_numpy(exact.grid).float()[None, :, None].expand(len(states), -1, -1))[..., 0].numpy()
    rows = []
    for i in range(len(states)):
        x, a = states[i, :, 0].double().numpy(), exact.high * action[i, :, 0].double().numpy()
        v = exact.values(push[i])
        own = exact.values(push[i], smooth) if smooth else v
        rows.append([(first[i] - exact.q(v, x, a)).mean(), (first[i] - exact.q(own, x, a)).mean(), (first[i] - second[i]).mean(), best - v @ exact.start, abs(first[i] - second[i]).mean()])
    return np.array(rows).T


def on_rail(job):
    name, step, seed, count = job
    torch.set_num_threads(1)
    start, rows, exact = time.time(), [], s.Exact(rail["Rail"]())
    rule, v = exact.best()

    def look(t, actor, critics, memory):
        if t >= 1500 and t % EVERY == 0:
            rows.append(judge_rail(actor, critics, memory, exact, v @ exact.start, s.PARTS[name].get("smooth", 0.2)))
    s.learn(s.Lucky(count, seed, LUCK), MOVES + 1, seed, look, gamma=0.8, lr=step, **s.PARTS[name])
    return name, step, np.array(rows), time.time() - start            # [check, quantity, learner]


def on_pendulum(job):
    name, seed = job
    torch.set_num_threads(1)
    start, rows = time.time(), []

    def look(t, actor, critics, memory):
        if t and t % OFTEN == 0:
            states = memory.draw(100, np.random.default_rng(29))[0]
            with torch.no_grad():
                action = actor(states)
                first, second = s.twin_values(critics, states, action).numpy()
            truth = s.true_values(s.Pendulums, actor, states, action)
            rows.append([s.test(s.Pendulums, actor), (first - truth).mean(1), (first - second).mean(1)])
    s.learn(s.Pendulums(RIDERS, seed), LONG + 1, seed, look, **s.PARTS[name])
    return name, np.array(rows), time.time() - start


def around(job):
    """By how much noise around the actor's push lowers the first critic, and by how much it lowers the true value. In next states, as in the targets."""
    name, seed, count, moves = job
    torch.set_num_threads(1)
    exact, rows = s.Exact(rail["Rail"]()), []
    noise, weight = s.bell(0.2, 41)
    noise = noise.clip(-0.5, 0.5)

    def look(t, actor, critics, memory):
        if t > 0.6 * moves and t % (moves // 10) == 0:
            new = memory.draw(200, np.random.default_rng(3))[3]
            with torch.no_grad():
                action = actor(new)
                said = lambda a: 10 * s.twin_values(critics, new, a)[0].double().numpy()
                learned = sum(w * said((action + float(d)).clamp(-1, 1)) for d, w in zip(noise, weight)) - said(action)
                push = 2 * actor(torch.from_numpy(exact.grid).float()[None, :, None].expand(count, -1, -1))[..., 0].numpy()
            for i in range(count):
                v, x, a = exact.values(push[i], s.PARTS[name].get("smooth", 0.2)), new[i, :, 0].double().numpy(), action[i, :, 0].double().numpy()
                true = sum(w * exact.q(v, x, 2 * (a + d).clip(-1, 1)) for d, w in zip(noise, weight)) - exact.q(v, x, 2 * a)
                rows.append((i, learned[i].mean(), true.mean()))
    s.learn(s.Lucky(count, seed, LUCK), moves + 1, seed, look, gamma=0.8, lr=3e-4, **s.PARTS[name])
    rows = np.array(rows)
    return name, np.array([rows[rows[:, 0] == i, 1:].mean(0) for i in range(count)]).tolist()


def why(count=10, moves=10_000):
    with get_context("spawn").Pool(2) as pool:
        found = dict(pool.map(around, [(name, 1300, count, moves) for name in ("TD3", "no noise in the target")]))
    for name, rows in found.items():
        learned, true = np.array(rows).T
        print(f"      {name}: noise lowers the critic by {-learned.mean():.3f}, the true value by {-true.mean():.3f}, {show('later moves together, extra', 4 * (true - learned))}", flush=True)
    return found


def film(job):
    """What the first critic of one learner promises along the rail, and the exact truth about its actor."""
    name, moves = job
    torch.set_num_threads(1)
    exact, frames = s.Exact(rail["Rail"]()), []
    states = torch.from_numpy(exact.grid).float()[None, :, None]

    def look(t, actor, critics, memory):
        if t >= 1000 and t % 50 == 0:
            with torch.no_grad():
                action = actor(states)
                promise = 10 * s.twin_values(critics, states, action)[0, 0].numpy()
            push = 2 * action[0, :, 0].double().numpy()
            smooth = 0.0 if name == "DDPG" else 0.2
            frames.append((t, promise, exact.values(push), exact.q(exact.values(push, smooth), exact.grid, push), push))
    s.learn(s.Lucky(1, 77, LUCK), moves + 1, 77, look, gamma=0.8, **s.PARTS[name])
    return name, [np.array(x) for x in zip(*frames)]


def show(name, x):
    return f"{name} {x.mean():.2f} +- {x.std(ddof=1) / len(x) ** 0.5:.2f}"


def tune():
    """Every variant gets the same three step sizes and the same ten learners. The smallest loss in the last checks wins."""
    table = {}
    with get_context("spawn").Pool(2) as pool:
        for name, step, rows, seconds in pool.imap_unordered(on_rail, [(name, step, 500, CROWD if smoke else 10) for name in s.PARTS for step in STEPS]):
            last = rows[-LAST:].mean(0)                               # [quantity, learner], the quantities of judge_rail
            table.setdefault(name, {})[str(step)] = [[float(x.mean()), float(x.std(ddof=1))] for x in last]
            print(f"      tuning {name}, step {step}: {show('too high', last[0])}, {show('own question', last[1])}, {show('first minus second', last[2])}, {show('loss', last[3])}, scatter {last.std(1, ddof=1).round(2).tolist()}, {seconds:.0f} s", flush=True)
    if not smoke:
        (here / "data/tuning.json").write_text(json.dumps(table, indent=1) + "\n")
    return table


def main():
    rng = np.random.default_rng(290)

    # ------------------------------------------------------------ closed forms
    n = 100_000 if smoke else 1_000_000
    # E min(x^2, x y) = 1/2 - (1 + pi/4) / pi for independent normal x, y. The lower of two promises is the truth plus e^2 / 2 times this
    low = 0.5 - (1 + np.pi / 4) / np.pi
    fine, seen = True, {}
    for critics, error, bend in ((1, 1.0, 1.0), (2, 1.0, 1.0), (1, 0.5, 2.0), (2, 0.5, 2.0)):
        promise, truth = s.promise_and_truth(n, critics, error, rng, bend)
        unit = error ** 2 / 4 / bend
        want = unit if critics == 1 else -unit + 2 * unit * low
        z = max(abs(promise.mean() - want) / promise.std(), abs(truth.mean() + unit) / truth.std()) * n ** 0.5
        fine &= z < 4.5
        seen[f"{critics}, {error}, {bend}"] = [float(promise.mean()), float(truth.mean()), float(want), float(z)]
    check("correctness", "decision", fine, "; ".join(f"{k}: promise {v[0]:.4f} (by hand {v[2]:.4f}), truth {v[1]:.4f}" for k, v in seen.items()))
    results.update(decision=seen, low=float(low))
    promise, truth = s.repeated(n // 50, 1, 0.2, 0.97, 200, rng)
    series = 0.01 * (1 - 0.97 ** 200) / 0.03
    z = max(abs(promise.mean() - series) / promise.std(), abs(truth.mean() + series) / truth.std()) * len(promise) ** 0.5
    check("correctness", "repeated", z < 4.5, f"promise {promise.mean():.4f}, truth {truth.mean():.4f}, series {series:.4f}")

    # ------------------------------------------------------------ exact values
    world = rail["Rail"]()
    wide = s.Exact(world, wall=9.0, high=9.0, n=901)
    gaps = [abs(wide.values(-k * wide.grid, noise / 9, 1.0) @ wide.start - rail["worth"](world, np.array([[k]]), noise)) for k, noise in ((0.5, 0.0), (0.3, 0.0), (0.7, 0.2), (0.5, 0.2))]
    check("correctness", "exact", max(gaps) < 0.01, f"four rules, differences {np.round(gaps, 4).tolist()} for values around -10")
    exact = s.Exact(world)
    rule, v = exact.best()
    noisy = exact.values(rule, 0.2)
    runs, off = 20_000 if smoke else 400_000, []
    for smooth, u in ((0.0, v), (0.2, noisy)):
        x, total = rng.normal(size=runs), 0
        x = x[np.abs(x) < 3]
        for t in range(60):
            a = (np.interp(x, exact.grid, rule) + 2 * (smooth * rng.normal(size=len(x))).clip(-0.5, 0.5)).clip(-2, 2)
            total = total + 0.8 ** t * (-3 * x ** 2 - 4 * a ** 2)
            x = (x + a + 0.5 * rng.normal(size=len(x))).clip(-3, 3)
        off.append((total.mean() - u @ exact.start) / total.std() * len(total) ** 0.5)
    check("correctness", "walls", max(map(abs, off)) < 4.5, f"values {v @ exact.start:.2f} and {noisy @ exact.start:.2f}, simulated runs differ by {np.round(off, 1).tolist()} standard errors; best pushes at 1 and 2 {np.interp([1, 2], exact.grid, rule).round(3).tolist()}")
    results["exact"] = [float(v @ exact.start), float(noisy @ exact.start)]
    # noise with spread 0.4, cut off at 1, costs (4 + 0.8 * 5) times its average square in every move, from the next move on
    z = np.linspace(-8, 8, 400_001)
    p = np.exp(-z * z / 2) / np.exp(-z * z / 2).sum()
    want = -0.8 / 0.2 * 8 * 0.16 * (p * z.clip(-2.5, 2.5) ** 2).sum()
    shift = exact.q(noisy, exact.grid, rule) - exact.q(v, exact.grid, rule)
    check("correctness", "shift", abs(shift - want).max() < 0.02, f"noise in the target lowers the true q by {-shift.max():.3f} to {-shift.min():.3f}, by hand {-want:.3f}")
    results["shift"] = float(shift @ exact.start)

    # ------------------------------------------------------------ the parts of the program
    class Fixed(torch.nn.Module):
        def __init__(self, f):
            super().__init__()
            self.f = f

        def forward(self, *x):
            return self.f(*x)
    actor = Fixed(lambda state: torch.full((*state.shape[:-1], 1), 0.9))
    critics = Fixed(lambda state, action: action[..., 0] * torch.tensor([[-10.0], [-20.0]]))          # first critic -10 a, second -20 a
    reward, ended, new = torch.zeros(1, 40_000), torch.zeros(1, 40_000), torch.zeros(1, 40_000, 1)
    ended[0, 0] = 1.0
    reward[0, 0] = 7.0
    y = s.td3_target(actor, critics, reward, new, ended, 0.5, 0.2, 0.5, True)[0].numpy()
    # half of the second critic: -10 a with a = 0.9 + noise, at most 1. Noise is cut at -0.5, so a lies between 0.4 and 1
    a = -y[1:] / 10
    z = np.linspace(-6, 6, 200_001)
    p = np.exp(-z * z / 2) / np.exp(-z * z / 2).sum()
    want = ((0.9 + (0.2 * z).clip(-0.5, 0.5)).clip(-1, 1) * p).sum()
    single = s.td3_target(actor, critics, reward, new, ended, 0.5, 0.0, 0.5, False)[0, 1].item()
    check("correctness", "target", y[0] == 7 and abs(a.min() - 0.4) < 1e-5 and abs(a.max() - 1) < 1e-6 and abs(a.mean() - want) < 4.5 * a.std() / 200 and abs(single + 4.5) < 1e-6,
          f"ended run {y[0]}, actions from {a.min():.3f} to {a.max():.3f}, average {a.mean():.4f}, by hand {want:.4f}; one critic without noise {single:.3f}, by hand -4.5")

    torch.manual_seed(3)
    both, state, action = s.Critic(4, 3, 1), torch.randn(2, 5, 3), torch.randn(2, 5, 1)
    alone = [s.Critic(2, 3, 1) for _ in range(2)]
    for i, net in enumerate(alone):
        for mine, whole in zip(net.parameters(), both.parameters()):
            mine.data = whole.data[2 * i:2 * i + 2].clone()
    values = s.twin_values(both, state, action)
    gap = max((values[i] - alone[i](state, action)).abs().max().item() for i in range(2))
    check("correctness", "twins", gap < 1e-6, f"largest difference {gap:.0e}")

    torch.manual_seed(4)
    actor, critics = s.Actor(2, 3, 1), s.Critic(4, 3, 1)
    old_actor, old_critic = s.Actor(2, 3, 1), s.Critic(2, 3, 1)
    for mine, theirs in zip(old_actor.parameters(), actor.parameters()):
        mine.data = theirs.data.clone()
    for mine, theirs in zip(old_critic.parameters(), critics.parameters()):
        mine.data = theirs.data[:2].clone()
    s.td3(s.Pendulums(2, 7), actor, critics, 300, 7, first=64, **s.PARTS["DDPG"])
    s.before["ddpg"](s.Pendulums(2, 7), old_actor, old_critic, 300, 7, first=64)
    gap = max(max((a - b).abs().max().item() for a, b in zip(old_actor.parameters(), actor.parameters())), max((a - b[:2]).abs().max().item() for a, b in zip(old_critic.parameters(), critics.parameters())))
    check("correctness", "DDPG", gap < 1e-4, f"236 steps of learning, largest difference of a weight {gap:.0e}")

    counts = {"actor": 0, "copies": 0}
    follow, step = s.td3.__globals__["follow"], torch.optim.Adam.step
    def counting(*x):
        counts["copies"] += 1
        return follow(*x)
    def stepping(self, *x):
        counts["actor"] += 1
        return step(self, *x)
    s.td3.__globals__["follow"], torch.optim.Adam.step = counting, stepping
    s.td3(s.Pendulums(1, 0), s.Actor(1, 3, 1), s.Critic(2, 3, 1), 164, 0, first=64)
    s.td3.__globals__["follow"], torch.optim.Adam.step = follow, step
    check("correctness", "delay", counts == {"actor": 150, "copies": 100}, f"100 moves: {counts['actor']} steps of both optimisers (100 + 50), {counts['copies']} moves of copies (2 * 50)")

    plain, lucky, pays = s.Lucky(1000, 1), s.Lucky(1000, 1, LUCK), []
    for _ in range(50):
        push = rng.uniform(-2, 2, (1000, 1))
        (x, r, *_), (y, q, *_) = plain.step(push), lucky.step(push)
        assert np.array_equal(x, y)
        pays.append(q - r)
    pays = np.array(pays)
    check("correctness", "luck", abs(pays.mean()) < 4.5 * LUCK / pays.size ** 0.5 and abs(pays.std() / LUCK - 1) < 0.02, f"average {pays.mean():.3f}, spread {pays.std():.2f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ learners
    table = tune() if smoke else json.loads((here / "data/tuning.json").read_text())
    chosen = {name: float(min(steps, key=lambda x: steps[x][3][0])) for name, steps in table.items()}
    results.update(tuning=table, chosen=chosen)
    out, ride = {}, {}
    with get_context("spawn").Pool(2) as pool:
        for name, step, rows, seconds in pool.imap_unordered(on_rail, [(name, chosen[name], 900, CROWD) for name in s.PARTS]):
            out[name] = rows
            last = rows[-LAST:].mean(0)
            print(f"      rail, {name}, step {step}: {show('first critic too high by', last[0])}, {show('for its own question', last[1])}, {show('first minus second', last[2])}, {show('loss', last[3])}, {seconds:.0f} s", flush=True)
        for name, rows, seconds in pool.imap_unordered(on_pendulum, [(name, 900) for name in s.PARTS]):
            ride[name] = rows
            print(f"      pendulum, {name}: return {rows[:, 0].mean(1).round().tolist()}, too high {rows[:, 1].mean(1).round(1).tolist()}, first minus second {rows[:, 2].mean(1).round(2).tolist()}, {seconds:.0f} s", flush=True)
        reels = dict(pool.map(film, [("DDPG", 1500 if smoke else 5000), ("TD3", 1500 if smoke else 5000)]))
    if smoke:
        why(2, 1500)
    results["rail"] = {k: v.tolist() for k, v in out.items()}
    results["pendulum"] = {k: v.tolist() for k, v in ride.items()}
    if not smoke:
        np.savez_compressed(here / "data/figures.npz", **{f"{name} {what}": x.astype(np.float32) for name, reel in reels.items() for what, x in zip(("when", "promise", "truth", "own", "push"), reel)})
        predictions(results)
        eighth()
        text(results)
    save()


def gap(x, y):
    """The difference of two averages and its standard error."""
    return float(x.mean() - y.mean()), float((x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)) ** 0.5)


def predictions(r):
    last = {name: np.array(rows)[-LAST:].mean(0) for name, rows in r["rail"].items()}           # [quantity, learner]
    ride = {name: np.array(rows)[:, 0] for name, rows in r["pendulum"].items()}                 # [check, learner]
    parts, full, plain = [name for name in s.PARTS if name.startswith("no ")], last["TD3"], last["DDPG"]
    r["last"] = {name: [[float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5)] for x in rows] for name, rows in last.items()}
    high, loss = plain[0].mean(), plain[3].mean()
    check("prediction", "P1", 0.6 < high < 1.6, show("DDPG too high by", plain[0]))
    draws = np.random.default_rng(0).integers(CROWD, size=(10_000, CROWD))
    ratios = plain[0][draws].mean(1) / plain[3][draws].mean(1)
    r["ratio"] = [float(high / loss), *(float(x) for x in np.quantile(ratios, [0.025, 0.975]))]
    check("prediction", "P2", 1.3 < high / loss < 3, f"{high:.2f} / {loss:.2f} = {high / loss:.2f}, 95 % of resampled learners between {r['ratio'][1]:.2f} and {r['ratio'][2]:.2f}")
    r["higher"] = gap(last["no lower of two"][1], full[1])
    check("prediction", "P3", r["higher"][0] > 0.4, "{:.2f} +- {:.2f}".format(*r["higher"]))
    r["shifted"] = gap(last["no noise in the target"][0], full[0])
    check("prediction", "P4", 4.5 < r["shifted"][0] < 5.5, "{:.2f} +- {:.2f}".format(*r["shifted"]))
    r["losses"] = {name: gap(last[name][3], full[3]) for name in parts}
    check("prediction", "P5", all(abs(d) < 2.8 * e for d, e in r["losses"].values()), "; ".join(f"{name} loses {d:.2f} +- {e:.2f} more" for name, (d, e) in r["losses"].items()))
    slow = gap(ride["no waiting"][5], ride["TD3"][5])
    r["ends"] = {name: gap(ride[name][-1], ride["TD3"][-1]) for name in parts}
    r["slow"] = slow
    check("prediction", "P6", slow[0] > 200 and all(abs(d) < 2.8 * e for d, e in r["ends"].values()), f"after 6000 moves {slow[0]:.0f} +- {slow[1]:.0f}; at the end " + "; ".join(f"{name} {d:.0f} +- {e:.0f}" for name, (d, e) in r["ends"].items()))
    second = plain[2]
    check("prediction", "P7", 0 < second.mean() < 0.2 * high, f"{second.mean():.3f} +- {second.std(ddof=1) / len(second) ** 0.5:.3f} of {high:.2f}")


def save():
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def eighth():
    """P8, the only prediction that needs a run of its own."""
    results["why"] = why()
    extra = {name: 4 * (np.array(rows)[:, 1] - np.array(rows)[:, 0]) for name, rows in results["why"].items()}
    check("prediction", "P8", all(0.7 < x.mean() < 1.7 for x in extra.values()), "; ".join(show(name, x) for name, x in extra.items()))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    page, minus, last = (here / "index.qmd").read_text(), lambda x: x.replace("-", "−"), r["last"]
    extra = {name: np.array([4 * (true - learned) for learned, true in rows]) for name, rows in r["why"].items()}
    more = lambda x: f"{x.mean():.1f} ± {x.std(ddof=1) / len(x) ** 0.5:.1f}"
    ends = [np.array(rows)[-1, 0].mean() for rows in r["pendulum"].values()]
    losses = [v[3][0] for v in last.values()]
    waits = gap(np.array(r["rail"]["TD3"])[-LAST:].mean(0)[1], np.array(r["rail"]["no waiting"])[-LAST:].mean(0)[1])
    seen = 2.8 * max(e for _, e in r["losses"].values())
    claims = [
        minus(f"the promise is {r['decision']['1, 1.0, 1.0'][2]:.2f} and the truth −0.25"), minus(f"= {r['low']:.3f}$ for $e = 1$").replace("−", "-"), "it gives 0.33, and the truth is −0.33",
        minus(f"the start is worth {r['exact'][0]:.2f}"), f"give {-r['shift']:.2f} for the best rule",
        f"too high by {last['DDPG'][0][0]:.2f} ± {last['DDPG'][0][1]:.2f} at the pushes", f"The actors lose {last['DDPG'][3][0]:.2f} against", f"The ratio is {r['ratio'][0]:.2f}", f"lie between {r['ratio'][1]:.2f} and {r['ratio'][2]:.2f}",
        *(minus(f"| {a} | {last[b][0][0]:.2f} | {last[b][1][0]:.2f} | {last[b][3][0]:.2f} |") for a, b in (("DDPG", "DDPG"), ("TD3", "TD3"), ("no lower of two", "no lower of two"), ("no waiting", "no waiting"), ("no noise in target", "no noise in the target"))),
        "higher by {:.2f} ± {:.2f}".format(*r["higher"]), f"says only {last['DDPG'][2][0]:.2f} less than the first, {100 * last['DDPG'][2][0] / last['DDPG'][0][0]:.0f} %", f"are {last['TD3'][4][0]:.2f} apart",
        "It was {:.2f} ± {:.2f}".format(*r["shifted"]), f"extra part is {more(extra['TD3'])} for TD3 and {more(extra['no noise in the target'])} for TD3 without", f"missing part was {r['shifted'][0] - 5:.1f}",
        "lower by {:.2f} ± {:.2f}".format(*waits), f"between {min(losses):.2f} and {max(losses):.2f}. A difference of {seen:.2f}",
        "returns {:.0f} ± {:.0f} less".format(*r["slow"]), minus(f"between {max(ends):.0f} and {min(ends):.0f}"), "It was 0.0003 for all five",
    ]
    missing = [c for c in claims if c not in page]
    if set(r["chosen"].values()) != {0.0003}:
        missing.append("the step size")
    check("correctness", "text", not missing, f"{len(claims)} numbers of the text" + (f", not found: {missing}" if missing else ""))


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune()
    elif "--text" in sys.argv or "--why" in sys.argv:                                        # compares the page with the stored results, without a new run
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] not in ("29-text", *(["29-P8"] if "--why" in sys.argv else []))]
        if "--why" in sys.argv:
            eighth()
        text(results)
        save()
    else:
        main()
