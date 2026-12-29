"""Checks of chapter 22.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    five moves of the learner in a corridor A, B, C, socket, with the numbers of the text worked out by hand
  advantage  the average TD error for every room and move is q - v, for a correct critic. From 100 000 single steps per pair, in standard errors
  noise      bias and noise of the one-step estimate from linear equations (exact.py of chapter 21) against simulated runs, for three critics
  own room   the bias does not change when the critic is wrong only about the state being left, worked out by hand for one state
  entropy    the slope of the entropy against PyTorch, and the best policy for one state, softmax(q / bonus), against a search
  loop       one learner at a time against learners side by side
  critic     with the actor frozen the critic of the learner finds the values of chapter 07
  targets    the targets of a run that ended and of one that was stopped, by hand
  network    the slope of the network loss is the one-step rule: a network that is a table against the arrays
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P4, word for word in predictions.txt, written before the runs
"""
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
sys.path.append(str(here / "../21-reinforce"))
import exact                                                          # noqa: E402

smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
LRS = [(0.003, 0.003), (0.003, 0.01), (0.003, 0.03), (0.01, 0.01), (0.01, 0.03)]


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"22-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def cartpole(job):
    one_step, (lr, critic_lr), seed, moves = job
    torch.set_num_threads(1)
    lengths = np.array(s.train(gym.make("CartPole-v1"), moves, seed, lr, critic_lr, one_step=one_step)[2])
    end = lengths.cumsum()
    windows = [(end > a) & (end <= a + moves / 25) for a in np.arange(25) * moves / 25]
    return [float(lengths[x].mean()) if x.any() else np.nan for x in windows], float(lengths[end > 0.8 * moves].mean())


def network_slopes(job):
    """Everything stands still after a part of the training. The same runs and the same critic, judged with returns and with one step."""
    seed, moves, count = job
    torch.set_num_threads(1)
    rng, env = np.random.default_rng(1000 + seed), gym.make("CartPole-v1")
    actor, critic, _ = s.train(env, moves, seed, 0.003, 0.01, one_step=False)
    rows, misses, lengths = {"returns": [], "one step": []}, [], []
    for _ in range(count):
        states, actions, rewards, terminated = s.play(env, actor, rng)
        with torch.no_grad():
            V = critic(states)[:, 0]
        back = torch.tensor(s.one["returns_to_go"]([*rewards.tolist(), 0.0 if terminated else V[-1].item()], 0.99)[:-1])
        lengths.append(len(actions))
        misses.append(float(((V[:-1] - back) ** 2).mean()) ** 0.5)
        for name, target in (("returns", back), ("one step", s.targets(critic, states, rewards, terminated, 0.99))):
            grads = torch.autograd.grad(s.policy_loss(actor, states[:-1], actions, target - V[:-1]), actor.parameters())
            rows[name].append(-torch.cat([x.flatten() for x in grads]).numpy())
    a, b = [np.array(rows[k], dtype=float) for k in ("returns", "one step")]
    cosine = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    half = count // 2
    return {"length": float(np.mean(lengths)), "miss": float(np.mean(misses)), "cosine": cosine(a.mean(axis=0), b.mean(axis=0)), "halves": [cosine(x[:half].mean(axis=0), x[half:].mean(axis=0)) for x in (a, b)], "noise": float(b.var(axis=0).sum() / a.var(axis=0).sum()),
            "size": float(np.linalg.norm(b.mean(axis=0)) / np.linalg.norm(a.mean(axis=0)))}


def main():
    rng = np.random.default_rng(220)
    P, R = s.flat()
    J = lambda path: s.one["worth"](P, R, path)
    even = np.full((8, 4), 0.25)
    v, q = s.values(P, R, even, 1)
    g = s.gradient(P, R, even, 1)

    # ------------------------------------------------------------ the TD error is an advantage
    n = 10_000 if smoke else 100_000
    worst = 0
    ends = np.append(v, [0, 0, 0])
    for room in range(8):
        for move in range(4):
            new = rng.choice(11, size=n, p=P[room, move])
            error = R[room, move, new] + ends[new] - v[room]
            worst = max(worst, abs(error.mean() - (q[room, move] - v[room])) / max(error.std() / n ** 0.5, 1e-12))
            if (room, move) == (0, 3):
                print(f"      right in A: average TD error {error.mean():.2f}, scatter {error.std():.2f}, single errors", {" ABCDEFGHsxc"[k + 1]: round(float(R[room, move, k] + ends[k] - v[room]), 2) for k in np.unique(new)})
    check("correctness", "advantage", worst < 4.5, f"32 pairs, largest difference to q - v {worst:.1f} standard errors")

    # ------------------------------------------------------------ bias and noise, exactly
    def judge(policy, V):
        """Everything as a multiple of the squared slope of this policy."""
        g = s.gradient(P, R, policy, 1)
        size = (g ** 2).sum()
        mean, square = exact.one_step(P, R, policy, V)
        monte = exact.to_go(P, R, policy, V)[1][0].sum() - size
        bias, noise = ((mean - g) ** 2).sum(), square - (mean ** 2).sum()
        return {"bias": bias / size, "noise": noise / size, "return noise": monte / size, "cosine": (mean * g).sum() / (size * (mean ** 2).sum()) ** 0.5, "break even": (monte - noise) / bias if bias > 1e-12 * size else np.inf}

    runs = 20_000 if smoke else 200_000
    wild = v + rng.normal(size=8) * 5
    critics = {"zero": np.zeros(8), "half": v / 2, "wild": wild}
    sums = {name: [] for name in critics}
    for _ in range(runs // 10_000):
        state, action, reward, going = s.one["many_runs"](P, R, even, 10_000, rng)
        following = np.vstack([state[1:], np.zeros((1, state.shape[1]), int)])
        still = np.vstack([going[1:], np.zeros((1, state.shape[1]), bool)])
        for name, V in critics.items():
            x = s.one["slopes"](state, action, going, reward + V[following] * still - V[state], even)
            sums[name].append((x.mean(axis=0), (x ** 2).mean(axis=0), (x ** 2).sum(axis=(1, 2)).mean(), ((x ** 2).sum(axis=(1, 2)) ** 2).mean()))
    off = {}
    for name, rows in sums.items():
        mean, second, square, fourth = [np.mean([row[i] for row in rows], axis=0) for i in range(4)]
        want_mean, want_square = exact.one_step(P, R, even, critics[name])
        off[name] = [float(np.abs((mean - want_mean) / ((second - mean ** 2) / runs) ** 0.5).max()), float(abs(square - want_square) / ((fourth - square ** 2) / runs) ** 0.5)]
    check("correctness", "noise", max(max(x) for x in off.values()) < 4.5, f"{runs} runs, average and average square in standard errors: { {k: [round(y, 1) for y in x] for k, x in off.items()} }")

    # one state with two actions that end the run: a wrong critic for this state shifts every weight by the same number
    single_P, single_R = np.zeros((1, 2, 2)), np.zeros((1, 2, 2))
    single_P[0, :, 1], single_R[0, 0, 1], single_R[0, 1, 1] = 1, 3, 1
    policy = np.array([[0.25, 0.75]])
    found = [exact.one_step(single_P, single_R, policy, np.array([c])) for c in (0, 1.5, 100)]
    by_hand = [0.25 * 2 * (0.75 * (3 - c)) ** 2 + 0.75 * 2 * (0.25 * (1 - c)) ** 2 for c in (0, 1.5, 100)]
    check("correctness", "own room", all(np.allclose(x[0], [[0.375, -0.375]]) for x in found) and np.allclose([x[1] for x in found], by_hand), "average 0.375 for critics of 0, 1.5 and 100")

    share = np.round(np.arange(0, 1.0001, 0.05), 2)
    climb, h = {}, np.zeros((8, 4))
    for k in range(301):
        if k in (0, 100, 300):
            pi = s.softmax(h)
            w = s.values(P, R, pi, 1)[0]
            climb[k] = [judge(pi, c * w) for c in share]
            print(f"      after {k} exact steps, value {w[0]:.2f}")
            for c in (0, 0.5, 0.9, 1):
                print(f"        critic {c}: ", {a: round(float(b), 3) for a, b in climb[k][int(round(c * 20))].items()})
        h = h + 0.1 * s.gradient(P, R, s.softmax(h), 1)

    # a critic that learns with the actor standing still
    learned = {}
    for count in (1, 10, 100, 1000):
        crowd = 20 if smoke else 200
        V = np.zeros((crowd, 11))
        each = np.arange(crowd)
        for _ in range(count if not smoke else min(count, 100)):
            state, action, reward, going = s.one["many_runs"](P, R, even, crowd, rng)
            for t in range(len(state)):
                on, new = going[t], np.where(going[t + 1], state[t + 1], 8) if t + 1 < len(state) else np.full(crowd, 8)
                V[each[on], state[t][on]] += 0.1 * (reward[t] + V[each, new] - V[each, state[t]])[on]
        learned[count] = [float(np.mean([judge(even, x[:8])[key] for x in V])) for key in ("bias", "noise", "cosine")]
        print(f"      critic after {count} runs of TD: bias {learned[count][0]:.3f}, noise {learned[count][1]:.2f}, cosine {learned[count][2]:.3f}")

    # ------------------------------------------------------------ the learner
    line_P, line_R = np.zeros((3, 4, 4)), np.zeros((3, 4, 4))         # A to B to C to the socket, whatever the robot does
    for i, pay in enumerate((-1, -1, 3)):
        line_P[i, :, i + 1], line_R[i, :, i + 1] = 1, pay
    (h1, V1), (h3, V3), (_, V5) = [s.actor_critic(line_P, line_R, k, 0.1, 0.1, rng) for k in (1, 3, 5)]
    fine = np.allclose(np.sort(h1[0]), [-0.075, 0.025, 0.025, 0.025]) and np.allclose(V1, [-0.1, 0, 0, 0]) and np.allclose(np.sort(h3[2]), [-0.075, -0.075, -0.075, 0.225])
    check("correctness", "by hand", fine and np.allclose(V3, [-0.1, -0.1, 0.3, 0]) and np.allclose(V5, [-0.2, -0.16, 0.3, 0]), "V is -0.1, -0.1, 0.3 after the first run, and the error in B is then -0.6; preferences move by -0.075 in A and 0.225 in C")
    crowd = 200
    loops = 10 if smoke else 100
    alone = np.array([s.values(P, R, s.softmax(s.actor_critic(P, R, 1000, 0.1, 0.3, rng)[0]), 1)[0][0] for _ in range(loops)])
    path, _ = s.side_by_side(P, R, 1000, 1000, 0.1, 0.3, rng)
    together = J(path)[-1]
    gap = abs(alone.mean() - together.mean()) / (alone.var() / loops + together.var() / 1000) ** 0.5
    check("correctness", "loop", gap < 4, f"value after 1000 moves {alone.mean():.2f} alone, {together.mean():.2f} side by side, {gap:.1f} standard errors")
    _, frozen = s.side_by_side(P, R, 200, 60_000 if smoke else 150_000, 0.0, 0.03 if smoke else 0.01, rng, every=1000)
    miss = np.abs(frozen[2 * len(frozen) // 3:].mean(axis=(0, 1)) - v).max()
    check("correctness", "critic", miss < (1 if smoke else 0.3), f"actor frozen at the even policy, largest difference to the exact values {miss:.2f}")

    # ------------------------------------------------------------ learning in the flat
    moves = 1000 if smoke else 6000
    crowd = 50 if smoke else 200
    actor_steps, critic_steps = ((0.1,), (0.3,)) if smoke else ((0.01, 0.03, 0.1, 0.3), (0.01, 0.03, 0.1, 0.3, 1.0))
    curves, area = {}, {}
    for alpha in actor_steps:
        for beta in critic_steps:
            curves[alpha, beta] = J(s.side_by_side(P, R, crowd, moves, alpha, beta, np.random.default_rng(1))[0])
            area[alpha, beta] = curves[alpha, beta].mean()
    top = max(area, key=area.get)
    grid = np.arange(0, moves + 1, 100)
    rivals = {}
    for alpha in ((0.01,) if smoke else (0.003, 0.01, 0.03, 0.1)):
        policies, used, _ = s.one["classroom"](P, R, crowd, 100 if smoke else 1500, alpha, np.random.default_rng(1), beta=0.1)
        value = J(policies)
        rivals[alpha] = np.array([value[np.minimum((used <= m).sum(axis=0) - 1, len(value) - 1), np.arange(crowd)] for m in grid])
        print(f"      REINFORCE with a table, step {alpha}: average {rivals[alpha].mean():.2f}, fewest moves used {used[-1].min()}")
    best_rival = max(rivals, key=lambda a: rivals[a].mean())
    fresh = J(s.side_by_side(P, R, crowd, moves, *top, np.random.default_rng(2))[0])
    a, b = fresh.mean(axis=0), rivals[best_rival].mean(axis=0)
    print("      actor-critic, average value over all moves:", {k: round(float(x), 2) for k, x in area.items()})
    print(f"      best steps {top}: {a.mean():.2f} +- {a.std() / crowd ** 0.5:.2f} with new seeds, at the end {fresh[-1].mean():.2f}; REINFORCE with {best_rival}: {b.mean():.2f} +- {b.std() / crowd ** 0.5:.2f}, at the end {rivals[best_rival][-1].mean():.2f}", flush=True)
    results["flat"] = {"actor-critic": [float(a.mean()), float(a.std() / crowd ** 0.5), float(fresh[-1].mean())], "reinforce": [float(b.mean()), float(b.std() / crowd ** 0.5), float(rivals[best_rival][-1].mean())], "steps": [*top, best_rival], "area": {str(k): float(x) for k, x in area.items()}}

    # ------------------------------------------------------------ entropy
    gap = 0
    for _ in range(20):
        t = torch.tensor(rng.normal(size=4) * 2, requires_grad=True)
        logs = torch.log_softmax(t, 0)
        (-(logs.exp() * logs).sum()).backward()
        gap = max(gap, np.abs(s.entropy_slope(s.softmax(t.detach().numpy())) - t.grad.numpy()).max())
    pay, bonus = np.array([3.0, 1.0]), 0.5
    line = np.linspace(0.001, 0.999, 99_801)
    found = line[np.argmax(line * 3 + (1 - line) + bonus * s.entropy(np.stack([line, 1 - line], axis=1)))]
    check("correctness", "entropy", gap < 1e-12 and abs(found - s.softmax(pay / bonus)[0]) < 2e-5, f"largest difference to PyTorch {gap:.0e}; best share {found:.4f} by search, {s.softmax(pay / bonus)[0]:.4f} by formula")
    habit = np.zeros((8, 4))
    habit[range(8), [s.twenty["MOVES"].index(max(c, key=c.get)) for c in s.twenty["six"]["SOCKET"].values()]] = np.log(97)
    mild = np.zeros((8, 4))
    entropies = {}
    for start_name, start in (("habit", habit), ("even", mild)):
        for bonus in ((0, 0.3) if smoke else (0, 0.1, 0.3, 1.0)):
            value = J(s.side_by_side(P, R, crowd, 1000 if smoke else 30_000, 0.1, 0.3, np.random.default_rng(3), bonus=bonus, h=start)[0])
            entropies[start_name, bonus] = value
            print(f"      from the {start_name} policy with bonus {bonus}: {value[0].mean():.2f} at first, {value[len(value) * 8 // 30].mean():.2f} after 8000 moves, {value[-1].mean():.2f} +- {value[-1].std() / crowd ** 0.5:.2f} at the end, share above 3 {(value[-1] > 3).mean():.0%}")
    ceiling = {}
    for bonus in (0, 0.1, 0.3, 1.0):                                  # exact slopes of J, plus the bonus at every visit, for a long time
        h = np.zeros((8, 4))
        for _ in range(500 if smoke else 10_000):
            p = s.softmax(h)
            h = h + 0.1 * (s.gradient(P, R, p, 1) + bonus * s.twenty["visits"](P, p, 1)[:, None] * s.entropy_slope(p))
        ceiling[bonus] = float(J(s.softmax(h)))
    print("      where exact slopes with a bonus come to rest:", {k: round(x, 2) for k, x in ceiling.items()})

    # ------------------------------------------------------------ with a network
    critic = torch.nn.Linear(1, 1)
    with torch.no_grad():
        critic.weight.fill_(2.0)
        critic.bias.fill_(1.0)
    states, rewards = torch.tensor([[0.0], [1.0], [2.0]]), torch.tensor([1.0, 1.0])
    ended, stopped = s.targets(critic, states, rewards, True, 0.5), s.targets(critic, states, rewards, False, 0.5)
    check("correctness", "targets", ended.tolist() == [2.5, 1.0] and stopped.tolist() == [2.5, 3.5], "V(x) = 1 + 2x, discount 0.5: 2.5 and 1 if the run ended, 2.5 and 3.5 if it was stopped")
    actor = torch.nn.Linear(8, 4, bias=False).double()
    h = rng.normal(size=(8, 4))
    with torch.no_grad():
        actor.weight.copy_(torch.tensor(h.T))
    state, action, reward, going = s.one["many_runs"](P, R, s.softmax(h), 1, rng)
    V = np.append(rng.normal(size=8), 0)
    following = np.append(state[1:, 0], 8)
    weight = reward[:, 0] + V[following] - V[state[:, 0]]
    s.policy_loss(actor, torch.eye(8, dtype=torch.float64)[state[:, 0]], torch.tensor(action[:, 0]), torch.tensor(weight)).backward()
    gap = np.abs(-actor.weight.grad.numpy().T - s.one["slopes"](state, action, going, weight[:, None], s.softmax(h))[0]).max()
    check("correctness", "network", gap < 1e-10, f"largest difference {gap:.0e}")

    start, moves = time.time(), 2500 if smoke else 50_000
    lrs = LRS[-2:-1] if smoke else LRS
    with get_context("spawn").Pool(2) as pool:
        jobs = [(kind, lr, seed, moves) for kind in (True, False) for lr in lrs for seed in range(2 if smoke else 5)]
        tuned = dict(zip(jobs, pool.map(cartpole, jobs, chunksize=1)))
        choice = {kind: max(lrs, key=lambda lr: np.mean([x[1] for j, x in tuned.items() if j[:2] == (kind, lr)])) for kind in (True, False)}
        jobs = [(kind, choice[kind], seed, moves) for kind in (True, False) for seed in range(100, 102 if smoke else 110)]
        final = dict(zip(jobs, pool.map(cartpole, jobs, chunksize=1)))
        still = pool.map(network_slopes, [(seed, 1000 if smoke else 8000, 30 if smoke else 300) for seed in range(1 if smoke else 6)], chunksize=1)
    last = {kind: np.array([x[1] for j, x in final.items() if j[0] == kind]) for kind in (True, False)}
    for kind, name in ((True, "one step"), (False, "returns")):
        print(f"      CartPole, {name}: tuning", {lr: round(np.mean([x[1] for j, x in tuned.items() if j[:2] == (kind, lr)])) for lr in lrs}, f"new seeds {last[kind].mean():.0f} +- {last[kind].std(ddof=1) / len(last[kind]) ** 0.5:.0f}", last[kind].round().astype(int))
    for x in still:
        print("      a standing network, slope from one step against slope from returns:", {k: np.round(y, 3).tolist() for k, y in x.items()})
    print(f"      CartPole took {time.time() - start:.0f} s")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ predictions, files
    if not smoke:                                                     # the smoke run is too short to decide these
        check("prediction", "P1", a.mean() - b.mean() >= 0.3, f"{a.mean():.2f} against {b.mean():.2f}")
        check("prediction", "P2", learned[100][0] <= 0.05, f"{learned[100][0]:.3f}")
        with_bonus, without = entropies["habit", 0.3][80], entropies["habit", 0][80]
        check("prediction", "P3", with_bonus.mean() - without.mean() >= 0.5, f"{with_bonus.mean():.2f} with the bonus, {without.mean():.2f} without")
        check("prediction", "P4", last[False].mean() - last[True].mean() >= 50, f"{last[True].mean():.0f} with one step, {last[False].mean():.0f} with returns")
        np.savez_compressed(here / "data/figures.npz", grid=grid, ac=[fresh.mean(axis=1), fresh.std(axis=1) / crowd ** 0.5], rf=[rivals[best_rival].mean(axis=1), rivals[best_rival].std(axis=1) / crowd ** 0.5],
                            area=[[area[x, y] for y in critic_steps] for x in actor_steps], actor_steps=actor_steps, critic_steps=critic_steps,
                            **{f"entropy {k} {b}": x.mean(axis=1) for (k, b), x in entropies.items()}, **{f"cart {name}": np.array([x[0] for j, x in final.items() if j[0] == kind]) for kind, name in ((True, "one step"), (False, "returns"))})
        table = {room: {move: [[round(float(P[i, j, k]), 10), [*s.twenty["ROOMS"], "s", "x", "c"][k], float(R[i, j, k])] for k in np.flatnonzero(P[i, j])] for j, move in enumerate(s.twenty["MOVES"])} for i, room in enumerate(s.twenty["ROOMS"])}
        (here / "data/critic.json").write_text(json.dumps({"map": s.twenty["six"]["MAP"], "next": table, "v": v.round(4).tolist(), "q": q.round(4).tolist(), "share": share.tolist(), "stages": {str(k): [[round(float(x[key]), 5) for key in ("bias", "noise", "return noise", "cosine")] for x in rows] for k, rows in climb.items()}}) + "\n")
    results.update(still=still, climb={k: [{a: float(b) for a, b in x.items()} for x in rows] for k, rows in climb.items()}, learned=learned, choice={str(k): x for k, x in choice.items()}, last={str(k): x.tolist() for k, x in last.items()}, tuned={str(k[:3]): x[1] for k, x in tuned.items()}, ceiling=ceiling, entropy={f"{k}, {b}": [float(x[len(x) * 8 // 30].mean()), float(x[-1].mean()), float(x[-1].std() / crowd ** 0.5), float((x[-1] > 3).mean())] for (k, b), x in entropies.items()})
    text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    P, R = s.flat()
    even = np.full((8, 4), 0.25)
    v, q = s.values(P, R, even, 1)
    ends = np.append(v, [0, 0, 0])
    error = R[0, 3] + ends - v[0]
    row = lambda k, c: r["climb"][k][int(round(20 * c))]
    three = lambda x: float(f"{x:.3g}")
    age = np.arange(1, 501)
    want = {"right in A": [-24.625, 0.8, 4.5, 0.1, -1.0, 0.1, -2.5, 3.25, 2.52], "moves": [27.5, 2600],
            "nothing": [0.905, 0.223, 86.9, 95.8, 0.36], "half": [0.226, 0.736, 57.1, 249, 0.99], "90 %": [0.009, 1.86, 46.7, 4958], "all": [0, 2.24, 46.0, 20.6], "after 100": [0.518, 0.75], "after 300": [74, 265], "exercise 4": [0.024, 67.0, 239.8, 346],
            "stopped": [80.3, 37.2, 100.0, 99], "entropy": [1.39, 0.982]}
    a, b, c = row(0, 0), row(0, 0.5), row(0, 0.9)
    d, e = row(0, 1), row(300, 0.9)
    moves = s.twenty["visits"](P, even, 1).sum()
    real = {"right in A": [round(float(x), 3 if i == 0 else 2) for i, x in enumerate((v[0], P[0, 3, 1], error[1], P[0, 3, 0], error[0], P[0, 3, 3], error[3], q[0, 3] - v[0], (P[0, 3] @ (error - q[0, 3] + v[0]) ** 2) ** 0.5))], "moves": [round(float(moves), 1), round(float(95.76 * moves), -2)],
            "nothing": [round(a["bias"], 3), three(a["noise"]), three(a["return noise"]), three(a["break even"]), round(a["cosine"], 2)], "half": [round(b["bias"], 3), three(b["noise"]), three(b["return noise"]), three(b["break even"]), round(b["cosine"], 2)],
            "90 %": [round(c["bias"], 3), three(c["noise"]), three(c["return noise"]), round(c["break even"])], "all": [round(d["bias"], 9), three(d["noise"]), three(d["return noise"]), three(d["return noise"] / d["noise"])],
            "after 100": [round(row(100, 0.5)["bias"], 3), round(row(100, 0.5)["cosine"], 2)], "after 300": [round(row(300, 1)[k]) for k in ("noise", "return noise")], "exercise 4": [round(e["bias"], 3), three(e["noise"]), round(e["return noise"], 1), round(e["return noise"] / (e["bias"] + e["noise"] / 100))],
            "stopped": [round(float(((1 - 0.99 ** age[:n]) / 0.01).mean()), 1) for n in (500, 100)] + [round(1 / (1 - 0.99), 1), round((1 - 0.99 ** 500) / 0.01)], "entropy": [round(float(s.entropy(np.full(4, 0.25))), 2), round(float(s.softmax(np.array([3.0, 1.0]) / 0.5)[0]), 3)]}
    if not smoke:
        want |= {"learned": [0.85, 0.54, 0.08, 0.07], "grid": [1.37, 1.25, 1.16, 0.19], "slow actors": True, "flat": [1.10, 0.16, -0.80, 0.17, 1.90], "steps": [0.1, 1.0, 0.03], "ceiling": [4.11, 4.11, 3.75, 0.88],
                 "habit 0": [-0.01, 0.82, 0.06, 4], "habit 0.1": [0.11, 2.22, 0.10, 39], "habit 0.3": [1.59, 3.61, 0.02, 94], "habit 1.0": [0.61, 0.79, 0.03, 0], "from even": [3.72, 3.41], "gain": 1.6, "cart": [440, 40, 106, 45, 334, 2], "cart steps": [0.01] * 4, "still": [-0.92, 0.92, 3, 1, 5, 21, 34], "one way": 9}
        area = lambda *x: r["flat"]["area"][str(x)]
        x, y, habits = r["flat"]["actor-critic"], r["flat"]["reinforce"], {f"habit {b}": r["entropy"][f"habit, {b}"] for b in (0, 0.1, 0.3, 1.0)}
        long, short = np.array(r["last"]["False"]), np.array(r["last"]["True"])
        still = {k: [x[k] for x in r["still"]] for k in ("cosine", "noise", "miss")}
        env, ways = gym.make("CartPole-v1"), []
        for k in range(400):                                          # a cart that always pushes the same way
            env.reset(seed=k)
            count = 1
            while not env.step(k % 2)[2]:
                count += 1
            ways.append(count)
        real |= {"cart": [round(float(x)) for x in (long.mean(), long.std(ddof=1) / len(long) ** 0.5, short.mean(), short.std(ddof=1) / len(short) ** 0.5, long.mean() - short.mean(), (short < 10).sum())], "cart steps": [*r["choice"]["False"], *r["choice"]["True"]],
                 "still": [round(min(still["cosine"]), 2), round(max(still["cosine"]), 2), sum(x < 0 for x in still["cosine"]), round(100 * min(still["noise"])), round(100 * max(still["noise"])), round(min(still["miss"])), round(max(still["miss"]))], "one way": round(float(np.mean(ways)))}
        real |= {"learned": [round(k[0], 2) for k in r["learned"].values()], "grid": [round(area(*k), 2) for k in ((0.1, 1.0), (0.1, 0.3), (0.3, 0.3), (0.1, 0.1))], "slow actors": all(area(k, i) < area(k, j) for k in (0.01, 0.03, 0.1) for i, j in ((0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1.0))),
                 "flat": [round(k, 2) for k in (*x[:2], *y[:2], x[0] - y[0])], "steps": r["flat"]["steps"], "ceiling": [round(k, 2) for k in r["ceiling"].values()], **{k: [*(round(z, 2) for z in w[:3]), round(100 * w[3])] for k, w in habits.items()},
                 "from even": [round(r["entropy"][f"even, {b}"][1], 2) for b in (0.3, 0)], "gain": round(habits["habit 0.3"][0] - habits["habit 0"][0], 1)}
    wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


if __name__ == "__main__":
    main()
