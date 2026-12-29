"""Checks of chapter 23.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    the returns of the three robots of the text, worked out by hand
  chapter 12 returns of random rollouts against n_step_target() of chapter 12, which knows nothing of rollouts, and targets() of chapter 22
  new starts the logs of three kinds of Gymnasium worlds against single worlds that are reset by hand, a clock of 3 moves by hand, and the setting SAME_STEP
  shares     how often each room is visited by robots that never stop, linear equation against simulation, and one new start per run
  batch      what moves in a row are worth: two rooms by hand, the flat against simulation
  slopes     noise of a batch of one-step slopes, from equations against simulation, for one robot and for sixteen
  clock      what TD believes in the end with the right rows, with the new starts and with a clock taken for an end: linear equations against simulation
  loss       the slope of a2c_loss() for networks that are tables, against the rule for tables of chapter 21
  crowd      learners side by side against a2c_loss() and torch.optim.Adam, three updates
  a3c        one update per rollout, one worker is never late, and K workers are late by K - 1 updates on average at most
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P6, word for word in predictions.txt, written before the runs
"""
import json
import runpy
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import crowd
import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
one, twenty = s.two["one"], s.two["twenty"]
CREWS = [(1, 1), (4, 1), (16, 1), (64, 1), (1, 16)]                   # robots, rollouts per update
LRS = [0.001, 0.003, 0.01, 0.02, 0.04]
cart = lambda n: gym.make_vec("CartPole-v1", num_envs=n)
score = lambda curves: curves.mean(axis=1)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"23-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- jobs for two processes
def crew_job(job):
    """One size of the crew: step sizes on five seeds, then the best one on new seeds."""
    (robots, repeat), moves, few, many = job
    torch.set_num_threads(1)
    lrs = LRS[1:3] if smoke else LRS
    tuned = score(crowd.a2c(cart, list(range(few)) * len(lrs), np.repeat(lrs, few), moves, robots, repeat=repeat)[0]).reshape(len(lrs), few).mean(axis=1)
    best = lrs[int(tuned.argmax())]
    curves = crowd.a2c(cart, list(range(300, 300 + many)), [best] * many, moves, robots, repeat=repeat)[0]
    return {"tuning": dict(zip(lrs, tuned.tolist())), "lr": best, "curves": curves.tolist(), "score": score(curves).tolist()}


def plain_job(job):
    """Learners with a given step size. For 64 robots with as much processor time as one robot needs for the first tenth of
    its moves, by data/speed.json, and for one robot that fills a batch alone with the step size of the section on mistakes."""
    seed, lr, moves, many, robots, options = job
    torch.set_num_threads(1)
    return crowd.a2c(cart, list(range(seed, seed + many)), [lr] * many, moves, robots, **options)[0].tolist()


def mistake_job(job):
    mistake, moves, many = job
    torch.set_num_threads(1)
    curves, _, critic = crowd.a2c(cart, list(range(400, 400 + many)), [0.01] * many, moves, 16, mistake=mistake)
    envs, rng = cart(400), np.random.default_rng(0)                   # what does each critic say about carts that have just fallen?
    states, _, _, terminated, _, _ = s.rollout(s.Crew(envs, 0), lambda x: rng.integers(2, size=len(x)), 100)
    fallen = torch.from_numpy(states[1:][terminated])
    with torch.no_grad():
        say = [critic(x.expand(many, *x.shape))[..., 0].mean(dim=1).numpy() for x in (fallen, torch.from_numpy(states[0]))]
    return {"curves": curves.tolist(), "score": score(curves).tolist(), "fallen": say[0].tolist(), "fresh": say[1].tolist()}


def standing_job(job):
    """A policy half way through its training stands still. The noise of a slope from 80 moves of one robot, against 5 moves of 16 robots.

    Robots that started together stay in step for a long time. So every robot is watched from a random moment on.
    """
    seed, moves, groups = job
    torch.set_num_threads(1)
    _, actor, critic = crowd.a2c(cart, [seed], [0.01], moves, 16)
    many = [w.detach().expand(groups, *w.shape[1:]).clone().requires_grad_() for w in actor.weights + critic.weights]
    actor.weights, critic.weights = many[:4], many[4:]
    noise, states = {}, {}
    for name, robots, repeat in (("one", 1, 16), ("sixteen", 16, 1)):
        crew, rng, window = s.Crew(cart(groups * robots), seed), np.random.default_rng(seed), 5 * repeat
        act = lambda x: s.draw(lambda y: actor(y.view(groups, -1, 4)).flatten(0, 1), rng)(x)
        s.rollout(crew, act, 500)
        log = s.rollout(crew, act, 500 + window)
        begin, each = rng.integers(500, size=groups * robots), np.arange(groups * robots)
        watched = [np.stack([x[begin + t, each] for t in range(window + (x is log[0]))]) for x in log]
        parts = [[crowd.split(x[5 * k:5 * k + 5 + (x is watched[0])], groups) for x in watched] for k in range(repeat)]
        batch = [np.concatenate(x, axis=2) for x in zip(*parts)]
        slopes = torch.cat([g.flatten(1) for g in crowd.slopes(actor, critic, batch)[:4]], dim=1).double().numpy()
        noise[name] = float(slopes.var(axis=0, ddof=1).sum())
        states[name] = batch[0][:-1].mean(axis=(0, 2)).var(axis=0)
        length = float(log[5].sum() / (log[3] | log[4]).sum())
    return {"length": length, "noise": noise["one"] / noise["sixteen"], "states": (states["one"] / states["sixteen"]).tolist()}


# ---------------------------------------------------------------- exact answers for tables
def slope_noise(P, R, policy, robots, moves):
    """Average squared distance to the truth of the slope from `moves` moves in a row of `robots` robots, one-step weights, a perfect critic.
    Also the noise for the same number of independent moves. In multiples of the squared slope."""
    chain, share = s.endless(P, policy)
    v, q = s.two["values"](P, R, policy, 1)
    n, k = policy.shape
    psi = np.eye(k)[None] - policy[:, None]                            # [s, a, b]
    error = R + np.append(v, np.zeros(P.shape[2] - n)) - v[:, None, None]
    w = share[:, None, None] * policy[:, :, None] * P
    own = np.eye(n)[:, :, None] * (policy * (q - v[:, None]))[:, None]  # the average slope of a move in s, as an array [s, room, button]
    truth = np.einsum("s,sjb->jb", share, own)
    single = np.einsum("san,san,sab->", w, error ** 2, psi ** 2) - (truth ** 2).sum()
    after = np.zeros((P.shape[2], n))                                  # where the next move begins
    after[:n], after[n:, 0] = np.eye(n), 1
    first = np.einsum("san,san,sab,nj->sbj", w, error, psi, after)     # slope of this move, where it leads
    total = moves * single
    for gap in range(1, moves):
        later = np.einsum("jm,msb->jsb", np.linalg.matrix_power(chain, gap - 1), own)
        total += 2 * (moves - gap) * (np.einsum("sbj,jsb->", first, later) - (truth ** 2).sum())
    size = (truth ** 2).sum()
    return total / moves ** 2 / robots / size, single / moves / robots / size


def luck(P, R):
    """Share of the variance of a one-step slope that comes from the dice of a single move, for the policy that moves at random."""
    _, share = s.endless(P, np.full((8, 4), 0.25))
    v, q = s.two["values"](P, R, np.full((8, 4), 0.25), 1)
    square = np.einsum("s,san,san,sab->", share / 4, P, (R + np.append(v, [0, 0, 0]) - v[:, None, None]) ** 2, (np.eye(4) - 0.25)[None] ** 2)
    own = (q - v[:, None]) / 4                                         # average slope of a move in s
    return (square - (share[:, None] * own ** 2).sum()) / (square - ((share[:, None] * own) ** 2).sum())


def clock_values(P, R, policy, limit, gamma, mistake):
    """What a TD learner believes in the end if every run is stopped after `limit` moves."""
    n = len(P)
    chain, pays = np.einsum("sa,san->sn", policy, P)[:, :n], np.einsum("sa,san,san->s", policy, P, R)
    here, seen = np.eye(n)[0], np.zeros(n)
    for t in range(limit):
        seen, last, here = seen + here, here, here @ chain             # after the loop, here holds the rooms where the clock strikes
    ordinary, struck = seen[:, None] * chain, last[:, None] * chain
    if mistake == "clock":
        return np.linalg.solve(np.diag(seen) - gamma * (ordinary - struck), seen * pays)
    extra = here if mistake == "resets" else 0 * here                  # rows that say: from this room to A, for nothing
    return np.linalg.solve(np.diag(seen + extra) - gamma * (ordinary + np.outer(extra, np.eye(n)[0])), seen * pays)


def main():
    rng = np.random.default_rng(230)
    P, R = s.flat()
    even = np.full((8, 4), 0.25)
    chain, share = s.endless(P, even)
    v = s.two["values"](P, R, even, 1)[0]
    walk = lambda states: rng.integers(4, size=len(states))

    # ------------------------------------------------------------ returns
    values = np.array([[2, 4, 6], [4, 6, 8], [6, 9, 2], [8, 2, 4]])
    rewards = np.array([[-1, -1, -1], [-1, -10, -1], [-1, 0, 0]])
    ended, stopped = np.zeros((3, 3), bool), np.zeros((3, 3), bool)
    ended[1, 1] = stopped[1, 2] = True
    got = s.n_step_returns(rewards, values, ended, stopped, 0.5)
    check("correctness", "by hand", got[:, 0].tolist() == [-0.75, 0.5, 3] and got[:2, 1].tolist() == [-6, -10] and got[:2, 2].tolist() == [-1, 0], "-0.75, 0.5, 3 for the first robot, -6 and -10 after a fall, -1 and 0 with the clock")

    V, gap, seen = np.append(rng.normal(size=8), rng.normal(size=3) * 100), 0, {"end": 0, "clock": 0, "both": 0}
    target12 = runpy.run_path(str(here / "../12-traces/scratch.py"))["n_step_target"]
    crew = s.Crew(s.Tables(P, R, 50, limit=6), 1)
    for _ in range(20):
        states, actions, rewards, ended, stopped, real = s.rollout(crew, walk, 7)
        fast = s.n_step_returns(rewards, V[states], ended, stopped, 0.9)
        seen = {"end": seen["end"] + ended.sum(), "clock": seen["clock"] + stopped.sum(), "both": seen["both"] + (ended & stopped).sum()}
        for k in range(50):
            for t in range(7):
                if real[t, k]:
                    stop = next((j + 1 for j in range(t, 7) if ended[j, k] or stopped[j, k]), 7)
                    run = [(states[j, k], rewards[j, k], states[j + 1, k], ended[j, k]) for j in range(t, stop)]
                    gap = max(gap, abs(fast[t, k] - target12(V, run, 0, 7, 0.9)))
    critic = torch.nn.Linear(1, 1).double()
    x = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    for over in (True, False):                                         # chapter 22 with one step: every rollout is one move long
        old = s.two["targets"](critic, x, torch.tensor([1.0, 2.0]), over, 0.9)
        y = critic(x)[:, 0].detach().numpy()
        new = [s.n_step_returns(np.array([[r]]), y[t:t + 2, None], np.array([[over and t == 1]]), np.array([[False]]), 0.9).item() for t, r in enumerate((1.0, 2.0))]
        gap = max(gap, np.abs(old.numpy() - new).max())
    check("correctness", "chapter 12", gap < 1e-6 and min(seen.values()) > 0, f"largest difference {gap:.0e}, with {seen} rows")

    # ------------------------------------------------------------ new starts in Gymnasium
    def log(envs, actions, seed):
        crew = s.Crew(envs, seed)
        given = iter(actions)
        out = s.rollout(crew, lambda states: next(given), len(actions))
        envs.close()
        return out

    actions = rng.integers(2, size=(120, 2))
    short = lambda: gym.make("CartPole-v1", max_episode_steps=15)
    kinds = {"loop": gym.vector.SyncVectorEnv([short] * 2), "processes": gym.vector.AsyncVectorEnv([short] * 2), "arithmetic": gym.make_vec("CartPole-v1", num_envs=2, max_episode_steps=15)}
    fine, counted = True, {}
    for name, envs in kinds.items():
        fine &= envs.metadata["autoreset_mode"] == gym.vector.AutoresetMode.NEXT_STEP
        states, _, rewards, ended, stopped, real = log(envs, actions, 7)
        counted[name] = [int(ended.sum()), int(stopped.sum()), int((~real).sum())]
        for k in range(2):
            env = short()
            now, _ = env.reset(seed=7 + k)
            if name == "arithmetic":                                   # it draws the starts of both robots from one generator, so they are copied
                now = states[0, k]
            for t in range(120):
                if name == "arithmetic" and not real[t, k]:
                    want = states[t + 1, k], 0.0, False, False
                    fine &= np.abs(states[t + 1, k]).max() <= 0.05
                elif not real[t, k]:
                    want = env.reset()[0], 0.0, False, False
                else:
                    if name == "arithmetic":
                        if t == 0 or not real[t - 1, k]:
                            env.reset()
                        env.unwrapped.state = states[t, k].astype(float)
                    want = env.step(int(actions[t, k]))[:4]
                fine &= np.allclose(states[t + 1, k], want[0], atol=1e-5) and rewards[t, k] == want[1] and ended[t, k] == want[2] and stopped[t, k] == want[3]
    line_P = np.zeros((4, 1, 5))                                       # rooms 0 to 3 in a row and a clock of 3 moves: 0 1 2 3, new start, 0 1 2 3
    line_P[range(4), 0, range(1, 5)] = 1
    states, _, _, ended, stopped, real = s.rollout(s.Crew(s.Tables(line_P, line_P * 1.0, 1, limit=3), 0), lambda x: np.zeros(1, int), 9)
    fine &= states[:, 0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1] and np.flatnonzero(stopped[:, 0]).tolist() == [2, 6] and np.flatnonzero(~real[:, 0]).tolist() == [3, 7] and not ended.any()
    envs, twins = gym.vector.SyncVectorEnv([short] * 2, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP), [short(), short()]
    envs.reset(seed=7)                                                 # the other setting: a new start comes at once, the last state is put aside
    for k, env in enumerate(twins):
        env.reset(seed=7 + k)
    same = 0
    for action in actions:
        states, reward, ended, stopped, info = envs.step(action)
        for k, env in enumerate(twins):
            state, *want = env.step(int(action[k]))[:4]
            if want[1] or want[2]:
                same, state = same + 1, env.reset()[0] if np.allclose(info["final_obs"][k], state) else state * np.nan
            fine &= np.allclose(states[k], state) and want == [reward[k], ended[k], stopped[k]]
    check("correctness", "new starts", fine and min(same, *map(min, counted.values())) > 0, f"every row of 120 agrees; ends, stops and new starts: {counted}; {same} ends with a new start in the same step")

    # ------------------------------------------------------------ what is in a batch
    crowd_size, long = (200, 300) if smoke else (2000, 1000)
    crew = s.Crew(s.Tables(P, R, crowd_size), 2)
    s.rollout(crew, walk, 300)
    states, _, _, ended, _, real = s.rollout(crew, walk, long)
    per_robot = np.array([[(states[:-1, k][real[:, k]] == room).mean() for room in range(8)] for k in range(crowd_size)])
    off = np.abs(per_robot.mean(axis=0) - share).max() / (per_robot.std(axis=0) / crowd_size ** 0.5).max()
    runs = real.sum() / (~real).sum()
    fine = abs(runs - s.two["twenty"]["visits"](P, even, 1).sum()) < (1.5 if smoke else 0.3)
    check("correctness", "shares", off < 4.5 and fine, f"largest difference {off:.1f} standard errors, {runs:.2f} real moves per new start")

    flip = np.array([[0.9, 0.1], [0.1, 0.9]])                          # by hand: moves k apart have the correlation 0.8 ** k
    fine = np.allclose([s.worth_of_batch(flip, np.array([0.5, 0.5]), m) for m in (1, 2, 3)], [1, 2 / 1.8, 3 / (1 + 4 / 3 * 0.8 + 2 / 3 * 0.64)])
    where, rows = rng.choice(8, size=40_000 if smoke else 400_000, p=share), []
    for _ in range(20):
        rows.append(where)
        where = (rng.random((len(where), 1)) > chain[where].cumsum(axis=1)[:, :-1]).sum(axis=1)
    counts = np.stack([(np.array(rows) == room).mean(axis=0) for room in range(8)], axis=1)
    each = ((counts - share) ** 2).sum(axis=1)
    want = (1 - (share ** 2).sum()) / s.worth_of_batch(chain, share, 20)
    off = abs(each.mean() - want) / (each.std() / len(each) ** 0.5)
    worths = {m: float(s.worth_of_batch(chain, share, m)) for m in (1, 2, 4, 5, 8, 16, 32, 64, 80)}
    check("correctness", "batch", fine and off < 4, f"two rooms by hand; flat, squared error of the shares after 20 moves {each.mean():.4f}, equation {want:.4f}, {off:.1f} standard errors; worth {({k: round(x, 1) for k, x in worths.items()})}")

    pi, off, noise = even, 0, {}
    V = np.append(v, [0, 0, 0])
    q = s.two["values"](P, R, even, 1)[1]
    truth = share[:, None] * even * (q - v[:, None])
    for robots, moves in ((1, 80), (16, 5)):
        exact, free = slope_noise(P, R, pi, robots, moves)
        noise[robots] = [exact, free]
        groups = 500 if smoke else 10_000
        where, x = rng.choice(8, size=(groups, robots), p=share), np.zeros((groups, 8, 4))
        g = np.arange(groups)[:, None]
        for _ in range(moves):
            a = rng.integers(4, size=where.shape)
            new = (rng.random((*where.shape, 1)) > P[where, a].cumsum(axis=-1)[..., :-1]).sum(axis=-1)
            error = R[where, a, new] + V[new] - V[where]
            for b in range(4):
                np.add.at(x, (g, where, b), error * ((a == b) - 0.25))
            where = np.where(new < 8, new, 0)
        each = ((x / robots / moves - truth) ** 2).sum(axis=(1, 2)) / (truth ** 2).sum()
        off = max(off, abs(each.mean() - exact) / (each.std() / groups ** 0.5))
        print(f"      {robots} robots, {moves} moves each: noise {each.mean():.3f} +- {each.std() / groups ** 0.5:.3f}, equation {exact:.3f}, independent moves {free:.3f}")
    check("correctness", "slopes", off < 4, f"noise of the slope from 80 moves {noise[1][0]:.3f} with one robot and {noise[16][0]:.3f} with 16, independent moves {noise[1][1]:.3f}; largest difference {off:.1f} standard errors")

    # ------------------------------------------------------------ mistakes, exactly
    believed, off = {name: clock_values(P, R, even, 10, 1, name) for name in ("right", "resets", "clock")}, {}
    robots, long = (500, 2000) if smoke else (4000, 6000)
    for name in believed:                                              # the values at which the errors of all rows of a room add up to 0, as in the section on a few runs of chapter 09
        crew, A, b = s.Crew(s.Tables(P, R, robots, limit=10), 3), np.zeros((8, 11)), np.zeros(8)
        for _ in range(long // 50):
            states, _, rewards, ended, stopped, real = s.rollout(crew, walk, 50)
            use = (np.ones_like(real) if name == "resets" else real) & (states[:-1] < 8)
            np.add.at(A, (states[:-1][use], states[:-1][use]), 1)
            goes_on = use & ~(ended | stopped if name == "clock" else ended)
            np.add.at(A, (states[:-1][goes_on], states[1:][goes_on]), -1)
            np.add.at(b, states[:-1][use], rewards[use])
        W = np.linalg.solve(A[:, :8], b)
        off[name] = float(np.abs(W[:8] - believed[name]).max())
    check("correctness", "clock", max(off.values()) < (0.6 if smoke else 0.15) and np.allclose(believed["right"], v), f"largest difference { {k: round(x, 2) for k, x in off.items()} }; A is worth { {k: round(float(x[0]), 2) for k, x in believed.items()} }, F { {k: round(float(x[5]), 2) for k, x in believed.items()} }")

    # ------------------------------------------------------------ the loss and the crowd
    h = rng.normal(size=(8, 4))
    actor, critic = torch.nn.Linear(11, 4, bias=False), torch.nn.Linear(11, 1, bias=False)
    with torch.no_grad():
        actor.weight.copy_(torch.tensor(np.vstack([h, np.zeros((3, 4))]).T))
        critic.weight.copy_(torch.tensor(V[None]))
    states, actions, rewards, ended, stopped, real = s.rollout(s.Crew(s.Tables(P, R, 6, limit=9), 4), walk, 12)
    s.a2c_loss(actor, critic, (np.eye(11, dtype=np.float32)[states], actions, rewards, ended, stopped, real), 0.9).backward()
    weight = s.n_step_returns(rewards, V[states], ended, stopped, 0.9) - V[states[:-1]]
    want = one["slopes"](np.where(real, states[:-1], 0), actions, real, weight, s.softmax(h)).sum(axis=0) / real.sum()
    gap = np.abs(-actor.weight.grad.numpy().T[:8] - want).max()
    want = np.bincount(states[:-1][real], -2 * weight[real], 11) / real.sum()
    gap = max(gap, np.abs(critic.weight.grad.numpy()[0] - want).max())
    check("correctness", "loss", gap < 1e-5 and not real.all(), f"largest difference {gap:.0e}")

    seeds, lrs = [3, 4], [0.003, 0.02]
    nets = crowd.start(seeds, 4, 2)
    optimiser, batches = crowd.Adam(nets[0].weights + nets[1].weights, lrs), []
    crew = s.Crew(gym.make_vec("CartPole-v1", num_envs=2 * 3, max_episode_steps=12), 5)
    for _ in range(3):
        batches.append([crowd.split(x, 2) for x in s.rollout(crew, lambda x: rng.integers(2, size=len(x)), 9)])
        optimiser.step(crowd.slopes(*nets, batches[-1], bonus=0.01))
    gap = 0
    for i, (seed, lr) in enumerate(zip(seeds, lrs)):
        torch.manual_seed(seed)
        pair = torch.nn.ModuleList([s.make_net(4, 2), s.make_net(4, 1)])
        adam = torch.optim.Adam(pair.parameters(), lr=lr)
        for batch in batches:
            adam.zero_grad()
            s.a2c_loss(*pair, [x[:, i] for x in batch], bonus=0.01).backward()
            adam.step()
        gap = max(gap, max(float((a - b[i]).abs().max().detach()) for a, b in zip(pair.parameters(), nets[0].weights + nets[1].weights)))
    check("correctness", "crowd", gap < 1e-5, f"largest difference of a weight after three updates {gap:.0e}")

    late = {k: s.a3c(cart, 500 if smoke else 3000, k, 0)[2] for k in (1, 4)}
    moves = 500 if smoke else 3000
    check("correctness", "a3c", set(late[1]) == {0} and len(late[1]) == moves / 5 and moves / 5 <= len(late[4]) <= moves / 5 + 3 and 0 < np.mean(late[4]) <= 3, f"4 workers: {len(late[4])} updates, {np.mean(late[4]):.2f} late on average")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ CartPole
    begin, moves = time.time(), 4000 if smoke else 100_000
    crews = CREWS[2:3] + CREWS[4:] if smoke else sorted(CREWS)
    mistakes = [None, "resets"] if smoke else [None, "resets", "clock", "borders"]
    with get_context("spawn").Pool(2) as pool:
        alone = pool.apply_async(plain_job, [(400, 0.01, moves, 3 if smoke else 60, 1, {"repeat": 16})])
        first = pool.map_async(crew_job, [(c, moves, 2 if smoke else 5, 3 if smoke else 20) for c in crews], chunksize=1)
        second = pool.map_async(mistake_job, [(m, moves, 3 if smoke else 60) for m in mistakes], chunksize=1)
        third = pool.map_async(standing_job, [(k, 2000 if smoke else 40_000, 50 if smoke else 500) for k in range(1 if smoke else 6)], chunksize=1)
        crews, mistakes, standing = dict(zip(crews, first.get())), dict(zip(mistakes, second.get())), third.get()
        patient = pool.apply(plain_job, [(500, 0.01 if smoke else crews[64, 1]["lr"], 10_000 if smoke else 500_000, 2 if smoke else 20, 64, {"tests": 1})])
        patient, alone = [x[0] for x in patient], np.array(alone.get())
    tell = lambda x: f"{np.mean(x):.0f} +- {np.std(x, ddof=1) / len(x) ** 0.5:.0f} (scatter {np.std(x, ddof=1):.0f})"
    for c, x in crews.items():
        print(f"      {c[0]} robots, {c[1]} rollouts per update: step {x['lr']}, average length {tell(x['score'])}, at the end {tell(np.array(x['curves'])[:, -1])}, tuning", {k: round(y) for k, y in x["tuning"].items()})
    for m, x in mistakes.items():
        print(f"      mistake {m}: average length {tell(x['score'])}, at the end {tell(np.array(x['curves'])[:, -1])}, critic on fallen carts {tell(x['fallen'])}, on new ones {tell(x['fresh'])}")
    for x in standing:
        print("      standing policy:", json.dumps(x))
    early = np.array(crews[16 if smoke else 1, 1]["curves"])[:, 0]
    print(f"      for the same time: 64 robots {tell(patient)}, one robot {tell(early)}")
    print(f"      both with step 0.01 and 80 moves per update: one robot {tell(score(alone))}, at the end {tell(alone[:, -1])}; 16 robots {tell(mistakes[None]['score'])}")
    print(f"      CartPole took {time.time() - begin:.0f} s")

    if not smoke:                                                      # the smoke run is too short to decide these
        mean = lambda x: float(np.mean(x["score"]))
        check("prediction", "P1", mean(crews[16, 1]) - mean(crews[1, 16]) <= 60, f"{mean(crews[1, 16]):.0f} with one robot, {mean(crews[16, 1]):.0f} with 16")
        check("prediction", "P2", mean(crews[4, 1]) - mean(crews[64, 1]) >= 150, f"{mean(crews[4, 1]):.0f} with 4 robots, {mean(crews[64, 1]):.0f} with 64")
        check("prediction", "P3", abs(mean(mistakes["resets"]) - mean(mistakes[None])) < 34, f"{mean(mistakes['resets']):.0f} against {mean(mistakes[None]):.0f}")
        check("prediction", "P4", mean(mistakes[None]) - mean(mistakes["clock"]) >= 15, f"{mean(mistakes['clock']):.0f} against {mean(mistakes[None]):.0f}")
        check("prediction", "P5", np.mean(patient) - early.mean() >= 100, f"{np.mean(patient):.0f} with 64 robots and 500 000 moves, {early.mean():.0f} with one robot and 10 000")
        check("prediction", "P6", mean(mistakes[None]) - score(alone).mean() <= 38, f"{score(alone).mean():.0f} with one robot, {mean(mistakes[None]):.0f} with 16")
        np.savez_compressed(here / "data/figures.npz", alone=alone, share=share, **{f"crew {a} {b}": np.array(x["curves"]) for (a, b), x in crews.items()}, **{f"mistake {m}": np.array(x["curves"]) for m, x in mistakes.items()})
        rooms = twenty["ROOMS"]
        table = {room: {move: [[round(float(P[i, j, k]), 10), [*rooms, "s", "x", "c"][k], float(R[i, j, k])] for k in np.flatnonzero(P[i, j])] for j, move in enumerate(twenty["MOVES"])} for i, room in enumerate(rooms)}
        (here / "data/parallel.json").write_text(json.dumps({"map": twenty["six"]["MAP"], "next": table, "v": v.round(3).tolist(), "share": share.round(6).tolist(), "alone": round(float(1 - (share ** 2).sum()), 6), "worth": {str(k): round(x, 4) for k, x in worths.items()}}) + "\n")
    results.update(worth={str(k): x for k, x in worths.items()}, noise={str(k): x for k, x in noise.items()}, believed={k: x.tolist() for k, x in believed.items()}, crews={str(k): x for k, x in crews.items()}, mistakes={str(k): x for k, x in mistakes.items()}, standing=standing, patient=patient, alone=alone.tolist(), share=share.tolist())
    text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    P, R = s.flat()
    chain, share = s.endless(P, np.full((8, 4), 0.25))
    worth, digits = lambda m: float(s.worth_of_batch(chain, share, m)), lambda x, n=2: [round(float(y), n) for y in x]
    runs = float(s.two["twenty"]["visits"](P, np.full((8, 4), 0.25), 1).sum())
    speed = json.loads((here / "data/speed.json").read_text())
    acting, learning, workers = speed["arithmetic"], speed["learning"], speed["threads"]
    noise = [x["1"] if "1" in x else x[1] for x in (r["noise"],)][0] + r["noise"].get("16", r["noise"].get(16))
    want = {"worth": [19.9, 23.0, 35.1, 64, 1.1], "slope": [0.645, 0.568, 0.564, 70, 25, 81], "believed": [-24.62, -23.62, -38.41, -39.18, -8.77, -6.19], "updates": [20_000, 5000, 1250, 312],
            "run": [27.5, 3.5], "exercise 4": [11.6, 1.29, 32.3], "acting": [200, 20, 2.9, 1.2], "learning": [1097, 76, 21, 52, 11], "same time": 500_000, "processes": [106, 428], "workers": [83, 147, 264, 476], "late": [0, 1.0, 2.8, 6.8], "eight": 5.7}
    real = {"worth": [*digits((worth(64), 4 * worth(16), 16 * worth(4), 64 * worth(1), 2 / 1.8), 1)], "slope": [*digits((noise[0], noise[2], noise[1]), 3), round(80 * noise[1] / noise[0]), round(worth(80)), round(100 * luck(P, R))],
            "believed": [round(r["believed"][k][room], 2) for k in ("right", "resets", "clock") for room in (0, 5)], "updates": [100_000 // (5 * k) for k in (1, 4, 16, 64)], "run": digits((runs, 100 / (runs + 1)), 1),
            "exercise 4": [round(solutions.worth(0.8, 100), 1), round(solutions.worth(0.8, 4), 2), round(25 * solutions.worth(0.8, 4), 1)], "acting": [round(acting["1"]), round(acting["16"]), *digits((acting["256"], acting["4096"]), 1)],
            "learning": [*(round(learning[k]) for k in ("1", "16", "64")), round(learning["1"] / learning["64"]), round(learning["1"] / 100)], "same time": round(1e4 * learning["1"] / learning["64"], -5), "processes": [round(speed["two in a loop, wall"]), round(speed["two processes, wall"])],
            "workers": [round(workers[k]["moves per second"]) for k in "1248"], "late": digits((workers[k]["late"] for k in "1248"), 1), "eight": round(workers["8"]["moves per second"] / workers["1"]["moves per second"], 1)}
    if not smoke:
        short = lambda x: [round(float(np.mean(x))), round(float(np.std(x, ddof=1) / len(x) ** 0.5))]
        last = lambda x: short(np.array(x["curves"])[:, -1])
        want |= {"crew (1, 1)": [0.003, 404, 11, 475, 25], "crew (4, 1)": [0.02, 308, 48, 339, 48], "crew (16, 1)": [0.02, 292, 33, 358, 43], "crew (64, 1)": [0.02, 112, 12, 174, 33], "crew (1, 16)": [0.02, 260, 40, 346, 50],
                 "mistake None": [288, 11, 438, 16], "mistake resets": [302, 10, 444, 15], "mistake clock": [253, 9, 369, 20], "mistake borders": [21, 2, 29, 4], "alone": [332, 12, 467, 13], "early": [253, 37], "patient": [436, 36], "standing": [0.87, 1.31, 1.0, 10.5],
                 "tuning": [458, 145, 197, 7]}
        real |= {f"crew {k}": [x["lr"], *short(x["score"]), *last(x)] for k, x in r["crews"].items()} | {f"mistake {k}": [*short(x["score"]), *last(x)] for k, x in r["mistakes"].items()}
        real |= {"early": short(np.array(r["crews"]["(1, 1)"]["curves"])[:, 0]), "patient": short(r["patient"]),
                 "tuning": [round(list(r["crews"]["(4, 1)"]["tuning"].values())[3]), round(2.8 * float(np.sqrt(sum(np.var(r["crews"][k]["score"], ddof=1) for k in ("(1, 16)", "(16, 1)")) / 20))), round(float(np.mean(r["crews"]["(4, 1)"]["score"]) - np.mean(r["crews"]["(64, 1)"]["score"]))), sum(x < 100 for x in r["crews"]["(4, 1)"]["score"])], "alone": [*short(score(np.array(r["alone"]))), *short(np.array(r["alone"])[:, -1])], "standing": digits((f(x["noise"] for x in r["standing"]) for f in (min, max))) + digits((f(x["states"][0] for x in r["standing"]) for f in (min, max)), 1)}
    wrong = {k: (real[k], want.get(k)) for k in real if real[k] != want.get(k)}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


if __name__ == "__main__":
    main()
