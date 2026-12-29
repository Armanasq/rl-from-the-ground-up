"""Checks of chapter 24.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    credits of the three robots of the text and of room 17 of chapter 12, worked out by hand
  chapter 12 advantages() plus the values against lambda_targets() of chapter 12, on random rollouts with ends and a clock
  lengths    advantages() against the mixture of all lengths, and the two ends of the dial against chapters 22 and 23
  leaks      everything that belongs to another run is overwritten, first with other numbers and then with "not a number"
  credit     average and scatter of the credit of every move, linear equations against rollouts of a crew
  slope      bias and noise of the slope, linear equations against runs, against chapter 21 for lambda = 1 and chapter 22 for lambda = 0
  cut        slopes from rollouts of 16 steps, equations against a crew that goes through the borders of its rollouts
  learner    one update of flat_a2c() against automatic differentiation of a2c_loss() of chapter 23
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   word for word in predictions.txt, written before the runs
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

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
sys.path += [str(here / "../21-reinforce"), str(here / "../23-parallel")]
import crowd                                                          # learners side by side, from chapter 23
import exact                                                          # noise of a slope without a run, from chapter 21

smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
two, three = s.three["two"], s.three
LAMBDAS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 1]
KNOWS = [0, 0.25, 0.5, 0.75, 0.9, 1]
STAGES = [0, 100, 300]
cart = lambda n: gym.make_vec("CartPole-v1", num_envs=n)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"24-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- exact answers
def judge(P, R, policy, V, gamma, lam):
    """Bias and noise of the slope of a whole run with these credits, in multiples of the squared slope of J with gamma = 1."""
    truth = two["gradient"](P, R, policy, 1)
    mean, square = exact.to_go(P, s.shaped(P, R, V, gamma), policy, np.zeros(len(P)), gamma * lam)
    size = (truth ** 2).sum()
    return {"bias": float(((mean[0] - truth) ** 2).sum() / size), "noise": float((square[0].sum() - (mean[0] ** 2).sum()) / size),
            "cosine": float((mean[0] * truth).sum() / np.sqrt(size * (mean[0] ** 2).sum()))}


def cut_credit(P, R, policy, V, gamma, lam, left):
    """Average credit [s, a] of a move that is followed by left - 1 more moves of the same rollout."""
    D, after = s.shaped(P, R, V, gamma), np.zeros(P.shape[2])
    for _ in range(left):
        mean = np.einsum("san,san->sa", P, D + gamma * lam * after)
        after = np.append((policy * mean).sum(axis=1), np.zeros(P.shape[2] - len(P)))
    return mean


def cut_slope(P, R, policy, V, gamma, lam, steps):
    """Average slope per move of a crew that has walked for a long time and learns from rollouts of `steps` steps."""
    _, share = three["endless"](P, policy)
    mean = np.mean([cut_credit(P, R, policy, V, gamma, lam, left) for left in range(1, steps + 1)], axis=0)
    return share[:, None] * policy * (mean - (policy * mean).sum(axis=1, keepdims=True))


def worth(P, R, policies):
    """Exact return from the first room of many policies at once, for runs that are stopped after 256 moves."""
    n = len(P)
    chain, sums = np.einsum("lsa,san->lsn", policies, P[:, :, :n]), np.einsum("lsa,san,san->ls", policies, P, R)[..., None]
    for _ in range(8):                                                # k moves become 2 k moves
        sums, chain = sums + chain @ sums, chain @ chain
    return sums[:, 0, 0]


# ---------------------------------------------------------------- learners, for two processes
def flat_job(job):
    """The best pair of step sizes for one lambda, then new learners with it."""
    lam, moves, few, many = job
    (P, R), tuned = s.flat(), {}

    def learn(alpha, beta, seed, learners):
        curve = []
        s.flat_a2c(P, R, 4, 16, lam, alpha, beta, moves // 64, np.random.default_rng(seed), learners, seen=lambda policy, _: curve.append(worth(P, R, policy)))
        return np.array(curve)

    for alpha in (0.05, 0.1, 0.2):
        for beta in (0.3, 1.0):
            tuned[alpha, beta] = float(learn(alpha, beta, 1, few).mean())
    best = max(tuned, key=tuned.get)
    curve = learn(*best, 2, many)
    return {"steps": best, "tuning": {str(k): x for k, x in tuned.items()}, "score": curve.mean(axis=0).tolist(), "end": curve[-1].tolist()}


def cart_job(job):
    """All values of lambda side by side. Every learner has its own."""
    lams, lrs, seeds, moves = job
    torch.set_num_threads(1)
    return crowd.a2c(cart, seeds, lrs, moves, 4, steps=64, returns=s.targets(np.array(lams)[:, None]))[0].tolist()


def main():
    rng = np.random.default_rng(240)
    P, R = s.flat()
    even = np.full((8, 4), 0.25)
    v, q = two["values"](P, R, even, 1)
    walk = lambda states: rng.integers(4, size=len(states))

    # ------------------------------------------------------------ the numbers of one rollout
    values = np.array([[2, 4, 6], [4, 6, 8], [6, 9, 2], [8, 2, 4]])
    rewards = np.array([[-1, -1, -1], [-1, -10, -1], [-1, 0, 0]])
    ended, stopped = np.zeros((3, 3), bool), np.zeros((3, 3), bool)
    ended[1, 1] = stopped[1, 2] = True
    got = s.advantages(rewards, values, ended, stopped, 0.5, 0.5)
    room = s.advantages(np.array([0, 0, 1]), np.array([0.2, 0.3, 0.6, 9]), np.array([0, 0, 1], bool), np.zeros(3, bool), 1, 0.5)
    fine = got[:, 0].tolist() == [-1.6875, -2.75, -3] and got[:2, 1].tolist() == [-6, -16] and got[:2, 2].tolist() == [-5, -8] and np.allclose(room, [0.35, 0.5, 0.4])
    check("correctness", "by hand", fine, "-1.6875, -2.75, -3 for the first robot, -6 and -16 after a fall, -5 and -8 with the clock; 0.35, 0.5, 0.4 for rooms 17 to 19")

    V, gap, ends, seen = np.append(rng.normal(size=8), rng.normal(size=3) * 100), 0, 0, {"end": 0, "clock": 0, "both": 0}
    mixture = runpy.run_path(str(here / "../12-traces/scratch.py"))["lambda_targets"]
    td_error = runpy.run_path(str(here / "../22-actor-critic/solutions.py"))["td_error"]
    crew, leak = s.Crew(s.Tables(P, R, 50, limit=6), 1), 0
    for lam in (0, 0.3, 0.9, 1) * 5:
        states, actions, rewards, ended, stopped, real = s.rollout(crew, walk, 13)
        rewards = rewards + rng.normal(size=rewards.shape)            # rewards that differ in every row
        value = V[states]
        fast, over = s.advantages(rewards, value, ended, stopped, 0.9, lam), ended | stopped
        seen = {"end": seen["end"] + ended.sum(), "clock": seen["clock"] + stopped.sum(), "both": seen["both"] + (ended & stopped).sum()}
        for k in range(50):
            begin = 0
            while begin < 13:
                if not real[begin, k]:
                    begin += 1
                    continue
                stop = next((j + 1 for j in range(begin, 13) if over[j, k]), 13)
                run = [(states[j, k], rewards[j, k], states[j + 1, k], ended[j, k]) for j in range(begin, stop)]
                gap = max(gap, np.abs(fast[begin:stop, k] + value[begin:stop, k] - mixture(V, run, lam, 0.9)).max())
                begin = stop
        if lam == 0:                                                  # chapter 22: one reward
            want = [td_error(rewards[t, k], value[t, k], value[t + 1, k], ended[t, k], 0.9) for t in range(13) for k in range(50)]
            ends = max(ends, np.abs(fast.ravel() - want).max())
        if lam == 1:                                                  # chapter 23: all rewards of the rollout
            ends = max(ends, np.abs((fast + value[:-1] - three["n_step_returns"](rewards, value, ended, stopped, 0.9))[real]).max())
        # leaks: for one robot after the other, everything after its first end gets new numbers. Then the rows that are no moves and the values of real ends become nan
        first = np.where(over.any(axis=0), over.argmax(axis=0), 13)
        later = np.arange(13)[:, None] > first
        other = np.where(np.vstack([np.zeros((2, 50), bool), later[1:]]), rng.normal(size=value.shape) * 50, value)   # not the value of the state in which the run was stopped
        again = s.advantages(np.where(later, 77.0, rewards), other, ended, stopped, 0.9, lam)
        leak = max(leak, np.abs((again - fast)[~later]).max())
        empty = value.copy()
        empty[1:][ended] = np.nan
        leak = max(leak, np.abs(np.nan_to_num(s.advantages(np.where(real, rewards, np.nan), empty, ended, stopped, 0.9, lam), nan=1e9) - fast)[real].max())
    check("correctness", "chapter 12", gap < 1e-9 and min(seen.values()) > 0, f"largest difference {gap:.0e}, with {seen} rows")
    r, x = rng.normal(size=9), rng.normal(size=10)
    no = np.zeros(9, bool)
    gap = max(abs(s.advantages(r, x, no, no, g, lam)[0] - s.by_lengths(r, x, g, lam)) for g in (0.9, 1) for lam in (0, 0.4, 0.95, 1))
    check("correctness", "lengths", gap < 1e-12 and ends < 1e-9, f"mixture of nine lengths {gap:.0e}, ends of the dial {ends:.0e}")
    check("correctness", "leaks", leak == 0, f"largest change of a credit {leak}")

    # ------------------------------------------------------------ credit of every move
    half, off, spread = 0.5 * v, 0, 0
    crew_size, long = (400, 300) if smoke else (4000, 1000)
    for lam, V in ((0.5, v), (0.9, half)):
        crew = s.Crew(s.Tables(P, R, crew_size), 2)
        states, actions, rewards, ended, stopped, real = s.rollout(crew, walk, long)
        credit = s.advantages(rewards, np.append(V, [0, 0, 0])[states], ended, stopped, 1, lam)
        use = real & (np.arange(long) < long - 200)[:, None]          # the credit lost behind the border is below 1e-9
        mean, scatter = s.expected_credit(P, R, even, V, 1, lam)
        for a in range(8):
            for b in range(4):
                got = credit[use & (states[:-1] == a) & (actions == b)]
                off, spread = max(off, abs(got.mean() - mean[a, b]) / (scatter[a, b] / len(got) ** 0.5)), max(spread, abs(got.std() / scatter[a, b] - 1))
    check("correctness", "credit", off < 4.5 and spread < 0.225, f"averages of 32 moves and two critics, largest difference {off:.1f} standard errors; largest difference of a scatter {100 * spread:.1f} %")

    # ------------------------------------------------------------ bias and noise of the slope of a run
    h, table, policies = np.zeros((8, 4)), [], {}
    for k in range(max(STAGES) + 1):
        if k in STAGES:
            policies[k] = s.softmax(h)
        h += 0.1 * two["gradient"](P, R, s.softmax(h), 1)
    for k in STAGES:
        value = two["values"](P, R, policies[k], 1)[0]
        table.append([[list(judge(P, R, policies[k], c * value, 1, lam).values())[:2] for lam in LAMBDAS] for c in KNOWS])
    size, gap = (two["gradient"](P, R, even, 1) ** 2).sum(), 0
    for c in (0, 0.5, 1):
        mean, square = exact.one_step(P, R, even, c * v)              # chapter 22, equations written for one step
        x = judge(P, R, even, c * v, 1, 0)
        gap = max(gap, abs((square - (mean ** 2).sum()) / size - x["noise"]))
        mean, square = exact.to_go(P, R, even, c * v)                 # chapter 21, returns minus a number per room
        y = judge(P, R, even, c * v, 1, 1)
        gap = max(gap, abs((square[0].sum() - (mean[0] ** 2).sum()) / size - y["noise"]), y["bias"])
    chapter22 = [round(table[0][i][j][k], d) for i, j, k, d in ((0, 0, 0, 3), (0, 0, 1, 2), (0, -1, 1, 1), (2, 0, 0, 3), (2, 0, 1, 3), (2, -1, 1, 1))]
    fine = gap < 1e-6 and chapter22 == [0.905, 0.22, 86.9, 0.226, 0.736, 57.1]
    crew, many = s.Crew(s.Tables(P, R, 2000 if smoke else 60_000), 3), 2000 if smoke else 60_000
    x, alive, late = np.zeros((many, 8, 4)), np.ones(many, bool), []
    log = s.rollout(crew, walk, 400)
    states, actions, rewards, ended, stopped, real = log
    credit = s.advantages(rewards, np.append(half, [0, 0, 0])[states], ended, stopped, 1, 0.9)
    first = np.cumsum(ended, axis=0) - ended == 0                     # only the first run of every robot
    i, t = np.arange(many)[None].repeat(400, 0)[first], states[:-1][first]
    np.add.at(x, (i, t, actions[first]), credit[first])
    for b in range(4):
        np.add.at(x, (i, t, b), -0.25 * credit[first])
    want, truth = judge(P, R, even, half, 1, 0.9), two["gradient"](P, R, even, 1)
    each = ((x - x.mean(axis=0)) ** 2).sum(axis=(1, 2)) / size
    noise = [each.mean(), each.std() / many ** 0.5]
    unfinished = float((~ended.any(axis=0)).mean())
    mean, _ = exact.to_go(P, s.shaped(P, R, half, 1), even, np.zeros(8), 0.9)
    off = max(abs(noise[0] - want["noise"]) / noise[1], float((np.abs(x.mean(axis=0) - mean[0]) / (x.std(axis=0) / many ** 0.5)).max()))
    check("correctness", "slope", fine and off < 4.5, f"against chapters 21 and 22 {gap:.0e}, their printed numbers {chapter22}; lambda 0.9 and half a critic, noise {noise[0]:.2f} +- {noise[1]:.2f}, equation {want['noise']:.2f}, largest difference {off:.1f} standard errors, {100 * unfinished:.2f} % of the runs longer than 400 moves")

    # ------------------------------------------------------------ rollouts with borders
    _, share = three["endless"](P, even)
    truth = share[:, None] * even * (q - v[:, None])
    borders = {str(steps): [float(((cut_slope(P, R, even, half, 1, lam, steps) - truth) ** 2).sum() / (truth ** 2).sum()) for lam in (0, 0.9, 0.95, 1)] for steps in (1, 5, 16, 64, 256)}
    gap = max(abs(borders["1"][k] - table[0][2][0][0]) for k in range(4))    # one step is lambda = 0, whatever the dial says
    robots, rounds = (300, 40) if smoke else (2000, 400)
    crew, sums = s.Crew(s.Tables(P, R, robots), 4), []
    s.rollout(crew, walk, 300)
    for _ in range(rounds):
        states, actions, rewards, ended, stopped, real = s.rollout(crew, walk, 16)
        credit = s.advantages(rewards, np.append(half, [0, 0, 0])[states], ended, stopped, 1, 0.95)[real]
        x = np.zeros((8, 4))
        np.add.at(x, (states[:-1][real], actions[real]), credit)
        x -= 0.25 * x.sum(axis=1, keepdims=True)
        sums.append(x / real.sum())
    x = np.array(sums)
    off = float((np.abs(x.mean(axis=0) - cut_slope(P, R, even, half, 1, 0.95, 16)) / (x.std(axis=0, ddof=1) / rounds ** 0.5)).max())
    check("correctness", "cut", gap < 1e-9 and off < 4.5, f"largest difference of 32 slopes {off:.1f} standard errors; bias with half a critic, for lambda 0, 0.9, 0.95, 1: { {k: [round(y, 3) for y in x] for k, x in borders.items()} }")

    # ------------------------------------------------------------ the learner in the flat
    pi, V = s.flat_a2c(P, R, 6, 12, 0.7, 0.1, 0.0, 1, np.random.default_rng(5), gamma=0.9)
    again = np.random.default_rng(5)
    crew = s.Crew(s.Tables(P, R, 6), int(again.integers(2 ** 31)))
    log = s.rollout(crew, lambda x: (again.random((6, 1)) > np.full((6, 4), 0.25).cumsum(axis=1)[:, :-1]).sum(axis=1), 12)
    actor, critic = torch.nn.Linear(11, 4, bias=False), torch.nn.Linear(11, 1, bias=False)
    torch.nn.init.zeros_(actor.weight), torch.nn.init.zeros_(critic.weight)
    three["a2c_loss"](actor, critic, (np.eye(11, dtype=np.float32)[log[0]], *log[1:]), 0.9, returns=s.targets(0.7)).backward()
    want = -actor.weight.grad.numpy().T[:8] * log[5].sum() * 0.1
    gap = np.abs(s.softmax(want) - pi[0]).max()
    check("correctness", "learner", gap < 1e-6 and np.abs(want).max() > 0.1, f"largest difference of a probability {gap:.0e}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ learning with the dial
    begin, grid, lrs = time.time(), [0, 0.5, 1] if smoke else [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1], [0.01, 0.02, 0.04]
    lams, moves, few, many = [0, 0.95, 1] if smoke else [0, 0.5, 0.8, 0.9, 0.95, 1], 5000 if smoke else 100_000, 2 if smoke else 5, 3 if smoke else 20
    tell = lambda x: f"{np.mean(x):.2f} +- {np.std(x, ddof=1) / len(x) ** 0.5:.2f} (scatter {np.std(x, ddof=1):.2f})"
    with get_context("spawn").Pool(2) as pool:
        tuning = pool.apply_async(cart_job, [([x for x in lams for _ in range(3 * few)], [x for _ in lams for x in lrs for _ in range(few)], list(range(few)) * 3 * len(lams), moves)])
        learned = dict(zip(grid, pool.map(flat_job, [(lam, 1000 if smoke else 6000, 20 if smoke else 200, 50 if smoke else 1000) for lam in grid], chunksize=1)))
        tuned = np.array(tuning.get()).mean(axis=1).reshape(len(lams), 3, few).mean(axis=2)
        best = [lrs[k] for k in tuned.argmax(axis=1)]
        curves = np.array(pool.apply(cart_job, [([x for x in lams for _ in range(many)], [x for x in best for _ in range(many)], list(range(600, 600 + many)) * len(lams), moves)])).reshape(len(lams), many, -1)
    for lam, x in learned.items():
        print(f"      flat, lambda {lam}: steps {x['steps']}, average value {tell(x['score'])}, at the end {tell(x['end'])}")
    carts = {str(lam): {"lr": lr, "tuning": row.tolist(), "score": c.mean(axis=1).tolist(), "end": c[:, -1].tolist()} for lam, lr, row, c in zip(lams, best, tuned, curves)}
    for lam, x in carts.items():
        print(f"      CartPole, lambda {lam}: step {x['lr']}, average length {tell(x['score'])}, at the end {tell(x['end'])}, tuning {[round(y) for y in x['tuning']]}")
    print(f"      learning took {time.time() - begin:.0f} s")
    if not smoke:
        flat, length = {k: float(np.mean(x["score"])) for k, x in learned.items()}, {k: float(np.mean(x["score"])) for k, x in carts.items()}
        check("prediction", "P1", flat[0.5] - flat[0] >= 0.25, f"{flat[0.5]:.2f} against {flat[0]:.2f}")
        check("prediction", "P2", flat[0.5] - flat[1] >= 0.8, f"{flat[0.5]:.2f} against {flat[1]:.2f}")
        check("prediction", "P3", length["1"] - length["0.5"] >= 150, f"{length['1']:.0f} against {length['0.5']:.0f}")
        check("prediction", "P4", length["0.95"] - length["1"] < 40, f"{length['0.95']:.0f} against {length['1']:.0f}")
        fine = np.linspace(0, 1, 201)
        exactly = [judge(P, R, even, half, 1, lam) for lam in fine]
        np.savez_compressed(here / "data/figures.npz", lam=fine, bias=[x["bias"] for x in exactly], noise=[x["noise"] for x in exactly], flat=[[np.mean(x["score"]), np.std(x["score"], ddof=1) / len(x["score"]) ** 0.5] for x in learned.values()], grid=grid,
                            cart=[[np.mean(x["score"]), np.std(x["score"], ddof=1) / many ** 0.5] for x in carts.values()], lams=lams)
        rows = [("A", "up (wall)", "the bump", -1, 0), ("A", "down", "the move to D", -1, 1), ("D", "down", "the move to F", -1, 1), ("F", "right", "the move to G", -1, 3), ("G", "right", "the move to H", -1, 3), ("H", "right", "the last move", 10, 3)]
        run = [{"room": a, "move": b, "name": c, "reward": d, "truth": round(float((q - v[:, None])["ABCDEFGH".index(a), e]), 4)} for a, b, c, d, e in rows]
        critics = {name: [round(float(x), 4) for x in value[["ABCDEFGH".index(row["room"]) for row in run]]] for name, value in (("that is right", v), ("that knows half", half), ("that knows nothing", 0 * v))}
        tidy = [[[[float(f"{x:.4g}") if x > 1e-9 else 0 for x in pair] for pair in row] for row in stage] for stage in table]
        (here / "data/gae.json").write_text(json.dumps({"run": {"rows": run, "critics": critics}, "dial": {"lambdas": LAMBDAS, "knows": KNOWS, "stages": STAGES, "table": tidy}}) + "\n")
    results.update(table=table, borders=borders, flat={str(k): x for k, x in learned.items()}, cart=carts)
    text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    P, R = s.flat()
    even = np.full((8, 4), 0.25)
    v = two["values"](P, R, even, 1)[0]
    three_digits = lambda x: float(f"{x:.3g}")
    lams = (0, 0.5, 0.8, 0.9, 0.95, 1)
    fine = np.linspace(0, 1, 1001)
    half = [judge(P, R, even, 0.5 * v, 1, lam) for lam in fine]
    best = {}
    for runs in (10, 100, 1000):
        total = np.array([x["bias"] + x["noise"] / runs for x in half])
        best[runs] = [round(float(fine[total.argmin()]), 2), *(round(float(x), 3) for x in (total.min(), total[0], total[-1]))]
    want = {"right": [3.25, 2.52, 1.62, 1.26, 3.25, 3.82, 1.65, 2.0, 3.25, 6.95, 1.76, 4.14, 3.25, 9.76, 1.96, 6.53, 3.25, 12.85, 2.24, 9.68, 3.25, 23.32, 3.25, 23.32],
            "slope": [0.905, 0.223, 0.226, 0.736, 0, 2.24, 0.824, 0.470, 0.206, 0.943, 0, 2.41, 0.669, 1.87, 0.167, 2.23, 0, 4.35, 0.488, 5.25, 0.122, 4.91, 0, 7.73, 0.289, 13.0, 0.072, 10.4, 0, 13.3, 0, 86.9, 0, 57.1, 0, 46.0],
            "cut": [0.226, 0.196, 0.193, 0.191, 0.226, 0.161, 0.147, 0.128, 0.226, 0.132, 0.094, 0.029, 0.226, 0.125, 0.077, 0.002], "best": [0.28, 0.92, 0.99, 0.169, 0.234, 0.571], "gamma": [0.289, 0.289, 0.289, 46.0, 4.12], "run": 27.5, "weight": 0.44, "exercise 2": 76}
    credits = [s.expected_credit(P, R, even, c * v, 1, lam) for lam in lams for c in (1, 0.5)]
    other = two["values"](P, R, even, 0.95)[0]
    shorter = [judge(P, R, even, other, 0.95, lam) for lam in (0, 0.9, 1)]
    real = {"right": [round(float(x), 2) for mean, scatter in credits for x in (mean[0, 3] - mean[0].mean(), scatter[0, 3])], "slope": [f(x[k]) for lam in lams for c in (0, 0.5, 1) for x in [judge(P, R, even, c * v, 1, lam)] for k, f in (("bias", lambda y: round(y, 3)), ("noise", three_digits))],
            "cut": [round(x, 3) for steps in ("5", "16", "64", "256") for x in r["borders"][steps]], "best": [*(best[k][0] for k in best), *best[100][1:]], "gamma": [*(round(x["bias"], 3) for x in shorter), three_digits(judge(P, R, even, v, 1, 1)["noise"]), three_digits(shorter[-1]["noise"])],
            "run": round(float(two["twenty"]["visits"](P, even, 1).sum()), 1), "weight": round(0.95 ** 16, 2), "exercise 2": solutions.reach(0.99, 0.95, 0.01)}
    if not smoke:
        short = lambda x, n: [round(float(np.mean(x)), n), round(float(np.std(x, ddof=1) / len(x) ** 0.5), n)]
        trained = np.array(r["table"][2][2]) @ [1, 0.001]
        want |= {"flat": [1.68, 0.04, 1.30, 0.04, 0.49, 0.07], "stuck": [1, 0, 0], "cart": [111, 30, 409, 14, 429, 18, 64], "exercise 6": [0.9, 0.22, 0.636, 0.29]}
        close = 2.8 * np.sqrt(sum(np.var(r["cart"][k]["score"], ddof=1) for k in ("0.95", "1")) / 20)
        real |= {"flat": [x for k in ("0.5", "0", "1") for x in short(r["flat"][k]["score"], 2)], "stuck": [sum(x < -20 for x in r["flat"][k]["end"]) for k in ("0.9", "0.5", "0")],
                 "cart": [*(x for k in ("0.5", "0.95", "1") for x in short(r["cart"][k]["score"], 0)), round(float(close))], "exercise 6": [LAMBDAS[trained.argmin()], *(round(float(x), 3) for x in (trained.min(), trained[0], trained[-1]))]}
    wrong = {k: (real[k], want.get(k)) for k in real if real[k] != want.get(k)}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


if __name__ == "__main__":
    main()
