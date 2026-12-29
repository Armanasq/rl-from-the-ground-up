"""The code of chapter 67, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example

The world is the flat with a weak battery. P[room, move, next] holds the chances. `next` counts the 8 rooms, then the socket,
the stairs, the charger and an empty battery. A run starts in room B.
"""
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
twenty = runpy.run_path(str(Path(__file__).parent / "../20-policies/scratch.py"))
flat, softmax, ROOMS, MOVES = (twenty[name] for name in ("flat", "softmax", "ROOMS", "MOVES"))
START, EMPTY = ROOMS.index("B"), 0.05


def weak_flat(empty=EMPTY):
    """The flat of chapter 05. A run also ends, with this chance, after every move that would go on."""
    P = np.zeros((8, 4, 12))
    P[:, :, :11] = flat()[0]
    P[:, :, 11] = empty * P[:, :, :8].sum(axis=2)
    P[:, :, :8] *= 1 - empty
    return P


P = weak_flat()


# ---------------------------------------------------------------- a dial that waits for a job
def after_step(start, jobs, alpha=0.5):
    """The loss of every job after one step downhill. A job is (its best setting, its steepness)."""
    return [a / 2 * ((1 - alpha * a) * (start - c)) ** 2 for c, a in jobs]


def best_start(jobs, weight):
    """The start with the smallest sum of a weight times the squared distance to the best setting of each job."""
    return sum(weight(a) * c for c, a in jobs) / sum(weight(a) for c, a in jobs)


# ---------------------------------------------------------------- old plans, new prices
COUNTS = np.stack([P[:, :, :8].sum(axis=2) + P[:, :, 11], P[:, :, 8], P[:, :, 9], P[:, :, 10]], axis=2)   # ordinary moves, socket, stairs, charger
PRICES = np.array([-1., 3, -10, 10])                 # COUNTS @ PRICES is the average reward of a move


def plan(prices):
    """Value iteration for one list of prices. Returns the best move of every room and the values."""
    v, change = np.zeros(8), 1
    while change > 1e-12:
        q = COUNTS @ prices + P[:, :, :8] @ v
        change, v = np.abs(q.max(axis=1) - v).max(), q.max(axis=1)
    return q.argmax(axis=1), v


def future_counts(moves):
    """psi[room, move, k]: how often event k is expected from now on, if `moves` is followed after this move."""
    rooms = np.arange(8)
    from_room = np.linalg.solve(np.eye(8) - P[rooms, moves, :8], COUNTS[rooms, moves])
    return COUNTS + np.einsum("san,nk->sak", P[:, :, :8], from_room)


def worth(moves, prices):
    """The exact value of every room for a plan."""
    return future_counts(moves)[np.arange(8), moves] @ prices


def best_of_old(library, prices):
    """In every room the move with the largest promise of any old plan."""
    q = np.array([psi @ prices for psi in library])      # q[plan, room, move]
    return q.max(axis=0).argmax(axis=1)


# ---------------------------------------------------------------- three jobs that are not told apart
JOBS = np.array([[-1., 10, 0, 0], [-1, 0, 10, 0], [-1, 0, 0, 10]])   # the parcel belongs to the socket, the stairs or the charger
WORLD, PAYS = torch.tensor(P[:, :, :8]), torch.tensor(np.einsum("sak,jk->jsa", COUNTS, JOBS))


def totals(h):
    """The exact average total of every job. h[..., job, room, move] are preferences."""
    policy = torch.softmax(h, dim=-1)
    chain = torch.einsum("...sa,san->...sn", policy, WORLD)
    v = torch.linalg.solve(torch.eye(8) - chain, (policy * PAYS).sum(dim=-1, keepdim=True))
    return v[..., START, 0]


def adapt(h, alpha, steps):
    """Steps uphill for every job by itself. The result still depends on h, and so do its slopes."""
    for _ in range(steps):
        slope, = torch.autograd.grad(totals(h).sum(), h, create_graph=True)
        h = h + alpha * slope
    return h


def find_start(steps, learners=1, seed=0, alpha=0.5, rounds=1500, rate=0.05):
    """The start from which `steps` steps uphill lead furthest, averaged over the jobs. With 0 steps, the best single policy."""
    dice = torch.Generator().manual_seed(seed)
    start = (0.1 * torch.randn(learners, 1, 8, 4, generator=dice)).requires_grad_()
    optimiser = torch.optim.Adam([start], rate)
    for _ in range(rounds):
        loss = -totals(adapt(start.expand(-1, len(JOBS), -1, -1), alpha, steps)).mean(dim=1).sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return start.detach()[:, 0].numpy()


def runs_of(policy, prices, n, rng):
    """n runs at once. Returns rooms, moves, rewards and who was still running, each with one row per move."""
    room, going, steps = np.full(n, START), np.ones(n, bool), []
    likely, ways, pay = policy.cumsum(axis=1), P.cumsum(axis=2), np.r_[np.full(8, prices[0]), prices[1:], prices[0]]
    while going.any():
        move = np.minimum((rng.random(n)[:, None] > likely[room]).sum(axis=1), 3)
        new = np.minimum((rng.random(n)[:, None] > ways[room, move]).sum(axis=1), 11)
        steps.append((room, move, np.where(going, pay[new], 0), going))
        going = going & (new < 8)
        room = np.where(going, new, 0)
    return [np.array(x) for x in zip(*steps)]


def slope_of(room, move, reward, going):
    """The slope of the average total for every preference: visits times (what followed the move - what followed on average)."""
    later = np.cumsum(reward[::-1], axis=0)[::-1]
    count, total = np.zeros((8, 4)), np.zeros((8, 4))
    np.add.at(count, (room[going], move[going]), 1)
    np.add.at(total, (room[going], move[going]), later[going])
    average = total.sum(axis=1, keepdims=True) / np.maximum(count.sum(axis=1, keepdims=True), 1)
    return (total - count * average) / going.shape[1]


def practise(h, job, updates, rng, runs=20, alpha=0.5):
    """Steps uphill from runs. Returns the exact average total before every update and at the end, and the moves used so far."""
    score, used = [], [0]
    for k in range(updates + 1):
        score.append(float(totals(torch.tensor(h).expand(len(JOBS), 8, 4))[job]))
        if k < updates:
            batch = runs_of(softmax(h), JOBS[job], runs, rng)
            h = h + alpha * slope_of(*batch)
            used.append(used[-1] + int(batch[3].sum()))
    return np.array(score), np.array(used)


# ---------------------------------------------------------------- the best learner there is
def ends_of(moves):
    """The chances of socket, stairs, charger and an empty battery from room B, and the average number of ordinary moves."""
    counts = future_counts(moves)[START, moves[START]]
    return [*counts[1:], 1 - counts[1:].sum()], counts[0]


def after(open_jobs, end):
    """The jobs that are still possible after a run has ended without pay. An empty battery (3) teaches nothing."""
    return tuple(j for j in open_jobs if j != end)


@lru_cache
def best_learner(open_jobs, runs):
    """The largest expected total of the next runs, if the job is one of `open_jobs`, all equally likely. Also the plan for the next run."""
    if runs == 0:
        return 0, None
    again = best_learner(open_jobs, runs - 1)[0]         # what the later runs are worth if this one teaches nothing
    prices = np.zeros(3)
    for end in range(3):
        right = 1 / len(open_jobs) if end in open_jobs else 0
        prices[end] = right * (10 + best_learner((end,), runs - 1)[0])
        if right < 1:
            prices[end] += (1 - right) * best_learner(after(open_jobs, end), runs - 1)[0]
    moves, v = plan(np.r_[-1, prices - again])           # so an empty battery counts 0
    return v[START] + again, moves


@lru_cache
def guesser(open_jobs, runs):
    """The same for a learner that draws one of the open jobs before each run and does the best for it."""
    if runs == 0:
        return 0
    total = 0
    for guess in open_jobs:
        chances, moves = ends_of(plan(JOBS[guess])[0])
        for job in open_jobs:
            total -= moves / len(open_jobs) ** 2
            for end in range(4):
                left = (end,) if end == job else after(open_jobs, end)
                total += chances[end] * (10 * (end == job) + guesser(left, runs - 1)) / len(open_jobs) ** 2
    return total


def arrows(moves):
    return "".join("↑↓←→"[a] for a in moves)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    jobs = ((0, 1.6), (10, 0.4))
    for name, weight in (("no step", lambda a: a), ("one step", lambda a: a * (1 - 0.5 * a) ** 2), ("one step, short cut", lambda a: a * (1 - 0.5 * a))):
        start = best_start(jobs, weight)
        print(f"best start for {name}: {start:.2f}, losses after one step {np.round(after_step(start, jobs), 3)}")
    moves, v = plan(PRICES)
    print("usual prices", arrows(moves), "value of B", v[START].round(3), "future counts from B", future_counts(moves)[START, moves[START]])
    library = [future_counts(plan(job)[0]) for job in JOBS]
    for prices in (PRICES, np.array([-1, 6, -10, 10]), np.array([-1, 4, 4, 8.])):
        new, best = best_of_old(library, prices), plan(prices)
        print(prices, "old plans", [worth(plan(job)[0], prices)[START].round(2) for job in JOBS], "combined", arrows(new), worth(new, prices)[START].round(3), "best", arrows(best[0]), best[1][START].round(3))
    print("known job", np.mean([plan(job)[1][START] for job in JOBS]).round(3))
    for steps in (0, 1):
        h = torch.tensor(find_start(steps, rounds=300))[:, None].expand(-1, 3, -1, -1).requires_grad_()
        print("start for", steps, "steps:", [totals(adapt(h, 0.5, k)).mean().item().__round__(2) for k in (0, 1, 2, 5, 10)], "surest move per room", torch.softmax(h[0, 0], -1).max(-1)[0].detach().numpy())
    print("from runs:", *practise(np.zeros((8, 4)), 0, 5, np.random.default_rng(0)))
    for runs in (1, 2, 3, 5):
        print(runs, "runs: best learner", round(best_learner((0, 1, 2), runs)[0], 3), "guesser", round(guesser((0, 1, 2), runs), 3), "first plan", arrows(best_learner((0, 1, 2), runs)[1]))
