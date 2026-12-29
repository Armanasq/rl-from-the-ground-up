"""The code of chapter 68, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example

The world is the flat of chapter 05 as two arrays, P[room, move, next] and R[room, move, next]. The robot starts in room B.
`next` holds the 8 rooms, then the socket, the stairs and the charger.
"""
import runpy
from pathlib import Path

import numpy as np

twenty = runpy.run_path(str(Path(__file__).parent / "../20-policies/scratch.py"))
flat, softmax, ROOMS, MOVES = (twenty[name] for name in ("flat", "softmax", "ROOMS", "MOVES"))
START, STAIRS = ROOMS.index("B"), 9


# ---------------------------------------------------------------- two scores for one policy
def two_pays(P, R):
    """What a move brings on average: the reward, and the chance of a fall."""
    return np.stack([(P * R).sum(axis=2), P[:, :, STAIRS]])


def scores(P, pays, policy):
    """v and q for both scores, and the visits to every room."""
    chain = np.einsum("sa,san->sn", policy, P[:, :, :8])
    ahead = np.linalg.inv(np.eye(8) - chain)
    v = np.einsum("sm,ma,kma->ks", ahead, policy, pays)
    q = pays + np.einsum("san,kn->ksa", P[:, :, :8], v)
    return v, q, ahead[START]


def plan(P, pay):
    """Value iteration. Returns the best policy, with a 1 for one move in every room."""
    v, change = np.zeros(8), 1
    while change > 1e-12:
        q = pay + P[:, :, :8] @ v
        change, v = np.abs(q.max(axis=1) - v).max(), q.max(axis=1)
    return np.eye(4)[q.argmax(axis=1)]


# ---------------------------------------------------------------- the best policy that keeps the rule
def both(P, pays, policy):
    """The expected total and the chance of a fall, from the start."""
    return scores(P, pays, policy)[0][:, START]


def best_within(P, pays, limit):
    """The two plans to mix, how often to take the first, and the price of a fall at which both are best."""
    wild = plan(P, pays[0])                              # price 0
    tame = plan(P, pays[0] - 1e4 * pays[1])              # a price that nobody pays
    while True:
        (total_w, falls_w), (total_t, falls_t) = both(P, pays, wild), both(P, pays, tame)
        price = (total_w - total_t) / (falls_w - falls_t)
        new = plan(P, pays[0] - price * pays[1])
        total, falls = both(P, pays, new)
        if total - price * falls < total_w - price * falls_w + 1e-9:
            share = (limit - falls_t) / (falls_w - falls_t)
            return wild, tame, share, price
        if falls > limit:
            wild = new
        else:
            tame = new


def merge(P, pays, wild, tame, share):
    """One policy with the same visits as a coin that picks one of two policies before each run."""
    use = share * scores(P, pays, wild)[2][:, None] * wild + (1 - share) * scores(P, pays, tame)[2][:, None] * tame
    return use / use.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- learning from runs
def sample(P, R, policy, n, rng):
    """n runs from the start at once. Returns rooms, moves, rewards, who was still running, and who fell."""
    room, going, fell = np.full(n, START), np.ones(n, bool), np.zeros(n)
    steps, likely, ways = [], policy.cumsum(axis=1), P.cumsum(axis=2)
    while going.any():
        move = np.minimum((rng.random(n)[:, None] > likely[room]).sum(axis=1), 3)
        new = np.minimum((rng.random(n)[:, None] > ways[room, move]).sum(axis=1), 10)
        steps.append((room, move, np.where(going, R[room, move, new], 0), going))
        fell[going & (new == STAIRS)] = 1
        going = going & (new < 8)
        room = np.where(going, new, 0)
    return *(np.array(x) for x in zip(*steps)), fell


def advantages(room, move, reward, going, fell):
    """For both scores: what followed a move, minus what followed on average in that room. Also the visits per run."""
    later = np.cumsum(reward[::-1], axis=0)[::-1]
    count, result = np.zeros((8, 4)), []
    np.add.at(count, (room[going], move[going]), 1)
    for follows in (later, np.broadcast_to(fell, later.shape)):
        total = np.zeros((8, 4))
        np.add.at(total, (room[going], move[going]), follows[going])
        average = total.sum(axis=1) / np.maximum(count.sum(axis=1), 1)
        result.append(np.where(count > 0, total / np.maximum(count, 1) - average[:, None], 0))
    return np.array(result), count / len(fell)


def priced_step(gain, danger, use, price, size):
    """A trust-region step for the total minus the price of the falls."""
    mixed = gain - price * danger
    return mixed * np.sqrt(2 * size / max((use * mixed ** 2).sum(), 1e-12))        # 0 if every room saw a single move


def ruled_step(gain, danger, use, over, size):
    """Constrained policy optimization for a table. `over` is the present rate of falls minus the limit."""
    dot = lambda x, y: (use * x * y).sum() + 1e-12       # never divide by 0
    free = gain * np.sqrt(2 * size / dot(gain, gain))
    if over + dot(danger, free) <= 0:             # case 1
        return free
    back = -over / dot(danger, danger) * danger
    if over > 0 and dot(back, back) >= 2 * size:  # case 3
        return -danger * np.sqrt(2 * size / dot(danger, danger))
    along = gain - dot(gain, danger) / dot(danger, danger) * danger
    rest = 2 * size - dot(back, back)             # case 2
    return back + along * np.sqrt(rest / dot(along, along))


def learn(P, R, h, method, steps, limit=0.05, size=0.005, price=0, rate=0, runs=50, rng=None):
    """Trains with runs, or with exact advantages if rng is None. Returns total, falls and price before every step."""
    pays, path = two_pays(P, R), []
    for _ in range(steps):
        policy = softmax(h)
        v, q, often = scores(P, pays, policy)
        path.append((*v[:, START], price))
        if rng is None:
            (gain, danger), use, falls = q - v[:, :, None], often[:, None] * policy, v[1, START]
        else:
            *batch, fell = sample(P, R, policy, runs, rng)
            (gain, danger), use = advantages(*batch, fell)
            falls = fell.mean()
        if method == "price":
            h = h + priced_step(gain, danger, use, price, size)
            price = max(0, price + rate * (falls - limit))
        else:
            h = h + ruled_step(gain, danger, use, falls - limit, size)
    return np.array(path)


# ---------------------------------------------------------------- the bad runs
def cvar(totals, share):
    """The average of the worst `share` of the runs. totals maps a total to its probability."""
    left, result = share, 0
    for total in sorted(totals):
        p = min(totals[total], left)
        result, left = result + p * total, left - p
    return result / share


def tail_plan(P, R, share):
    """The best CVaR from the start, and the plan for it: tables q[total so far] with a row per room."""
    calm = np.r_[scores(P, two_pays(P, R), plan(P, two_pays(P, R)[0]))[0][0], 0, 0, 0]
    best = (-np.inf,)
    for goal in range(-30, 10):
        short = {goal - 10: goal - 10 + calm - goal}     # even the charger cannot reach the goal: maximise the average
        plans = {}
        for total in range(goal - 9, 1):
            after = np.minimum(total + R - goal, 0)  # if it ends here
            after[:, :, :8] = short[total - 1][:8]   # a move costs 1
            plans[total] = (P * after).sum(axis=2)
            short[total] = np.r_[plans[total].max(axis=1), 0, 0, 0]
        best = max(best, (goal + short[0][START] / share, goal, plans), key=lambda x: x[0])
    return best


def spread(P, R, choose):
    """The probability of every total, and of a fall. choose(room, total) gives the move."""
    now, totals, fall = {(START, 0): 1.0}, {}, 0
    while sum(now.values()) > 1e-13:
        later = {}
        for (room, total), p in now.items():
            move = choose(room, total)
            for new in np.flatnonzero(P[room, move]):
                q, z = p * P[room, move, new], total + int(R[room, move, new])
                if new < 8:
                    later[new, z] = later.get((new, z), 0) + q
                else:
                    totals[z] = totals.get(z, 0) + q
                    fall += q * (new == STAIRS)
        now = later
    return totals, fall


# ---------------------------------------------------------------- a world that is not known exactly
def careful_plan(worlds):
    """Value iteration against an opponent who picks, for every room and move, the worst of several worlds."""
    v, change = np.zeros(8), 1
    while change > 1e-12:
        q = np.min([(P * R).sum(axis=2) + P[:, :, :8] @ v
                    for P, R in worlds], axis=0)
        change, v = np.abs(q.max(axis=1) - v).max(), q.max(axis=1)
    return np.eye(4)[q.argmax(axis=1)], v


def arrows(policy):
    return "".join("↑↓←→"[a] for a in np.argmax(policy, axis=1))


HABIT = np.log(np.where(np.eye(4)[[1, 2, 1, 1, 1, 3, 3, 3]] > 0, 0.85, 0.05))      # the long way, with 85 % in every room


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    P, R = flat()
    pays = two_pays(P, R)
    for price in (0, 5, 10, 50):
        policy = plan(P, pays[0] - price * pays[1])
        print("price", price, arrows(policy), "total and falls:", both(P, pays, policy))
    wild, tame, share, price = best_within(P, pays, 0.05)
    one = merge(P, pays, wild, tame, share)
    print(f"rule 5 %: {share:.3f} of the runs the short way, price {price:.3f};", both(P, pays, one), "room B:", one[1])
    print("start of the learners:", both(P, pays, softmax(HABIT)))
    for name, options in (("right price", {"method": "price", "price": price}), ("learned price", {"method": "price", "rate": 20}), ("rule", {"method": "rule"})):
        path = learn(P, R, HABIT, steps=300, **options)
        noisy = np.array([learn(P, R, HABIT, steps=300, rng=np.random.default_rng(seed), **options) for seed in range(2)])
        print(f"{name:14s} exact slopes, last step {path[-1]}, highest rate {path[:, 1].max():.3f}; from runs, last 100 steps {noisy[:, -100:].mean(axis=(0, 1))}")
    mean = plan(P, pays[0]).argmax(axis=1)
    totals, fall = spread(P, R, lambda room, total: mean[room])
    value, goal, plans = tail_plan(P, R, 0.1)
    tail, tail_fall = spread(P, R, lambda room, total: plans[total][room].argmax() if total in plans else mean[room])
    print(f"worst tenth: plan for the average {cvar(totals, 0.1):.2f} (falls {fall:.3f}), plan for the tail {cvar(tail, 0.1):.3f} = {value:.3f} (falls {tail_fall:.3f}, average {sum(z * p for z, p in tail.items()):.2f})")
    print("goal", goal, {total: arrows(plans[total]) for total in (0, -2, -4, -6)})
    policy, v = careful_plan([flat(slip=0.1), flat(slip=0.4)])
    print("careful:", arrows(policy), "worst case", round(v[START], 2))
    for slip in (0.1, 0.2, 0.3, 0.4):
        world = flat(slip=slip)
        print("  slip", slip, *(f"{name} {both(world[0], two_pays(*world), p)[0]:.2f}" for name, p in (("planned for 0.2:", plan(P, pays[0])), ("careful:", policy))))
