"""The code of chapter 45, in the order of the text. Needs NumPy. The learners of the milestone are in milestone.py.

    python scratch.py            # runs every example, in a few seconds
"""
import runpy
from pathlib import Path

import numpy as np

offline = runpy.run_path(str(Path(__file__).parent / "../41-offline/scratch.py"))
P, F = offline["tables"](offline["Grid"](offline["MAP"]))     # the flat: chances of the next room and of the events
POINTS, GAMMA, EXPERT_WAY = (offline[k] for k in ("POINTS", "GAMMA", "EXPERT_WAY"))

# ---------------------------------------------------------------- the flat with a room for those who have finished
END, ROOMS = 8, 9
CHANCES = np.zeros((ROOMS, 4, 12))                            # room, action, what happens
CHANCES[:END, :, :8], CHANCES[:END, :, 8:11], CHANCES[END, :, 11] = P, F[:, :, 1:], 1
TO = np.r_[np.arange(8), [END] * 4]                           # the next room
PAYS = np.r_[[-1.0] * 8, POINTS[1:], 0]                       # the points


def careless(share):
    """The expert of chapter 41, but with this share of the moves at random."""
    policy = (1 - share) * EXPERT_WAY + share / 4
    return np.vstack([policy, np.full(4, 1 / 4)])


def draw(p, rng):
    """One number for each row of p."""
    return (rng.random((len(p), 1)) > p.cumsum(axis=1)).sum(axis=1).clip(max=p.shape[1] - 1)


def drive(policy, runs, rng, longest=100):
    """Many runs from room A. One row per run, filled up with stays in the last room."""
    room, rows = np.zeros(runs, int), []
    for _ in range(longest):
        action = draw(policy[room], rng)
        event = draw(CHANCES[room, action], rng)
        rows.append((room, action, PAYS[event], TO[event]))
        room = TO[event]
        if (room == END).all():
            break
    return dict(zip(("room", "action", "reward", "to"), (np.stack(x, axis=1) for x in zip(*rows))))


def true_values(policy):
    """q and v of a policy, from the tables."""
    reward, next_room = CHANCES @ PAYS, CHANCES @ np.eye(ROOMS)[TO]
    walk = np.einsum("sa,sat->st", policy, next_room)
    v = np.linalg.solve(np.eye(ROOMS) - GAMMA * walk, (policy * reward).sum(axis=1))
    return reward + GAMMA * next_room @ v, v


# ---------------------------------------------------------------- weights
def discounted(x):
    return x * GAMMA ** np.arange(x.shape[1])


def one_weight(reward, ratio):
    """Chapter 08: the whole run gets the product of all its ratios."""
    return ratio.prod(axis=1) * discounted(reward).sum(axis=1)


def step_weights(reward, ratio):
    """Every reward gets the product of the ratios up to its own step."""
    return discounted(ratio.cumprod(axis=1) * reward).sum(axis=1)


def shared_weights(reward, ratio):
    """The same, but the weights of a step are divided by their average."""
    weight = ratio.cumprod(axis=1)
    average = weight.mean(axis=0)
    return discounted(weight / np.where(average > 0, average, 1) * reward).sum(axis=1)


# ---------------------------------------------------------------- values
def fitted_values(log, policy, sees=np.arange(ROOMS), rounds=200):
    """q of the policy from the log. Rooms with the same number in sees look the same."""
    q, kinds = np.zeros((ROOMS, 4)), sees.max() + 1
    cell = (sees[log["room"]] * 4 + log["action"]).ravel()
    count = np.bincount(cell, minlength=4 * kinds)
    for _ in range(rounds):
        v = (policy * q).sum(axis=1)
        target = log["reward"] + GAMMA * v[log["to"]]
        total = np.bincount(cell, target.ravel(), minlength=4 * kinds)
        q = (total / np.maximum(count, 1)).reshape(kinds, 4)[sees]
    return q


# ---------------------------------------------------------------- both
def doubly_robust(log, ratio, q, policy):
    """Start with the values and correct them by the weighted surprises, from the last step backwards."""
    v, estimate = (policy * q).sum(axis=1), 0
    for t in reversed(range(ratio.shape[1])):
        room, action, reward = (log[k][:, t] for k in ("room", "action", "reward"))
        estimate = v[room] + ratio[:, t] * (reward + GAMMA * estimate - q[room, action])
    return estimate


# ---------------------------------------------------------------- from the log into the world
def go_on(q, policy_share, runs, step, rng):
    """Q-learning that starts from q and drives with some careless moves. Gives the true value of its greedy policy before every run."""
    q, history = q.copy(), []
    for _ in range(runs):
        history.append(true_values(np.eye(4)[q.argmax(axis=1)])[1][0])
        room = 0
        while room != END:
            action = q[room].argmax() if rng.random() > policy_share else rng.integers(4)
            event = draw(CHANCES[[room], action], rng)[0]
            q[room, action] += step * (PAYS[event] + GAMMA * q[TO[event]].max() - q[room, action])
            room = TO[event]
    return history


if __name__ == "__main__":
    rng = np.random.default_rng(45)
    policy, driver = careless(0.05), careless(0.5)
    print(f"from the tables: the policy is worth {true_values(policy)[1][0]:.2f} points, the driver of the log {true_values(driver)[1][0]:.2f}")
    for runs in (30, 100, 1000):
        log = drive(driver, runs, rng)
        ratio = policy[log["room"], log["action"]] / driver[log["room"], log["action"]]
        q = fitted_values(log, policy)
        print(f"judged from {runs} runs of the driver")
        for name, each in (("one weight per run", one_weight(log["reward"], ratio)), ("weights for each step", step_weights(log["reward"], ratio)),
                           ("shared weights", shared_weights(log["reward"], ratio)), ("doubly robust", doubly_robust(log, ratio, q, policy))):
            print(f"  {name:22} {each.mean():7.2f} ± {2 * each.std() / runs**0.5:.2f}")
        print(f"  {'fitted values':22} {policy[0] @ q[0]:7.2f}")
    print("one correction by hand:", doubly_robust({"room": np.array([[0]]), "action": np.array([[0]]), "reward": np.array([[10.0]])},
                                                   np.array([[2.0]]), np.array([[6.0, 2.0]]), np.array([[0.5, 0.5]])))
