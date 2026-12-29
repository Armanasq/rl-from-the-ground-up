"""The code of chapter 65, in the order of the text. Needs NumPy.

    python scratch.py

A house with four rooms and four doors. P[place, move, next place] is its table. The only reward is 1 for reaching a goal.
"""
import numpy as np

HOUSE = """
....#....
....#....
.........
....#....
#.#####.#
....#....
.........
....#....
....#...."""
PLACES = [(r, c) for r, row in enumerate(HOUSE.split()) for c, mark in enumerate(row) if mark == "."]
INDEX = {place: i for i, place in enumerate(PLACES)}
DOORS = [(2, 4), (4, 1), (4, 7), (6, 4)]             # top, left, right, bottom
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]            # up, down, left, right
N, GAMMA, START = len(PLACES), 0.95, INDEX[0, 0]
CORNER, DOOR = INDEX[8, 8], INDEX[6, 4]               # two goals


# ---------------------------------------------------------------- the house, and a plan for every door of every room
def house(slip=0.2):
    P = np.zeros((N, 4, N))
    for i, (r, c) in enumerate(PLACES):
        to = [INDEX.get((r + dr, c + dc), i) for dr, dc in MOVES]
        for move in range(4):
            P[i, move, to[move]] += 1 - slip
            for side in ((2, 3) if move < 2 else (0, 1)):
                P[i, move, to[side]] += slip / 2
    return P


def door_plans(P):
    """One plan for each door of each room: (where it can start and goes on, its moves, its door)."""
    plans = []
    for top in (0, 5):
        for left in (0, 5):
            room = {p for p in PLACES if top <= p[0] < top + 4 and left <= p[1] < left + 4}
            doors = [d for d in DOORS if any((d[0] + a, d[1] + b) in room for a, b in MOVES)]
            for door in doors:
                inside = np.array([p in room or (p in doors and p != door) for p in PLACES])
                v = np.zeros(N)
                for _ in range(300):
                    v[INDEX[door]] = 1
                    q = GAMMA * P @ v
                    v = np.where(inside, q.max(axis=1), 0)
                plans.append((inside, q.argmax(axis=1), INDEX[door]))
    return plans


# ---------------------------------------------------------------- a plan as one long move
def as_one_move(P, plan, goal):
    """M[s, s'] = expected discount on arrival, if the plan starts in s and ends in s'. It also ends at the goal."""
    inside, moves, _ = plan
    step = GAMMA * P[np.arange(N), moves]
    on = inside.copy()
    on[goal] = False
    M = np.linalg.inv(np.eye(N) - step * on) @ (step * ~on)
    return M * inside[:, None]


def solve(choices, goal, tolerance=1e-10):
    """Value iteration. choices[c, s, s'] are discounted arrivals. Returns the values after every sweep."""
    v, history = np.zeros(N), []
    while True:
        v[goal] = 1
        new = (choices @ v).max(axis=0)
        new[goal] = 1
        history.append(new)
        if np.abs(new - v).max() < tolerance:
            return np.array(history)
        v = new.copy()


# ---------------------------------------------------------------- learning with plans
def learn(P, plans, goal, budget, rng, how="steps", alpha=0.2, epsilon=0.1, forget=False, watch=None, every=100):
    """Q-learning for `budget` moves, run after run from the start.

    how = "steps": single moves only
          "plans": moves and plans are choices, learned when they end
          "look":  a random choice may be a plan, but only single moves are learned, at every step
          "both":  moves and plans are choices, and the moves are learned at every step as well
    """
    allowed = np.ones((N, 4 + len(plans)), bool)
    for k, (inside, _, _) in enumerate(plans):
        allowed[:, 4 + k] = inside
    learned = allowed.copy()
    if how in ("steps", "look"):
        learned[:, 4:] = False
    if how == "steps":
        allowed = learned
    q = np.where(learned, 0.0, -1.0)
    edges = P.cumsum(axis=2)[:, :, :-1]
    s, t, history = START, 0, []
    while t < budget:
        if t // every >= len(history):
            history.append(q.copy() if watch is None else watch(q))
        if rng.random() < epsilon:
            choice = rng.choice(np.flatnonzero(allowed[s]))
        else:
            choice = rng.choice(np.flatnonzero(q[s] == q[s].max()))
        first, length = s, 0
        while True:
            move = choice if choice < 4 else plans[choice - 4][1][s]
            new = int((rng.random() >= edges[s, move]).sum())
            length, t = length + 1, t + 1
            if how != "plans" or choice < 4:
                future = 1 if new == goal else q[new].max()
                q[s, move] += alpha * (GAMMA * future - q[s, move])
            s = new
            if choice < 4 or s == goal or not plans[choice - 4][0][s]:
                break
        if choice >= 4 and learned[first, choice]:
            future = 1 if s == goal else q[s].max()
            discount = GAMMA if forget else GAMMA ** length
            old = q[first, choice]
            q[first, choice] = old + alpha * (discount * future - old)
        if s == goal:
            s = START
    return history


def worth(q, choices, goal):
    """The exact value of the start if the best choices of q are taken, equal ones by lot."""
    best = q >= q.max(axis=1, keepdims=True) - 1e-12
    share = best / best.sum(axis=1, keepdims=True)
    step = np.einsum("sc,csx->sx", share, choices[:q.shape[1]])
    arrive = step[:, goal].copy()
    step[:, goal] = 0
    return np.linalg.solve(np.eye(N) - step, arrive)[START]


def search_time(P, plans, goal, share):
    """Mean number of moves from the start to the goal, if nothing is known and all choices are made by lot.

    With chance `share` the lot is drawn among moves and plans, otherwise among moves only.
    """
    count = 4 + sum(inside.astype(int) for inside, _, _ in plans)
    weight = share / count + (1 - share) / 4
    ends, time = weight[:, None] * P.sum(axis=1), 4 * weight
    for inside, moves, _ in plans:
        step, on = P[np.arange(N), moves], inside.copy()
        on[goal] = False
        rest = np.linalg.inv(np.eye(N) - step * on)
        weight = share * inside / count
        ends += weight[:, None] * (rest @ (step * ~on))
        time += weight * rest.sum(axis=1)
    ends[:, goal] = 0
    return np.linalg.solve(np.eye(N) - ends, time)[START]


# ---------------------------------------------------------------- skills without a reward
def presence(P, skill, start):
    """The share of discounted time that a skill spends in every place, after its first move."""
    step = np.einsum("sa,sax->sx", skill, P)
    return (1 - GAMMA) * np.linalg.solve(np.eye(N) - GAMMA * step.T, step[start])


def practise(P, reward, noise, sweeps=250):
    """The best skill for a reward on arrival, if random moves are worth `noise` times their entropy."""
    v = np.zeros(N)
    for _ in range(sweeps):
        q = P @ (reward + GAMMA * v)
        top = q.max(axis=1, keepdims=True)
        weight = np.exp((q - top) / noise)
        v = top[:, 0] + noise * np.log(weight.sum(axis=1))
    return weight / weight.sum(axis=1, keepdims=True)


def diverse(P, count, rng, noise=0.1, rounds=40, start=INDEX[2, 4]):
    """Skills that an observer can tell apart by the places where they are. Returns the skills and what every round reached."""
    skills = rng.dirichlet(np.ones(4), size=(count, N))
    history = []
    for _ in range(rounds):
        seen = np.array([presence(P, skill, start) for skill in skills])
        guess = seen / seen.sum(axis=0)
        reward = np.log(count * guess + 1e-12)
        history.append(((seen * reward).sum() / count, seen))
        skills = np.array([practise(P, r, noise) for r in reward])
    return skills, history


if __name__ == "__main__":
    P = house()
    plans = door_plans(P)
    steps = GAMMA * P.transpose(1, 0, 2)
    for name, goal in (("the last door", DOOR), ("the far corner", CORNER)):
        long = np.array([as_one_move(P, plan, goal) for plan in plans])
        print(f"goal: {name}")
        for label, choices in (("single moves", steps), ("moves and plans", np.concatenate([steps, long])), ("plans only", long)):
            values = solve(choices, goal)
            sweeps = next(k for k, v in enumerate(values, 1) if abs(v[START] - values[-1][START]) < 0.01)
            print(f"  {label:16s} value of the start {values[-1][START]:.3f}, within 0.01 after {sweeps} sweeps")
        print("  moves until a robot that chooses by lot arrives, with single moves, with 10 % plans, with plans:", *(round(search_time(P, plans, goal, share)) for share in (0, 0.1, 1)))
    choices = np.concatenate([steps, [as_one_move(P, plan, DOOR) for plan in plans]])
    for how in ("steps", "plans"):
        q = learn(P, plans, DOOR, 1500, np.random.default_rng(0), how)[-1]
        print(f"learned with {how} for 1500 moves: {worth(q, choices, DOOR):.3f}")
    skills, history = diverse(P, 4, np.random.default_rng(0), rounds=12)
    print("what the place tells about the skill, in nats:", [round(float(h[0]), 2) for h in history], f"at most {np.log(4):.2f}")
