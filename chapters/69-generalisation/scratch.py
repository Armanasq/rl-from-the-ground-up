"""The code of chapter 69, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example

A flat has 12 places in 3 rows. One is the charger, one the stairs, two are walls, and the robot starts in any of the other 8.
The battery is weak: after every move that would go on, the run ends with a chance of 5 %, as in chapter 67.
"""
import itertools
import runpy
from pathlib import Path

import numpy as np
import torch

ROWS, COLUMNS, EMPTY = 3, 4, 0.05
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))               # up, down, left, right
PLACES = ROWS * COLUMNS


# ---------------------------------------------------------------- all flats
def reachable(charger, stairs, walls):
    """Can the charger be reached from every free place without the stairs?"""
    seen, todo = {charger}, [charger]
    while todo:
        r, c = divmod(todo.pop(), COLUMNS)
        for dr, dc in MOVES:
            new = (r + dr) * COLUMNS + c + dc
            if 0 <= r + dr < ROWS and 0 <= c + dc < COLUMNS and new not in seen and new not in walls and new != stairs:
                seen.add(new)
                todo.append(new)
    return len(seen) == PLACES - 1 - len(walls)


def all_flats():
    """Every flat as (charger, stairs, wall, wall)."""
    return np.array([(c, x, *walls) for c, x in itertools.permutations(range(PLACES), 2)
                     for walls in itertools.combinations([p for p in range(PLACES) if p not in (c, x)], 2)
                     if reachable(c, x, walls)])


def worlds(flats, slip=0.2):
    """P[flat, place, move, new place] for moves that go on, the average reward of a move, and the free places."""
    n = len(flats)
    P, R, free = np.zeros((n, PLACES, 4, PLACES)), np.zeros((n, PLACES, 4)), np.ones((n, PLACES), bool)
    np.put_along_axis(free, flats, False, axis=1)
    row = np.arange(n)
    walls = np.zeros((n, PLACES), bool)
    np.put_along_axis(walls, flats[:, 2:], True, axis=1)
    for place in range(PLACES):
        r, c = divmod(place, COLUMNS)
        for move in range(4):
            sides = (2, 3) if move < 2 else (0, 1)
            for direction, chance in ((move, 1 - slip), (sides[0], slip / 2), (sides[1], slip / 2)):
                dr, dc = MOVES[direction]
                inside = 0 <= r + dr < ROWS and 0 <= c + dc < COLUMNS
                new = np.full(n, (r + dr) * COLUMNS + c + dc if inside else place)
                new = np.where(walls[row, new], place, new)
                reward = np.where(new == flats[:, 0], 10, np.where(new == flats[:, 1], -10, -1))
                R[:, place, move] += chance * reward
                np.add.at(P, (row, place, move, new), chance * (1 - EMPTY) * free[row, new])
    return P * free[:, :, None, None], R * free[:, :, None], free


def best(P, R):
    """Value iteration for many flats at once. Returns the best moves and the values."""
    v, change = np.zeros(P.shape[:2]), 1
    while change > 1e-10:
        q = R + np.einsum("fsan,fn->fsa", P, v)
        change, v = np.abs(q.max(axis=2) - v).max(), q.max(axis=2)
    return q.argmax(axis=2), v


# ---------------------------------------------------------------- a network that reads the map
def pictures(flats):
    """What the robot sees in every place: where the charger, the stairs and the walls are, and where it is itself."""
    n = len(flats)
    seen = np.zeros((n, PLACES, 4, PLACES), np.float32)
    row = np.arange(n)
    seen[row, :, 0, flats[:, 0]] = 1
    seen[row, :, 1, flats[:, 1]] = 1
    seen[row, :, 2, flats[:, 2]] = 1
    seen[row, :, 2, flats[:, 3]] = 1
    seen[:, np.arange(PLACES), 3, np.arange(PLACES)] = 1
    return seen.reshape(n, PLACES, -1)


def networks(copies, inputs, width=64, seed=0):
    """Weights of several networks with two hidden layers, trained side by side."""
    dice, sizes = torch.Generator().manual_seed(seed), (inputs, width, width, 4)
    return [(torch.randn(copies, a, b, generator=dice) * (0.01 if b == 4 else 1) / a ** 0.5).requires_grad_() if k == 0 else torch.zeros(copies, 1, b, requires_grad=True)
            for a, b in zip(sizes, sizes[1:]) for k in (0, 1)]


def policy(weights, seen):
    """Chances of the moves. seen[copy, picture, input]."""
    x = seen
    for k in range(0, 6, 2):
        x = x @ weights[k] + weights[k + 1]
        if k < 4:
            x = torch.relu(x)
    return torch.softmax(x, dim=-1)


def totals(chances, P, R, free):
    """The exact average total of every flat, over all free places as a start."""
    chain = torch.einsum("...sa,...san->...sn", chances, P)
    v = torch.linalg.solve(torch.eye(PLACES) - chain, (chances * R).sum(-1, keepdim=True))[..., 0]
    return (v * free).sum(-1) / free.sum(-1)


FLATS = all_flats()
P, R, FREE = worlds(FLATS)
TABLES = [torch.tensor(x.astype(np.float32)) for x in (P, R, FREE, pictures(FLATS))]


def papers(shape, rng):
    """A wallpaper of 12 dark and light spots for each entry of `shape`."""
    return torch.tensor(rng.choice([-1, 1], (*shape, 12)).astype(np.float32))


def show(i, paper=None):
    """The pictures of the flats i, with their wallpaper if there is one."""
    seen = TABLES[3][i]
    if paper is not None:
        seen = torch.cat([seen, paper[..., None, :].expand(*seen.shape[:-1], 12)], dim=-1)
    return seen


def with_mirrors(known):
    """Every training flat with its three mirror images: left and right swapped, up and down swapped, both."""
    r, c = np.divmod(FLATS, COLUMNS)
    swapped = [FLATS, r * COLUMNS + 3 - c, (2 - r) * COLUMNS + c, (2 - r) * COLUMNS + 3 - c]
    name = lambda flats: np.concatenate([flats[:, :2], np.sort(flats[:, 2:], axis=1)], axis=1) @ PLACES ** np.arange(4)
    order = np.argsort(name(FLATS))
    index = [order[np.searchsorted(name(FLATS)[order], name(flats))] for flats in swapped]
    return np.concatenate([i[known] for i in index], axis=1)


def train(known, steps=1000, batch=64, seed=0, wallpaper=None, rate=2e-3):
    """Networks trained side by side, known[copy] being the training flats. `wallpaper` is None, "fixed" or "new every time"."""
    rng = np.random.default_rng([seed, known.shape[1]])
    fixed = papers([len(FLATS)], rng)                    # every flat has its own
    weights = networks(len(known), 60 if wallpaper else 48, seed=seed)
    optimiser = torch.optim.Adam(weights, rate)
    for _ in range(steps):
        i = known if known.shape[1] <= batch else np.take_along_axis(known, rng.integers(0, known.shape[1], (len(known), batch)), axis=1)
        paper = {None: None, "fixed": fixed[i], "new every time": papers(i.shape, rng)}[wallpaper]
        chances = policy(weights, show(i, paper).flatten(1, 2)).reshape(*i.shape, PLACES, 4)
        loss = -totals(chances, *(x[i] for x in TABLES[:3])).mean(dim=1).sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return weights, fixed


def chances_everywhere(weights, copy, paper=None):
    """The chances of one network in all flats."""
    with torch.no_grad():
        return policy([w[copy:copy + 1] for w in weights], show(np.arange(len(FLATS)), paper).flatten(0, 1)[None]).reshape(len(FLATS), PLACES, 4)


def score(chances, sure=False):
    """The average total in every flat. With sure=True the robot always takes its likeliest move."""
    if sure:
        chances = torch.nn.functional.one_hot(chances.argmax(dim=-1), 4).float()
    return totals(chances, *TABLES[:3]).numpy()


# ---------------------------------------------------------------- a floor that slips more than the simulator says
twenty = runpy.run_path(str(Path(__file__).parent / "../20-policies/scratch.py"))
SLIPS = np.arange(13) * 0.05                             # 0 to 0.6
PLANS = np.array(list(itertools.product(range(4), repeat=8)))


def worth(slip):
    """The value of room B in the usual flat, for all 4^8 plans."""
    P, R = twenty["flat"](slip=slip)
    rooms, going = np.arange(8), (1 - EMPTY) * P[:, :, :8]
    return np.linalg.solve(np.eye(8) - going[rooms, PLANS], (P * R).sum(axis=2)[rooms, PLANS][:, :, None])[:, 1, 0]


def simulator_plan(table, low, high):
    """The plan with the best average over simulators with a slip from low to high. table[slip, plan] comes from `worth`."""
    inside = (SLIPS > low - 1e-9) & (SLIPS < high + 1e-9)
    return table[inside].mean(axis=0).argmax()


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    torch.set_num_threads(1)
    top = (best(P, R)[1] * FREE).sum(axis=1) / 8
    print(len(FLATS), "flats, best average total", top.mean().round(2), "equal chances", score(torch.full((len(FLATS), PLACES, 4), 0.25)).mean().round(2))
    rng = np.random.default_rng(0)
    for n in (3, 30, 300):
        known = np.array([rng.permutation(len(FLATS))[:n]])
        weights, _ = train(known, steps=300)
        chances = chances_everywhere(weights, 0)
        got, new = score(chances), np.setdiff1d(np.arange(len(FLATS)), known[0])
        print(n, "flats: known", got[known[0]].mean().round(2), "new", got[new].mean().round(2), "new, always the likeliest move", score(chances, True)[new].mean().round(2))
    table = np.array([worth(slip) for slip in SLIPS])
    for low, high in ((0, 0), (0.1, 0.4), (0.3, 0.6)):
        k = simulator_plan(table, low, high)
        print(f"simulators {low} to {high}:", "".join("↑↓←→"[a] for a in PLANS[k]), table[::2, k])
