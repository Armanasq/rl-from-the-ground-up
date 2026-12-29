"""The code of chapter 39, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example, under 20 seconds
"""
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

# ---------------------------------------------------------------- a footbridge five tiles wide
EDGE = 3                       # tiles -2 to 2, water from 3 on
MOVES = (-1, 0, 1)             # left, straight, right


def expert(tile):
    """Back to the middle."""
    return (tile < 0) - (tile > 0)


def clone(pairs):
    """The most frequent move of the expert on each tile that was shown."""
    counts = {}
    for tile, move in pairs:
        counts.setdefault(tile, Counter())[move] += 1
    return {tile: c.most_common(1)[0][0] for tile, c in counts.items()}


def move_chances(copy, tile, slip=0.1):
    """The copy misses its move now and then, and guesses where it knows nothing."""
    if tile not in copy:
        return {m: 1 / 3 for m in MOVES}
    return {m: 1 - slip if m == copy[tile] else slip / 2 for m in MOVES}


def stay_dry(copy, steps, slip=0.1):
    """The exact chance that the copy is still on the bridge after so many steps."""
    chance = {0: 1.0}
    for _ in range(steps):
        new = {}
        for tile, p in chance.items():
            for move, q in move_chances(copy, tile, slip).items():
                if abs(tile + move) < EDGE:
                    new[tile + move] = new.get(tile + move, 0) + p * q
        chance = new
    return sum(chance.values())


# ---------------------------------------------------------------- small mistakes add up
def lost_steps(steps, mistake, back):
    """Expected number of lost steps. `back` is the chance to find back."""
    lost, total = 0.0, 0.0
    for _ in range(steps):
        lost = lost * (1 - back) + (1 - lost) * mistake
        total += lost
    return total


# ---------------------------------------------------------------- ask the expert about the copy's own steps
def dagger_on_bridge(pairs, questions, rng, slip=0.1):
    """The copy walks and learns from what the expert would have done."""
    pairs, tile = list(pairs), 0
    for _ in range(questions):
        chances = move_chances(clone(pairs), tile, slip)
        pairs.append((tile, expert(tile)))
        tile += int(rng.choice(MOVES, p=[chances[m] for m in MOVES]))
        if abs(tile) >= EDGE:
            tile = 0            # fished out, back to the middle
    return pairs


# ---------------------------------------------------------------- a winding path and a robot with a steering wheel
TURNS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])            # the five positions of the wheel, radians per second
HALF, SPEED, DT = 0.25, 1.0, 0.1                         # half the width of the path in metres, metres per second, seconds
BEND = 0.6                                               # largest curvature, a circle with a radius of 1 / 0.6 metres


class Path:
    """Many robots, each on a winding path of its own."""

    def __init__(self, robots, rng, shaking=0.0):
        bends = rng.uniform(-BEND, BEND, (robots, 60))    # curvature of 60 pieces, each 2 to 6 metres long
        self.curves = np.repeat(bends, rng.integers(20, 60, 60), axis=1)
        self.along, self.offset, self.heading = np.zeros((3, robots))
        self.rng, self.shaking, self.falls = rng, shaking, np.zeros(robots, int)

    def see(self):
        """Distance from the middle, angle to the path, curvature of the path here."""
        tenth = (self.along * 10).astype(int) % self.curves.shape[1]
        return np.stack([self.offset, self.heading, self.curves[np.arange(len(tenth)), tenth]], axis=1)

    def drive(self, wheel):
        bend = self.see()[:, 2]
        turn = TURNS[wheel] + self.shaking * self.rng.normal(size=len(wheel))
        forward = SPEED * np.cos(self.heading) / (1 - bend * self.offset)
        self.along += DT * forward
        self.offset += DT * SPEED * np.sin(self.heading)
        self.heading += DT * (turn - bend * forward)
        off = np.abs(self.offset) > HALF
        self.falls += off
        self.offset[off] = self.heading[off] = 0         # put back in the middle


def driver(seen):
    """The expert: turn with the path, against the offset and against the angle."""
    wish = seen[:, 2] - seen[:, 0] - 2 * seen[:, 1]
    return np.abs(wish[:, None] - TURNS).argmin(axis=1)


def record(policy, robots, steps, rng, shaking=0.0):
    """Let the policy drive. Returns what was seen, what the expert would do, and falls per 1000 steps."""
    path, seen = Path(robots, rng, shaking), []
    for _ in range(steps):
        seen.append(path.see())
        path.drive(policy(seen[-1]))
    seen = np.concatenate(seen)
    return seen, driver(seen), 1000 * path.falls.mean() / steps


def imitate(seen, wheel, seed, steps=600):
    """Behavioural cloning: from what is seen to a position of the wheel."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(3, 32), nn.ReLU(),
                        nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 5))
    optimiser = torch.optim.Adam(net.parameters(), lr=0.003)
    x, y = torch.tensor(seen, dtype=torch.float32), torch.tensor(wheel)
    for _ in range(steps):
        rows = torch.randint(len(x), (128,))
        loss = cross_entropy(net(x[rows]), y[rows])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

    def policy(seen):
        with torch.no_grad():
            scores = net(torch.tensor(seen, dtype=torch.float32))
        return scores.argmax(dim=1).numpy()
    return policy


def dagger(rounds, rng, seed, steps=300):
    """The expert drives in round one, then the copies do."""
    seen, wheel, _ = record(driver, 1, steps, rng)
    for _ in range(rounds):
        copy = imitate(seen, wheel, seed)
        yield copy, len(seen)
        more, answers, _ = record(copy, 1, steps, rng)
        seen = np.concatenate([seen, more])
        wheel = np.concatenate([wheel, answers])


if __name__ == "__main__":
    torch.set_num_threads(1)
    straight = [(0, 0)] * 12
    print("12 steps of an expert who never leaves the middle:", clone(straight), f"dry after 50 steps: {stay_dry(clone(straight), 50):.3f}")
    print("all five tiles known:", round(stay_dry({t: expert(t) for t in range(-2, 3)}, 50), 3))
    rng = np.random.default_rng(39)
    print("12 answers about the copy's own steps:", clone(dagger_on_bridge(straight, 12, rng)))
    for steps in (10, 100, 1000):
        print(steps, "steps, 1 % mistakes, steps lost:", [round(lost_steps(steps, 0.01, back), 2) for back in (0, 0.1, 0.99)])
    seen, wheel, falls = record(driver, 10, 300, rng)
    copy = imitate(seen, wheel, 0)
    print("falls per 1000 steps, expert", falls, "copy", round(record(copy, 100, 500, np.random.default_rng(9))[2], 2),
          "disagrees on the expert's steps", round(float((copy(seen) != wheel).mean()), 3))
    for copy, answers in dagger(4, rng, 0):
        print("DAgger with", answers, "answers:", round(record(copy, 100, 500, np.random.default_rng(9))[2], 2), "falls per 1000 steps")
