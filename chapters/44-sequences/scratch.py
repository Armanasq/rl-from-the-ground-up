"""The code of chapter 44, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example, under 20 seconds

Chapter 45 loads learn_runs, pendulum_runs, Asker and drive from here.
"""
import math
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

# ---------------------------------------------------------------- a street with three lanes
STREET = ["00113031",                                     # points on each tile
          "21201101",
          "12033100"]
GAMBLE = ["001?3031",                                     # ? pays 8 points one time in eight
          "2?20?101",
          "12033?00"]
MOVES = (-1, 0, 1)                                        # one lane up, straight on, one lane down
PRIZE, LUCK = 8, 1 / 8


def step(street, lane, column, move, rng):
    """New lanes and points of many robots. At the edge of the street a robot stays in its lane."""
    lane = np.clip(lane + np.array(MOVES)[move], 0, len(street) - 1)
    tile = np.array([row[column] for row in street])[lane]
    prize = PRIZE * (rng.random(len(lane)) < LUCK)
    return lane, np.where(tile == "?", prize, np.where(tile == "?", "0", tile).astype(int))


def walk(street, policy, runs, rng):
    """Every robot starts in the middle. policy(column, lane, points so far) gives the moves."""
    lane, total, rows = np.ones(runs, int), np.zeros(runs, int), []
    for column in range(len(street[0])):
        move = policy(column, lane, total)
        new, points = step(street, lane, column, move, rng)
        rows.append((lane, move, points))
        lane, total = new, total + points
    lane, move, points = (np.stack(x, axis=1) for x in zip(*rows))
    return dict(lane=lane, move=move, points=points, rest=to_come(points))


def to_come(points):
    """The points from each step to the end of the run."""
    return points[:, ::-1].cumsum(axis=1)[:, ::-1]


# ---------------------------------------------------------------- do what the runs did that ended as wished
def wish_table(log):
    """counts[column, lane, points still to come, move]"""
    columns, most = log["lane"].shape[1], log["rest"].max()
    counts = np.zeros((columns, 3, most + 1, 3))
    column = np.broadcast_to(np.arange(columns), log["lane"].shape)
    np.add.at(counts, (column, log["lane"], log["rest"], log["move"]), 1)
    return counts


def fulfil(counts, wish, rng):
    """A policy that asks at every tile for what is still missing."""
    def policy(column, lane, total):
        move = np.zeros(len(lane), int)
        for i, (l, missing) in enumerate(zip(lane, wish - total)):
            seen = np.flatnonzero(counts[column, l].sum(axis=1))
            nearest = seen[np.abs(seen - missing).argmin()]          # in case nobody got exactly this
            n = counts[column, l, nearest]
            move[i] = rng.choice(3, p=n / n.sum())
        return move
    return policy


# ---------------------------------------------------------------- the same log, read step by step
def best_moves(log):
    """The value of every move that is in the log, from the last column backwards."""
    lane, move, points = log["lane"], log["move"], log["points"]
    columns = lane.shape[1]
    q = np.full((columns, 3, 3), -np.inf)
    for t in reversed(range(columns)):
        after = q[t + 1].max(axis=1)[lane[:, t + 1]] if t + 1 < columns else 0
        for l in range(3):
            for m in range(3):
                here = (lane[:, t] == l) & (move[:, t] == m)
                if here.any():
                    q[t, l, m] = (points[:, t] + after)[here].mean()
    return q


# ---------------------------------------------------------------- a transformer that reads runs
def attention(q, k, v):
    """Each place collects numbers from itself and from the places before it."""
    fit = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    later = torch.ones(fit.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
    share = fit.masked_fill(later, -math.inf).softmax(-1)
    return share @ v


class Block(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(size), nn.LayerNorm(size)
        self.qkv, self.mix = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.up, self.down = nn.Linear(size, 4 * size), nn.Linear(4 * size, size)

    def split(self, x):
        """Queries, keys and values of every head."""
        rows, places, size = x.shape
        return self.qkv(self.norm1(x)).view(rows, places, 3, self.heads, -1).permute(2, 0, 3, 1, 4)

    def forward(self, x):
        x = x + self.mix(attention(*self.split(x)).transpose(1, 2).flatten(2))
        return x + self.down(torch.relu(self.up(self.norm2(x))))


class Reader(nn.Module):
    """Reads wish, state, action, wish, state, action ... and gives one number per action at every state."""

    def __init__(self, sees, actions, longest, scale=10.0, size=64, blocks=2, heads=2):
        super().__init__()
        self.scale = scale
        self.wish, self.state = nn.Linear(1, size), nn.Linear(sees, size)
        self.action, self.time = nn.Embedding(actions, size), nn.Embedding(longest, size)
        for table in (self.action, self.time):
            nn.init.normal_(table.weight, std=0.02)       # small, or they drown the state
        self.blocks = nn.ModuleList(Block(size, heads) for _ in range(blocks))
        self.norm, self.out = nn.LayerNorm(size), nn.Linear(size, actions)

    def forward(self, wish, state, action, time):
        when = self.time(time)
        x = torch.stack([self.wish(wish[..., None] / self.scale) + when,
                         self.state(state) + when,
                         self.action(action) + when], dim=2).flatten(1, 2)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, 1::3]))            # the places of the states


def as_runs(log):
    """A log of the street as the reader wants it: one row per run."""
    return dict(wish=log["rest"].astype(np.float32), action=log["move"],
                state=np.eye(3, dtype=np.float32)[log["lane"]])


def learn_runs(runs, steps, seed, look_back, batch=64, rate=1e-3, **kind):
    """Copying with a wish: read a piece of a run and name the action at every state."""
    torch.manual_seed(seed)
    wish, state, action = (torch.tensor(runs[k]) for k in ("wish", "state", "action"))
    longest = action.shape[1]
    model = Reader(state.shape[2], int(action.max()) + 1, longest, **kind)
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    for _ in range(steps):
        rows = torch.randint(len(action), (batch, 1))
        time = torch.randint(longest - look_back + 1, (batch, 1)) + torch.arange(look_back)
        scores = model(wish[rows, time], state[rows, time], action[rows, time], time)
        loss = cross_entropy(scores.flatten(0, 1), action[rows, time].flatten())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


class Asker:
    """A policy with a memory. What has been received is taken off the wish."""

    def __init__(self, model, wish, look_back, generator=None):
        self.model, self.wish, self.look_back = model, wish, look_back
        self.generator, self.past = generator, []

    def __call__(self, state, received):
        """One action for each row. Without a generator it is the most probable one."""
        now = [torch.tensor(self.wish - received, dtype=torch.float32),
               torch.tensor(state, dtype=torch.float32), torch.zeros(len(state), dtype=torch.long)]
        self.past.append(now)                             # the action is not known yet
        piece = [torch.stack(x, dim=1) for x in zip(*self.past[-self.look_back:])]
        time = torch.arange(len(self.past))[-self.look_back:].expand(piece[2].shape)
        with torch.no_grad():
            scores = self.model(*piece, time)[:, -1]
        now[2] = scores.argmax(dim=1) if self.generator is None else \
            torch.multinomial(scores.softmax(dim=1), 1, generator=self.generator)[:, 0]
        return now[2].numpy()


def on_street(asker):
    return lambda column, lane, total: asker(np.eye(3)[lane], total)


# ---------------------------------------------------------------- a sign at the first step, a door at the last
def signs(runs, rng, steps=8):
    """The sign is seen in step 0 only. In the last step the action has to repeat it. Moves are random."""
    sign, action = rng.integers(2, size=runs), rng.integers(2, size=(runs, steps))
    state = np.zeros((runs, steps, 2), dtype=np.float32)
    state[np.arange(runs), 0, sign] = 1
    right = (action[:, -1] == sign).astype(np.float32)
    return dict(wish=np.repeat(right[:, None], steps, axis=1), state=state, action=action)


# ---------------------------------------------------------------- the four logs of chapter 41
offline = runpy.run_path(str(Path(__file__).parent / "../41-offline/scratch.py"))
LENGTH, TORQUES, see, swing = (offline[k] for k in ("LENGTH", "TORQUES", "see", "swing"))


def pendulum_runs(data):
    """One row per run of 200 steps, from make_data of chapter 41."""
    table = lambda x: x.reshape(-1, LENGTH, *x.shape[1:])
    return dict(wish=to_come(table(data["reward"])).astype(np.float32), action=table(data["action"]),
                state=table(see(data["angle"], data["speed"])))


def drive(asker, runs=100, seed=7):
    """Total reward of runs from the same starts as in chapter 41."""
    rng = np.random.default_rng(seed)
    angle, speed = rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)
    total = np.zeros(runs)
    for _ in range(LENGTH):
        torque = TORQUES[asker(see(angle, speed), total)]
        angle, speed, reward = swing(angle, speed, torque)
        total += reward
    return total


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng, draw = np.random.default_rng(44), torch.Generator().manual_seed(44)
    anyhow = lambda column, lane, total: rng.integers(3, size=len(lane))
    for name, street in (("street", STREET), ("street with gambles", GAMBLE)):
        log = walk(street, anyhow, 500, rng)
        q, counts = best_moves(log), wish_table(log)
        print(f"{name}: 500 random runs, {log['rest'][:, 0].mean():.1f} points on average, at most {log['rest'][:, 0].max()}")
        for wish in (6, 12, 16, 24):
            print(f"  the table is asked for {wish} and gets {walk(street, fulfil(counts, wish, rng), 500, rng)['points'].sum(axis=1).mean():.1f}")
        planned = walk(street, lambda column, lane, total: q[column, lane].argmax(axis=1), 2000, rng)
        print(f"  dynamic programming on the same log gets {planned['points'].sum(axis=1).mean():.1f}")

    q = torch.tensor([[0.0, 0], [0, 0], [2, 0]])
    k, v = torch.tensor([[1.0, 0], [0, 1], [0, 1]]), torch.tensor([[1.0], [0], [0]])
    print("attention, what each of three places collects:", attention(q, k, v)[:, 0].numpy().round(3))
    model = learn_runs(as_runs(log), 100, 0, look_back=8, size=32)
    for wish in (6, 12):
        got = walk(GAMBLE, on_street(Asker(model, wish, 8, draw)), 500, rng)["points"].sum(axis=1).mean()
        print(f"a small reader after 100 steps of training is asked for {wish} and gets {got:.1f}")
