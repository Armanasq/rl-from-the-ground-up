"""Chapter 19: a game seen as pictures, a network that looks at them, and six changes to DQN in one program.   python scratch.py"""
import runpy
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad, stack_module_state, vmap

here = Path(__file__).parent
chapter = lambda name: SimpleNamespace(**runpy.run_path(str(here / f"../{name}/scratch.py")))
replay, dist = chapter("17-replay"), chapter("18-distributions")
SIZE = 10


# ---------------------------------------------------------------- the game
class Catch:
    """Many games at once. Two balls fall over a field of 10 by 10 points, five rows apart, and bounce off the sides.
    The paddle in the lowest row moves left, stays or moves right. A caught ball pays 1. The game never ends."""

    def __init__(self, games, device="cpu"):
        self.games, self.device = games, device
        self.paddle = self.any(SIZE)
        self.x, self.way = self.any(SIZE, 2), 2 * self.any(2, 2) - 1
        self.y = self.any(5, 1) + torch.tensor([0, 5], device=device)

    def any(self, below, *shape):
        return torch.randint(below, (self.games, *shape), device=self.device)

    def picture(self):
        field, row = torch.zeros(self.games, SIZE, SIZE, device=self.device), torch.arange(self.games, device=self.device)
        field[row, SIZE - 1, self.paddle] = 0.5
        for ball in (0, 1):
            field[row, self.y[:, ball], self.x[:, ball]] += 1
        return field

    def step(self, action):
        self.paddle = (self.paddle + action - 1).clamp(0, SIZE - 1)
        self.y = (self.y + 1) % SIZE
        x = self.x + self.way
        self.way = torch.where((x < 0) | (x >= SIZE), -self.way, self.way)
        x = self.x + self.way
        new = self.y == 0                                  # a ball that was in the lowest row starts again at the top
        self.x = torch.where(new, self.any(SIZE, 2), x)
        self.way = torch.where(new, 2 * self.any(2, 2) - 1, self.way)
        return ((self.y == SIZE - 1) & (self.x == self.paddle[:, None])).sum(1).float()


def play(game, choose, moves):
    """The share of the balls caught by each game. choose(pictures) names the actions, pictures holds the last two."""
    before, caught = game.picture(), 0
    now = before
    for _ in range(moves):
        caught = caught + game.step(choose(torch.stack([before, now], 1)))
        before, now = now, game.picture()
    return caught / (moves / 5)                              # a ball lands in every fifth move


# ---------------------------------------------------------------- the best possible play
def perfect(blind=False, gamma=1.0, sweeps=400):
    """Value iteration over 5 phases, 10 places of the paddle and 20 x 20 balls. A ball is the number 2 * column + (1 if it goes right).
    Phase k: the upper ball is in row k, the lower one in row k + 5. blind: a ball in row 0 does not show its direction, as in two pictures.
    Returns q[phase, paddle, action, upper, lower] and, with gamma 1, the share of balls caught in the long run."""
    column, right = np.divmod(np.arange(2 * SIZE), 2)
    to = column + 2 * right - 1
    out = (to < 0) | (to >= SIZE)
    right = np.where(out, 1 - right, right)
    column = column + 2 * right - 1
    then, paddle = 2 * column + right, np.clip(np.arange(SIZE)[:, None] + np.arange(3) - 1, 0, SIZE - 1)
    v, share = np.zeros((SIZE, 2 * SIZE, 2 * SIZE)), 0.0     # the values of phase 0
    for _ in range(sweeps):
        w, q = v, np.zeros((5, SIZE, 3, 2 * SIZE, 2 * SIZE))
        for phase in range(4, -1, -1):
            if phase == 4:                                   # the lower ball starts again and is the upper one from now on
                following = np.repeat(w.mean(1)[:, then, None], 2 * SIZE, 2)
            else:
                following = w[:, then][:, :, then]
            q[phase] = gamma * following[paddle]
            if phase == 3:
                q[phase] += paddle[:, :, None, None] == column
            if blind and phase == 0:                         # the mean over both directions of the upper ball
                q[phase] = q[phase].reshape(SIZE, 3, SIZE, 2, 2 * SIZE).mean(3).repeat(2, axis=2)
            w = q[phase].max(1)
        share = (w - v).mean()
        v = w - w.min() if gamma == 1 else w
    return q, share


def look_up(q, game):
    """The exact values of the three actions, for someone who is told the directions."""
    upper, ball = game.y.argmin(1, keepdim=True), 2 * game.x + (game.way + 1) // 2
    return q[game.y.min(1).values, game.paddle, :, ball.gather(1, upper)[:, 0], ball.gather(1, 1 - upper)[:, 0]]


# ---------------------------------------------------------------- the network
class Noisy(replay.Noisy):
    """The layer of chapter 17, with new noise in every call. In a test it uses the means."""

    def forward(self, x):
        with x.device:
            self.new_noise()
        if not self.training:
            self.noise = torch.zeros_like(self.noise)
        return super().forward(x)


class Eyes(nn.Module):
    """Two layers of filters, then two ordinary layers. Answers with scores of shape (batch, actions, atoms)."""

    def __init__(self, pictures=2, actions=3, atoms=1, dueling=False, noisy=False, hidden=128):
        super().__init__()
        layer = Noisy if noisy else nn.Linear
        self.look = nn.Sequential(nn.Conv2d(pictures, 16, 3), nn.ReLU(), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.Flatten())
        self.think = nn.Sequential(layer(32 * 6 * 6, hidden), nn.ReLU())
        self.advantage, self.shape = layer(hidden, actions * atoms), (actions, atoms)
        self.value = layer(hidden, atoms) if dueling else None

    def forward(self, pictures):
        h = self.think(self.look(pictures))
        a = self.advantage(h).unflatten(1, self.shape)
        if self.value is None:
            return a
        return self.value(h)[:, None] + a - a.mean(1, keepdim=True)


# ---------------------------------------------------------------- one learner with six switches
PARTS = ("double", "priority", "dueling", "steps", "bins", "noisy")


def averages(scores, atoms):
    """The value of every action, from the scores of a network with or without bins."""
    return scores[..., 0] if atoms is None else (scores.softmax(-1) * atoms).sum(-1)


def losses(q, q_new, q_copy, action, reward, discount, atoms):
    """One loss per step of the batch. q: scores for the state. For the state n moves later, q_new chooses the action and q_copy judges it."""
    row = torch.arange(len(action), device=action.device)
    best = averages(q_new, atoms).argmax(1)
    if atoms is None:
        return (reward + discount * q_copy[row, best, 0] - q[row, action, 0]) ** 2
    wanted = dist.project(reward[:, None] + discount * atoms, q_copy[row, best].softmax(1), atoms)
    return (torch.xlogy(wanted, wanted) - wanted * q[row, action].log_softmax(1)).sum(1)       # 0 if both agree


class Memory:
    """The last `size` moves of many games for many networks, whose learning runs side by side: pictures, actions, rewards, urgency."""

    def __init__(self, first, size, n, pictures):
        self.size, self.n, self.pictures, self.move = size, n, pictures, 0
        seeds, self.games = first.shape[:2]
        self.seen = torch.zeros(seeds, size, *first.shape[1:], device=first.device)
        self.seen[:, 0] = first
        self.paid, self.urgency = torch.zeros(2, seeds, size, self.games, device=first.device)
        self.acted = torch.zeros_like(self.paid, dtype=torch.long)
        self.me, self.ahead = torch.arange(seeds, device=first.device)[:, None], torch.arange(n, device=first.device)

    def add(self, action, reward, picture):
        """The move from the last picture to this one."""
        self.acted[:, self.move % self.size], self.paid[:, self.move % self.size] = action, reward
        self.move += 1
        now = self.move % self.size
        self.seen[:, now] = picture
        # A move can be learned from if its picture, the one before it and the n moves after it are in the memory.
        self.urgency[:, [(now + k) % self.size for k in range(self.pictures + 1)]] = 0
        if self.move >= self.n + self.pictures:
            self.urgency[:, (now - self.n) % self.size] = self.urgency.amax((1, 2))[:, None].clamp(min=1e-3)

    def stack(self, t, game):
        """The last pictures up to time t, the newest one at the end."""
        return torch.stack([self.seen[self.me, (t - k) % self.size, game] for k in reversed(range(self.pictures))], 2)

    def draw(self, batch, gamma, by_urgency):
        p = self.urgency.flatten(1) if by_urgency else (self.urgency.flatten(1) > 0).float()
        drawn = torch.multinomial(p, batch, replacement=True)
        t, game = drawn // self.games, drawn % self.games
        self.drawn = self.me, t, game
        reward = (self.paid[self.me[..., None], (t[..., None] + self.ahead) % self.size, game[..., None]] * gamma ** self.ahead).sum(2)
        return self.stack(t, game), self.stack(t + self.n, game), self.acted[self.drawn], reward, p.gather(1, drawn)


def train(parts, seeds=1, updates=3000, games=16, batch=128, memory=2000, gamma=0.95, lr=1e-3, period=100, n=3, seed=0, pictures=2, device="cpu", test=None, every=250):
    """`seeds` networks learn side by side, each with its own games, memory and random numbers. One update follows every move of the games.
    Returns a function that gives the values for pictures of shape (seeds, batch, pictures, 10, 10), and the results of the tests."""
    torch.manual_seed(seed)
    on = SimpleNamespace(**{part: part in parts for part in PARTS})
    n = n if on.steps else 1
    atoms = torch.linspace(0, 5, 51, device=device) if on.bins else None
    nets = [Eyes(pictures, atoms=51 if on.bins else 1, dueling=on.dueling, noisy=on.noisy).to(device) for _ in range(seeds)]
    weights = {k: w.detach().clone() for k, w in stack_module_state(nets)[0].items()}
    copy, one = {k: w.clone() for k, w in weights.items()}, nets[0]
    ask = lambda w, x: functional_call(one, w, (x,))
    ask_all = vmap(ask, randomness="different")

    def loss(w, w_copy, now, later, action, reward, weight):
        with torch.no_grad():
            q_copy = ask(w_copy, later)
            q_new = ask(w, later) if on.double else q_copy
        each = losses(ask(w, now), q_new, q_copy, action, reward, gamma ** n, atoms)
        return (weight * each).mean(), each

    def values(x):
        one.eval()                                            # no noise in a test
        with torch.no_grad():
            q = averages(ask_all(weights, x), atoms)
        one.train()
        return q

    slopes, optimiser = vmap(grad(loss, has_aux=True), randomness="different"), torch.optim.Adam(weights.values(), lr=lr)
    game, first, history = Catch(seeds * games, device), 200, []
    picture = lambda: game.picture().view(seeds, games, SIZE, SIZE)
    past, all_games = Memory(picture(), memory, n, pictures), torch.arange(games, device=device).expand(seeds, -1)
    for move in range(1, updates + first + 1):
        with torch.no_grad():
            action = averages(ask_all(weights, past.stack(torch.full_like(all_games, past.move), all_games)), atoms).argmax(2)
        chance = 0.0 if on.noisy else max(0.02, 1 - move / 1000)
        action = torch.where(torch.rand(seeds, games, device=device) < chance, torch.randint(3, (seeds, games), device=device), action)
        past.add(action, game.step(action.flatten()).view(seeds, games), picture())
        update = move - first
        if update < 1:
            continue
        *step, p = past.draw(batch, gamma, on.priority)
        weight = p ** -(0.4 + 0.6 * update / updates)
        slope, each = slopes(weights, copy, *step, weight / weight.amax(1, keepdim=True))
        for k, w in weights.items():
            w.grad = slope[k]
        optimiser.step()
        past.urgency[past.drawn] = (each.detach() + 1e-6) ** 0.5
        if update % period == 0:
            copy = {k: w.clone() for k, w in weights.items()}
        if test and update % every == 0:
            history.append(test(values))
    return values, history


def test_play(values, seeds, games=64, moves=500, device="cpu"):
    """The share of the balls that each network catches without random moves."""
    choose = lambda x: values(x.view(seeds, games, *x.shape[1:])).argmax(2).flatten()
    return play(Catch(seeds * games, device), choose, moves).view(seeds, games).mean(1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)
    print(Catch(1).picture()[0].numpy())
    for blind in (False, True):
        q, share = perfect(blind)
        q, game = torch.tensor(q), Catch(2000)
        print(f"best player, {'two pictures' if blind else 'directions known'}: catches {share:.4f} of the balls, in a simulation {play(game, lambda _: look_up(q, game).argmax(1), 500).mean():.4f}")
    print(f"random moves catch {play(Catch(2000), lambda x: torch.randint(3, (2000,)), 500).mean():.4f}, weights of the network {sum(p.numel() for p in Eyes().parameters())}")
    for parts in ((), PARTS):
        start = time.time()
        train(parts, 1, 20, games=4, batch=32)
        print(f"{len(parts)} parts: 20 updates and 220 moves of 4 games in {time.time() - start:.1f} s. runs.py makes 3000 updates")
