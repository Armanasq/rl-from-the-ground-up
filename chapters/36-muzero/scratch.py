"""The code of chapter 36, in the order of the text.   python scratch.py     (about 20 seconds)

The game and the way results are told come from chapter 33.
"""
import math
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
ch33 = runpy.run_path(str(here / "../33-search/scratch.py"))
tell, solve, good_moves = ch33["tell"], ch33["solve"], ch33["good_moves"]
game = ch33["Rows"]()                                            # tic-tac-toe, a move is a cell from 0 to 8
CELLS = 9


def encode(states):
    """18 numbers for each position: where the player to move has marks, and where the other one has."""
    out = np.zeros((len(states), 2, CELLS), np.float32)
    for row, state in zip(out, states):
        mine = "XO" if state.count("X") == state.count("O") else "OX"
        for cell, mark in enumerate(state):
            if mark != ".":
                row[mine.index(mark), cell] = 1
    return torch.from_numpy(out.reshape(len(states), -1))


# ---------------------------------------------------------------- the tree
class Node:
    """A move that can be made. `total` adds up the results for the player who makes it."""
    __slots__ = "prior", "n", "total", "state", "children"       # saves memory and time

    def __init__(self, prior):
        self.prior, self.n, self.total = prior, 0, 0.0
        self.state = self.children = None                        # until the first visit


def select(node, c):
    """The move with the best average plus a bonus that the prior scales."""
    bonus = c * math.sqrt(node.n)

    def score(move):
        child = node.children[move]
        average = child.total / child.n if child.n else 0
        return average + bonus * child.prior / (1 + child.n)
    return max(node.children, key=score)


def grow(node, state, priors, value):
    """The node gets its position, and a child for every move that has a prior."""
    node.state = state
    node.children = {move: Node(p) for move, p in priors.items()}
    return value


def search(model, states, simulations, c=1.5, rng=None, noise=0.25):
    """One tree for each position. All trees grow together, so that the network is asked about many positions at once."""
    roots = [Node(1) for _ in states]
    for root, *judged in zip(roots, *model.begin(states)):
        grow(root, *judged)
        root.n = 1                                               # its own visit, as for every other position
        if rng is not None:                                      # only while learning
            for child, luck in zip(root.children.values(), rng.dirichlet([1] * len(root.children))):
                child.prior = (1 - noise) * child.prior + noise * luck
    for _ in range(simulations):
        paths, moves = [], []
        for root in roots:
            path = [root]
            while path[-1].children:                             # 1. walk down
                move = select(path[-1], c)
                path.append(path[-1].children[move])
            paths.append(path)
            moves.append(move)
        parents = [path[-2].state for path in paths]
        for path, *judged in zip(paths, *model.step(parents, moves)):
            value = grow(path[-1], *judged)      # 2. and 3. a new position and its value
            tell(path, value)                    # 4. tell everybody
    return roots


def visits(root):
    """The share of the visits that each cell got."""
    share = np.zeros(CELLS, np.float32)
    for move, child in root.children.items():
        share[move] = child.n
    return share / share.sum()


# ---------------------------------------------------------------- AlphaZero: a network that judges, rules that move
class Judge(nn.Module):
    """A position goes in. Out come a number for each cell and the expected result for the player to move."""

    def __init__(self, inputs=2 * CELLS, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.policy = nn.Linear(hidden, CELLS)
        self.value = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.body(x)
        return self.policy(x), torch.tanh(self.value(x))[..., 0]


def shares(logits, allowed):
    """Softmax over the allowed cells, one dictionary for each row."""
    out = []
    for row, cells in zip(logits.tolist(), allowed):
        top = max(row[k] for k in cells)
        weight = {k: math.exp(row[k] - top) for k in cells}
        total = sum(weight.values())
        out.append({k: w / total for k, w in weight.items()})
    return out


class Rules:
    """The tree holds boards. The rules make the moves and end the games, the network judges the rest."""

    def __init__(self, net):
        self.net, self.known = net, {}

    @torch.no_grad()
    def begin(self, states):
        new = [state for state in dict.fromkeys(states) if state not in self.known]
        self.known.update((state, ({}, game.score(state))) for state in new)
        going = [state for state in new if game.score(state) is None]
        if going:
            logits, values = self.net(encode(going))
            self.known.update(zip(going, zip(shares(logits, map(game.moves, going)), values.tolist())))
        return states, *zip(*(self.known[state] for state in states))

    def step(self, states, moves):
        return self.begin([game.play(state, move) for state, move in zip(states, moves)])


# ---------------------------------------------------------------- MuZero: the rules are learned too
def squash(s):
    """Every list of numbers is stretched to the range from 0 to 1."""
    low, high = s.min(-1, keepdim=True).values, s.max(-1, keepdim=True).values
    return (s - low) / (high - low + 1e-5)


class Imagined(nn.Module):
    """h turns a board into a list of numbers, g makes a move on such a list, f judges it."""

    def __init__(self, size=64, hidden=128):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(2 * CELLS, hidden), nn.ReLU(), nn.Linear(hidden, size))
        self.g = nn.Sequential(nn.Linear(size + CELLS, hidden), nn.ReLU(), nn.Linear(hidden, size))
        self.f = Judge(size, hidden)

    def look(self, x):
        return squash(self.h(x))

    def move(self, s, cell):
        return squash(self.g(torch.cat([s, nn.functional.one_hot(cell, CELLS).float()], -1)))

    @torch.no_grad()
    def begin(self, states):
        s = self.look(encode(states))
        logits, values = self.f(s)
        return s, shares(logits, map(game.moves, states)), values.tolist()

    @torch.no_grad()
    def step(self, parents, moves):
        s = self.move(torch.stack(parents), torch.tensor(moves))
        logits, values = self.f(s)
        allowed = [range(CELLS)] * len(moves)                    # all of them
        return s, shares(logits, allowed), values.tolist()


# ---------------------------------------------------------------- games against itself
def random_moves(count, rng):
    state = game.start
    for _ in range(count):
        state = game.play(state, int(rng.choice(game.moves(state))))
    return state


def self_play(model, games, simulations, rng, c=1.5, opening=0):
    """Each game is a list of positions, moves and visit shares, and the result for the player who begins.

    With opening=4 the games begin after 0 to 4 random moves.
    """
    records = [([random_moves(int(rng.integers(opening + 1)), rng)], [], []) for _ in range(games)]
    while going := [r for r in records if game.score(r[0][-1]) is None]:
        now = [states[-1] for states, _, _ in going]
        roots = search(model, now, simulations, c, rng)
        for (states, moves, targets), root in zip(going, roots):
            targets.append(visits(root))
            moves.append(int((rng.random() < targets[-1].cumsum()).argmax()))
            states.append(game.play(states[-1], moves[-1]))
    return [(*r, game.score(r[0][-1]) * (-1) ** len(r[1])) for r in records]


def examples(records, depth, rng):
    """For each position: the board, the next `depth` moves, and what the network should say after 0 to `depth` of them.

    After the end the players go on with moves that change nothing. No visit shares are asked there, and the result stays.
    """
    boards, moves, targets, results = [], [], [], []
    for states, played, shares_, result in records:
        played = played + list(rng.integers(CELLS, size=depth))
        shares_ = shares_ + [np.zeros(CELLS, np.float32)] * depth
        for t, state in enumerate(states[:-1]):
            boards.append(state)
            moves.append(played[t:t + depth])
            targets.append(shares_[t:t + depth + 1])
            results.append([result * (-1) ** k for k in range(t, t + depth + 1)])       # for the player whose turn it would be
    return encode(boards), torch.tensor(np.array(moves, int)), torch.from_numpy(np.array(targets)), torch.tensor(results).float()


def loss_of(net, boards, moves, targets, results):
    """Squared error of the result plus cross-entropy to the visit shares, after 0, 1, 2, ... imagined moves."""
    imagined = isinstance(net, Imagined)
    s, judge, total = (net.look(boards), net.f, 0) if imagined else (boards, net, 0)
    for k in range(targets.shape[1]):
        if k:
            s = net.move(s, moves[:, k - 1])
        logits, value = judge(s)
        total = total + ((results[:, k] - value) ** 2).mean()
        total = total - (targets[:, k] * logits.log_softmax(-1)).sum(-1).mean()
    return total / targets.shape[1]


def learn(net, rounds, games=50, simulations=25, steps=50, batch=128, depth=0, memory=20, lr=2e-3, seed=0, opening=0, test=None):
    """Play, remember, fit, and again. depth is the number of imagined moves, 0 for AlphaZero."""
    rng, buffer = np.random.default_rng(seed), []
    optimiser = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    for k in range(rounds):
        played = self_play(net if isinstance(net, Imagined) else Rules(net), games, simulations, rng, opening=opening)
        buffer = buffer[-(memory - 1):] + [examples(played, depth, rng)]
        pool = [torch.cat(part) for part in zip(*buffer)]
        for _ in range(steps):
            rows = torch.from_numpy(rng.integers(len(pool[0]), size=batch))
            loss = loss_of(net, *(part[rows] for part in pool))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if test:
            test(k + 1, net)
    return net


# ---------------------------------------------------------------- judged by the exact answers
def doubtful(known):
    """All positions with at least 5 empty cells in which a mistake is possible, with their good moves. `known` is filled by solve."""
    solve(game, game.start, known)
    early = [state for state in known if state.count(".") >= 5 and game.score(state) is None]
    good = {state: good_moves(game, state, known) for state in early}
    return {state: moves for state, moves in good.items() if len(moves) < len(game.moves(state))}


def mistakes(model, good, simulations):
    """The share of positions in which the most visited move throws something away."""
    roots = search(model, list(good), simulations)
    return np.mean([visits(root).argmax() not in moves for root, moves in zip(roots, good.values())])


# ---------------------------------------------------------------- two small models without a network, for the examples
class Told:
    """The tree of the text. Priors and values are written down for each position."""

    def __init__(self, table):
        self.table = table

    def begin(self, states):
        return states, *zip(*(self.table[state] for state in states))

    def step(self, states, moves):
        return self.begin([state + str(move) for state, move in zip(states, moves)])


class OneStep:
    """Every move ends the game, and its average is known. What remains is the rule that hands out the visits."""

    def __init__(self, priors, averages):
        self.priors, self.averages = priors, averages

    def begin(self, states):
        return states, [dict(enumerate(self.priors))] * len(states), [0] * len(states)

    def step(self, states, moves):
        return states, [{}] * len(states), [-self.averages[move] for move in moves]


# the position of chapter 33 in which O has to stop the right column. The numbers of the network are made up
TOLD = {"O": ({4: 0.5, 6: 0.05, 7: 0.05, 8: 0.4}, 0), "O4": ({6: 0.4, 7: 0.2, 8: 0.4}, 0.6),
        "O8": ({4: 0.6, 6: 0.2, 7: 0.2}, 0.1), "O84": ({6: 0.5, 7: 0.5}, 0)}

if __name__ == "__main__":
    torch.set_num_threads(1)
    root = search(Told(TOLD), ["O"], 3)[0]
    for move, child in root.children.items():
        print(f"move {move}: prior {child.prior}, visits {child.n}, total {child.total:.2f}")
    for prior in (0.1, 0.02):
        n = 1
        while not search(OneStep([1 - prior, prior], [0.3, 0.5]), ["?"], n)[0].children[1].n:
            n += 1
        print(f"a better move with the prior {prior} is first looked at in simulation {n}")

    good = doubtful({})
    print(len(good), "positions in which a mistake is possible")
    for name, net, depth in (("AlphaZero", Judge(), 0), ("MuZero", Imagined(), 5)):
        for part in range(2):
            model = net if depth else Rules(net)
            print(f"{name}, {'after 150 games' if part else 'untrained'}: wrong in {mistakes(model, good, 1):.0%} by the first hunch, {mistakes(model, good, 10):.0%} with 10 simulations")
            if not part:
                learn(net, 5, games=30, depth=depth, opening=4)
