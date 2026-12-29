"""The code of chapter 33, in the order of the text. Needs only Python.

    python scratch.py            # runs every example, a few seconds
"""
import math
import random


# ---------------------------------------------------------------- a game, told by its rules
class Rows:
    """Two players set marks in turn, X first. Whoever has `line` marks in a row wins.

    A position is a string with one sign per cell. With drop=True a mark falls down in its column.
    """

    def __init__(self, rows=3, cols=3, line=3, drop=False):
        self.rows, self.cols, self.drop = rows, cols, drop
        self.start = "." * (rows * cols)
        self.lines = [[(r + k * dr) * cols + c + k * dc for k in range(line)]
                      for r in range(rows) for c in range(cols) for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
                      if r + (line - 1) * dr < rows and 0 <= c + (line - 1) * dc < cols]

    def score(self, state):
        """The result for the player whose turn it would be: -1 lost, 0 a draw, None if the game goes on."""
        for line in self.lines:
            first = state[line[0]]
            if first != "." and all(state[cell] == first for cell in line):
                return -1                                        # only the other player can have finished a line
        return None if "." in state else 0

    def moves(self, state):
        """The cells that may be marked. Empty if the game is over."""
        if self.score(state) is not None:
            return []
        free = [cell for cell, mark in enumerate(state) if mark == "."]
        if self.drop:
            free = [cell for cell in free if cell + self.cols >= len(state) or state[cell + self.cols] != "."]
        return free

    def play(self, state, cell):
        mark = "X" if state.count("X") == state.count("O") else "O"
        return state[:cell] + mark + state[cell + 1:]


# ---------------------------------------------------------------- the exact answer
def solve(game, state, known):
    """The value for the player to move if both sides play perfectly."""
    if state not in known:
        value = game.score(state)
        if value is None:
            value = max(-solve(game, game.play(state, move), known)
                        for move in game.moves(state))
        known[state] = value
    return known[state]


def good_moves(game, state, known):
    """All moves that keep the value."""
    return [move for move in game.moves(state)
            if -solve(game, game.play(state, move), known) == solve(game, state, known)]


# ---------------------------------------------------------------- play to the end by chance
def rollout(game, state, rng):
    """The result of one random game, for the player to move in `state`."""
    sign, value = 1, game.score(state)
    while value is None:
        state = game.play(state, rng.choice(game.moves(state)))
        sign, value = -sign, game.score(state)
    return sign * value


def without_tree(game, state, simulations, rng):
    """The same number of random games for every move, then the best average."""
    moves = game.moves(state)
    totals = dict.fromkeys(moves, 0)
    for k in range(simulations):
        move = moves[k % len(moves)]
        totals[move] -= rollout(game, game.play(state, move), rng)
    count = {move: len(range(i, simulations, len(moves))) for i, move in enumerate(moves)}
    return max(moves, key=lambda move: totals[move] / max(1, count[move]))


def chance_value(game, state, known):
    """The exact average of all random games, for the player to move."""
    if state not in known:
        value = game.score(state)
        if value is None:
            moves = game.moves(state)
            value = -sum(chance_value(game, game.play(state, move), known)
                         for move in moves) / len(moves)
        known[state] = value
    return known[state]


# ---------------------------------------------------------------- a tree that remembers
class Node:
    """A position in the tree. `total` adds up the results for the player who moved into it."""

    def __init__(self, game, state):
        self.state, self.untried, self.children = state, list(game.moves(state)), {}
        self.n, self.total = 0, 0


def select(node, c):
    """The child with the best average plus a bonus for few visits."""
    def score(child):
        return child.total / child.n + c * math.sqrt(math.log(node.n) / child.n)
    return max(node.children.values(), key=score)


def tell(path, value):
    """`value` is the result for whoever moves next at the end."""
    for node in reversed(path):
        value = -value        # good for one, bad for the other
        node.n += 1
        node.total += value


def search(game, state, simulations, c, rng, evaluate=rollout, tell=tell):
    root = Node(game, state)
    for _ in range(simulations):
        path = [root]                                # 1. walk down
        while not path[-1].untried and path[-1].children:
            path.append(select(path[-1], c))
        leaf = path[-1]                              # 2. add one position
        if leaf.untried:
            move = leaf.untried.pop(rng.randrange(len(leaf.untried)))
            leaf.children[move] = Node(game, game.play(leaf.state, move))
            path.append(leaf.children[move])
        value = game.score(path[-1].state)           # 3. the result
        if value is None:                            #    or an estimate
            value = evaluate(game, path[-1].state, rng)
        tell(path, value)                            # 4. tell everybody
    return root


def decide(root):
    """The move with the most visits."""
    return max(root.children, key=lambda move: root.children[move].n)


# ---------------------------------------------------------------- three ways to get the sign wrong
def one_view(path, value):
    """Everybody is told the result as the player at the root sees it."""
    if len(path) % 2 == 0:
        value = -value
    for node in path:
        node.n += 1
        node.total += value


def one_too_late(path, value):
    """The sign is changed after the value is used, not before."""
    for node in reversed(path):
        node.n += 1
        node.total += value
        value = -value


def no_change(path, value):
    """The sign is never changed."""
    for node in path:
        node.n += 1
        node.total += value


BLOCK = "XOXO.X..."                                              # O has to stop the right column
CORNERS = "X...O...X"                                            # O loses with a corner

if __name__ == "__main__":
    game, known, average, rng = Rows(), {}, {}, random.Random(1)
    print("tic-tac-toe is worth", solve(game, game.start, known), "to the first player,", len(known), "positions")
    for state in (BLOCK, CORNERS):
        print("\n".join(state[i:i + 3] for i in (0, 3, 6)), "good moves", good_moves(game, state, known))
        print("  average of all random games", {move: round(-chance_value(game, game.play(state, move), average), 2) for move in game.moves(state)})
        for simulations in (30, 300, 3000):
            root = search(game, state, simulations, 1.4, rng)
            print(f"  {simulations} simulations, move: visits, average", {move: (child.n, round(child.total / child.n, 2)) for move, child in sorted(root.children.items())})
    for wrong in (one_view, one_too_late, no_change):
        print(wrong.__name__, "chooses", decide(search(game, BLOCK, 1000, 1.4, rng, tell=wrong)))
    drop, known = Rows(4, 4, 4, drop=True), {}
    print("the drop game is worth", solve(drop, drop.start, known), "to the first player,", len(known), "positions")
