"""Checks of chapter 36.   python validate.py [--smoke]      full run about 40 minutes with 2 processes on a busy machine
python validate.py --text          compares the text with the stored results of the last full run

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    the three simulations of the text, whose visits and totals were worked out by hand
  price      the first look at a move with a small prior, against the root of a quadratic equation, for 12 cases
  shares     visits after 100 000 simulations with fixed averages, against the solution of the equation of the text (bisection)
  rule       the share rule never lowers the average of the prior, in 1000 random cases, and the averages it gives are known to
             lie between those of the prior and of the best move
  told truth with a judge that knows the exact values and no preference for any move, 100 simulations make no mistake in 895 positions
  books      visits and totals of every node in 200 trees add up, for the rules and for an imagined game
  games      every move of 200 recorded games is legal, and every result agrees with a list of the 8 lines typed by hand
  targets    the examples cut from one game that was written down by hand, with the signs after its end
  loss       the loss of a small batch against PyTorch's own functions, and its slope through 3 imagined moves against differences
  worst case the function that looks for the best opponent finds a draw against exact play and the loss of a player who always
             takes the first free cell
  lessons    an imagined game trained on exact answers from random games is wrong in at most 3 % of the 895 positions with 10
             simulations, so the code can learn the game if it is told the truth about all of it
  solutions  the printed solutions pass exercise.py, whose expected numbers were worked out by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29, before the full run. "Wrong" is the share of the 895 positions, a mean over 5 learners after 3000
             games. Known before were pilots with other seeds: programs with the rules, one or two learners each (first hunch wrong in
             16 % from the usual start and in 6 to 7 % with random openings), and learners with an imagined game (first hunch 29 and
             32 %, 10 simulations 26 and 28 %, 100 simulations 27 and 31 %; with the rules in the tree 5 % for 100), and the board
             read from one of them (84 % after 3 moves, 87 % from an untrained network)
             Smallest effects: the pilots with an imagined game differ from learner to learner by 2 points (first hunch), and the paired
             difference of P4 by 1 point. Five learners then show 3 points between two kinds of learners and 1.5 points in P4 (80 %
             power). The pilots gave 0.2 to 2.1 points for P4, so it may stay open. All other effects are 10 points or more
  P1         random openings at least halve the wrong first hunches of the program with the rules                       (pilots agree)
  P2         a program that learned with 5 simulations per move instead of 25 is wrong less than twice as often by its hunch     (new)
  P3         without a search, 1 simulation per move, the hunch stays wrong in at least 40 %                                     (new)
  P4         in an imagined game 100 simulations are wrong more often than 10                                       (pilots agree)
  P5         the same network with the rules in the tree is wrong at most half as often as in imagination, 30 simulations (pilots agree)
  P6         after 3 imagined moves the board is read no better from the trained network than from an untrained one, up to 5 points
             (one pilot agrees)
  P7         right after an imagined winning move the network gives the loser less than -0.5 on average                          (new)
  P8         after 4 imagined moves the hunch is wrong at least 1.5 times as often as after a look at the same boards             (new)
"""
import base64
import functools
import gc
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

torch.set_num_threads(1)
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
game = s.game
game.score, game.moves = functools.cache(game.score), functools.cache(game.moves)       # saves time
known = {}
good = s.doubtful(known)
judged = dict(list(good.items())[::12]) if smoke else good
SEEDS = [11, 12] if smoke else [11, 12, 13, 14, 15]
ROUNDS = 3 if smoke else 60
STOPS = [1, 3] if smoke else [1, 5, 10, 20, 30, 40, 50, 60]
CORNER = "X........"                                             # O has to take the centre


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"36-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the best opponent
def worst(choose, who):
    """The exact result of a program against the opponent who does it the most harm, and its mistakes in the positions this
    opponent can reach. who = 0: the program begins. The program has no luck in its moves, so the opponent can plan ahead."""
    layers, choice, turn = [[game.start]], {}, 0
    while layers[-1]:
        going, new = [x for x in layers[-1] if game.score(x) is None], set()
        if turn % 2 == who and going:
            chosen = dict(zip(going, choose(going)))
            choice.update(chosen)
            new = {game.play(x, move) for x, move in chosen.items()}
        elif going:
            new = {game.play(x, move) for x in going for move in game.moves(x)}
        layers.append(sorted(new))
        turn += 1
    value = {}
    for layer in reversed(layers):
        for x in layer:
            value[x] = game.score(x)
            if value[x] is None:
                value[x] = -value[game.play(x, choice[x])] if x in choice else max(-value[game.play(x, m)] for m in game.moves(x))
    wrong = sum(-known[game.play(x, m)] != known[x] for x, m in choice.items())
    return [value[game.start] * (1 if who == 0 else -1), wrong, len(choice)]


def chooser(model, simulations):
    return lambda states: [int(s.visits(root).argmax()) for root in s.search(model, states, simulations)]


# ---------------------------------------------------------------- one learner
class Look(torch.nn.Module):
    """h and f of an imagined game, for boards. In Rules it puts the learned judge into a tree of true positions."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.f(self.net.look(x))


def models(net):
    return {"imagined": net, "rules": s.Rules(Look(net))} if isinstance(net, s.Imagined) else {"rules": s.Rules(net)}


LADDER = (1, 3, 10, 30) if smoke else (1, 3, 10, 30, 100, 300)


def learner(job):
    """Trains one program and measures it. kind: az or mz."""
    kind, seed, opening, simulations = job
    torch.manual_seed(seed)
    gc.disable()                                                 # the trees have no cycles; the collector would take half of the time
    net, start, seen, curve, film, stages = (s.Imagined if kind == "mz" else s.Judge)(), time.time(), set(), [], [], {0: None}
    stages[0] = numbers(net)
    play = s.self_play

    def noted(*a, **k):
        records = play(*a, **k)
        seen.update(x for r in records for x in r[0][:-1])
        return records
    s.self_play = noted

    def test(k, net):
        gc.collect()
        ways = models(net)
        root = s.search(ways["rules"], [CORNER], 25)[0]
        film.append([[root.children[m].prior if m in root.children else 0 for m in range(9)], s.visits(root).tolist()])
        if k in (1, 10, ROUNDS):
            stages[k] = numbers(net)
        if k in STOPS:
            curve.append([k] + [{name: float(s.mistakes(way, judged, n)) for name, way in ways.items()} for n in (1, 25)])
    s.learn(net, ROUNDS, simulations=simulations, seed=seed, opening=opening, depth=5 if kind == "mz" else 0, test=test)
    s.self_play = play
    trained = time.time() - start
    out = {"curve": curve, "film": film, "seen": len(seen), "seconds": trained, "ladder": {}, "worst": {}, "stages": stages}
    for name, way in models(net).items():
        out["ladder"][name] = {n: float(s.mistakes(way, judged, n)) for n in LADDER if n <= 100 or kind == "az"}
        out["worst"][name] = {n: [worst(chooser(way, n), who) for who in (0, 1)] for n in ((1, 5) if smoke else (1, 25))}
    if kind == "az":                                             # are the mistakes in positions that never came up?
        wrong = [m not in good[x] for x, m in zip(good, chooser(s.Rules(net), 1)(list(good)))]
        met = [x in seen for x in good]
        out["met"] = [sum(met), sum(w and m for w, m in zip(wrong, met)), len(met) - sum(met), sum(w and not m for w, m in zip(wrong, met))]
    else:
        out["inside"] = inside(net, seed)
    return out


def numbers(net):
    return {name: x.numpy().copy() for name, x in net.state_dict().items()}


# ---------------------------------------------------------------- inside an imagined game
def undo(state, k, rng):
    """A position k moves earlier and the moves that lead back. Every order of the marks is possible, since nobody has won."""
    moves = []
    for _ in range(k):
        mark = "X" if state.count("X") > state.count("O") else "O"
        cell = int(rng.choice([i for i, m in enumerate(state) if m == mark]))
        state, moves = state[:cell] + "." + state[cell + 1:], [cell] + moves
    return state, moves


@torch.no_grad()
def imagine(net, starts, moves):
    x = net.look(s.encode(starts))
    for column in torch.tensor(moves).reshape(len(starts), -1).T:
        x = net.move(x, column)
    return x


def contents(states):
    """For each cell 0 (mark of the player to move), 1 (mark of the other one) or 2 (empty)."""
    marks = s.encode(states).numpy().reshape(-1, 2, 9)
    return np.where(marks[:, 0] > 0, 0, np.where(marks[:, 1] > 0, 1, 2))


def read_board(net, k, rng, half, count):
    """Linear least squares from the imagined state after k moves to the board. Fitted on one half of all boards, tested on the other."""
    boards = [x for x in known if game.score(x) is None and 9 - x.count(".") >= k]
    boards = [boards[i] for i in rng.integers(len(boards), size=count)]
    back = [undo(x, k, rng) for x in boards]
    x = np.c_[imagine(net, [b for b, _ in back], [m for _, m in back]).numpy(), np.ones(count)]
    y, train = contents(boards), np.array([half[b] for b in boards])
    right, usual = [], []
    for cell in range(9):
        w = np.linalg.lstsq(x[train], np.eye(3)[y[train, cell]], rcond=1e-6)[0]
        right.append(((x[~train] @ w).argmax(1) == y[~train, cell]).mean())
        usual.append((y[~train, cell] == np.bincount(y[train, cell]).argmax()).mean())
    return [float(np.mean(right)), float(np.mean(usual))]


@torch.no_grad()
def inside(net, seed):
    rng, out = np.random.default_rng(seed), {}
    last = [x for x in good if x.count(".") == 5]                # the same boards for every k
    depth = []
    for k in range(5):
        back = [undo(x, k, rng) for x in last]
        logits, value = net.f(imagine(net, [b for b, _ in back], [m for _, m in back]))
        p = logits.softmax(-1).numpy()
        free = np.array([[c == "." for c in x] for x in last])
        depth.append({"wrong": float(np.mean([m not in good[x] for x, m in zip(last, np.where(free, p, -1).argmax(1))])),
                      "value": float(np.abs(value.numpy() - [known[x] for x in last]).mean()), "taken": float((p * ~free).sum(1).mean())})
    out["depth"], out["boards"] = depth, len(last)
    ends = [(x, m) for x in known if game.score(x) is None for m in game.moves(x) if game.score(game.play(x, m)) == -1]
    ends = [ends[i] for i in rng.integers(len(ends), size=1000)]
    after = [[m] + rng.integers(9, size=3).tolist() for _, m in ends]
    out["ends"] = [net.f(imagine(net, [x for x, _ in ends], [a[:k] for a in after]))[1].mean().item() for k in (1, 2, 3, 4)]
    half = {x: bool(rng.random() < 0.5) for x in known}
    torch.manual_seed(1000 + seed)
    out["read"] = {name: [read_board(which, k, rng, half, 1000 if smoke else 6000) for k in range(6)] for name, which in (("trained", net), ("untrained", s.Imagined()))}
    return out


# ---------------------------------------------------------------- other jobs for the second process
def lessons(_):
    """An imagined game that is told the exact answers for positions of random games."""
    rng, records, values = np.random.default_rng(0), [], []
    for _ in range(500 if smoke else 10_000):
        states, moves, shares = [game.start], [], []
        while game.score(states[-1]) is None:
            best = [m for m in game.moves(states[-1]) if -known[game.play(states[-1], m)] == known[states[-1]]]
            shares.append(np.isin(np.arange(9), best).astype(np.float32) / len(best))
            moves.append(int(rng.choice(game.moves(states[-1]))))
            states.append(game.play(states[-1], moves[-1]))
        records.append((states, moves, shares, 0))
        line = [known[x] for x in states]
        line += [line[-1] * (-1) ** k for k in range(1, 6)]
        values += [line[t:t + 6] for t in range(len(moves))]
    boards, moves, shares, _ = s.examples(records, 5, rng)
    values = torch.tensor(values).float()
    torch.manual_seed(0)
    net, steps = s.Imagined(), 100 if smoke else 4000
    optimiser = torch.optim.Adam(net.parameters(), lr=2e-3)
    for k in range(steps):
        if k == steps * 3 // 4:
            optimiser.param_groups[0]["lr"] = 4e-4
        rows = torch.from_numpy(rng.integers(len(values), size=512))
        loss = s.loss_of(net, boards[rows], moves[rows], shares[rows], values[rows])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return {"ladder": {n: float(s.mistakes(net, judged, n)) for n in (1, 10)}, "inside": inside(net, 0)}


def baselines(part):
    """Random games in the tree of chapter 33, and a tree of rules whose judge knows nothing."""
    import random
    if part == "chance":
        rng = random.Random(1)
        return {n: float(np.mean([s.ch33["decide"](s.ch33["search"](game, x, n, 1.4, rng)) not in moves for x, moves in judged.items()])) for n in LADDER}
    blank = s.Rules(lambda x: (torch.zeros(len(x), 9), torch.zeros(len(x))))
    return {n: float(s.mistakes(blank, judged, n)) for n in LADDER}


# ---------------------------------------------------------------- checks of the parts
class Truth:
    """A judge that knows the exact value of every position and has no opinion about moves."""

    def begin(self, states):
        return states, [dict.fromkeys(game.moves(x), 1 / max(1, len(game.moves(x)))) for x in states], [known[x] for x in states]

    def step(self, states, moves):
        return self.begin([game.play(x, m) for x, m in zip(states, moves)])


def share_rule(prior, average, simulations, c=1.5):
    """Solves 1 + N = c sqrt(n) P / (level - Q) for the level at which the visits add up, by bisection."""
    pull = c * math.sqrt(simulations) * prior
    low, high = average.max() + 1e-12, average.max() + pull.sum() + 1
    for _ in range(200):
        level = (low + high) / 2
        low, high = (level, high) if (pull / (level - average)).sum() > simulations + len(prior) else (low, level)
    n = pull / (level - average)
    return n / n.sum()


def parts():
    root = s.search(s.Told(s.TOLD), ["O"], 3)[0]
    got = {m: (c.n, round(c.total, 9)) for m, c in root.children.items()}
    replies = {m: (c.n, c.total) for m, c in root.children[8].children.items()}
    check("correctness", "by hand", got == {4: (1, -0.6), 6: (0, 0), 7: (0, 0), 8: (2, -0.1)} and replies == {4: (1, 0), 6: (0, 0), 7: (0, 0)} and root.n == 4, f"moves of O {got}, answers {replies}")

    rows = []
    for p in (0.3, 0.1, 0.05, 0.02):
        for q in (0.1, 0.3, 0.6):
            root_n = (q + math.sqrt(q * q + 4 * 1.5 * p * 1.5 * (1 - p))) / (2 * 1.5 * p)                 # c p x^2 - q x - c (1 - p) = 0
            want = math.floor(root_n ** 2) + 1
            tree = s.search(s.OneStep([1 - p, p], [q, 0.9]), ["?"], want)[0].children[1].n, s.search(s.OneStep([1 - p, p], [q, 0.9]), ["?"], want - 1)[0].children[1].n if want > 1 else 0
            rows.append((p, q, want, tree == (1, 0)))
    check("correctness", "price", all(r[-1] for r in rows), f"prior, average of the other move, first look: {[r[:3] for r in rows]}")
    results["price"] = {str(p): next(r[2] for r in rows if r[:2] == (p, 0.3)) for p in (0.3, 0.1, 0.05, 0.02)}

    rng, off, gain, few = np.random.default_rng(3), 0, [], {n: 0 for n in (10, 25, 100)}
    for k in range(5 if smoke else 20):
        p, q = rng.dirichlet(np.ones(5)), rng.uniform(-1, 1, 5)
        n = 5000 if smoke else 100_000
        off = max(off, np.abs(s.visits(s.search(s.OneStep(p.tolist(), q.tolist()), ["?"], n)[0])[:5] - share_rule(p, q, n)).max())
    check("correctness", "shares", off < (2e-3 if smoke else 1e-4), f"largest difference of a share {off:.1e}")
    for k in range(1000):
        p, q = rng.dirichlet(np.ones(5)), rng.uniform(-1, 1, 5)
        gain.append([share_rule(p, q, 100) @ q - p @ q, q.max() - share_rule(p, q, 100) @ q])
        for n in few:
            few[n] += float(s.visits(s.search(s.OneStep(p.tolist(), q.tolist()), ["?"], n)[0])[:5] @ q) < p @ q - 1e-6
    check("correctness", "rule", np.min(gain) > 0, f"smallest gain over the prior {np.min(gain, 0)[0]:.1e}, smallest distance to the best move {np.min(gain, 0)[1]:.1e}")
    results["whole visits"] = few
    results["example"] = s.visits(s.search(s.OneStep([0.75, 0.25], [0, 0.5]), ["?"], 100)[0])[:2].tolist()

    wrong = s.mistakes(Truth(), good, 100)
    check("correctness", "told truth", wrong == 0 and len(good) == 895, f"{wrong:.1%} wrong in {len(good)} positions")

    torch.manual_seed(5)
    net, bad, nodes = s.Imagined(), 0, 0
    for model in (s.Rules(s.Judge()), net):
        stack = [(root, True) for root in s.search(model, list(good)[:100], 60)]
        while stack:
            node, top = stack.pop()
            nodes += 1
            if node.children:
                below = list(node.children.values())
                bad += node.n != 1 + sum(x.n for x in below)
                stack += [(x, False) for x in below if x.n]
                if not top:                                      # what is left is the node's own judgement, seen by the player who moved into it
                    own = node.total + sum(x.total for x in below)
                    judged = model.known[node.state][1] if isinstance(model, s.Rules) else net.f(node.state[None])[1].item()
                    bad += abs(own + judged) > 1e-5
            else:
                bad += abs(node.total + game.score(node.state) * node.n) > 1e-9
    check("correctness", "books", bad == 0, f"{bad} of {nodes} nodes with wrong books")

    lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    records, bad = s.self_play(s.Rules(s.Judge()), 200, 5, np.random.default_rng(1), opening=4), 0
    for states, moves, shares, result in records:
        board = list(states[0])
        for k, m in enumerate(moves):
            bad += board[m] != "." or "".join(board) != states[k] or abs(shares[k].sum() - 1) > 1e-6
            board[m] = "XO"[(9 - board.count(".")) % 2]
        winner = next((board[a] for a, b, c in lines if board[a] != "." and board[a] == board[b] == board[c]), None)
        first = "XO"[(9 - states[0].count(".")) % 2]
        bad += result != (0 if winner is None else 1 if winner == first else -1)
    check("correctness", "games", bad == 0, f"{bad} errors in {len(records)} games, results of the first player {[sum(r[-1] == v for r in records) for v in (1, 0, -1)]}")

    shares = [np.eye(9, dtype=np.float32)[k] for k in (0, 3, 1, 4, 2)]                         # X takes the upper row in five moves
    record = ([".........", "X........", "X..O.....", "XX.O.....", "XX.OO....", "XXXOO...."], [0, 3, 1, 4, 2], shares, 1)
    boards, moves, targets, values = s.examples([record], 3, np.random.default_rng(0))
    ok = values.tolist() == [[1, -1, 1, -1], [-1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, -1, 1], [1, -1, 1, -1]] and moves[0].tolist() == [0, 3, 1] and moves[3, :2].tolist() == [4, 2]
    ok &= targets[3].sum(-1).tolist() == [1, 1, 0, 0] and targets[1].argmax(-1).tolist() == [3, 1, 4, 2] and boards[3].nonzero()[:, 0].tolist() == [3, 9, 10]
    check("correctness", "targets", ok, f"results {values.int().tolist()}")

    torch.manual_seed(6)
    net = s.Imagined(8, 16).double()
    batch = [x.double() if x.is_floating_point() else x for x in s.examples(records[:3], 3, np.random.default_rng(0))]
    state, want = net.look(batch[0]), 0
    for k in range(4):
        state = net.move(state, batch[1][:, k - 1]) if k else state
        logits, value = net.f(state)
        want = want + torch.nn.functional.mse_loss(value, batch[3][:, k]) + torch.nn.functional.cross_entropy(logits, batch[2][:, k])
    loss = s.loss_of(net, *batch)
    loss.backward()
    worst_slope = 0
    with torch.no_grad():
        for weight in net.parameters():
            i = weight.grad.abs().argmax()
            flat, old = weight.view(-1), weight.view(-1)[i].item()
            pair = []
            for shift in (1e-6, -1e-6):
                flat[i] = old + shift
                pair.append(s.loss_of(net, *batch).item())
            flat[i] = old
            worst_slope = max(worst_slope, abs((pair[0] - pair[1]) / 2e-6 - weight.grad.view(-1)[i].item()))
    check("correctness", "loss", abs(loss.item() - want.item() / 4) < 1e-12 and worst_slope < 1e-7, f"{loss.item():.6f}, PyTorch {want.item() / 4:.6f}, largest difference of a slope {worst_slope:.1e}")

    exact = [worst(lambda states: [next(m for m in game.moves(x) if -known[game.play(x, m)] == known[x]) for x in states], who) for who in (0, 1)]
    naive = [worst(lambda states: [game.moves(x)[0] for x in states], who) for who in (0, 1)]
    check("correctness", "worst case", [x[:2] for x in exact] == [[0, 0], [0, 0]] and [x[0] for x in naive] == [-1, -1], f"exact play {exact}, first free cell {naive}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")


def pack(stage):
    """Weights as whole numbers of two bytes each, for the page."""
    out = {}
    for name, x in stage.items():
        scale = float(np.abs(x).max()) / 32767
        out[name] = [list(x.shape), scale, base64.b64encode(np.round(x / scale).astype("<i2").tobytes()).decode()]
    return out


def unpack(packed, net):
    net.load_state_dict({name: torch.tensor((np.frombuffer(base64.b64decode(text), "<i2") * scale).reshape(shape), dtype=torch.float32) for name, (shape, scale, text) in packed.items()})
    return net


def for_the_page(az, mz):
    """Networks and a reading of the imagined board for the interactive parts, with a few answers to compare with."""
    page = {"az": {k * 50: pack(stage) for k, stage in az["stages"].items() if stage}, "mz": pack(mz["stages"][ROUNDS])}
    net, rng, xs, ys = unpack(page["mz"], s.Imagined()), np.random.default_rng(8), [], []
    for k in range(6):                                           # one reading for all depths
        boards = [x for x in known if game.score(x) is None and 9 - x.count(".") >= k]
        boards = [boards[i] for i in rng.integers(len(boards), size=3000)]
        back = [undo(x, k, rng) for x in boards]
        xs.append(imagine(net, [b for b, _ in back], [m for _, m in back]).numpy())
        ys.append(contents(boards))
    x, y = np.c_[np.concatenate(xs), np.ones(18_000)], np.concatenate(ys)
    read = np.concatenate([np.linalg.lstsq(x, np.eye(3)[y[:, cell]], rcond=1e-6)[0] for cell in range(9)], 1)
    page["read"] = pack({"read": read})["read"]
    last = unpack(page["az"][ROUNDS * 50], s.Judge())
    root, dream = s.search(s.Rules(last), [CORNER], 100)[0], s.search(net, [CORNER], 100)[0]
    logits, value = net.f(imagine(net, ["." * 9], [[0, 4, 1]]))
    results["page"] = {"visits": [root.children[m].n if m in root.children else 0 for m in range(9)], "value": last(s.encode([CORNER]))[1].item(),
                       "imagined visits": [dream.children[m].n if m in dream.children else 0 for m in range(9)], "after 0 4 1": value.item()}
    (here / "data").mkdir(exist_ok=True)
    (here / f"data/nets{'.smoke' if smoke else ''}.json").write_text(json.dumps(page))


def spread(values):
    """Mean and standard error over the learners."""
    return [float(np.mean(values)), float(np.std(values, ddof=1) / len(values) ** 0.5)]


GROUPS = {"plain": ("az", 0, 25), "opening": ("az", 4, 25), "five": ("az", 4, 5), "none": ("az", 4, 1), "muzero": ("mz", 4, 25)}


def main():
    clock = time.time()
    parts()
    pool = ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"))
    jobs = {(name, seed): pool.submit(learner, (kind, seed, opening, simulations)) for name, (kind, opening, simulations) in reversed(GROUPS.items()) for seed in SEEDS}
    others = [pool.submit(lessons, 0), pool.submit(baselines, "chance"), pool.submit(baselines, "blank")]
    runs = {name: [jobs[name, seed].result() for seed in SEEDS] for name in GROUPS}
    taught, results["chance"], results["blank"] = (job.result() for job in others)
    pool.shutdown()
    check("correctness", "lessons", taught["ladder"][10] <= 0.03 or smoke, f"wrong by simulations {taught['ladder']}" + (", too short to judge" if smoke else ""))
    results["taught"] = taught
    for name, group in runs.items():
        results[name] = {"curve": [r["curve"] for r in group], "ladder": {way: {n: [r["ladder"][way][n] for r in group] for n in group[0]["ladder"][way]} for way in group[0]["ladder"]},
                         "worst": [r["worst"] for r in group], "seen": [r["seen"] for r in group], "seconds": [round(r["seconds"]) for r in group], **{key: [r[key] for r in group] for key in ("met", "inside") if key in group[0]}}
    results["film"] = {"opening": runs["opening"][0]["film"], "muzero": runs["muzero"][0]["film"]}
    for_the_page(runs["opening"][0], runs["muzero"][0])
    predictions()
    print(f"{(time.time() - clock) / 60:.1f} minutes")
    finish()


def predictions():
    last = ROUNDS
    final = lambda name, way="rules", n=1: [row for row in results[name]["ladder"][way][n]]
    pair = lambda a, b: f"{100 * np.mean(a):.1f} % against {100 * np.mean(b):.1f} %, difference {100 * spread(np.subtract(a, b))[0]:.1f} ± {100 * spread(np.subtract(a, b))[1]:.1f}"
    a, b = final("opening"), final("plain")
    check("prediction", "P1", np.mean(a) <= np.mean(b) / 2, pair(a, b))
    c = final("five")
    check("prediction", "P2", np.mean(c) < 2 * np.mean(a), pair(c, a))
    d = final("none")
    check("prediction", "P3", np.mean(d) >= 0.4, f"{100 * np.mean(d):.1f} %, learners {d}")
    top = 30 if smoke else 100
    a, b = final("muzero", "imagined", top), final("muzero", "imagined", 10)
    check("prediction", "P4", np.mean(a) > np.mean(b), pair(a, b))
    a, b = final("muzero", "rules", 30), final("muzero", "imagined", 30)
    check("prediction", "P5", np.mean(a) <= np.mean(b) / 2, pair(a, b))
    inner = results["muzero"]["inside"]
    a, b = ([r["read"][name][3][0] for r in inner] for name in ("trained", "untrained"))
    check("prediction", "P6", np.mean(a) - np.mean(b) < 0.05, pair(a, b))
    a = [r["ends"][0] for r in inner]
    check("prediction", "P7", np.mean(a) < -0.5, f"{np.mean(a):.2f}, learners {np.round(a, 2).tolist()}")
    a, b = [r["depth"][4]["wrong"] for r in inner], [r["depth"][0]["wrong"] for r in inner]
    check("prediction", "P8", np.mean(a) >= 1.5 * np.mean(b), pair(a, b))


def corner():
    """The decision of the text, with the rounded networks of the page. O has to take the centre (4), and 7 loses."""
    net = unpack(json.loads((here / "data/nets.json").read_text())["mz"], s.Imagined())
    out = {}
    for name, way in models(net).items():
        root = s.search(way, [CORNER], 100)[0]
        out[name] = {m: [root.children[m].prior, root.children[m].n] for m in (4, 7)}
    out["imagined value"] = net.f(imagine(net, [CORNER], [[7]]))[1].item()
    out["value of the board"] = Look(net)(s.encode([game.play(CORNER, 7)]))[1].item()
    return out


def text():
    """Every sentence with a measured number is built from the results and has to be in the chapter word for word."""
    results["corner"] = corner()
    r, chapter = json.loads(json.dumps(results, default=lambda x: x.item())), " ".join((here / "index.qmd").read_text().split())
    pc = lambda x: f"{100 * np.mean(x):.1f}"
    pm = lambda x: f"{100 * spread(x)[0]:.1f} ± {100 * spread(x)[1]:.1f}"
    minus = lambda x: f"{x:.2f}".replace("-", "−")
    ladder = lambda group, n, way="rules": r[group]["ladder"][way][str(n)]
    first = lambda group, k, way="rules", column=1: [next(row for row in x if 50 * row[0] == k)[column][way] for x in r[group]["curve"]]
    tens = lambda x: round(np.mean(x) / 10) * 10
    few, met = r["whole visits"], np.mean(r["plain"]["met"], 0)
    want = [f"give B {100 * r['example'][1]:.0f} % of the visits. The average result rises from 0.125 to {0.5 * r['example'][1]:.1f}.", f"worse than the prior {few['10']} times, 25 simulations once and 100 simulations never",
            f"is wrong in {pm(ladder('plain', 1))} % of the positions", f"| came up in the 3000 games | {met[0]:.0f} | {met[1] / met[0]:.0%} |".replace("% |", " % |"), f"| never came up | {met[2]:.0f} | {met[3] / met[2]:.0%} |".replace("% |", " % |"),
            f"Of the {sum(game.score(x) is None for x in known)} positions in which somebody has to move, only about {tens(r['plain']['seen'])} came up", f"about {tens(r['opening']['seen'])} positions come up, and the first hunch is wrong in {pm(ladder('opening', 1))} %",
            f"from {pc(first('opening', 50))} % wrong decisions after 50 games to {pc(ladder('opening', 1))} %", f"With 10 simulations it is wrong in {pc(ladder('opening', 10))} % and the tree of chapter 33 with its random games in {pc(r['chance']['10'])} %",
            f"With 100 it is {pc(ladder('opening', 100))} % against {pc(r['chance']['100'])} %", f"come down to {pc(r['blank']['100'])} %", f"almost gone, {pc(ladder('opening', 300))} % against {pc(r['chance']['300'])} %"]
    ends = lambda group, n, who, way="rules": [x[way][str(n)][who] for x in r[group]["worst"]]
    lost = [sum(x[0] < 0 for x in ends("opening", n, 1)) for n in (1, 25)]
    assert lost == [2, 2] and all(x[0] < 0 for n in (1, 25) for x in ends("plain", n, 1)) and all(x[0] == 0 for g in ("plain", "opening") for n in (1, 25) for x in ends(g, n, 0))
    want += [f"a single mistake in the {next(x[2] for x in ends('opening', 1, 1) if x[:2] == [-1, 1])} positions"]
    want += [f"| {n} | " + " | ".join(pm(ladder(g, k)) for k in (1, 10, 100)) + " |" for n, g in ((25, "opening"), (5, "five"), (1, "none"))] + ["| nothing learned | " + " | ".join(pc(r["blank"][k]) for k in ("1", "10", "100")) + " |"]
    want += [f"After 500 games the learners with 25 simulations were wrong in {pc(first('opening', 500))} %"]
    assert 500 * 25 < 3000 * 5 and round(np.mean(ladder("five", 1)) / np.mean(ladder("opening", 1))) == 3
    for title, group, way in (("learned and thinks with the rules", "opening", "rules"), ("learned and thinks in imagination", "muzero", "imagined"), ("learned in imagination, thinks with the rules", "muzero", "rules")):
        want.append(f"| {title} | " + " | ".join(pm(ladder(group, k, way)) for k in (1, 10, 30, 100)) + " |")
    worse, better = (np.subtract(ladder("muzero", a, "imagined"), ladder("muzero", b, "imagined")) for a, b in ((100, 10), (1, 10)))
    want += [f"After 50 games it was wrong in {pc(first('muzero', 50))} %", f"Ten simulations correct {100 * better.mean():.0f} points, and 100 are worse than 10 again, by {pm(worse)} points and in all five learners"]
    assert (worse > 0).all()
    c = r["corner"]
    want += [f"gives the centre a prior of {100 * c['imagined']['4'][0]:.0f} %", f"The bottom middle gets {100 * c['imagined']['7'][0]:.0f} %", f"{c['imagined']['7'][1]} visits have gone to the bottom middle", f"is worth {minus(c['imagined value'])} for X",
             f"it says {minus(c['value of the board'])} for X", f"the centre gets {c['rules']['4'][1]} visits", f"wrong in {pc(r['taught']['ladder']['1'])} % by the first hunch and in {pc(r['taught']['ladder']['10'])} % with 10 imagined simulations"]
    inner, taught = r["muzero"]["inside"], r["taught"]["inside"]
    deep = lambda k, key="wrong": pc([x["depth"][k][key] for x in inner])
    read = lambda name, k: pc([x["read"][name][k][0] for x in inner])
    tail = [minus(np.mean([x["ends"][k] for x in inner])) for k in range(4)]
    want += [f"the same {inner[0]['boards']} boards", f"its hunch is wrong in {deep(0)} %. If the last move is imagined it is {deep(1)} %, and with four imagined moves {deep(4)} %", f"right for {read('trained', 3)} % of the cells", f"random weights reach {read('untrained', 3)} %",
             f"after one move, {read('trained', 1)} % against {read('untrained', 1)} %, and easier after five, {read('trained', 5)} % against {read('untrained', 5)} %", f"keeps {pc(taught['read']['trained'][3][0])} % after three moves", f"The network says {tail[0]} on average",
             f"{tail[1]}, {tail[2]} and {tail[3]}", f"it gives {deep(4, 'taken')} % of its prior after four imagined moves"]
    want += [f"$N = {r['price'][p]}$ for $p = {p}$" for p in ("0.1", "0.05", "0.02")]
    missing = [w for w in want if w not in chapter]
    check("correctness", "text", not missing, f"{len(want)} passages, not in the text: {missing}")


def finish():
    if not smoke:                                                # the smoke run has other numbers
        text()
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1, default=lambda x: x.item()) + "\n")
    if "--text" not in sys.argv:
        print(json.dumps({k: x for k, x in results.items() if k not in ("checks", "film")}, default=lambda x: x.item()))
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


if __name__ == "__main__":
    if "--text" in sys.argv:
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] != "36-text"]
        finish()
    main()
