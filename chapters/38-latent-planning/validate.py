"""Checks of chapter 38.   python validate.py [--smoke | --text]     --text repeats only the comparison of the text with the stored results

correctness  must pass; compared with answers that scratch.py did not produce
  promises   the best promise after each first move against trying every series of moves
  row        where the robot in the row of rooms ends, against a table made by hand, and the value of room 3 by formula
  tomorrow   the robot that waits forever: promises and loss by hand; it loses more than the limit with 1 - gamma^H allows
  limit      halls in which the loss reaches the limit for plans of 2 to 8 moves; random worlds, in which it is never above it; the smaller limit holds
             for robots that make all moves of a plan
  planner    plan() on a task with one number, whose best move follows from Riccati's equation, and is 0 without the value
  loss       latent_loss against plain loops over robots, rows and steps, with softmax and networks written out; the policy loss reaches policy and Q only
  solutions  the printed solutions pass exercise.py, and the weights 0.119 and 0.881 by formula
  grid       the value of the pendulum near the top against Riccati's equation (scipy), and at the bottom against the return of a robot that follows it
  same as before   the robots of chapter 34, run again, give the returns that are stored there
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before the full run, after pilots with other seeds. P1, P2, P5 and P6 had been seen there and are confirmations.
             For P3 and P4 there were pilots with a coarser grid and the plain sums of rewards. P8 follows from two separate pilots with five robots. P7 was
             written before its pilot was read, which did not clearly support it. P9 is new. With ten robots and the scatter of the pilots (110 for the
             planner after 8 runs) differences of about 140 can be seen between two groups
  P1         random worlds, plans of one move: more than half of the value is lost without a value at the end, less than 5 % with one that is wrong by a tenth
             of its range. The run was made twice with the same seeds. For the second one the computing times on the way and the last positions of the rod were
             stored too, and the text was compared. The predictions and their limits stayed as they were
  P2         pendulum, discounted sums: with the right value plans of every length come within 10 of the best value; plans of 5 moves without it lose more than 40
  P3         with a value that is wrong by up to 30 every length stays within 20 of the best
  P4         with 60 % of the gravity in the model plans of 20 moves lose more than 60, and 5 moves with the right value lose less than 20 for every gravity
  P5         learned networks: plans of 5 moves are more than 500 points better than the policy of the same networks
  P6         on these networks plans of 5 moves are better than plans of 1 by more than two standard errors
  P7         and plans of 20 moves are worse than plans of 5 by more than two standard errors, because the errors of the model grow
  P8         SAC needs at least twice as many real moves as the latent planner until the average return is above -500
  P9         if the gravity of the world changes by a fifth after learning, SAC loses less than both planners, since it follows no model that is wrong now
"""
import itertools
import json
import math
import runpy
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
GAMMA = 0.97
WORLDS, ROBOTS, RUNS, LONG, SAC_MOVES, PHYSICS, SEEDS = (20, 2, 1, 1, 400, 1, 1) if smoke else (300, 10, 10, 32, 8000, 5, 10)
results = {"checks": []}
m34 = s.models


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"38-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


mean_se = lambda x: [float(np.mean(x)), float(np.std(x, ddof=1) / len(x) ** 0.5)] if len(x) > 1 else [float(np.mean(x)), 0.0]


# ================================================================ tables
def loss_of_planning(new, reward, truth, guess, length, gamma):
    """How much less than the best the planner gets from each state, if it plans again after every move."""
    q = s.promises(new, reward, guess, length, gamma)
    return truth - s.worth(new, reward, q.argmax(1), gamma)


def random_world(rng, states=12, actions=3):
    return rng.integers(states, size=(states, actions)), rng.random((states, actions))


def by_enumeration(new, reward, value, length, gamma):
    """The same as promises(), by trying every series of moves."""
    n, k = reward.shape
    best = np.full((n, k), -np.inf)
    for first in range(n):
        for plan in itertools.product(range(k), repeat=length):
            state, total = first, 0.0
            for t, a in enumerate(plan):
                total += gamma ** t * reward[state, a]
                state = new[state, a]
            best[first, plan[0]] = max(best[first, plan[0]], total + gamma ** length * value[state])
    return best


# ---------------------------------------------------------------- the robot that will go tomorrow
def postponer(cost, error, gamma):
    """States: hall, behind the door, further on. Only in the hall is there a choice, to wait, which costs something, or to go. The best value is 0 everywhere."""
    new = np.array([[0, 1], [2, 2], [2, 2]])
    reward = np.array([[-cost, 0], [0, 0], [0, 0.0]])
    return new, reward, np.zeros(3), np.array([0, error, -error])


# ================================================================ the pendulum with the true physics or a wrong one
def heavy(factor):
    """The physics with another gravity."""
    def model(state, torque):
        spin = np.clip(state[..., 1:] + 0.05 * (15 * factor * np.sin(state[..., :1]) + 3 * np.clip(torque, -2, 2)), -8, 8)
        return np.concatenate([state[..., :1] + 0.05 * spin, spin], -1)
    return model


def drive(model, value, length, seed, moves=200):
    """Like drive() of chapter 34 with the same search, but with a value at the end of each plan. The world is always the true pendulum.
    Returns the sum of all rewards, the discounted sum, which is what the plans are made for, and how far from the top the rod is in the last 30 moves, in degrees."""
    rng, state, plan, paid, away = np.random.default_rng(seed), m34["HANGING"], np.zeros((length, 1)), np.zeros(2), []
    for t in range(moves):
        score = lambda plans: s.imagine_on(model, m34["pendulum_reward"], value, state, plans, GAMMA)
        plan = m34["cem"](score, length, 1, 2, rng, start=plan)
        paid += float(m34["pendulum_reward"](state[None], plan[:1])[0]) * np.array([1, GAMMA ** t])
        state = m34["pendulum"](state[None], plan[:1])[0]
        away.append(np.degrees(abs(m34["wrap"](state[0]))))
        plan = np.concatenate([plan[1:], np.zeros((1, 1))])
    return [*paid.tolist(), float(np.mean(away[-30:]))]


nothing = lambda states: np.zeros(len(states))


def waves(grid, seed, size):
    """The right value plus a smooth error of the given largest size."""
    a, b = grid.points.T
    p = np.random.default_rng(seed).uniform(0, 2 * np.pi, 4)
    error = np.sin(2 * a + p[0]) * np.sin(b / 2 + p[1]) + np.sin(a + p[2]) * np.sin(b + p[3])
    wrong = s.Grid(len(grid.angles), len(grid.spins))
    wrong.value = grid.value + size * error / np.abs(error).max()
    return wrong


# ================================================================ checks of the program
def chain(length, cost, error):
    """The postponer for any length of plan: a hall, then rooms 1, 2, ... The error is +error in room length - 1 and -error in room length."""
    n = length + 1
    new = np.minimum(np.arange(n) + 1, n - 1)[:, None].repeat(2, 1)
    new[0] = 0, 1                                                       # wait, go
    reward = np.zeros((n, 2))
    reward[0, 0] = -cost
    guess = np.zeros(n)
    guess[length - 1], guess[length] = error, -error                    # for plans of one move, room 0 is the hall itself
    return new, reward, np.zeros(n), guess


def carry_out(new, reward, truth, guess, length, gamma):
    """The value of a robot that makes all moves of its plan before it plans again."""
    n = len(new)
    rows, paid, ends = np.eye(n), np.zeros(n), np.zeros(n, int)
    tables = [guess]
    for _ in range(length):
        tables.append((reward + gamma * tables[-1][new]).max(1))
    for state in range(n):
        here_now = state
        for t in range(length):
            a = (reward + gamma * tables[length - 1 - t][new])[here_now].argmax()
            paid[state] += gamma ** t * reward[here_now, a]
            here_now = new[here_now, a]
        ends[state] = here_now
    return np.linalg.solve(rows - gamma ** length * rows[ends], paid)


def table_checks():
    rng, worst = np.random.default_rng(1), 0.0
    for length in (1, 2, 3, 4):
        new, reward = random_world(rng, 6, 3)
        value = rng.normal(size=6)
        worst = max(worst, np.abs(s.promises(new, reward, value, length, 0.9) - by_enumeration(new, reward, value, length, 0.9)).max())
    check("correctness", "promises", worst < 1e-12, f"plans of 1 to 4 moves against all series of moves, largest difference {worst:.0e}")

    new, reward = s.row()
    truth, ends = s.solve(new, reward, 0.9), []
    drive_row = lambda guess, length: walk(new, s.promises(new, reward, guess, length, 0.9), 3)
    for length in range(1, 13):
        ends.append(drive_row(np.zeros(14), length))
    by_hand = [3, 3] + [0] * 6 + [12] * 4                                    # nothing in sight, the small socket, the charger
    ok = ends == by_hand and drive_row(truth, 1) == 12 and abs(truth[3] - 0.9 ** 8 * 10) < 1e-9
    check("correctness", "row", ok, f"ends in room {ends} with plans of 1 to 12 moves, in room {drive_row(truth, 1)} with one move and the value; room 3 is worth {truth[3]:.3f}")

    new, reward, truth, guess = postponer(1.5, 1, 0.9)
    q, lost = s.promises(new, reward, guess, 2, 0.9)[0], loss_of_planning(new, reward, truth, guess, 2, 0.9)[0]
    whole = -carry_out(new, reward, truth, guess, 2, 0.9)[0]
    results["tomorrow"] = [float(q[1]), float(q[0]), float(lost), 2 * 0.81 / 0.1, 2 * 0.81 / 0.19, float(whole)]
    ok = np.allclose([q[1], q[0], lost], [-0.81, -0.69, 15]) and 2 * 0.81 / 0.19 < lost < 16.2
    check("correctness", "tomorrow", ok, f"go promises {q[1]:.2f}, wait {q[0]:.2f}, lost {lost:.2f}, limits {2 * 0.81 / 0.1:.2f} and {2 * 0.81 / 0.19:.2f}; {whole:.2f} lost if both moves are made")

    share = [loss_of_planning(*(c := chain(H, 0.9999 * 2 * 0.9 ** H, 1.0)), H, 0.9)[0] / (20 * 0.9 ** H) for H in range(2, 9)]
    small, large, open_loop = 0.0, 0.0, 0.0
    rng = np.random.default_rng(2)
    for _ in range(WORLDS):
        new, reward = random_world(rng)
        truth = s.solve(new, reward, 0.9)
        for H in (1, 2, 3, 5, 8):
            error = float(rng.choice([0.1, 1, 5]))
            guess = truth + error * rng.uniform(-1, 1, len(truth))
            loss = loss_of_planning(new, reward, truth, guess, H, 0.9)
            small, large = min(small, loss.min()), max(large, loss.max() / (2 * 0.9 ** H * error / 0.1))
            open_loop = max(open_loop, (truth - carry_out(new, reward, truth, guess, H, 0.9)).max() / (2 * 0.9 ** H * error / (1 - 0.9 ** H)))
    results["limit"] = {"chains": [float(x) for x in share], "random": large, "all moves": open_loop}
    ok = min(share) > 0.999 and max(share) <= 1 and small > -1e-9 and large <= 1 and open_loop <= 1
    check("correctness", "limit", ok, f"halls reach {min(share):.4f} to {max(share):.4f} of the limit with plans of 2 to 8 moves; in {WORLDS} random worlds at most {large:.2f}; "
          f"with the smaller limit for robots that make all moves {open_loop:.2f}")


def walk(new, q, state):
    """The room in which the robot ends. With equal promises it prefers to stay, then right."""
    for _ in range(40):
        if state in (0, 12):
            break
        state = new[state, max((1, 2, 0), key=lambda a: round(q[state, a], 9))]
    return int(state)


class Known:
    """A model for plan() whose best plan can be computed: z moves by a, and z*z + a*a is paid. The value at the end is P z*z."""
    robots = 3

    def __init__(self, P):
        self.P = P

    encode = staticmethod(lambda x: x)
    next = staticmethod(lambda z, a: z + a)
    reward = staticmethod(lambda z, a: -(z ** 2 + a ** 2)[..., 0])
    policy = staticmethod(lambda z: torch.zeros_like(z))

    def values(self, z, a):
        return torch.stack([-self.P * z[..., 0] ** 2] * 2)


def network_checks():
    # ---------------------------------------- the planner, on a task with a known best move
    P = 1.0
    for _ in range(200):
        P = 1 + 0.9 * P - (0.9 * P) ** 2 / (1 + 0.9 * P)                    # Riccati's equation for one number
    gain = 0.9 * P / (1 + 0.9 * P)
    torch.manual_seed(0)
    x = torch.tensor([0.2, -0.5, 0.8])[:, None, None]
    with_value = torch.stack([s.plan(Known(P), x, torch.zeros(3, 1, 1), 0.9, rounds=6, count=2000, sharp=50.0)[:, 0, 0] for _ in range(5)]).mean(0) / x[:, 0, 0]
    without = torch.stack([s.plan(Known(P), x, torch.zeros(3, 1, 1), 0.9, use_value=False, rounds=6, count=2000, sharp=50.0)[:, 0, 0] for _ in range(5)]).mean(0) / x[:, 0, 0]
    far = max(float((with_value + gain).abs().max()), float(without.abs().max()))
    check("correctness", "planner", far < 0.05, f"one move ahead: {[round(float(v), 3) for v in with_value]} times the state with the value, exact {-gain:.3f}; without it {[round(float(v), 3) for v in without]}, exact 0")

    # ---------------------------------------- the loss, again with plain loops for one robot at a time
    torch.manual_seed(1)
    model, slow = s.Latent(2, size=16, width=8).double(), s.Latent(2, size=16, width=8).double()
    x, a, r = torch.rand(2, 5, 4, 3).double(), torch.rand(2, 5, 3, 1).double(), torch.rand(2, 5, 3).double()
    loss, inside, weight = s.latent_loss(model, slow, x, a, r, 0.9)
    numbers = lambda net, robot: [(m.W[robot], m.b[robot, 0]) for m in net if hasattr(m, "W")]

    def run(net, robot, v):                                                 # one input at a time
        parts = numbers(net, robot)
        for i, (w, b) in enumerate(parts):
            v = v @ w + b
            v = torch.nn.functional.silu(v) if i < len(parts) - 1 else v
        return v

    def groups(v):
        out = []
        for i in range(0, len(v), 8):
            e = torch.exp(v[i:i + 8])
            out.append(e / e.sum())
        return torch.cat(out)

    total = 0.0
    for robot in range(2):
        for row in range(5):
            z = groups(run(model.look, robot, x[robot, row, 0]))
            for t in range(3):
                both = torch.cat([z, a[robot, row, t]])
                real = groups(run(slow.look, robot, x[robot, row, t + 1]))
                fresh = groups(run(model.look, robot, x[robot, row, t + 1]))
                after = torch.cat([real, torch.tanh(run(model.act, robot, fresh))])
                target = r[robot, row, t] + 0.9 * min(run(q, robot, after)[0] for q in slow.q)
                z = groups(run(model.step, robot, both))
                part = (run(model.pay, robot, both)[0] - r[robot, row, t]) ** 2 + sum((run(q, robot, both)[0] - target) ** 2 for q in model.q) + 20 * ((z - real) ** 2).sum()
                total += 0.5 ** t * part / 10 / 3
    total, loss = total.detach(), loss.detach()
    apart = abs(float(total - loss))
    s.policy_loss(model, inside, weight).backward()
    only_policy = all((p.grad is not None) == name.startswith(("act", "q")) for name, p in model.named_parameters())
    check("correctness", "loss", apart < 1e-12 and only_policy, f"{float(loss):.6f}, with plain loops {float(total):.6f}, difference {apart:.0e}")
    w = solutions.weigh([-2001, -1999], 1)
    check("correctness", "solutions", not exercise.grade(solutions) and abs(w[0] - 1 / (1 + math.e ** 2)) < 1e-9, f"problems found: {exercise.grade(solutions)}")


def grid_checks():
    """The value on the grid against Riccati's equation near the top, and against what a robot that follows it really gets."""
    grid = s.best_value(m34["pendulum"], GAMMA, torques=17)
    A, B = np.array([[1 + 0.05 * 0.75, 0.05], [0.75, 1]]), np.array([[0.05 * 0.15], [0.15]])
    P = solve_discrete_are(A * GAMMA ** 0.5, B * GAMMA ** 0.5, np.diag([1, 0.1]), np.array([[0.001]]))
    near = np.array([[0.1, 0], [0.05, 0], [0, 0.3], [0.1, -0.3], [-0.2, 0.7]])
    exact = -np.einsum("si,ij,sj->s", near, P, near)
    results["top"] = {"exact": exact.tolist(), "grid": grid(near).tolist()}
    state, got = m34["HANGING"][None], 0.0
    choices = np.linspace(-2, 2, 201)[:, None]
    for t in range(400):
        q = m34["pendulum_reward"](state.repeat(201, 0), choices) + GAMMA * grid(m34["pendulum"](state.repeat(201, 0), choices))
        a = choices[[q.argmax()]]
        got += GAMMA ** t * float(m34["pendulum_reward"](state, a)[0])
        state = m34["pendulum"](state, a)
    says = float(grid(m34["HANGING"][None])[0])
    results["hanging"] = [says, got]
    off = np.abs(grid(near) - exact).max()
    check("correctness", "grid", off < 0.25 and abs(says - got) < 2, f"near the top at most {off:.2f} from Riccati's equation (values {exact.min():.1f} to {exact.max():.1f}); hanging is worth {says:.1f} on the grid, and a robot that follows the grid gets {got:.1f}")
    return grid


# ================================================================ experiments
LENGTHS = (1, 5, 20) if smoke else (1, 2, 3, 5, 10, 20)
GRAVITY = (0.6, 1.0) if smoke else (0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4)                         # in the model, the world has 1
ERRORS = (10, 30, 60)                                                 # largest error of the value of the pendulum, which goes from 0 to -185
CHANGED = (0.8, 1.0, 1.2) if smoke else (0.8, 0.9, 1.0, 1.1, 1.2)                                   # in the world, after learning with 1


def random_worlds():
    """The loss in worlds with 20 states and few rewards, as a share of what is possible."""
    out, rng = {}, np.random.default_rng(3)
    lengths = (1, 2, 3, 5, 8, 12)
    for _ in range(WORLDS):
        new = rng.integers(20, size=(20, 3))
        reward = 10 * rng.random((20, 3)) * (rng.random((20, 3)) < 0.1)
        truth = s.solve(new, reward, 0.9)
        if truth.max() < 1e-9:
            continue
        middle, half, sign = (truth.max() + truth.min()) / 2, (truth.max() - truth.min()) / 2, rng.choice([-1, 1], 20)
        guesses = {"nothing": np.full(20, middle)} | {f"{k}": truth + k * half * sign for k in (0.1, 0.3, 1.0)}
        for name, guess in guesses.items():
            for H in lengths:
                error = half if name == "nothing" else float(name) * half
                loss = loss_of_planning(new, reward, truth, guess, H, 0.9)
                out.setdefault(name, {}).setdefault(H, []).append([loss.mean() / truth.mean(), loss.max() / (20 * 0.9 ** H * error)])
    return {name: {H: mean_se(np.array(v)[:, 0]) + [float(np.array(v)[:, 1].max())] for H, v in d.items()} for name, d in out.items()}


def swing_job(job):
    """One run of a planner with physics. job = (name, value at the end, gravity in the model, length, seed)"""
    torch.set_num_threads(1)
    name, value, gravity, length, seed = job
    return name, length, gravity, drive(heavy(gravity), value or nothing, length, seed)


def value_job(gravity):
    return gravity, s.best_value(heavy(gravity), GAMMA, angles=121, spins=81)


def in_other_worlds(act):
    """act(world) makes a run of every robot and returns the rewards added up. The robots learned with the gravity 1."""
    return {str(g): act(heavy(g)) for g in CHANGED}


def learn_job(how):
    """A group of robots that learn side by side: latent planners, the same networks without plans, SAC of chapter 30, planners with the networks of chapter 34."""
    torch.set_num_threads(1)
    return how, {"plan": latent, "policy": latent, "sac": sac_from_hanging, "physics": learned_physics}[how](how)


def latent(how):
    runs = RUNS if how == "plan" else LONG
    out, clock = {"moves": [], "tests": {way: [] for way in (("plan", "policy") if how == "plan" else ("policy",))}, "seconds": 0.0, "clock": []}, [time.process_time()]
    test = lambda model, way, length=5, world=m34["pendulum"]: s.make_run(model, way, length, GAMMA, 0, m34["HANGING"], moves=40 if smoke else 200, world=world)[2].sum(1).tolist()

    def watch(n, model, record):                                            # the tests cost no real moves, change no random numbers and are not timed
        out["seconds"] += time.process_time() - clock[0]
        kept = torch.random.get_rng_state()
        if n % (1 if how == "plan" else 2) == 0:
            out["moves"].append(200 * (n + 1))
            out["clock"].append(out["seconds"])
            for way, curve in out["tests"].items():
                curve.append(test(model, way))
        torch.random.set_rng_state(kept)
        clock[0] = time.process_time()

    model, _ = s.swing(ROBOTS, runs, 38, how=how, gamma=GAMMA, updates=20 if smoke else 200, watcher=watch)
    if how == "plan":
        out["lengths"] = {way: {H: test(model, way, H) for H in LENGTHS} for way in ("plan", "plan without value")}
    out["changed"] = in_other_worlds(lambda world: test(model, how, world=world))
    out["numbers"] = sum(p[0].numel() for p in model.parameters())
    return out


def sac_from_hanging(_):
    """SAC as it is in chapter 30, with the temperature 0.01, the best one there after 4000 moves. Every run starts hanging."""
    m30 = runpy.run_path(str(here / "../30-sac/scratch.py"))
    out, clock = {"moves": [], "tests": {"policy": []}, "seconds": 0.0, "clock": []}, [time.process_time()]

    class Hanging(m30["Pendulums"]):
        def restart(self, which):
            super().restart(which)
            self.angle, self.speed = np.where(which, np.pi, self.angle), np.where(which, 0.0, self.speed)
            self.state = self.see()
            return self.state

    def test(actor, world=m34["pendulum"]):
        state, total = np.tile(m34["HANGING"], (ROBOTS, 1)), np.zeros(ROBOTS)
        for _ in range(200):
            seen = np.stack([np.cos(state[:, 0]), np.sin(state[:, 0]), state[:, 1] / 8], 1).astype(np.float32)
            with torch.no_grad():
                torque = 2 * m30["mean_action"](actor)(torch.from_numpy(seen)[:, None])[:, 0].numpy().astype(float)
            total += m34["pendulum_reward"](state, torque)
            state = world(state, torque)
        return total.tolist()

    def look(t, actor, critics, alpha, memory):
        if t % 400 == 0 and t:
            out["seconds"] += time.process_time() - clock[0]
            out["moves"].append(t)
            out["clock"].append(out["seconds"])
            out["tests"]["policy"].append(test(actor))
            clock[0] = time.process_time()

    torch.manual_seed(38)
    actor = m30["Actor"](ROBOTS, 3, 1)
    m30["sac"](Hanging(ROBOTS, 38), actor, m30["Critic"](2 * ROBOTS, 3, 1), SAC_MOVES + 1, 38, alpha=0.01, first=200, look=look)
    out["changed"] = in_other_worlds(lambda world: test(actor, world))
    return out


def learned_physics(_):
    """The robots of chapter 34 again, with the same seeds. They are given the rule for the reward."""
    out = {"moves": [200 * (n + 1) for n in range(PHYSICS)], "tests": {"plan": []}, "seconds": 0.0, "changed": {str(g): [] for g in CHANGED}}
    clock = np.zeros((ROBOTS, PHYSICS))
    for seed in range(ROBOTS):
        begin = time.process_time()
        record, model = m34["learn_to_swing"](PHYSICS, seed, watch=lambda model, record: clock[seed].__setitem__(len(record) - 2, time.process_time() - begin))
        out["seconds"] += time.process_time() - begin
        out["tests"]["plan"].append([float(m34["total"](run)) for run in record[1:]])
        for g in CHANGED:
            out["changed"][str(g)].append(float(m34["total"](m34["drive"](heavy(g), model, m34["pendulum_reward"], m34["HANGING"], 200, 20, 2, np.random.default_rng(seed)))))
    out["tests"]["plan"], out["clock"] = np.array(out["tests"]["plan"]).T.tolist(), clock.sum(0).tolist()
    return out


def table(rows):
    """{name: {x: [mean, standard error of the sums, mean, standard error of the discounted sums]}}"""
    out = {}
    for name, x, value in rows:
        out.setdefault(name, {}).setdefault(str(x), []).append(value)
    return {name: {x: mean_se(np.array(v)[:, 0]) + mean_se(np.array(v)[:, 1]) for x, v in d.items()} for name, d in out.items()}


def first(group, way, middle=np.mean, level=-500):
    """Real moves and computing seconds of the whole group until its mean or median is above the level, or None."""
    return next(([m, c] for m, c, t in zip(group["moves"], group["clock"], group["tests"][way]) if middle(t) > level), None)


def wanted(r):
    """What the text has to say, from the results. Numbers that do not depend on the size of the run are checked in the smoke test too."""
    n = lambda x, digits=0: f"{x:.{digits}f}".replace("-", "−")
    ends, limit = r["hanging"], r["tomorrow"]
    want = {
        "grid": f"A pendulum that hangs still is worth {n(ends[0], 1)}, and a robot that follows this value without any plan gets {n(ends[1], 1)}",
        "tomorrow": f"In the end it has paid $1.5 / (1 - 0.9) = {limit[2]:.0f}$",
        "limit": f"allows $2 \\cdot 0.81 / 0.1 = {limit[3]:.1f}$. The formula of the paper allows $2 \\cdot 0.81 / 0.19 = {limit[4]:.2f}$",
        "weights": f"the second one gets $e^{{-1}} / (e^{{-3}} + e^{{-1}}) = {math.exp(-1) / (math.exp(-3) + math.exp(-1)):.2f}$",
        "numbers": f"{r['learn']['plan']['numbers']:,} numbers for each robot".replace(",", "&nbsp;"),
        "socket": f"$0.9^2 \\cdot 2 = {0.81 * 2:.2f}$ from room 3",
        "charger": f"$0.9^8 \\cdot 10 = {0.9 ** 8 * 10:.2f}$",
    }
    old = {name: json.loads((here / f"../{name}/results.json").read_text()) for name in ("32-dyna", "33-search", "34-models", "35-ensembles", "36-muzero", "37-dreams")}
    way, wrong, slides, dreams = old["32-dyna"]["to short way"], old["33-search"]["wrong"]["drop game"], old["35-ensembles"]["stairs"]["20 slides, 500 steps"], old["37-dreams"]["groups"]
    judge = lambda who, how: 100 * np.mean(old["36-muzero"][who]["ladder"][how]["100"])
    runs35 = {k: np.mean(v) for k, v in old["35-ensembles"]["swings"].items()}
    assert runs35["five, spread"] < runs35["one"] and old["35-ensembles"]["pole late"]["5, true physics"][0] < old["35-ensembles"]["pole late"]["0"][0]       # "worse on the pendulum", "nothing on the pole"
    want |= {
        "ch 32": f"in a maze {way['50']['after first']:.0f} instead of {way['0']['after first']:.0f} real moves",
        "ch 33": f"{100 * wrong['tell']['1000'][0]:.1f} % wrong decisions instead of {100 * wrong['flat']['1000'][0]:.1f} % with random games alone",
        "ch 34": f"as good as with the true physics, {n(old['34-models']['curves']['plain'][4][0])} |",
        "ch 35": f"cost {slides['five, spread'][0]:.1f} instead of {slides['one'][0]:.1f} for a slide",
        "ch 36": f"tic-tac-toe, {judge('opening', 'rules'):.1f} % wrong decisions with 100 simulations",
        "ch 36, MuZero": f"{judge('muzero', 'imagined'):.1f} % wrong after the same 3000 games",
        "ch 36, time": "about four times as long as with the rules" if 3.5 < np.mean(old["36-muzero"]["muzero"]["seconds"]) / np.mean(old["36-muzero"]["opening"]["seconds"]) < 4.5 else "time?",
        "ch 37": f"{np.mean(dreams['dreams']['final']):.2f} of 3 balls after 650 runs. Without a model 16&nbsp;000 runs for 2.45",
        "ch 37, time": f"{dreams['dreams']['seconds'] / 60:.0f} minutes of computing, against {dreams['alone']['seconds'] / 60:.0f} for the learner without a model",
    }
    if smoke:
        return want

    w, sw, gr, learn, away = r["worlds"], r["swing"], r["gravity"], r["learn"], r["away"]
    share = lambda name, H: 100 * w[name][str(H)][0]
    lost = lambda part, name, x: ends[0] - part[name][str(x)][2]
    end = lambda how, way: mean_se(learn[how]["tests"][way][-1])
    diff = lambda a, b, digits=0: "{} ± {}".format(*(n(x, digits) for x in mean_se(np.array(a) - np.array(b))))
    plus = lambda v: "{}&nbsp;±&nbsp;{}".format(*(n(x) for x in mean_se(v)))
    final, L = learn["plan"]["tests"]["plan"][-1], learn["plan"]["lengths"]
    L = {k: {str(H): v for H, v in d.items()} for k, d in L.items()}
    at1600 = learn["plan"]["tests"]["plan"][learn["plan"]["moves"].index(1600)]
    beside = sorted(away["wrong 30, 3 moves, gravity 1.0"])
    per, moved = lambda how: r["need"][how][1] / ROBOTS, lambda how: r["need, median"][how][0]
    changed = lambda how: learn[how]["changed"]
    worse = lambda how: " ± ".join(n(abs(x)) for x in mean_se(r["knows"]["1.2"] - np.array(changed(how)["1.2"])))
    ordered = sorted(final, reverse=True)
    want |= {
        "one move": f"Without a value plans of one move lose {share('nothing', 1):.0f} % of what was possible. With a value that is wrong by 10 % it is {share('0.1', 1):.1f} %",
        "eight moves": "With 8 moves the average loss is below 1 %" if max(share(name, 8) for name in w) < 1 else "eight?",
        "worst": f"the loss was {100 * max(v[2] for d in w.values() for v in d.values()):.1f} % of what",
        "without": f"Without a value 5 moves give {n(sw['nothing']['5'][2], 1)}, and the robot never gets up",
        "one move is enough": f"One move already gives {n(sw['right']['1'][2], 1)}",
        "plain sums": f"5 moves give {n(round(sw['nothing']['5'][0], -1))} without the value and {n(sw['right']['5'][0])} with it, and 20 moves without a value {n(sw['nothing']['20'][0])}",
        "twenty": f"{n(sw['right']['20'][2], 1)} against {n(sw['right']['5'][2], 1)}",
        "waves": f"Plans of 3 moves lose {lost(sw, 'wrong 30', 3):.0f} on average",
        "waves, long": "Plans of 10 and 20 moves lose about 10" if all(9 < lost(sw, "wrong 30", H) < 11 for H in (10, 20)) else "long?",
        "beside": f"Three of the ten robots push against the rod near the bottom until the end, and the others come to rest {beside[0]:.0f}° to {beside[6]:.0f}° beside the top" if beside[7] > 150 else "beside?",
        "stuck": f"the rod stops {180 - np.mean(away['20 moves, 20 moves, gravity 0.6']):.0f}° from the bottom",
        "loss with gravity": f"The loss is {lost(gr, '20 moves', 0.6):.0f}",
        "right value": "lose less than 6 for every gravity" if max(ends[0] - v[2] for v in gr["5 moves, right value"].values()) < 6 else "right value?",
        "own value": "the loss is still below 9" if max(ends[0] - v[2] for v in gr["5 moves, own value"].values()) < 9 else "own value?",
        "1600": f"After 1600 real moves the average is {n(np.mean(at1600))}, and nine of the ten robots are above −500" if sum(x > -500 for x in at1600) == 9 else "1600?",
        "at the end": f"eight are between {n(ordered[0])} and {n(ordered[7])}, one is at {n(ordered[8])}, and one is at {n(ordered[9])}",
        "lost again": f"had already reached {n(max(np.array(learn['plan']['tests']['plan'])[:, int(np.argmin(final))]))} and lost it again",
        "average": f"It pulls the average down to {n(np.mean(final))}",
        "policy": f"gets only {n(end('plan', 'policy')[0])} when it acts alone, {diff(final, learn['plan']['tests']['policy'][-1])} worse",
        "never planned": "After 6600 moves three of its ten robots could swing up" if sum(x > -500 for x in learn["policy"]["tests"]["policy"][-1]) == 3 else "never?",
        "no value": f"they get {n(np.mean(L['plan without value']['5']))}, a loss of {diff(L['plan']['5'], L['plan without value']['5'])}",
        "no value, 20": f"even 20 moves bring only {n(np.mean(L['plan without value']['20']))}",
        "lengths": f"The differences are {diff(L['plan']['5'], L['plan']['1'])} and {diff(L['plan']['5'], L['plan']['20'])}",
        "row SAC": f"| SAC | {r['need']['sac'][0]} | {per('sac'):.0f} s | {plus(learn['sac']['tests']['policy'][-1])} after 8000 | {plus(changed('sac')['0.8'])} | {plus(changed('sac')['1.2'])} |",
        "row policy": f"| latent, no plans | not in 6600 | – | {plus(learn['policy']['tests']['policy'][-1])} after 6600 | {plus(changed('policy')['0.8'])} | {plus(changed('policy')['1.2'])} |",
        "row planner": f"| latent planner | {r['need']['plan'][0]} | {per('plan'):.0f} s | {plus(final)} after 2200 | {plus(changed('plan')['0.8'])} | {plus(changed('plan')['1.2'])} |",
        "row physics": f"| learned physics | {r['need']['physics'][0]} | {per('physics'):.0f} s | {plus(learn['physics']['tests']['plan'][-1])} after 1000 | {plus(changed('physics')['0.8'])} | {plus(changed('physics')['1.2'])} |",
        "real time": f"4800 moves are {4800 * 0.05:.0f} seconds, 1600 are {1600 * 0.05:.0f} and 400 are {400 * 0.05:.0f}",
        "median": f"it is {moved('physics')} and {moved('plan')} moves against {moved('sac')}",
        "knows": f"A planner that knows the new physics gets {n(r['knows']['0.8'])}",
        "knows more": f"With more gravity it gets {n(r['knows']['1.2'])}. SAC loses {worse('sac')} against it, the learned physics {worse('physics')}, the latent planner {worse('plan')}",
    }
    return want


def finish():
    """Compare the text with the results, store everything, and leave with 1 if a check of correctness failed."""
    text = (here / "index.qmd").read_text().replace("&nbsp;", " ")
    want = wanted(json.loads(json.dumps(results)))        # as read from the file, where the keys are text
    lost = [f"{k}: {v}" for k, v in want.items() if v.replace("&nbsp;", " ") not in text]
    results["checks"] = [c for c in results["checks"] if c["id"] != "38-text"]
    check("correctness", "text", not lost, f"{len(want)} passages, not in the text: {lost}")
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    if any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]):
        sys.exit(1)


if __name__ == "__main__" and "--text" in sys.argv:
    results = json.loads((here / "results.json").read_text())
    finish()

elif __name__ == "__main__":
    begun, pool = time.time(), Pool(2)                                     # the pool sleeps until the checks are done, then this process only waits
    table_checks()
    network_checks()
    grid = grid_checks()
    small = s.Grid(121, 81)
    (here / "data").mkdir(exist_ok=True)
    (here / "data/value.json").write_text(json.dumps({"angles": 121, "spins": 81, "gamma": GAMMA, "value": grid(small.points).round(1).tolist()}))
    results["worlds"] = random_worlds()
    for name, row in results["worlds"].items():
        print("     ", name, {H: [round(x, 3) for x in v] for H, v in row.items()}, flush=True)

    own = dict(pool.map(value_job, GRAVITY))
    kinds = {"nothing": lambda seed: None, "right": lambda seed: grid} | {f"wrong {e}": (lambda seed, e=e: waves(grid, seed, e)) for e in ERRORS}
    jobs = [(name, make(seed), 1.0, H, seed) for name, make in kinds.items() for H in LENGTHS for seed in range(SEEDS)]
    done = pool.map(swing_job, jobs, chunksize=1)
    results["swing"] = table((name, H, paid) for name, H, _, paid in done)
    jobs = [job for g in GRAVITY for seed in range(SEEDS) for job in (("20 moves", None, g, 20, seed), ("5 moves, right value", grid, g, 5, seed), ("5 moves, own value", own[g], g, 5, seed), ("1 move, right value", grid, g, 1, seed))]
    more = pool.map(swing_job, jobs, chunksize=1)
    results["gravity"] = table((name, g, paid) for name, _, g, paid in more)
    results["away"] = {}                                                   # degrees from the top at the end of each run
    for name, H, g, paid in done + more:
        results["away"].setdefault(f"{name}, {H} moves, gravity {g}", []).append(paid[2])
    for part in ("swing", "gravity"):
        for name, row in results[part].items():
            print("     ", part, name, {x: [round(y, 1) for y in v] for x, v in row.items()}, flush=True)

    learn = {}
    for how, out in pool.imap_unordered(learn_job, ["plan", "policy", "physics", "sac"]):
        learn[how] = out
        print(f"      {how}: {out['seconds']:.0f} s", {way: [(m, round(np.mean(t))) for m, t in zip(out["moves"], curve)] for way, curve in out["tests"].items()}, "changed", {g: round(np.mean(v)) for g, v in out["changed"].items()}, flush=True)
    print("      lengths", {way: {H: [round(np.mean(v)), [round(x) for x in v]] for H, v in d.items()} for way, d in learn["plan"]["lengths"].items()}, flush=True)
    results["learn"] = learn
    results["knows"] = {str(g): float(np.mean([m34["total"](m34["drive"](heavy(g), heavy(g), m34["pendulum_reward"], m34["HANGING"], 200, 20, 2, np.random.default_rng(i))) for i in range(SEEDS)])) for g in CHANGED}
    pool.close()

    stored = json.loads((here / "../34-models/results.json").read_text())["all"]["plain"]
    again = np.array(learn["physics"]["tests"]["plan"]).T                   # (robots, runs)
    apart = max(abs(a - b) for x, y in zip(again, stored) for a, b in zip(x, y[1:]))                 # the first stored return is the one of the random run
    check("correctness", "same as before", apart < 1e-6, f"the robots of chapter 34, run again: largest difference to its stored returns {apart:.0e}")

    # ---------------------------------------- predictions
    P = lambda name, ok, detail: check("prediction", name, ok, detail)
    w, sw, gr, L = results["worlds"], results["swing"], results["gravity"], learn["plan"]["lengths"]
    last = lambda how, way: np.array(learn[how]["tests"][way][-1])
    P("P1", w["nothing"][1][0] > 0.5 and w["0.1"][1][0] < 0.05, f"one move loses {100 * w['nothing'][1][0]:.1f} % without a value and {100 * w['0.1'][1][0]:.1f} % with one that is wrong by a tenth")
    best, longest = results["hanging"][0], str(LENGTHS[-1])
    P("P2", all(best - v[2] < 10 for v in sw["right"].values()) and best - sw["nothing"]["5"][2] > 40, f"discounted, best {best:.1f}: with the value {[round(v[2], 1) for v in sw['right'].values()]}, without {[round(v[2], 1) for v in sw['nothing'].values()]}")
    P("P3", all(best - v[2] < 20 for v in sw["wrong 30"].values()), f"value wrong by up to 30: {[round(v[2], 1) for v in sw['wrong 30'].values()]}")
    low = str(GRAVITY[0])
    P("P4", gr["20 moves"][low][2] < best - 60 and all(best - v[2] < 20 for v in gr["5 moves, right value"].values()), f"gravity {low} in the model: 20 moves {gr['20 moves'][low][2]:.1f}; 5 moves and the right value {[round(v[2], 1) for v in gr['5 moves, right value'].values()]}")
    d = mean_se(last("plan", "plan") - last("plan", "policy"))
    P("P5", d[0] > 500, f"plans of 5 moves are {d[0]:.0f} +- {d[1]:.0f} better than the policy of the same networks")
    d = mean_se(np.array(L["plan"][5]) - np.array(L["plan"][1]))
    P("P6", d[0] > 2 * d[1], f"5 moves better than 1 on the same networks by {d[0]:.0f} +- {d[1]:.0f}")
    d = mean_se(np.array(L["plan"][20]) - np.array(L["plan"][5]))
    P("P7", d[0] < -2 * d[1], f"20 moves minus 5 moves {d[0]:.0f} +- {d[1]:.0f}")
    ways = {"plan": "plan", "policy": "policy", "physics": "plan", "sac": "policy"}
    results["need"] = {how: first(learn[how], way) for how, way in ways.items()}
    results["need, median"] = {how: first(learn[how], way, np.median) for how, way in ways.items()}
    need = {how: v and v[0] for how, v in results["need"].items()}
    P("P8", need["plan"] is not None and (need["sac"] or 1e9) >= 2 * need["plan"], f"real moves until the average return is above -500: {need}")
    drop = {how: float(np.mean(learn[how]["changed"]["1.0"]) - np.mean([np.mean(learn[how]["changed"][g]) for g in ("0.8", "1.2")])) for how in learn}
    results["drop"] = drop
    results["heavy"] = {how: mean_se(np.array(learn[how]["changed"]["1.2"]) - np.array(learn[how]["changed"]["1.0"])) for how in learn}
    P("P9", drop["sac"] < drop["plan"] and drop["sac"] < drop["physics"], f"loss if the gravity of the world changes by a fifth, mean of both directions: { {k: round(v) for k, v in drop.items()} }")

    results["minutes"] = (time.time() - begun) / 60
    finish()
    print(f"{results['minutes']:.1f} minutes")
