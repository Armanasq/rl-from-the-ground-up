"""Checks of chapter 28.   python validate.py [--smoke | --text]

correctness  must pass; compared with answers that scratch.py did not produce
  theorem    slopes from the exact critic against numerical derivatives of the exact value, in a world with 2 states and 2 actions, in standard errors
  chain      torch's slope for the knob through a critic with the exact weights, against the formula
  collinear  the slope of a critic from moves without noise against p k (1 + 2 k^2) / (1 + k^2 + k^4), derived by hand, and its value against the exact one
  apart      networks side by side: outputs and slopes of every learner against ordinary networks that are trained alone
  copies     a copy after n steps against 1 - (1 - tau)^n
  memory     every learner gets its own moves, all of them equally often, and the oldest are overwritten
  target     a target computed by hand, for a move that ends the run and one that does not
  returns    exact values of the pendulum against Gymnasium's pendulum, started in the same states
  rail       DDPG finds the best rule of the rail: ten learners, value at least -10.1 (best -10), average k within 0.03 of 0.5
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P7, word for word in predictions.txt, written before the runs
"""
import copy
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
worth, best_gain = s.rail["worth"], s.rail["best_gain"]
LEARNERS, MOVES, EVERY, SEED = (2, 1300, 650, 0) if smoke else (10, 8000, 1000, 100)
VARIANTS = {"full": {}, "no copies": {"tau": 1.0}, "no noise": {"noise": 0.0, "first": 64}, "less noise": {"first": 64},
            "average": {"tau": 1.0}, "fixed actor": {"actor_lr": 0.0}, "fixed actor, no copies": {"actor_lr": 0.0, "tau": 1.0}}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"28-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- one variant on the pendulum, ten learners side by side
def judge(actor, critic, memory):
    """The critic against the truth in 200 states from the memory, for every learner: average error, its size, and how often the slope for the action has the right sign."""
    states = memory.draw(200, np.random.default_rng(28))[0]
    with torch.no_grad():
        action = actor(states).clamp(-0.95, 0.95)
    d = 0.05
    truth = s.true_values(s.Pendulums, actor, states, action)
    slope = s.true_values(s.Pendulums, actor, states, action + d) - s.true_values(s.Pendulums, actor, states, action - d)
    action.requires_grad_()
    said = critic(states, action)
    uphill = torch.autograd.grad(said.sum(), action)[0][..., 0].numpy()
    error = said.detach().numpy() - truth
    return {"return": s.test(s.Pendulums, actor).tolist(), "error": error.mean(1).tolist(), "size": ((error ** 2).mean(1) ** 0.5).tolist(), "sign": (np.sign(uphill) == np.sign(slope)).mean(1).tolist()}


def slope(critic, states, action):
    """The critic's slope for the action."""
    action = action.clone().requires_grad_()
    return torch.autograd.grad(critic(states, action).sum(), action)[0][..., 0]


def climb_on_average():
    """Replaces the loss of the actor: it climbs on a critic that is averaged over the last steps. The targets don't use this average."""
    average = []

    def loss(actor, critic, state):
        average or average.append(copy.deepcopy(critic))
        s.follow(average[0], critic, 0.005)
        return -average[0](state, actor(state)).mean(-1).sum()
    s.ddpg.__globals__["actor_loss"] = loss


def pendulum(job):
    name, seed, weights = job
    torch.set_num_threads(1)
    start, rows, last, plain = time.time(), [], {}, s.ddpg.__globals__["actor_loss"]

    def look(t, actor, critic, memory):
        if t and t % EVERY == 0:
            rows.append(judge(actor, critic, memory))
            states = memory.draw(200, np.random.default_rng(29))[0]
            with torch.no_grad():
                action = actor(states)
            last.update(states=states, action=action, slope=slope(critic, states, action), weights={k: v.clone() for k, v in actor.state_dict().items()})
        if t > EVERY and t % EVERY == 100:                            # the same states and actions 100 moves later
            rows[-1]["steady"] = (torch.sign(slope(critic, last["states"], last["action"])) == torch.sign(last["slope"])).float().mean(1).tolist()
    if name == "average":
        climb_on_average()
    s.learn_pendulum(LEARNERS, MOVES + 101, seed, look, weights, **VARIANTS[name])
    s.ddpg.__globals__["actor_loss"] = plain
    return name, {k: [row[k] for row in rows] for k in rows[0]}, last["weights"], time.time() - start


def rail_film(seed=0):
    """Pictures of a network critic and its actor on the rail during training."""
    torch.manual_seed(seed)
    actor, critic, frames = s.Actor(1, 1, 1), s.Critic(1, 1, 1), []
    x, a = torch.linspace(-2, 2, 41), torch.linspace(-2, 2, 41)
    grid = torch.cartesian_prod(x, a)[None]

    def look(t, actor, critic, _):
        if t >= 200 and t % 20 == 0:
            with torch.no_grad():
                frames.append((t, critic(grid[..., :1], grid[..., 1:] / 2).view(41, 41).numpy(), 2 * actor(x[None, :, None])[0, :, 0].numpy()))
    s.ddpg(s.Walls(1, seed), actor, critic, 400 if smoke else 3000, seed, gamma=0.8, first=200, look=look)
    look(400 if smoke else 3000, actor, critic, None)
    return frames


def main():
    rng, rail = np.random.default_rng(280), s.Rail()

    # ------------------------------------------------------------ the theorem
    plane = s.Rail(np.array([[1.0, 0.2], [0.0, 0.9]]), np.array([[1.0, 0.0], [0.3, 0.8]]), np.diag([1.0, 2.0]), np.diag([1.0, 0.5]), 0.9, 0.4)
    K, h, n = 0.6 * best_gain(plane)[0], 1e-5, 2000 if smoke else 20_000
    want = np.array([[(worth(plane, K + h * e) - worth(plane, K - h * e)) / 2 / h for e in np.eye(4)[2 * i:2 * i + 2].reshape(2, 2, 2)] for i in range(2)])
    got = s.deterministic_slopes(plane, K, n, 100, rng)
    z = np.abs(got.mean(0) - want) / got.std(0) * n ** 0.5
    k = np.array([[0.3]])
    single = s.deterministic_slopes(rail, k, 4 * n, 50, rng).ravel()
    exact = (worth(rail, k + h) - worth(rail, k - h)) / 2 / h
    results["runs"] = float(single.var() / exact ** 2)
    check("correctness", "theorem", z.max() < 4.5, f"four gains, differences {z.ravel().round(1).tolist()} standard errors; on the rail {results['runs']:.2f} runs until the noise is as large as the slope")

    p = s.judge_gain(rail, k)[0][0, 0]
    constant = float(-s.judge_gain(rail, k)[1])
    actor, critic = s.Gain(1), s.Bowl(1)                              # q(s, a) = -c - (3 + 0.8 p) s^2 - 1.6 p s a - (4 + 0.8 p) a^2
    actor.k.data.fill_(0.3)
    critic.w.data[0, :, 0] = torch.tensor([constant, -3 - 0.8 * p, -1.6 * p, -4 - 0.8 * p])
    states = torch.from_numpy(rng.normal(size=(1, 500, 1))).float()
    s.actor_loss(actor, critic, states).backward()
    x = states[0].double().numpy()
    formula = (s.action_slope(rail, k, x, -0.3 * x) * x).mean()       # minus the slope for k, since the loss is minus the value
    value_gap = abs(critic(states, actor(states)).detach().numpy() - (-p * x[:, 0] ** 2 + constant)).max()
    check("correctness", "chain", abs(actor.k.grad.item() - formula) < 1e-4 and value_gap < 1e-4, f"torch {actor.k.grad.item():.5f}, formula {formula:.5f}")

    # ------------------------------------------------------------ a critic from a fixed memory
    at, table = s.shape(1.0, -0.3), {}
    truth = [float(at @ critic.w.detach().numpy()[0, :, 0]), float(s.action_slope(rail, k, np.array([[1.0]]), np.array([[-0.3]]))[0, 0])]
    for spread in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
        w = np.array([s.fit_critic(rail, 0.3, spread, 20, 50, rng) for _ in range(100 if smoke else 2000)])
        value, slope = w @ at, w[:, 2] - 0.6 * w[:, 3]
        table[spread] = [float(v) for v in (value.mean(), value.std(), slope.mean(), slope.std(), (slope > 0).mean())]
        print(f"      noise {spread}: value {value.mean():.2f} +- {value.std():.2f} (exact {truth[0]:.2f}), slope {slope.mean():.2f} +- {slope.std():.2f} (exact {truth[1]:.2f}), wrong sign {(slope > 0).mean():.1%}")
    by_hand, runs = p * 0.3 * (1 + 2 * 0.09) / (1 + 0.09 + 0.0081), 100 if smoke else 2000
    check("correctness", "collinear", abs(table[0.0][2] - by_hand) < 5 * table[0.0][3] / runs ** 0.5 + 0.01 and abs(table[0.0][0] - truth[0]) < 5 * table[0.0][1] / runs ** 0.5 + 0.02, f"slope {table[0.0][2]:.3f}, by hand {by_hand:.3f}; value {table[0.0][0]:.2f}, exact {truth[0]:.2f}")
    results.update(table={str(a): b for a, b in table.items()}, truth=truth)

    # ------------------------------------------------------------ the parts of the program
    torch.manual_seed(1)
    crowd, inputs = s.Nets(3, 4, 2), torch.randn(3, 7, 4)
    aim, gaps = torch.randn(3, 7, 2), []
    ((crowd(inputs) - aim) ** 2).mean((1, 2)).sum().backward()
    for i in range(3):
        alone = torch.nn.Sequential(torch.nn.Linear(4, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
        for layer, w, b in zip(alone[::2], crowd.w, crowd.b):
            layer.weight.data, layer.bias.data = w.data[i].T.clone(), b.data[i, 0].clone()
        ((alone(inputs[i]) - aim[i]) ** 2).mean().backward()
        gaps += [(alone(inputs[i]) - crowd(inputs)[i]).abs().max().item(), *((layer.weight.grad - w.grad[i].T).abs().max().item() for layer, w in zip(alone[::2], crowd.w))]
    check("correctness", "apart", max(gaps) < 1e-5, f"three learners, largest difference in outputs and slopes {max(gaps):.0e}")

    copy, net = s.Gain(1), s.Gain(1)
    net.k.data.fill_(1.0)
    seen = {}
    for step in range(1, 1001):
        s.follow(copy, net, 0.005)
        seen[step] = copy.k.item()
    half = min(i for i, v in seen.items() if v >= 0.5)
    check("correctness", "copies", half == 139 and abs(seen[1000] - (1 - 0.995 ** 1000)) < 1e-4, f"half the way after {half} steps (138.3 by hand), {1 - seen[1000]:.4f} left after 1000 ({0.995 ** 1000:.4f} by hand)")

    memory = s.Memory(2, 5, 1, 1)
    for i in range(7):                                                # learner 0 stores i, learner 1 stores 100 + i
        both = np.array([i, 100 + i], np.float32)
        memory.add(both[:, None], both[:, None], both, both[:, None], np.zeros(2))
    drawn = memory.draw(50_000, rng)
    counts = [torch.unique(x, return_counts=True) for x in drawn[2]]
    fine = counts[0][0].tolist() == [2, 3, 4, 5, 6] and counts[1][0].tolist() == [102, 103, 104, 105, 106] and all(torch.equal(x.squeeze(-1), drawn[2]) for x in (drawn[0], drawn[1], drawn[3]))
    check("correctness", "memory", fine and all(abs(c / 50_000 - 0.2).max() < 0.01 for _, c in counts), f"moves left {counts[0][0].tolist()} and {counts[1][0].tolist()}, shares {(counts[0][1] / 50_000).numpy().round(3).tolist()}")

    actor, critic = s.Gain(1), s.Bowl(1)                              # k = 0.5 and q = 1 - 2 s^2 - a^2: in state 2 the action is -1, the value 1 - 8 - 1 = -8
    actor.k.data.fill_(0.5)
    critic.w.data[0, :, 0] = torch.tensor([1.0, -2.0, 0.0, -1.0])
    ones = torch.ones(1, 2)
    moves = ones[..., None], 0 * ones[..., None], 3 * ones, 2 * ones[..., None], torch.tensor([[0.0, 1.0]])
    loss = s.critic_loss(critic, actor, critic, moves, 0.5).item()    # q(1, 0) = -1; targets 3 + 0.5 * -8 = -1 and 3; errors 0 and 4; average of the squares 8
    check("correctness", "target", abs(loss - 8) < 1e-5, f"loss {loss:.5f}, by hand 8")

    torch.manual_seed(2)
    actor, env = s.Actor(2, 3, 1, last=1.0), gym.make("Pendulum-v1").unwrapped
    angle, speed = rng.uniform(-3, 3, (2, 3)), rng.uniform(-2, 2, (2, 3))
    states = torch.from_numpy(np.stack([np.cos(angle), np.sin(angle), speed / 8], -1)).float()
    ours, worst = s.true_values(s.Pendulums, actor, states, torch.full((2, 3, 1), 0.5)), 0
    for i in range(2):
        for j in range(3):
            env.reset(seed=0)
            env.state, total, torque = np.array([angle[i, j], speed[i, j]]), 0.0, 1.0
            for t in range(300):
                seen, pay, *_ = env.step(np.array([torque]))
                total += 0.97 ** t * 0.1 * pay
                both = torch.from_numpy(seen / np.array([1, 1, 8], np.float32)).float().expand(2, 1, 3)
                torque = 2 * actor(both)[i, 0, 0].item()
            worst = max(worst, abs(total - ours[i, j]))
    check("correctness", "returns", worst < 1e-2, f"six states, largest difference {worst:.0e}, values from {ours.min():.1f} to {ours.max():.1f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ learning
    torch.manual_seed(0)
    actor, critic, paths = s.Gain(10), s.Bowl(10), []
    s.ddpg(s.rails(10, 0), actor, critic, 1300 if smoke else 6000, 0, gamma=0.8, lr=3e-3, look=lambda t, a, *_: paths.append(a.k[:, 0, 0].tolist()) if t % 50 == 0 else None)
    k = np.array(paths)[-20:].mean(0)
    values = [worth(rail, np.array([[x]])) for x in k]
    results.update(k=k.tolist())
    if not smoke:
        check("correctness", "rail", min(values) >= -10.1 and abs(k.mean() - 0.5) < 0.03, f"k {k.round(3).tolist()}, average {k.mean():.3f}, worst value {min(values):.3f}")
    frames = rail_film()
    with get_context("spawn").Pool(2) as pool:
        out, trained = {}, None
        for names in (list(VARIANTS)[:5], list(VARIANTS)[5:]):        # the fixed actors are the ones that the first job has trained
            for name, rows, weights, seconds in pool.imap_unordered(pendulum, [(name, SEED if trained is None else SEED + 1, trained) for name in names]):
                out[name] = rows
                if name == "full":
                    good = weights
                print(f"      {name}: return {np.mean(rows['return'], 1).round().tolist()}, single {np.round(rows['return'][-1]).tolist()}, size of the error {np.mean(rows['size'], 1).round(2).tolist()}, average error {np.mean(rows['error'], 1).round(2).tolist()}, slope right {np.mean(rows['sign'], 1).round(2).tolist()}, same sign 100 moves later {np.mean(rows['steady'], 1).round(2).tolist()}, {seconds:.0f} s", flush=True)
            trained = good
    results["pendulum"] = out
    if not smoke:
        predictions(out)
        np.savez_compressed(here / "data/figures.npz", paths=np.array(paths), when=np.array([f[0] for f in frames]), critic=np.array([f[1] for f in frames], np.float32), actor=np.array([f[2] for f in frames]))
        text(results)
    save()


def predictions(out):
    at = lambda name, what, moves: np.array(out[name][what])[moves // EVERY - 1]
    gap = lambda x, y: (float(x.mean() - y.mean()), float((x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)) ** 0.5))
    full = at("full", "return", 8000)
    check("prediction", "P1", full.mean() > -160, f"{full.mean():.0f} +- {full.std(ddof=1) / 10 ** 0.5:.0f}")
    d, e = gap(full, at("no copies", "return", 8000))
    check("prediction", "P2", d > 200, f"{d:.0f} +- {e:.0f}")
    d, e = gap(at("full", "return", 4000), at("no noise", "return", 4000))
    check("prediction", "P3", d > 150, f"{d:.0f} +- {e:.0f}")
    d, e = gap(at("full", "sign", 4000), at("no noise", "sign", 4000))
    check("prediction", "P4", d > 0.1, f"{d:.2f} +- {e:.2f}")
    d, e = gap(at("no copies", "size", 8000), at("full", "size", 8000))
    f, g = gap(at("fixed actor, no copies", "size", 8000), at("fixed actor", "size", 8000))
    check("prediction", "P5", d > 2.8 * e and f < d / 2, f"learning actor {d:.2f} +- {e:.2f}, fixed actor {f:.2f} +- {g:.2f}")
    steady = {name: np.array(rows["steady"])[3:].mean(0) for name, rows in out.items()}          # from 4000 moves on
    d, e = gap(steady["full"], steady["no copies"])
    f, g = gap(full, at("average", "return", 8000))
    check("prediction", "P6", steady["no copies"].mean() < 0.75 and steady["full"].mean() > 0.85 and f > 200, f"same sign {steady['no copies'].mean():.2f} against {steady['full'].mean():.2f}, difference {d:.2f} +- {e:.2f}; climbing on an average the return is {f:.0f} +- {g:.0f} lower")
    x = steady["fixed actor, no copies"]
    check("prediction", "P7", x.mean() > 0.75, f"{x.mean():.2f} +- {x.std(ddof=1) / 10 ** 0.5:.2f}, with copies {steady['fixed actor'].mean():.2f}")


def save():
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    page, minus = (here / "index.qmd").read_text(), lambda x: x.replace("-", "−")
    row = lambda name, what, moves=8000: np.array(r["pendulum"][name][what])[moves // EVERY - 1]
    both = lambda name, moves=8000: minus(f"{row(name, 'return', moves).mean():.0f} ± {row(name, 'return', moves).std(ddof=1) / 10 ** 0.5:.0f}")
    steady = lambda name: np.array(r["pendulum"][name]["steady"])[3:].mean()
    short = lambda x: f"{x:.0f}" if abs(x) >= 10 else f"{x:#.2g}"
    full, k = np.sort(row("full", "return")), np.array(r["k"])
    signs = row("full", "sign", 4000), row("no noise", "sign", 4000)
    size = {name: row(name, "size").mean() for name in ("full", "no copies", "fixed actor", "fixed actor, no copies")}
    claims = [
        f"needs {r['runs']:.1f} runs", "At position 1 it is $+1.78$", "the truth is $-3.79$",
        *(minus(f"| {float(x):g} | {v[0]:.2f} ± {v[1]:.2f} | {short(v[2])} ± {short(v[3])} | ") for x, v in r["table"].items() if float(x)),
        minus(f"| 0 | {r['table']['0.0'][0]:.2f} ± {r['table']['0.0'][1]:.2f} | +{r['table']['0.0'][2]:.2f} ± {r['table']['0.0'][3]:.2f} | 100 % |"),
        *(f"| {100 * r['table'][x][4]:.2g} % |" for x in ("0.01", "0.03", "0.1")),
        f"end at {k.mean():.3f} on average", minus(f"is worth {min(worth(s.Rail(), np.array([[x]])) for x in k):.2f},"),
        f"reaches {both('full')} after 8000", minus(f"between {full[-1]:.0f} and {full[1]:.0f}, and one is at {full[0]:.0f}"),
        f"the return is {both('no noise', 4000)} without the two and {both('full', 4000)} with them", f"in {signs[1].mean():.2f} of the states against {signs[0].mean():.2f}", f"{both('no noise')} against {both('full')}",
        f"were at {both('less noise', 4000)} after 4000", f"much worse, {both('no copies')} after 8000 moves, and only {('no', 'one', 'two')[int((row('no copies', 'return') > -200).sum())]} learner",
        f"raises the error by {size['no copies'] - size['full']:.1f} if the actor learns and by {size['fixed actor, no copies'] - size['fixed actor']:.2f} if",
        *(f"{a} | {size[b]:.1f} | {steady(b):.2f} |" for a, b in (("learns, slow copies", "full"), ("learns, no copies", "no copies"), ("fixed, slow copies", "fixed actor"), ("fixed, no copies", "fixed actor, no copies"))),
        f"the larger one, {row('full', 'size', 4000).mean():.1f} against {row('no copies', 'size', 4000).mean():.1f}", f"The return was {both('average')}",
    ]
    missing = [c for c in claims if c not in page]
    check("correctness", "text", not missing, f"{len(claims)} numbers of the text" + (f", not found: {missing}" if missing else ""))


if __name__ == "__main__":
    if "--text" in sys.argv:                                          # compares the page with the stored results, without a new run
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] != "28-text"]
        text(results)
        save()
    main()
