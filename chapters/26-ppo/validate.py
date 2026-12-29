"""Checks of chapter 26. runs.py and runs.py --after have to run before (about 45 minutes with a graphics card).   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  four cases    value and slope of one move for a ratio of 0.7, 1 and 1.3 and an advantage of +1 and -1, by hand
  signs         one step on a single move: a good one gets likelier, a bad one rarer, the critic comes closer, the bonus makes the policy more even
  stored        the logarithms in the batch belong to the policy that acted, all ratios are 1 before the first step, and the actions come as often as their probabilities say
  first step    with a ratio of 1 the slope is the one of the actor in chapter 23
  loss          ppo_loss against a calculation in NumPy, move by move
  normalising   (4, 5, 9) becomes (-0.76, -0.38, 1.13) by hand, and the average is taken in the minibatch
  the clock     advantages, targets and number of rows for a robot that arrives and one that is stopped, by hand
  schedule      the step sizes that reach the optimiser, and how many there are
  the limit     the slope of a minibatch is shortened to 0.5 and keeps its direction
  same tries    the first pass of the game by hand
  two arms      every step of the arrays in many.py against Acrobot-v1 of Gymnasium
  many          a learner in many.py ends with the weights of ppo()
  robots        same_tries() against the arrays of slot_machines(), which play the game with 4000 robots
  solutions     the printed solutions pass exercise.py, whose expected numbers are typed by hand
  film          the pole falls at the start and stays up in the end, the two arms get to the line in the end
  text          pieces of the page with their numbers, put together from the values here
prediction   P1 to P11, word for word in predictions.txt. P10 and P11 were written after the full run and before "runs.py --after"
"""
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import torch

import exercise
import many
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
cart = lambda n: gym.make_vec("CartPole-v1", num_envs=n)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"26-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


class Road:
    """Two robots that walk on and get 1 per move. The first arrives after two moves, the second is stopped by the clock after three. A state is the number of moves."""
    num_envs = 2
    single_observation_space = gym.spaces.Box(0, 9, (1,))
    single_action_space = gym.spaces.Discrete(2)

    def reset(self, seed=None):
        self.age, self.over = np.zeros(2), np.zeros(2, bool)
        return self.look(), {}

    def look(self):
        return self.age[:, None].astype(np.float32)

    def step(self, action):
        reward = np.where(self.over, 0.0, 1.0)
        self.age = np.where(self.over, 0, self.age + 1)
        terminated, truncated = np.array([self.age[0] == 2, False]), np.array([False, self.age[1] == 3])
        self.over = terminated | truncated
        return self.look(), reward, terminated, truncated, {}


def correctness():
    rng = np.random.default_rng(260)
    # ------------------------------------------------------------ four cases
    want = {(1, 0.7): (0.7, 1), (1, 1.0): (1, 1), (1, 1.3): (1.2, 0), (-1, 0.7): (-0.8, 0), (-1, 1.0): (-1, -1), (-1, 1.3): (-1.3, -1)}
    fine = True
    for (gain, r), answer in want.items():
        ratio = torch.tensor(r, dtype=torch.float64, requires_grad=True)
        value = s.clipped(ratio, torch.tensor(float(gain), dtype=torch.float64))
        value.backward()
        fine &= np.allclose((value.item(), ratio.grad.item()), answer)
    ratio, gain = torch.rand(1000) * 3, torch.randn(1000)
    check("correctness", "four cases", fine and bool((s.clipped(ratio, gain) <= ratio * gain + 1e-6).all()), f"{len(want)} values and slopes by hand; for 1000 random moves never above ratio times advantage")

    # ------------------------------------------------------------ signs
    def after_a_step(gain, target=0.0, bonus=0.0, value_weight=0.0, start=None):
        torch.manual_seed(1)
        actor, critic = s.Buttons(2, 3), s.make_net(2, 1, 1.0)
        if start is not None:
            torch.nn.init.constant_(actor.net[-1].bias, 0.0)
            actor.net[-1].bias.data = torch.tensor(start)
        state, action = torch.tensor([[0.3, -0.5]]), torch.tensor([1])
        look = lambda: (actor.judge(state, action)[0].exp().item(), critic(state).item(), actor.judge(state, action)[1].item())
        old, before = actor.judge(state, action)[0].detach(), look()
        optimiser = torch.optim.SGD([*actor.parameters(), *critic.parameters()], lr=0.05)
        s.ppo_loss(actor, critic, state, action, old, torch.tensor([gain]), torch.tensor([target]), value_weight=value_weight, bonus=bonus, normalise=False).backward()
        optimiser.step()
        return before, look()
    (good, _, _), (better, _, _) = after_a_step(1.0)
    (bad, _, _), (worse, _, _) = after_a_step(-1.0)
    (_, v, _), (_, w, _) = after_a_step(0.0, target=5.0, value_weight=0.5)
    (_, _, h), (_, _, more) = after_a_step(0.0, bonus=0.5, start=[2.0, 0.0, 0.0])
    check("correctness", "signs", better > good and worse < bad and abs(5 - w) < abs(5 - v) and more > h, f"good move {good:.3f} -> {better:.3f}, bad move {bad:.3f} -> {worse:.3f}, critic {v:.2f} -> {w:.2f} with target 5, entropy {h:.3f} -> {more:.3f}")

    # ------------------------------------------------------------ stored at the time of acting
    torch.manual_seed(2)
    actor, critic = s.Buttons(4, 2), s.make_net(4, 1, 1.0)
    actor.net[-1].weight.data *= 1000                             # probabilities that are not all one half
    actor, critic = actor.double(), critic.double()               # twice the digits: in single precision the rounding, 1e-6, is as large as the limit
    with mock.patch.object(np, "float32", np.float64), mock.patch.object(torch.Tensor, "float", torch.Tensor.double):
        batch = s.collect(s.Crew(cart(8), 5), actor, critic, 64, rng, 0.99, 0.95)
    batch[0] = batch[0].double()
    states, actions, old, gain, target = batch
    p = torch.softmax(actor.net(states), 1).detach()
    exact = p[torch.arange(len(p)), actions].log()
    apart = (exact - old).abs().max().item()
    first = (actor.judge(states, actions)[0] - old).exp()
    odd = int(p[:, 1].argmin())                                   # the state with the most uneven choice
    state = states[odd:odd + 1].repeat(20_000, 1)
    with torch.no_grad():
        drawn, logs = actor.sample(state, rng)
    share, want_share = (drawn == 1).mean(), p[odd, 1].item()
    off = abs(share - want_share) / (want_share * (1 - want_share) / 20_000) ** 0.5
    check("correctness", "stored", apart < 1e-6 and (first - 1).abs().max() < 1e-5 and off < 4 and p.min() < 0.3, f"largest difference {apart:.0e}, ratios between {first.min():.6f} and {first.max():.6f}; action 1 with {want_share:.3f} was drawn with {share:.3f}, {off:.1f} standard errors")

    # ------------------------------------------------------------ first step = chapter 23
    slope = lambda loss: torch.cat([g.flatten() for g in torch.autograd.grad(loss, list(actor.parameters()))])
    ours = slope(s.ppo_loss(actor, critic, *batch, value_weight=0, bonus=0, normalise=False))
    theirs = slope(-(gain * torch.log_softmax(actor.net(states), 1).gather(1, actions[:, None])[:, 0]).mean())
    check("correctness", "first step", (ours - theirs).abs().max() < 1e-5 * theirs.abs().max(), f"largest relative difference {(ours - theirs).abs().max() / theirs.abs().max():.0e}")

    # ------------------------------------------------------------ the loss, move by move
    shifted = old + torch.randn(len(old)) * 0.3                   # old logarithms that differ from the new ones
    total = 0.0
    g = gain.numpy().astype(float)
    g = (g - g.mean()) / (g.std(ddof=1) + 1e-8)
    values = critic(states)[:, 0].detach().numpy()
    for i in range(len(old)):
        r = p[i, actions[i]].item() / np.exp(shifted[i].item())
        capped = min(max(r, 0.8), 1.2)
        total += -min(r * g[i], capped * g[i]) + 0.25 * (values[i] - target[i].item()) ** 2 + 0.01 * sum(x.item() * np.log(x.item()) for x in p[i])
    got = s.ppo_loss(actor, critic, states, actions, shifted, gain, target).item()
    check("correctness", "loss", abs(got - total / len(old)) < 1e-4 * abs(got), f"{got:.5f} against {total / len(old):.5f} in a loop over {len(old)} moves")

    # ------------------------------------------------------------ normalising
    three = torch.tensor([4.0, 5.0, 9.0])
    by_hand = torch.tensor([-2, -1, 3]) / 7 ** 0.5
    zero = lambda **more: s.ppo_loss(actor, critic, states[:3], actions[:3], old[:3] - 0.05, target=target[:3], value_weight=0, bonus=0, **more).item()
    check("correctness", "normalising", abs(zero(gain=three) - zero(gain=by_hand, normalise=False)) < 1e-6 and np.allclose(by_hand, [-0.76, -0.38, 1.13], atol=0.005), f"by hand {by_hand.numpy().round(2)}")

    # ------------------------------------------------------------ the clock
    class Tens(torch.nn.Module):                                  # a critic that says 10 times the number of moves
        def forward(self, x):
            return 10 * x

    states, actions, old, gain, target = s.collect(s.Crew(Road(), 0), s.Buttons(1, 2), Tens(), 5, rng, 0.9, 0.5)
    # TD errors by hand. Robot 1: 1 + 0.9 * 10 - 0 = 10, then 1 + 0 - 10 = -9 (it arrives), new start, then 10 and -9 again
    # Robot 2: 10, 1 + 0.9 * 20 - 10 = 9, 1 + 0.9 * 30 - 20 = 8 (stopped, the critic speaks for the rest), new start, 10
    # credit with 0.9 * 0.5 = 0.45: robot 1: 10 - 0.45 * 9 = 5.95 and -9; robot 2: 8, 9 + 3.6 = 12.6, 10 + 5.67 = 15.67 and 10 at the edge
    rows = [5.95, 15.67, -9, 12.6, 8, 5.95, -9, 10]
    want_target = [5.95, 15.67, 1, 22.6, 28, 5.95, 1, 10]
    check("correctness", "the clock", np.allclose(gain, rows) and np.allclose(target, want_target) and len(states) == 8, f"advantages {gain.numpy().round(2).tolist()}; {len(states)} of 10 rows are moves")

    # ------------------------------------------------------------ schedule and limit, seen by the optimiser
    seen, real_step = [], torch.optim.Adam.step

    def spy(self, *args, **kwargs):
        slopes = torch.cat([w.grad.flatten() for w in self.param_groups[0]["params"]])
        seen.append((self.param_groups[0]["lr"], slopes.norm().item()))
        return real_step(self, *args, **kwargs)
    torch.optim.Adam.step = spy
    s.ppo(cart(4), 10 * 512 + 100, seed=0, lr=0.001)
    torch.optim.Adam.step = real_step
    rates = np.array(seen)[:, 0].reshape(10, 16)
    check("correctness", "schedule", np.allclose(rates, (0.001 * (10 - np.arange(10)) / 10)[:, None]), f"10 updates with 16 steps each, step sizes from {rates[0, 0]} to {rates[-1, 0]:.4f}")
    longest = np.array(seen)[:, 1].max()
    vector = torch.nn.Parameter(torch.zeros(2))
    vector.grad = torch.tensor([3.0, 4.0])
    torch.nn.utils.clip_grad_norm_([vector], 0.5)
    check("correctness", "the limit", longest <= 0.5 + 1e-6 and np.allclose(vector.grad, [0.3, 0.4], atol=1e-6), f"longest slope {longest:.3f}; (3, 4) becomes (0.3, 0.4)")

    # ------------------------------------------------------------ the game
    buttons, payments = torch.tensor([0] * 4 + [1] * 6 + [2] * 2), torch.tensor([0, 2, 1, 1, 1, 3, 2, 0, 3, 1, 3, 4.0])
    e = np.exp(0.5 * np.array([-3, -0.5, 3.5]) / 12)              # the summed advantages of the buttons, 4 - 7 and so on, and even chances
    game = {clip: [s.same_tries(buttons, payments, n, clip).numpy() for n in (1, 20, 200)] for clip in (float("inf"), 0.2)}
    pays = np.array([1, 2, 0.5])
    results["game"] = {str(k): [[*map(float, p), float(p @ pays)] for p in x] for k, x in game.items()}
    print("      the same twelve tries, 1, 20 and 200 passes:", {k: np.round(x, 2).tolist() for k, x in results["game"].items()})
    check("correctness", "same tries", np.allclose(game[0.2][0], e / e.sum(), atol=1e-6), f"after one pass {game[0.2][0].round(4)}")

    # ------------------------------------------------------------ the arrays of many.py
    ours, theirs = many.Acrobats(5), [gym.make("Acrobot-v1") for _ in range(5)]
    ours.reset(0)
    for i, env in enumerate(theirs):
        env.reset(seed=i)
        env.unwrapped.state = ours.body[:, i].copy()
    worst, same, ends, over = 0, True, [0, 0], np.zeros(5, bool)
    for k in range(1500 if smoke else 4000):
        torque = rng.integers(3, size=5) if k % 1500 > 600 else np.where(ours.body[3] > 0, 2, 0)     # swinging up on purpose, then pushing at random
        look, reward, up, late, _ = ours.step(torque)
        for i, env in enumerate(theirs):
            if over[i]:
                env.reset()
                same &= (reward[i], up[i], late[i]) == (0, False, False) and np.abs(ours.body[:, i]).max() <= 0.1
            else:
                state, r, t, c, _ = env.step(int(torque[i]))
                worst = max(worst, np.abs(state - look[i]).max())
                same &= (r, t, c) == (reward[i], up[i], late[i])
                ends = [ends[0] + t, ends[1] + c]
            env.unwrapped.state = ours.body[:, i].copy()
        over = up | late
    check("correctness", "two arms", worst < 1e-5 and same and min(ends) > 0, f"largest difference {worst:.0e} with {ends[0]} arrivals and {ends[1]} stops by the clock")
    actor, critic = s.ppo(cart(4), 4096, 3, lr=1e-3)
    _, a, c = many.ppo(cart, [{"seed": 3, "lr": 1e-3}], 4096)
    gap = max((x - y[0].cpu()).abs().max().item() for x, y in zip([*actor.parameters(), *critic.parameters()], a + c))
    check("correctness", "many", gap < 1e-4, f"largest difference of a weight after 128 steps {gap:.0e}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")


# ---------------------------------------------------------------- the game with many robots and new tries
PAYS = np.array([1, 2, 0.5])


def slot_machines(rng, clip, robots, batches, passes, tries=12, step=0.5, given=None):
    """Average true payment and the chance of B after every batch, for every robot. given: the first batch, for the test."""
    h, p, pay = np.zeros((robots, 3)), np.full((robots, 3), 1 / 3), []
    for _ in range(batches):
        if given:
            buttons, payments = (np.tile(x, (robots, 1)) for x in given)
        else:
            buttons = (rng.random((robots, tries, 1)) > p[:, None].cumsum(-1)[..., :-1]).sum(-1)
            payments = PAYS[buttons] + rng.normal(size=buttons.shape)
        old, gain = np.take_along_axis(p, buttons, 1), payments - payments.mean(axis=1, keepdims=True)
        for _ in range(passes):
            ratio = np.take_along_axis(p, buttons, 1) / old
            push = np.where((gain > 0) & (ratio > 1 + clip) | (gain < 0) & (ratio < 1 - clip), 0, ratio * gain) / tries
            h += step * (np.stack([(push * (buttons == j)).sum(1) for j in range(3)], 1) - p * push.sum(1, keepdims=True))
            p = np.exp(h - h.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
        pay.append(np.stack([p @ PAYS, p[:, 1]], 1))
    return np.array(pay)


def machines():
    first = np.array([0] * 4 + [1] * 6 + [2] * 2), np.array([0, 2, 1, 1, 1, 3, 2, 0, 3, 1, 3, 4.0])
    gap = max(abs(slot_machines(None, clip, 1, 1, 200, given=first)[0, 0, 0] - s.same_tries(torch.tensor(first[0]), torch.tensor(first[1]), 200, clip).numpy() @ PAYS) for clip in (0.2, np.inf))
    check("correctness", "robots", gap < 1e-4, f"largest difference in the payment {gap:.0e}")
    robots = 400 if smoke else 4000
    out = {name: slot_machines(np.random.default_rng(268), clip, robots, 20, 200) for name, clip in (("clipped", 0.2), ("free", np.inf))}
    results["machines"] = {k: {"pay": x[..., 0].mean(1).tolist(), "error": (x[..., 0].std(1) / robots ** 0.5).tolist(), "lost": (x[..., 1] < 0.1).mean(1).tolist(), "worse": (x[..., 0] < PAYS.mean()).mean(1).tolist()} for k, x in out.items()}
    for k, x in results["machines"].items():
        print(f"      {k}: pays", np.round(x["pay"], 2).tolist(), "chance of B below 0.1:", np.round(x["lost"], 3).tolist())
    clipped, free = (results["machines"][k]["pay"] for k in ("clipped", "free"))
    check("prediction", "P8", free[0] - clipped[0] >= 0.2, f"after one batch {free[0]:.2f} without clipping, {clipped[0]:.2f} with it")
    check("prediction", "P9", clipped[-1] - free[-1] >= 0.05, f"after 20 batches {clipped[-1]:.2f} with clipping, {free[-1]:.2f} without it")


# ---------------------------------------------------------------- the runs of runs.py
def compare(rows, a, b):
    """Difference of two variants and its standard error, with the 20 new seeds."""
    x, y = (np.array([r["area"] for r in rows if r["variant"] == v]) for v in (a, b))
    return x.mean() - y.mean(), (x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)) ** 0.5


def experiments():
    if smoke:                                                     # the short form makes its own short runs
        subprocess.run([sys.executable, here / "runs.py", "--smoke"], check=True, stdout=subprocess.DEVNULL)
    runs = json.loads((here / f"data/runs{'.smoke' if smoke else ''}.json").read_text())
    table = {}
    for task, data in runs.items():
        names = list(data["best"])
        tuned = lambda v: {str(lr): float(np.mean([r["area"] for r in data["tuning"] if (r["variant"], r["lr"]) == (v, lr)])) for lr in sorted({r["lr"] for r in data["tuning"]})}
        table[task] = {v: {"best": data["best"][v], "tuning": tuned(v), "area": float(np.mean([r["area"] for r in data["fresh"] if r["variant"] == v])),
                           "scatter": float(np.std([r["area"] for r in data["fresh"] if r["variant"] == v], ddof=1)), "last": float(np.mean([r["last"] for r in data["fresh"] if r["variant"] == v])),
                           "change": [float(x) for x in compare(data["fresh"], v, "all")]} for v in names}
        for v in names:
            x = table[task][v]
            print(f"      {task}, {v}: best step size {x['best']}, {x['area']:.1f} (scatter {x['scatter']:.1f}), change {x['change'][0]:+.1f} +- {x['change'][1]:.1f}, last 100 runs {x['last']:.1f}")
        last = np.array([r["last"] for r in data["reference"]])
        table[task]["reference"] = [float(last.mean()), float(last.std(ddof=1)), last.round(1).tolist()]
        print(f"      {task}, settings of the reference: {last.mean():.2f}, scatter {last.std(ddof=1):.2f}, seeds {last.round(1).tolist()}")
    far = {}
    for r in runs["CartPole"]["far"]:
        far.setdefault(("clipped" if r["clip"] else "free") + f", {r['lr']}", []).append([r[k] for k in ("kl", "outside", "largest", "worst", "area")])
    table["far"] = {k: np.mean(x, axis=0).tolist() + [float(np.max(x, axis=0)[3])] for k, x in far.items()}
    for k, x in table["far"].items():
        print(f"      {k}: divergence {x[0]:.4f}, outside {x[1]:.3f}, largest ratio of an update {x[2]:.2f}, of the training {x[3]:.1f}, area {x[4]:.0f}")
    results["runs"] = table

    cart_, two = table["CartPole"], table["Acrobot"]
    check("prediction", "P1", cart_["no clipping"]["change"][0] <= -60, f"{cart_['no clipping']['change'][0]:+.0f} +- {cart_['no clipping']['change'][1]:.0f}")
    if not smoke:
        a, b = cart_["all"]["tuning"]["0.01"], cart_["no clipping"]["tuning"]["0.01"]
        check("prediction", "P2", a > 400 and b < 50, f"with step size 0.01: {a:.0f} and {b:.0f}")
    ten = compare(runs["CartPole"]["fresh"], "ten passes, no clipping", "ten passes")
    table["ten"] = [float(x) for x in ten]
    table["ten arms"] = [float(x) for x in compare(runs["Acrobot"]["fresh"], "ten passes, no clipping", "ten passes")]
    check("prediction", "P3", ten[0] <= -60, f"ten passes, without clipping {ten[0]:+.0f} +- {ten[1]:.0f}")
    details = ("no normalising", "constant step", "usual start", "no limit on the slope", "no bonus", "critic clipped")
    found = {t: [v for v in details if abs(table[t][v]["change"][0]) > 3 * table[t][v]["change"][1]] for t in runs}
    check("prediction", "P4", all(len(x) <= 2 for x in found.values()), f"above three standard errors: {found}")
    check("prediction", "P5", cart_["clock is an end"]["change"][0] <= -20, f"{cart_['clock is an end']['change'][0]:+.0f} +- {cart_['clock is an end']['change'][1]:.0f}")
    best = table["far"].get(f"clipped, {cart_['all']['best']}")
    check("prediction", "P6", best is not None and best[1] > 0.1, "best step size not among the measured ones" if best is None else f"{best[1]:.1%} of the ratios outside")
    check("prediction", "P7", 478 <= cart_["reference"][0] <= 500 and -90 <= two["reference"][0] <= -82, f"{cart_['reference'][0]:.2f} and {two['reference'][0]:.2f}")


# ---------------------------------------------------------------- the film
def films():
    page, stages = {}, (1, 4) if smoke else (10, 40, 200)
    for name, game, look in (("cart", "CartPole-v1", lambda e: [e.state[0], e.state[2]]), ("acrobot", "Acrobot-v1", lambda e: [e.state[0], e.state[1]])):
        page[name] = []

        def show(actor, moves):
            env, rng = gym.make(game), np.random.default_rng(77)
            state, _ = env.reset(seed=77)
            frames, ended, late = [look(env.unwrapped)], False, False
            while not (ended or late):
                with torch.no_grad():
                    action = actor.sample(torch.from_numpy(state)[None], rng)[0][0]
                state, _, ended, late, _ = env.step(int(action))
                frames.append(look(env.unwrapped))
            page[name].append({"moves": moves, "frames": [[round(float(x), 3) for x in f] for f in frames], "length": len(frames) - 1, "ended": bool(ended)})

        torch.manual_seed(0)                                      # the same first network as in ppo()
        envs = gym.make_vec(game, num_envs=4)
        show(s.Buttons(envs.single_observation_space.shape[0], int(envs.single_action_space.n)), 0)
        s.ppo(envs, stages[-1] * 512, seed=0, lr=0.003, watch=lambda actor, critic, batch, update: show(actor, (update + 1) * 512) if update + 1 in stages else None)
        print(f"      film {name}:", [(x["moves"], x["length"], x["ended"]) for x in page[name]])
    results["films"] = {k: [[x["moves"], x["length"], x["ended"]] for x in v] for k, v in page.items()}
    if not smoke:
        (here / "data/ppo.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")


def main():
    start = time.time()
    correctness()
    machines()
    films()
    experiments()
    text(results)
    results["seconds"] = time.time() - start
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """Pieces of the page, put together from the numbers here. Each must be found in the text, word for word."""
    page = " ".join((here / "index.qmd").read_text().replace("&nbsp;", " ").split())
    sign = lambda x, n=0: f"{x:+.{n}f}".replace("-", "−")
    plain = lambda x, n=0: f"{x:.{n}f}".replace("-", "−")
    game = r["game"]
    lost = [f"presses C with probability {game['inf'][2][2]:.2f} and earns {game['inf'][2][3]:.2f} per press", f"less than half of the {PAYS.mean():.2f}", f"It ends with {game['0.2'][2][3]:.2f} per press", f"button C has the ratio {3 * game['0.2'][2][2]:.2f} after 200 passes"]
    tries, gain = np.array([0] * 4 + [1] * 6 + [2] * 2), np.array([0, 2, 1, 1, 1, 3, 2, 0, 3, 1, 3, 4.0]) - 1.75
    pieces = [*lost, f"promises a gain of {(3 * np.array(game['inf'][2])[tries] * gain).mean():.2f}"]
    if not smoke:
        m, table = r["machines"], r["runs"]
        share = lambda x: f"{100 * x:.0f} %" if x else "none"
        for name, k in (("forecast", "free"), ("clipped", "clipped")):
            pieces.append(f"| {name} | {m[k]['pay'][0]:.2f} | {m[k]['pay'][-1]:.2f} | {share(m[k]['lost'][-1])} |")
        pieces += [f"need {1 + next(i for i in range(20) if m['clipped']['pay'][i] > m['free']['pay'][i])} batches to catch up".replace("6", "six"), f"in one case of {round(1 / m['free']['lost'][0])} ".replace("9", "nine")]
        for clip, word in (("clipped", "yes"), ("free", "no")):
            for lr in (0.001, 0.003, 0.01):
                x = table["far"][f"{clip}, {lr}"]
                pieces.append(f"| {lr} | {word} | {x[0]:.{2 if x[0] > 0.1 else 3}f} | {x[1]:.0%} | {x[2]:.2f} |".replace("%", " %"))
        names = {"no clipping": "no clipping", "one pass": "one pass", "ten passes": "ten passes", "ten passes, no clipping": "ten passes, no clipping", "whole returns": "$\\lambda = 1$",
                 "clock is an end": "stops as ends, starts learned", "no normalising": "no normalising", "constant step": "constant step size", "usual start": "usual start of weights",
                 "no limit on the slope": "no limit on the slope", "no bonus": "no entropy bonus", "critic clipped": "critic clipped too"}
        cart_, two = table["CartPole"], table["Acrobot"]
        cell = lambda c: (lambda s: f"**{s}**" if abs(c[0]) > 3 * c[1] else s)(f"{sign(c[0])} ± {c[1]:.0f}")
        pieces.append(f"| nothing (average return) | {cart_['all']['area']:.0f} ± {cart_['all']['scatter'] / 20 ** 0.5:.0f} | {plain(two['all']['area'])} ± {two['all']['scatter'] / 20 ** 0.5:.0f} |")
        pieces += [f"| {name} | {cell(cart_[v]['change'])} | {cell(two[v]['change'])} |" for v, name in names.items()]
        pieces += [f"| ours, 10 seeds | {cart_['reference'][0]:.2f} ± {cart_['reference'][1]:.2f} | {plain(two['reference'][0], 2)} ± {two['reference'][1]:.2f} |",
                   f"we would have reported {cart_['all']['tuning']['0.01']:.0f} against {cart_['no clipping']['tuning']['0.01']:.0f}", f"leaving out the clipping changes the average by {plain(table['ten'][0])} ± {table['ten'][1]:.0f}"]
        (_, first, _), (_, second, _), (_, third, _), (_, last, up) = r["films"]["cart"]
        arms = r["films"]["acrobot"]
        pieces += [f"After 5120 moves of training the pole falls after {second}", f"It gets there in {arms[1][1]} moves after 5120 moves of training and in {arms[2][1]} after 20 480"]
        check("correctness", "film", first == 31 and last == 500 and not up and not arms[0][2] and arms[3][2], f"{r['films']}")
        after = json.loads((here / "data/after.json").read_text())
        area = np.array([x["area"] for x in after["Acrobot"]])
        stop, both = (np.array([x["last"] for x in after["CartPole"] if x["starts"] == k]) for k in (False, True))
        r["after"] = {"Acrobot": [area.mean(), area.std(ddof=1) / 20 ** 0.5, *np.sort(area)[:3]], "stops": [stop.mean(), stop.std(ddof=1), *stop], "stops and starts": [both.mean(), both.std(ddof=1), *both]}
        r["after"] = {k: [float(v) for v in x] for k, x in r["after"].items()}
        print("      after:", {k: np.round(x, 1).tolist() for k, x in r["after"].items()})
        check("prediction", "P10", area.mean() > -140, f"{area.mean():.0f} +- {area.std(ddof=1) / 20 ** 0.5:.0f}")
        check("prediction", "P11", 480 <= stop.mean() <= 497, f"{stop.mean():.1f}, scatter {stop.std(ddof=1):.1f}; new starts learned too {both.mean():.1f}, scatter {both.std(ddof=1):.1f}")
        pieces += [f"20 seeds average {plain(area.mean())} ± {area.std(ddof=1) / 20 ** 0.5:.0f}", f"{stop.mean():.1f} ± {stop.std(ddof=1):.1f}"]
    wrong = [x for x in pieces if " ".join(x.split()) not in page]
    check("correctness", "text", not wrong, f"not on the page: {wrong}" if wrong else f"{len(pieces)} pieces with numbers found")


if __name__ == "__main__":
    main()
