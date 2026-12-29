"""Checks of chapter 65.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  long move    the table of a plan as one move against 20 000 simulated runs of the plan: where it ends and the discount on arrival
  planning     for all 68 goals, plans added to the moves change no value, and plans alone are never better; one value against simulated runs
  fixed point  learning with plans and a small step size against the exact values
  forgotten    with gamma in place of gamma^k, learning goes to the wrong values that a second calculation predicts
  search       the mean time until a robot that chooses by lot finds a goal, from a linear system and from simulated runs
  presence     the share of time in every place against simulated runs, for random skills
  climbing     every round of skill learning raises the objective, and the information never exceeds ln(number of skills)
  practise     no random change of a skill has a higher objective for its reward
  solutions    the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text         numbers typed in the text against the values here
prediction     written down on 2026-12-29 after a pilot of 10 other seeds (and 4 seeds with 2 to 16 skills), before the full run with 30 seeds
  P1           goal at the last door: the median number of moves until the plan has 80 % of the best value is with "plans" at most a fifth of "steps"
               (pilot 100 against 2950)
  P2           goal in the far corner: "plans" has a lower average quality over 40 000 moves than "steps" (pilot: twice the moves until 80 %)
  P3           "look", where plans only guide random choices, needs fewer moves than "steps" for both goals, by a factor of 1.3 or more in the mean (pilot 1.7 and 1.7)
  P4           in the corner "both" is worse than "look", although it learns the single moves from the same kind of data (pilot 18 400 against 6 300 moves)
  P5           32 skills, not tried in the pilot: their information stays below 2.6 of at most 3.47 nats, and more than a tenth of the places
               is still reached at less than 90 % of the best value by every skill
               With 30 seeds a difference in average quality of about 0.08 is seen at two standard errors
"""
import json
import sys
import types
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

warnings.simplefilter("error")
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
rng = np.random.default_rng(650)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"65-{name.replace(' ', '-')}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


P = s.house()
assert np.allclose(P.sum(axis=2), 1) and s.N == 68
plans = s.door_plans(P)
steps = s.GAMMA * P.transpose(1, 0, 2)
EDGES = P.cumsum(axis=2)


def moved(at, move):
    """Many robots make one move each."""
    return np.minimum((rng.random((len(at), 1)) >= EDGES[at, move]).sum(axis=1), s.N - 1)


# ---------------------------------------------------------------- a plan as one move
many, worst = 20_000, 0
for k, goal, start in ((0, s.CORNER, s.START), (1, s.CORNER, s.START), (7, s.CORNER, s.INDEX[4, 7]), (6, s.INDEX[7, 7], s.INDEX[6, 4])):
    inside, moves, door = plans[k]
    at, discount, on = np.full(many, start), np.ones(many), np.ones(many, bool)
    for _ in range(1000):
        at[on] = moved(at[on], moves[at[on]])
        discount[on] *= s.GAMMA
        on &= inside[at] & (at != goal)
        if not on.any():
            break
    table = s.as_one_move(P, plans[k], goal)[start]
    for place in np.unique(at):
        got = discount * (at == place)
        if (at == place).sum() > 30:
            worst = max(worst, abs(got.mean() - table[place]) / (got.std() / many**0.5))
    assert set(np.flatnonzero(table > 1e-9)) >= set(np.unique(at))
    if k == 1:
        example = float(discount.mean()), float(np.mean(np.log(discount) / np.log(s.GAMMA)))
check("correctness", "long move", worst < 4, f"largest difference {worst:.1f} standard errors over 4 plans")

gap = over = 0
for goal in range(s.N):
    long = np.array([s.as_one_move(P, plan, goal) for plan in plans])
    alone, mixed, only = (s.solve(c, goal)[-1] for c in (steps, np.concatenate([steps, long]), long))
    gap, over = max(gap, np.abs(alone - mixed).max()), max(over, (only - alone).max())
v = s.solve(steps, s.CORNER)[-1]
best_move = (steps @ np.where(np.arange(s.N) == s.CORNER, 1, v)).argmax(axis=0)
at, discount = np.full(many, s.START), np.ones(many)
for _ in range(600):
    on = at != s.CORNER
    at[on] = moved(at[on], best_move[at[on]])
    discount[on] *= s.GAMMA
off = abs(discount.mean() - v[s.START]) / (discount.std() / many**0.5)
check("correctness", "planning", gap < 1e-8 and over < 1e-8 and off < 4, f"largest change by adding plans {gap:.0e}, plans alone better by at most {over:.0e}; start {v[s.START]:.4f}, simulated {discount.mean():.4f}, {off:.1f} standard errors")

goals, table, sweeps = {"door": s.DOOR, "corner": s.CORNER}, {}, {}
choices, allowed = {}, np.concatenate([np.ones((4, s.N), bool), [plan[0] for plan in plans]])
for name, goal in goals.items():
    long = np.array([s.as_one_move(P, plan, goal) for plan in plans])
    choices[name] = np.concatenate([steps, long])
    for label, c in (("steps", steps), ("both", choices[name]), ("plans", long)):
        history = s.solve(c, goal)
        sweeps[name, label] = history
        table[f"{name} {label}"] = [round(float(history[-1][s.START]), 3), next(k for k, w in enumerate(history, 1) if abs(w[s.START] - history[-1][s.START]) < 0.01)]
lengths = {}
for name, goal in goals.items():                                   # the mean number of moves of the best plan, from a linear system
    pick = (steps @ np.where(np.arange(s.N) == goal, 1, sweeps[name, "steps"][-1])).argmax(axis=0)
    walk = P[np.arange(s.N), pick].copy()
    walk[:, goal] = 0
    lengths[name] = round(float(np.linalg.solve(np.eye(s.N) - walk, np.ones(s.N))[s.START]), 1)
print("      value of the start, and sweeps until it is within 0.01:", table, "moves of a run", lengths, "; plan 1 from the start:", example)


def exact_q(table_, goal):
    v_ = s.solve(table_, goal)[-1]
    q_ = (table_ @ v_).T
    return np.where(allowed.T, q_, -1), v_


# ---------------------------------------------------------------- learning goes where it should
truth, best = exact_q(choices["door"], s.DOOR)
budget = 100_000 if smoke else 300_000
runs = 1 if smoke else 2
learned = np.mean([s.learn(P, plans, s.DOOR, budget, np.random.default_rng([7, i]), "plans", alpha=0.02, epsilon=0.5)[-1][s.START] for i in range(runs)], axis=0)
use = [4, 5]
off_door = np.abs(learned - truth[s.START])[use].max()
check("correctness", "fixed point", off_door < (0.05 if smoke else 0.03), f"values of the two plans at the start, learned {learned[use].round(3)}, exact {truth[s.START][use].round(3)}")

gamma, s.GAMMA = s.GAMMA, 1 - 1e-13                                # the chance to end in a place, without discount
ends = {name: np.array([s.as_one_move(P, plan, goal) for plan in plans]) for name, goal in goals.items()}
s.GAMMA = gamma
wrong_q = {name: exact_q(np.concatenate([steps, gamma * ends[name]]), goal) for name, goal in goals.items()}
learned = np.mean([s.learn(P, plans, s.DOOR, budget, np.random.default_rng([8, i]), "plans", alpha=0.02, epsilon=0.5, forget=True)[-1][s.START] for i in range(runs)], axis=0)
off_door = np.abs(learned - wrong_q["door"][0][s.START])[use].max()
belief = {name: [round(float(v_[s.START]), 3), round(float(s.worth(q_, choices[name], goals[name])), 3)] for name, (q_, v_) in wrong_q.items()}
check("correctness", "forgotten", off_door < (0.05 if smoke else 0.03), f"learned {learned[use].round(3)}, predicted {wrong_q['door'][0][s.START][use].round(3)}; believed and true value of the start {belief}")

# ---------------------------------------------------------------- how long a robot without values searches
def simulate_search(goal, share, runs_):
    at, moves_made, plan_of = np.full(runs_, s.START), np.zeros(runs_), np.full(runs_, -1)
    inside_, moves_ = np.array([p[0] for p in plans]), np.array([p[1] for p in plans])
    going = at != goal
    while going.any():
        who = np.flatnonzero(going)
        free = who[plan_of[who] < 0]
        weight = np.concatenate([np.ones((len(free), 4)), (rng.random(len(free)) < share)[:, None] * inside_[:, at[free]].T], axis=1).cumsum(axis=1)
        pick = (rng.random((len(free), 1)) * weight[:, -1:] >= weight).sum(axis=1)
        plan_of[free] = pick - 4
        move = np.empty(runs_, int)
        move[free] = pick
        on_plan = who[plan_of[who] >= 0]
        move[on_plan] = moves_[plan_of[on_plan], at[on_plan]]
        at[who] = moved(at[who], move[who])
        moves_made[who] += 1
        plan_of[who] = np.where((plan_of[who] >= 0) & inside_[np.maximum(plan_of[who], 0), at[who]], plan_of[who], -1)
        going = at != goal
    return moves_made


found, worst = {}, 0
for name, goal in goals.items():
    found[name] = [round(s.search_time(P, plans, goal, share)) for share in (0, 0.1, 1)]
    for share in (0, 0.1, 1):
        times = simulate_search(goal, share, 500 if smoke else 2000)
        worst = max(worst, abs(times.mean() - s.search_time(P, plans, goal, share)) / (times.std() / len(times)**0.5))
faster = int(sum(s.search_time(P, plans, goal, 1) < s.search_time(P, plans, goal, 0) for goal in range(s.N) if goal != s.START))
check("correctness", "search", worst < 4, f"moves until the goal with single moves, 10 % plans, all choices: {found}; largest of 6 differences {worst:.1f} standard errors; plans find {faster} of 67 goals faster")

# ---------------------------------------------------------------- four learners
SEEDS, BUDGET = (3, 6000) if smoke else (30, 40_000)
learners, curves = {}, {}
two = get_context("fork")                                          # two processes, each run has its own seed, so the results do not depend on it


def one_run(name, how, seed):
    return s.learn(P, plans, goals[name], BUDGET, np.random.default_rng([seed, 65]), how, watch=lambda q: s.worth(q, choices[name], goals[name]))


for name, goal in goals.items():
    top = s.solve(steps, goal)[-1][s.START]
    for how in ("steps", "look", "plans", "both"):
        with two.Pool(2) as pool:
            runs_ = np.array(pool.starmap(one_run, [(name, how, seed) for seed in range(SEEDS)], chunksize=1)) / top
        first = np.array([100 * np.flatnonzero(row >= 0.8)[0] if (row >= 0.8).any() else BUDGET for row in runs_])
        quality = runs_.mean(axis=1)
        curves[f"{name} {how}"] = runs_
        learners[f"{name} {how}"] = {"median": float(np.median(first)), "mean": float(first.mean()), "mean se": float(first.std(ddof=1) / SEEDS**0.5), "quality": float(quality.mean()), "quality se": float(quality.std(ddof=1) / SEEDS**0.5),
                                     "never": int((first == BUDGET).sum()), "slow": int((first > 2000).sum())}
        print(f"      {name:6s} {how:5s}", {k: round(x, 3) for k, x in learners[f"{name} {how}"].items()}, flush=True)
# exercise 7: a plan is cut short where another choice has a higher value; judged with the same rule
source = (here / "scratch.py").read_text()
rule = "or not plans[choice - 4][0][s]:"
assert source.count(rule) == 1
cutting = {}
for label, more in (("cut", ""), ("cut where learned", " and q[s, choice] > 0")):
    cutting[label] = types.ModuleType("cutting")
    exec(source.replace(rule, rule[:-1] + " or q[s].max() > q[s, choice] + 1e-12" + more + ":"), cutting[label].__dict__)


def cut_worth(q, goal, label):
    tables = []
    for k, (inside, moves, _) in enumerate(plans):
        stop = q.max(axis=1) > q[:, 4 + k] + 1e-12
        if label == "cut where learned":
            stop &= q[:, 4 + k] > 0
        on = inside & ~stop
        on[goal] = False
        step = s.GAMMA * P[np.arange(s.N), moves]
        tables.append(np.linalg.solve(np.eye(s.N) - step * on, step * ~on) * inside[:, None])
    return s.worth(q, np.concatenate([steps, tables]), goal)


def one_cut(name, label, seed):
    return np.mean(cutting[label].learn(P, plans, goals[name], BUDGET, np.random.default_rng([seed, 65]), "plans", watch=lambda q: cut_worth(q, goals[name], label)))


few = min(SEEDS, 10)
for name, label in (("door", "cut"), ("door", "cut where learned"), ("corner", "cut")):
    goal = goals[name]
    top = s.solve(steps, goal)[-1][s.START]
    with two.Pool(2) as pool:
        quality = np.array(pool.starmap(one_cut, [(name, label, seed) for seed in range(few)], chunksize=1)) / top
    whole = curves[f"{name} plans"][:few].mean(axis=1)
    learners[f"{name} {label}"] = {"quality": float(quality.mean()), "whole": float(whole.mean()), "difference se": float((quality - whole).std(ddof=1) / few**0.5)}
    print(f"      {name:6s} plans, {label}: quality {quality.mean():.3f}, whole plans with the same seeds {whole.mean():.3f}, standard error of the difference {learners[f'{name} {label}']['difference se']:.3f}", flush=True)
if not smoke:
    d, c = ({how: learners[f"{name} {how}"] for how in ("steps", "look", "plans", "both")} for name in goals)
    check("prediction", "P1", d["plans"]["median"] <= d["steps"]["median"] / 5, f"median {d['plans']['median']:.0f} against {d['steps']['median']:.0f} moves")
    check("prediction", "P2", c["plans"]["quality"] < c["steps"]["quality"], f"{c['plans']['quality']:.2f} against {c['steps']['quality']:.2f}, standard errors {c['plans']['quality se']:.2f} and {c['steps']['quality se']:.2f}")
    check("prediction", "P3", all(x["steps"]["mean"] >= 1.3 * x["look"]["mean"] for x in (d, c)), f"factors {d['steps']['mean'] / d['look']['mean']:.1f} and {c['steps']['mean'] / c['look']['mean']:.1f}")
    check("prediction", "P4", c["both"]["quality"] < c["look"]["quality"], f"quality {c['both']['quality']:.2f} against {c['look']['quality']:.2f}, standard errors {c['both']['quality se']:.2f} and {c['look']['quality se']:.2f}")

# ---------------------------------------------------------------- skills
MIDDLE = s.INDEX[2, 4]
skill = rng.dirichlet(np.ones(4), size=s.N)
seen = s.presence(P, skill, MIDDLE)
lives, at = 100_000, np.full(100_000, MIDDLE)                       # a run goes on with chance gamma after each arrival, and we note where it ends
final, on = np.zeros(lives, int), np.ones(lives, bool)
while on.any():
    pick = (rng.random((on.sum(), 1)) >= skill[at[on]].cumsum(axis=1)[:, :-1]).sum(axis=1)
    at[on] = moved(at[on], pick)
    stop = on & (rng.random(lives) >= s.GAMMA)
    final[stop] = at[stop]
    on &= ~stop
rate = np.bincount(final, minlength=s.N) / lives
worst = (np.abs(rate - seen) / np.sqrt(np.maximum(seen * (1 - seen), 1e-5) / lives)).max()
check("correctness", "presence", worst < 4.5 and abs(seen.sum() - 1) < 1e-12, f"largest of 68 differences {worst:.1f} standard errors")


def objective(skills_, seen_, noise):
    """Information plus noise times entropy, from the definition H(Z) - H(Z | S) and a sum over the time before each move."""
    joint = seen_ / len(seen_)
    info = np.log(len(seen_)) + (joint * np.log(np.maximum(joint / joint.sum(axis=0), 1e-300))).sum()
    entropy = 0
    for skill_ in skills_:
        before = (1 - s.GAMMA) * np.linalg.solve(np.eye(s.N) - s.GAMMA * np.einsum("sa,sax->sx", skill_, P).T, np.eye(s.N)[MIDDLE])
        entropy += before @ -(skill_ * np.log(np.maximum(skill_, 1e-300))).sum(axis=1) / len(skills_)
    return info, info + noise * entropy


def practise_all(reward_, noise, sweeps_=250):
    """practise of scratch.py for all skills at once, only to save time. Both are compared for 2, 4 and 8 skills."""
    v_ = np.zeros(reward_.shape)
    for _ in range(sweeps_):
        q = ((reward_ + s.GAMMA * v_) @ P.reshape(-1, s.N).T).reshape(len(v_), s.N, 4)
        top_ = q.max(axis=2, keepdims=True)
        weight = np.exp((q - top_) / noise)
        v_ = top_[..., 0] + noise * np.log(weight.sum(axis=2))
    return weight / weight.sum(axis=2, keepdims=True)


direct = np.array([1.0 if g == MIDDLE else s.solve(steps, g)[-1][MIDDLE] for g in range(s.N)])


def reach(skill_):
    """For every place, the expected discount until a skill arrives there."""
    step, out = s.GAMMA * np.einsum("sa,sax->sx", skill_, P), np.ones(s.N)
    for g in range(s.N):
        if g != MIDDLE:
            other = step.copy()
            other[:, g] = 0
            out[g] = np.linalg.solve(np.eye(s.N) - other, step[:, g])[MIDDLE]
    return out


others, falls, excess, info_gap, useful, pictures = np.arange(s.N) != MIDDLE, 0, -9, 0, {}, {}
aimless = float((reach(np.full((s.N, 4), 0.25)) / direct)[others].mean())
for count in ((2, 4) if smoke else (2, 4, 8, 16, 32)):
    rows = []
    for seed in range(2 if smoke else 10):
        r = np.random.default_rng([seed, count, 65])
        now, _ = s.diverse(P, count, r, rounds=0)
        track, last = [], None
        for round_ in range(6 if smoke else 40):
            seen = np.array([s.presence(P, skill_, MIDDLE) for skill_ in now])
            info, value_ = objective(now, seen, 0.1)
            track.append((info, value_))
            if seed == 0 and round_ < 13:
                pictures.setdefault(str(count), []).append({"info": round(info, 3), "share": np.round(seen / seen.sum(axis=0), 3).T.tolist()})
            reward = np.log(count * seen / seen.sum(axis=0) + 1e-12)
            now = practise_all(reward, 0.1)
        if count <= 8:                                             # the program of the chapter does the same rounds
            again, history = s.diverse(P, count, np.random.default_rng([seed, count, 65]), rounds=len(track))
            info_gap = max(info_gap, np.abs(again - now).max(), max(abs(a[0] - b[0]) for a, b in zip(track, history)))
        falls, excess = min(falls, np.diff([x[1] for x in track]).min()), max(excess, max(x[0] for x in track) - np.log(count))
        reached = np.array([reach(skill_) for skill_ in now]).max(axis=0) / direct
        rows.append((track[-1][0], reached[others].mean(), (reached[others] >= 0.9).mean(), reached.min()))
    useful[count] = np.array(rows).mean(axis=0).round(4).tolist() + [float(np.array(rows)[:, 0].max()), float(np.array(rows)[:, 2].max())]
    print(f"      {count:2d} skills: information {useful[count][0]:.2f} of {np.log(count):.2f} nats, best skill for a place {useful[count][1]:.2f} of the best value, {100 * useful[count][2]:.0f} % of the places at 90 % or more", flush=True)
check("correctness", "climbing", falls > -1e-7 and excess < 0 and info_gap < 1e-6, f"largest fall {-falls:.0e}, largest information minus ln(count) {excess:.3f}, two ways to compute it differ by {info_gap:.0e}")

seen = np.array([s.presence(P, w, MIDDLE) for w in rng.dirichlet(np.ones(4), size=(4, s.N))])
reward = np.log(4 * seen / seen.sum(axis=0))[0]
skill = s.practise(P, reward, 0.1)


def score(skill_):
    before = np.linalg.solve(np.eye(s.N) - s.GAMMA * np.einsum("sa,sax->sx", skill_, P).T, np.eye(s.N)[MIDDLE])
    gain = np.einsum("sa,sax,x->s", skill_, P, reward) - 0.1 * (skill_ * np.log(np.maximum(skill_, 1e-300))).sum(axis=1)
    return before @ gain


top = score(skill)
tries = max(score((1 - w) * skill + w * rng.dirichlet(np.ones(4) * 0.5, size=s.N)) for w in (0.01, 0.1, 0.5) for _ in range(100))
check("correctness", "practise", tries <= top + 1e-9, f"objective {top:.4f}, best of 300 changes {tries:.4f}")
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == 6, f"problems found: {problems}")
if not smoke:
    check("prediction", "P5", useful[32][4] < 2.6 and useful[32][5] < 0.9, f"largest information {useful[32][4]:.2f} of 3.47 nats, at most {100 * useful[32][5]:.0f} % of the places at 90 % or more")

# ---------------------------------------------------------------- what the page and the figures read
if not smoke:
    page = {"places": [list(p) for p in s.PLACES], "doors": [list(d) for d in s.DOORS], "plans": [{"inside": np.flatnonzero(i).tolist(), "moves": m.tolist(), "door": d} for i, m, d in plans],
            "sweeps": {f"{a} {b}": h[:41].round(4).tolist() for (a, b), h in sweeps.items()}, "skills": {k: v_ for k, v_ in pictures.items() if k != "32"}, "best": {n: round(float(sweeps[n, "steps"][-1][s.START]), 5) for n in goals}}
    (here / "data/skills.json").write_text(json.dumps(page) + "\n")
    np.savez_compressed(here / "data/figures.npz", **{k: v_.astype(np.float32) for k, v_ in curves.items()}, useful=np.array([[k, *v_] for k, v_ in useful.items()]), aimless=aimless)

one_door = s.as_one_move(P, plans[1], s.CORNER)[s.START]
real = {"table": table, "belief": belief, "aimless": round(aimless, 2), "found": found, "faster": faster, "lengths": lengths, "one door": round(float(one_door.sum()), 2), "one door moves": round(example[1], 1)}
print("      numbers:", real)
want = {"table": {"door steps": [0.515, 20], "door both": [0.515, 2], "door plans": [0.515, 2], "corner steps": [0.352, 27], "corner both": [0.352, 14], "corner plans": [0.0, 1]}, "belief": {"door": [0.902, 0.515], "corner": [0.652, 0.347]},
        "aimless": 0.12, "found": {"door": [420, 173, 42], "corner": [682, 549, 8679]}, "faster": 35, "lengths": {"door": 13.1, "corner": 20.6}, "one door": 0.72, "one door moves": 6.5}
if not smoke:                                                     # numbers that need the full run
    want |= {"learners": {"door steps": [3900, 6100, 1500, 0.86], "door look": [1800, 2000, 300, 0.94], "door plans": [200, 5500, 2200, 0.94], "door both": [200, 5000, 2000, 0.95],
                          "corner steps": [6400, 7800, 700, 0.77], "corner look": [4450, 5500, 700, 0.83], "corner plans": [22350, 22900, 2200, 0.51], "corner both": [14550, 16700, 1600, 0.57]},
             "slow": [9, 3], "detour": [0.67] * 9, "cut": [0.68, 0.97, 0.92, 0.45, 0.5], "skills": {2: [0.68, 0.27, 3], 4: [1.29, 0.46, 17], 8: [1.82, 0.63, 36], 16: [2.2, 0.84, 66], 32: [2.37, 0.92, 83]}, "best seed": [2.42, 91]}
    slow = [row for row in curves["door plans"] if not (row[:21] >= 0.8).any()]
    first = [np.flatnonzero(row >= 0.8)[0] if (row >= 0.8).any() else len(row) for row in slow]
    real |= {"learners": {k: [round(v_["median"]), int(v_["mean"] / 100 + 0.5) * 100, int(v_["mean se"] / 100 + 0.5) * 100, round(v_["quality"], 2)] for k, v_ in learners.items() if "median" in v_},
             "slow": [learners["door plans"]["slow"], learners["door plans"]["never"]], "detour": [round(float(np.median(row[2:k])), 2) for row, k in zip(slow, first)],
             "cut": [round(learners[a][b], 2) for a, b in (("door cut", "quality"), ("door cut", "whole"), ("door cut where learned", "quality"), ("corner cut", "quality"), ("corner cut", "whole"))],
             "skills": {k: [round(v_[0], 2), round(v_[1], 2), round(100 * v_[2])] for k, v_ in useful.items()}, "best seed": [round(useful[32][4], 2), round(100 * useful[32][5])]}
wrong = {k: (real.get(k), want[k]) for k in want if real.get(k) != want[k]}
check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))
results.update(learners=learners, useful={str(k): v_ for k, v_ in useful.items()}, numbers=real)
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
