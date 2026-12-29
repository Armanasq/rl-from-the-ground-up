"""The training runs of chapter 26, one process per task, on the graphics card if there is one.   python runs.py [--smoke | --pilot | --after]

details    ppo() with one change at a time. Every variant gets the same five step sizes with the same five seeds, and then 20 new seeds with the step size that was best for it
far        how far a policy moves in one update, with and without clipping, ten seeds and three step sizes (CartPole)
reference  the settings of ppo.py in CleanRL (500 000 moves), ten seeds
after      two questions that came up when the results were there: does the variant "clock is an end" fail on Acrobot because of its step size,
           and is the clock the reason why the published result on CartPole is below ours? About ten minutes, writes data/after.json
Writes data/runs.json. The measure is the average return during the training: ten windows of equal length, the average of the runs that ended in each, and the average of the ten.
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

here = Path(__file__).parent
smoke, pilot = "--smoke" in sys.argv, "--pilot" in sys.argv
LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2) if pilot else (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)      # the pilot had its best sizes at the upper edge
VARIANTS = {"all": {}, "no clipping": {"clip": float("inf")}, "one pass": {"epochs": 1}, "no normalising": {"normalise": False}, "constant step": {"anneal": False},
            "usual start": {"orthogonal": False}, "no limit on the slope": {"max_norm": float("inf")}, "no bonus": {"bonus": 0.0}, "critic clipped": {"clip_value": 0.2},
            "whole returns": {"lam": 1.0}, "clock is an end": {"clock": True, "starts": True}, "ten passes": {"epochs": 10}, "ten passes, no clipping": {"epochs": 10, "clip": float("inf")}}
MOVES, SEEDS, FRESH = (5120, 1, 2) if smoke else (102_400, 3, 0) if pilot else (102_400, 5, 20)
WINDOWS = 10


def measure(runs, learner, moves):
    """The average return in ten windows, and of the last 100 runs."""
    import numpy as np
    mine = runs[runs[:, 0] == learner]
    curve = [mine[(mine[:, 1] > a) & (mine[:, 1] <= a + moves / WINDOWS), 2] for a in np.arange(WINDOWS) * moves / WINDOWS]
    curve = [float(x.mean()) if len(x) else None for x in curve]
    for k in range(WINDOWS):                                      # no run ended in this window: take the one before
        if curve[k] is None:
            curve[k] = curve[k - 1] if k else float(mine[0, 2]) if len(mine) else 0.0
    return {"curve": curve, "area": float(np.mean(curve)), "last": float(mine[-100:, 2].mean())}


def far(make, jobs):
    """After every update: the KL divergence, the share of moves with a ratio outside of 0.8 to 1.2 and the largest ratio, averaged over the training."""
    import torch

    import many
    rows = []

    def watch(update, actor, critic, columns, rows_):
        states, actions, old = columns[:3]
        with torch.no_grad():
            new = torch.log_softmax(many.forward(actor, states), -1).gather(-1, actions[..., None])[..., 0]
        ratio = (new - old).exp()
        for i, r in enumerate(rows_):
            mine = ratio[i, torch.from_numpy(r).to(ratio.device)]
            rows.append((i, (mine - 1 - mine.log()).mean().item(), ((mine < 0.8) | (mine > 1.2)).float().mean().item(), mine.max().item()))
    runs, _, _ = many.ppo(make, jobs, MOVES, watch=lambda update, actor, critic, columns, rows: watch(update, actor, critic, columns, rows))
    result = []
    for i, job in enumerate(jobs):
        mine = [row[1:] for row in rows if row[0] == i]
        kl, outside, largest = zip(*mine)
        result.append({"clip": job["clip"] if job["clip"] < 9 else None, "lr": job["lr"], "kl": sum(kl) / len(kl), "outside": sum(outside) / len(outside), "largest": sorted(largest)[len(largest) // 2], "worst": max(largest)} | measure(runs, i, MOVES))
    return result


def task(name):
    import gymnasium as gym
    import numpy as np
    import torch

    import many
    torch.set_num_threads(1)
    start = time.time()
    make = many.Acrobats if name == "Acrobot" else lambda n: gym.make_vec("CartPole-v1", num_envs=n)
    base = 9000 if pilot else 0

    def train(jobs, moves):
        """All jobs, those with equally many passes together and at most 300 at once."""
        rows, order = {}, sorted(range(len(jobs)), key=lambda i: jobs[i].get("epochs", 4))
        while order:
            part = [i for i in order[:300] if jobs[i].get("epochs", 4) == jobs[order[0]].get("epochs", 4)]
            order = order[len(part):]
            runs, _, _ = many.ppo(make, [jobs[i] for i in part], moves)
            rows |= {i: measure(runs, k, moves) for k, i in enumerate(part)}
            print(f"{name}: {len(rows)} of {len(jobs)} learners after {time.time() - start:.0f} s", flush=True)
        return [rows[i] for i in range(len(jobs))]

    lrs = LRS[2:3] if smoke else LRS
    jobs = [{"variant": v, "lr": lr, "seed": base + seed} for v in VARIANTS for lr in lrs for seed in range(SEEDS)]
    strip = lambda job: VARIANTS[job["variant"]] | {"lr": job["lr"], "seed": job["seed"]}
    result = {"tuning": [job | row for job, row in zip(jobs, train([strip(j) for j in jobs], MOVES))]}
    area = lambda v, lr: np.mean([x["area"] for x in result["tuning"] if (x["variant"], x["lr"]) == (v, lr)])
    result["best"] = {v: max(lrs, key=lambda lr: area(v, lr)) for v in VARIANTS}
    for v in VARIANTS:
        print(f"{name}, {v}: ", {lr: round(float(area(v, lr)), 1) for lr in lrs}, flush=True)
    if not pilot:
        jobs = [{"variant": v, "lr": result["best"][v], "seed": 1000 + seed} for v in VARIANTS for seed in range(FRESH)]
        result["fresh"] = [job | row for job, row in zip(jobs, train([strip(j) for j in jobs], MOVES))]
        if name == "CartPole":
            result["far"] = far(make, [{"lr": lr, "clip": clip, "seed": 3000 + seed} for clip in (0.2, float("inf")) for lr in LRS[1:4] for seed in range(1 if smoke else 10)])
        jobs = [{"seed": 2000 + seed, "clip_value": 0.2} for seed in range(2 if smoke else 10)]
        result["reference"] = train(jobs, 5120 if smoke else 500_000)
    result["seconds"] = time.time() - start
    return name, result


def after(name):
    import gymnasium as gym
    import torch

    import many
    torch.set_num_threads(1)
    if name == "Acrobot":
        jobs, moves, make = [VARIANTS["clock is an end"] | {"lr": 0.003, "seed": 1000 + seed} for seed in range(20)], 102_400, many.Acrobats
    else:
        jobs = [{"clip_value": 0.2, "clock": True, "starts": starts, "seed": 2000 + seed} for starts in (False, True) for seed in range(10)]
        moves, make = 500_000, lambda n: gym.make_vec("CartPole-v1", num_envs=n)
    runs, _, _ = many.ppo(make, jobs, moves)
    return name, [job | measure(runs, i, moves) for i, job in enumerate(jobs)]


if __name__ == "__main__" and "--after" in sys.argv:
    with get_context("spawn").Pool(2) as pool:
        (here / "data/after.json").write_text(json.dumps(dict(pool.imap_unordered(after, ["CartPole", "Acrobot"]))) + "\n")
elif __name__ == "__main__":
    with get_context("spawn").Pool(2) as pool:
        results = dict(pool.imap_unordered(task, ["CartPole", "Acrobot"]))
    (here / f"data/runs{'.smoke' if smoke else '.pilot' if pilot else ''}.json").write_text(json.dumps(results) + "\n")
