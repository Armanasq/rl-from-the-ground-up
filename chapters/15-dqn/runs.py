"""The training runs of chapter 15, in 3 processes. Writes data/runs.json, which validate.py and figures.py read.   python runs.py [--smoke | --nets]

Seven learners on CartPole, the same settings except for what the name says. 10 seeds each.
--nets repeats seed 0 of "both" and keeps its network at five moments in data/nets.json, for the film and the page.
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
LONG, SHORT, SEEDS = (6000, 6000, 1) if smoke else (100_000, 40_000, 10)
LEARNERS = {
    "both": (LONG, {}),
    "no memory": (LONG, {"replay": False}),
    "no copy": (LONG, {"period": 4}),                              # copied after every update
    "neither": (LONG, {"replay": False, "period": 4}),
    "one by one": (SHORT, {"replay": False, "period": 1, "batch": 1, "every": 1, "warmup": 1}),
    "both, clipped": (SHORT, {"clip": True}),
    "no copy, clipped": (SHORT, {"period": 4, "clip": True}),
}


def one(job):
    import gymnasium as gym
    import torch

    import scratch as s
    torch.set_num_threads(1)
    name, seed = job
    steps, settings = LEARNERS[name]
    settings = dict(settings)
    if settings.pop("clip", False):
        settings["loss"] = s.clipped_loss
    start = time.time()
    _, history = s.train(gym.make("CartPole-v1"), steps, seed, test=s.test_poles, **settings)
    return name, seed, history, time.time() - start


def nets():
    import gymnasium as gym
    import torch

    import scratch as s
    torch.set_num_threads(1)
    kept = []

    def test(net):
        kept.append([p.detach().numpy().round(4).tolist() for p in net.parameters()])
        return s.test_poles(net)
    _, history = s.train(gym.make("CartPole-v1"), LONG, 0, test=test)
    want = (1, 4, 8, 12, 20)                               # tests are 5000 steps apart
    rows = [{"step": history[i - 1][0], "moves": history[i - 1][1], "q": history[i - 1][2], "weights": kept[i - 1]} for i in want]
    (here / "data/nets.json").write_text(json.dumps(rows, separators=(",", ":")).replace(" ", "") + "\n")
    print([(r["step"], r["moves"], round(r["q"], 1)) for r in rows])


if __name__ == "__main__" and "--nets" in sys.argv:
    nets()
elif __name__ == "__main__":
    out = {name: {} for name in LEARNERS}
    with get_context("spawn").Pool(3) as pool:
        for name, seed, history, seconds in pool.imap_unordered(one, [(name, seed) for seed in range(SEEDS) for name in LEARNERS], chunksize=1):
            out[name][seed] = history
            print(f"{name:17s} seed {seed}: last {history[-1][1]:.0f} moves, Q {history[-1][2]:.3g}, {seconds:.0f} s", flush=True)
    (here / ("data/runs.smoke.json" if smoke else "data/runs.json")).write_text(json.dumps(out) + "\n")
