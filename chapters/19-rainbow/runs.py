"""The training runs of chapter 19, on the graphics card in 2 processes (about 0.6 GB each).   python runs.py [--smoke | --pilot] [--only NAME]

One process trains the ten networks of a learner side by side. Every 250 updates each network plays 64 games of 250 moves without random moves.
learn   plain (the DQN of chapter 15 with pictures), all six parts, all without one part, plain with a single picture, and plain with priority (added after the other results)
film    one plain network plays 60 moves before, during and after training
Writes data/runs.json: for every learner the tests (tests, seeds) and, after training, the share of best moves in the states where the moves differ, and the error of the values.
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

here = Path(__file__).parent
smoke, pilot, only = "--smoke" in sys.argv, "--pilot" in sys.argv, sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
UPDATES, SEEDS, BATCH, EVERY = (40, 2, 128, 20) if smoke else (3000, 10, 128, 250)
PARTS = ("double", "priority", "dueling", "steps", "bins", "noisy")
RATE = {"plain": 2e-3, "all": 2e-3}                         # the best of five for both learners together, in a pilot with other seeds
JOBS = ["all", "plain", *(f"all without {part}" for part in PARTS), "one picture", "plain with priority", "film"]


def one(name):
    import torch

    import scratch as s
    torch.set_num_threads(1)
    start, device = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    parts = ["priority"] if name == "plain with priority" else [p for p in PARTS if name.startswith("all") and not name.endswith(p)]
    pictures, lr = 1 if name == "one picture" else 2, RATE["all" if parts else "plain"]
    if name == "film":
        shown = []

        def record(values):
            torch.manual_seed(7)
            game, frames = s.Catch(1, device), []
            before = now = game.picture()
            for _ in range(60):
                q = values(torch.stack([before, now], 1)[None])[0, 0]
                frames.append([(2 * now[0]).int().flatten().tolist(), q.cpu().numpy().round(2).tolist()])
                game.step(q.argmax()[None])
                before, now = now, game.picture()
            shown.append(frames)
        s.train((), 1, UPDATES, batch=BATCH, lr=lr, seed=500, device=device, test=record, every=EVERY)
        return name, {"frames": [shown[k] for k in (0, 3, len(shown) - 1)] if not smoke else shown}, time.time() - start

    def test(values):
        choose = (lambda x: x) if pictures == 2 else (lambda x: x[:, 1:])
        return s.test_play(lambda x: values(x if pictures == 2 else x[:, :, 1:]), SEEDS, 64, 250, device)
    values, history = s.train(parts, SEEDS, UPDATES, batch=BATCH, lr=lr, seed=900 if pilot else 100, pictures=pictures, device=device, test=test, every=EVERY)
    # Compared with the truth: the best values with gamma 0.95, while the networks play.
    truth, game = torch.tensor(s.perfect(gamma=0.95)[0], device=device), s.Catch(SEEDS * 64, device)
    right, counts, off, before = 0, 0, 0, game.picture()
    now = before
    for _ in range(100 if smoke else 500):
        x = torch.stack([before, now], 1)[:, 2 - pictures:]
        q, exact = values(x.view(SEEDS, 64, *x.shape[1:])).view(-1, 3), s.look_up(truth, game)
        action = q.argmax(1)
        matters = exact.max(1).values - exact.min(1).values > 1e-3                          # often every move is as good as the others
        right, counts = right + (matters & (exact.gather(1, action[:, None])[:, 0] > exact.max(1).values - 1e-3)), counts + matters
        off = off + (q.max(1).values - exact.max(1).values).abs()
        game.step(action)
        before, now = now, game.picture()
    n = 100 if smoke else 500
    total = lambda v: v.view(SEEDS, 64).double().sum(1)
    mean = lambda v, count: [round(x, 4) for x in (total(v) / count).tolist()]
    memory = torch.cuda.max_memory_reserved() / 2 ** 20 if torch.cuda.is_available() else 0
    return name, {"tests": [[round(x, 4) for x in h.tolist()] for h in history], "best moves": mean(right, total(counts)), "error": mean(off, 64 * n), "seconds": round(time.time() - start), "MB": round(memory)}, time.time() - start


if __name__ == "__main__":
    file = here / f"data/runs{'.smoke' if smoke else '.pilot' if pilot else ''}.json"
    out = json.loads(file.read_text()) if only else {}      # one more learner beside those that are there
    with get_context("spawn").Pool(2) as pool:
        for name, rows, seconds in pool.imap_unordered(one, [only] if only else JOBS, chunksize=1):
            out[name] = rows
            print(name, f"last test {rows['tests'][-1]}, best moves {rows['best moves']}, error {rows['error']}, {rows['MB']} MB" if "tests" in rows else "", f"{seconds:.0f} s", flush=True)
    file.write_text(json.dumps(out, separators=(",", ":")) + "\n")
