"""Checks of chapter 20.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  corridor   the formula derived in the text, (2p - 4) / (p (1 - p)), against the linear equations and simulated walks; Sutton and Barto, p. 323 (0.59, -11.6, less than -44 and -82)
  softmax    a hand calculation, and PyTorch's log_softmax with its automatic derivative
  decision   the slope of the average pay for one decision, worked out by hand as 0.375
  runs       the average of many one-run estimates against the exact slopes, all 32 knobs, in standard errors
  visits     against counted visits of simulated runs, discounted and not
  theorem    the policy gradient in the flat against central differences of J, where J comes from the code of chapter 06, for random policies and two discounts
  autograd   the same against PyTorch, which differentiates through the solution of the linear equations
  own knobs  without the factor gamma ** t each room's slopes are only multiplied by a positive number, so the step still goes uphill
  parcel     J worked out by hand for the corridor with the parcel
  ceiling    climbing never passes the best value of chapter 07, and gets within 1 % of it from the even policy
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before they were computed. All three are exact calculations, so there is no scatter and any difference can be seen
  P1         from a habit (97 % for each move of the socket route), climbing to a value of 4.0 in A takes at least 20 times as many steps as from the even policy
  P2         switched corridor, gamma = 0.9: the update without gamma ** t comes to rest within 0.02 of the best share of "right"
  P3         flat, even policy, gamma = 0.9: the angle between the slopes with and without gamma ** t has a cosine of at least 0.9
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
WALKS = 2000 if smoke else 40_000
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"20-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(200)

# ---------------------------------------------------------------- the switched corridor
P, R = s.switched()
curve = lambda p: (2 * p - 4) / (p * (1 - p))
shares = np.linspace(0.02, 0.98, 97)
solved = np.array([s.values(P, R, np.tile([1 - p, p], (3, 1)), 1)[0][0] for p in shares])


def plain_walk(p, r):
    """The corridor written once more, without arrays."""
    place, moves = 0, 0
    while place < 3:
        right = r.random() < p
        if place == 1:
            right = not right
        place = place + 1 if right else max(0, place - 1)
        moves += 1
    return -moves


worst = 0
for p in (0.3, 0.586, 0.9):
    walks = np.array([plain_walk(p, rng) for _ in range(WALKS)])
    worst = max(worst, abs(walks.mean() - curve(p)) / (walks.std() / WALKS ** 0.5))
best = 2 - 2 ** 0.5
check("correctness", "corridor", np.abs(solved - curve(shares)).max() < 1e-9 and worst < 4 and round(best, 2) == 0.59 and int(curve(best) * 10) / 10 == -11.6 and curve(0.95) < -44 and curve(0.05) < -82 and curve(best) >= curve(np.linspace(0.001, 0.999, 9999)).max() - 1e-9,
      f"largest difference {np.abs(solved - curve(shares)).max():.0e}, walks {worst:.1f} standard errors off; best share {best:.4f} with {curve(best):.3f}, at 0.95 {curve(0.95):.1f}, at 0.05 {curve(0.05):.1f}")

# ---------------------------------------------------------------- softmax and its slope
p = s.softmax(np.log([1.0, 2.0, 5.0]))                             # by hand: 1/8, 2/8, 5/8
gap = 0
for _ in range(50):
    h, a = rng.normal(size=4) * 3, int(rng.integers(4))
    t = torch.tensor(h, requires_grad=True)
    logp = torch.log_softmax(t, 0)
    logp[a].backward()
    gap = max(gap, np.abs(s.softmax(h) - logp.detach().exp().numpy()).max(), np.abs(s.log_slope(s.softmax(h), a) - t.grad.numpy()).max())
check("correctness", "softmax", np.allclose(p, [0.125, 0.25, 0.625]) and np.allclose(s.log_slope(p, 1), [-0.125, 0.75, -0.625]) and gap < 1e-12 and np.isfinite(s.softmax(np.array([1000.0, 0.0]))).all(), f"hand calculation right, largest difference to PyTorch {gap:.0e}")

# ---------------------------------------------------------------- one decision
n, share, pay = 10 * WALKS, np.array([0.25, 0.75]), np.array([3.0, 1.0])
got = s.one_decision(share, pay, n, rng)
sd = np.sqrt(0.25 * (3 * 0.75) ** 2 + 0.75 * 0.25 ** 2 - 0.375 ** 2)
check("correctness", "decision", abs(got[0] - 0.375) < 4 * sd / n ** 0.5, f"{got[0]:.4f} against 0.375, standard error {sd / n ** 0.5:.4f}")

# ---------------------------------------------------------------- the flat: runs, visits, the theorem
F, G = s.flat()
even = np.full((8, 4), 0.25)
exact = s.gradient(F, G, even, 1)
sample, seen, seen9 = [], np.zeros(8), np.zeros(8)
for _ in range(WALKS // 2):
    steps = s.run(F, G, even, rng)
    sample.append(s.slope_from_run(steps, even))
    for t, (room, _, _) in enumerate(steps):
        seen[room] += 1
        seen9[room] += 0.9 ** t
sample = np.array(sample)
error = (sample.mean(axis=0) - exact) / (sample.std(axis=0) / len(sample) ** 0.5)
check("correctness", "runs", np.abs(error).max() < 4.5, f"{len(sample)} runs, largest of 32 differences {np.abs(error).max():.1f} standard errors")
off = max(np.abs(seen / len(sample) - s.visits(F, even, 1)).max(), np.abs(seen9 / len(sample) - s.visits(F, even, 0.9)).max())
check("correctness", "visits", off < (0.8 if smoke else 0.2), f"largest difference to the counts {off:.3f}, of {s.visits(F, even, 1).max():.2f} visits in A")
results["score sd"] = float(sample[:, 0, 3].std())

six, gap = s.six, 0
env = six["Flat"]()
for gamma in (1, 0.9):
    for k in range(3 if smoke else 10):
        h = rng.normal(size=(8, 4)) * (k > 0)
        J = lambda x: six["values"](env, {room: dict(zip(s.MOVES, row)) for room, row in zip(s.ROOMS, s.softmax(x))}, gamma)["A"]
        gap = max(gap, np.abs(s.gradient(F, G, s.softmax(h), gamma) - s.numerical(J, h)).max())
check("correctness", "theorem", gap < 1e-6, f"largest difference to the numerical slopes {gap:.0e}, largest slope {np.abs(exact).max():.2f}")

h = torch.tensor(rng.normal(size=(8, 4)), requires_grad=True)
policy, TF, TG = torch.softmax(h, 1), torch.tensor(F), torch.tensor(G)
chain = torch.einsum("sa,san->sn", policy, TF[:, :, :8])
torch.linalg.solve(torch.eye(8, dtype=torch.float64) - 0.9 * chain, (policy * (TF * TG).sum(2)).sum(1))[0].backward()
gap = np.abs(h.grad.numpy() - s.gradient(F, G, policy.detach().numpy(), 0.9)).max()
check("correctness", "autograd", gap < 1e-10, f"largest difference to PyTorch {gap:.0e}")

# ---------------------------------------------------------------- the factor gamma ** t
ok, cosines = True, []
for k in range(100):
    policy = s.softmax(rng.normal(size=(8, 4)) * (k > 0))
    full, bare = s.gradient(F, G, policy, 0.9), s.gradient(F, G, policy, 0.9, discount_visits=False)
    ratio = bare / full
    ok &= bool(np.ptp(ratio, axis=1).max() < 1e-6 * ratio.max() and ratio.min() > 0)
    cosines.append(float((full * bare).sum() / np.linalg.norm(full) / np.linalg.norm(bare)))
check("correctness", "own knobs", ok, f"100 policies, one positive factor per room; cosine for the even policy {cosines[0]:.3f}, lowest {min(cosines):.3f}")

Q, S = s.parcel()
flat_line = lambda p, gamma: p * (1 + 3 * gamma ** 60) - 2 * p * gamma ** 10       # 1 at once, 3 after 60 moves, 2 less after 10
two = lambda p: np.tile([p, 1 - p], (len(Q), 1))
gap = max(abs(s.values(Q, S, two(p), g)[0][0] - flat_line(p, g)) for p in (0, 0.3, 1) for g in (1, 0.9))
full, bare = [s.gradient(Q, S, two(0.5), 0.9, keep).sum(axis=0)[0] for keep in (True, False)]
by_hand = [0.25 * (1 + 3 * 0.9 ** 60 - 2 * 0.9 ** 10), 0.25 * (1 + 3 * 0.9 ** 60 - 2)]
check("correctness", "parcel", gap < 1e-12 and np.allclose([full, bare], by_hand), f"J is {flat_line(1, 1):.0f} without a discount and {flat_line(1, 0.9):.3f} with 0.9; slopes at one half {full:.3f} and {bare:.3f}")
parcel = {keep: s.climb_shared(Q, S, np.zeros(2), 0.5, 400, 0.9, discount_visits=keep)[1] for keep in (True, False)}

lines = np.linspace(0.01, 0.99, 9801)
J9 = np.array([s.values(P, R, np.tile([1 - p, p], (3, 1)), 0.9)[0][0] for p in lines[::7]])
field = np.array([s.gradient(P, R, np.tile([1 - p, p], (3, 1)), 0.9, False).sum(axis=0)[1] for p in lines])
crossing = lines[:-1][np.diff(np.sign(field)) != 0]
top = float(lines[::7][J9.argmax()])
print(f"      switched corridor at 0.9: best share {top:.3f} with {J9.max():.4f}, the bare update rests at {crossing}, worth {s.values(P, R, np.tile([1 - crossing[0], crossing[0]], (3, 1)), 0.9)[0][0]:.4f}")

# ---------------------------------------------------------------- climbing in the flat
best_value = six["flat"]["plan"](env, 400)[-1][1]["A"]
route = [s.MOVES.index(max(c, key=c.get)) for c in six["SOCKET"].values()]
habit = np.zeros((8, 4))
habit[range(8), route] = np.log(0.97 / 0.01)
STEPS = 3000 if smoke else 60_000
paths = {}
for name, start in (("even", np.zeros((8, 4))), ("habit", habit)):
    end, path = s.climb(F, G, start, 0.1, STEPS)
    paths[name] = (np.array(path), "".join(s.MOVES[a][0] for a in end.argmax(axis=1)))
first = {k: int(np.argmax(v[0] >= 4.0)) if v[0].max() >= 4.0 else None for k, v in paths.items()}
print("      steps to 4.0:", first, "routes:", {k: v[1] for k, v in paths.items()}, "values after 0, 100, 1000 and all steps:", {k: np.round(v[0][[0, 100, 1000, -1]], 3) for k, v in paths.items()}, "best", round(best_value, 4))
check("correctness", "ceiling", max(v[0].max() for v in paths.values()) <= best_value + 1e-9 and (smoke or paths["even"][0][-1] > 0.99 * best_value) and np.diff(paths["even"][0]).min() > -1e-9, f"best {best_value:.4f}, reached {paths['even'][0][-1]:.4f} after {STEPS} steps, never downhill")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- what the page and the figures read
if not smoke:
    table = {room: {move: [[round(p, 10), new, reward] for (new, reward), p in env.table(room, move).items()] for move in s.MOVES} for room in s.ROOMS}
    (here / "data/policies.json").write_text(json.dumps({"map": six["MAP"], "next": table, "best": best_value, "socket": [s.MOVES[a] for a in route]}) + "\n")
    keep = np.unique(np.round(np.logspace(0, np.log10(STEPS), 300)).astype(int)) - 1
    np.savez_compressed(here / "data/figures.npz", steps=keep, even=paths["even"][0][keep], habit=paths["habit"][0][keep], exact=exact, visits=s.visits(F, even, 1),
                        parcel_full=np.array(parcel[True])[:, 0], parcel_bare=np.array(parcel[False])[:, 0])

even_v, even_q = s.values(F, G, even, 1)
habit_p = s.softmax(habit)
bold = s.climb(F, G, np.zeros((8, 4)), 3, 3000)[1]
nudged = np.zeros((8, 4))
nudged[0, 3] = 0.1
late, bare_late = [s.climb_shared(*s.parcel(toll=2), np.zeros(2), 0.5, 400, 0.9, discount_visits=k)[1][-1][0] for k in (True, False)]
want = {"best": [0.586, -11.66], "sides": [-82, -44], "softmax": [0.576, 0.212], "A": [6.93, -24.625, -21.375, 5.63], "largest": 7.19, "nudge": [0.563, 0.560], "even": [-24.62, -9.49, 0.74, 3.89], "habit": [-0.38, 0.46], "best value": 4.12, "D": 0.18,
        "bold": [0.72, 1.17], "cosine": 0.93, "corridor 0.9": [0.597, 0.602], "parcel": [0.308, 0.077, -0.249], "factors": [0.05, 0.697, 0.005], "D visits": [5.5, 1.0, 3.25], "third room": [-0.61, True, True]}
real = {"best": [round(best, 3), round(curve(best), 2)], "sides": [round(curve(0.05)), round(curve(0.95))], "softmax": np.round(s.softmax(np.array([1, 0, 0]))[:2], 3).tolist(),
        "A": [round(s.visits(F, even, 1)[0], 2), round(even_v[0], 3), round(even_q[0, 3], 3), round(exact[0, 3], 2)], "largest": round(exact.max(), 2), "nudge": [round(0.1 * exact[0, 3], 3), round(s.values(F, G, s.softmax(nudged), 1)[0][0] - even_v[0], 3)],
        "even": [round(paths["even"][0][k] + 1e-9, 2) for k in (0, 1, 100, 1000)], "habit": [round(paths["habit"][0][k], 2) for k in (0, 1000)], "best value": round(best_value, 2), "D": round(s.visits(F, habit_p, 1)[3], 2), "bold": [round(bold[1], 2), round(bold[-1], 2)],
        "cosine": round(cosines[0], 2), "corridor 0.9": [round(top, 3), round(crossing[0] + 1e-9, 3)], "parcel": [round(flat_line(1, 0.9), 3), round(by_hand[0], 3), round(by_hand[1], 3)], "factors": [round(0.99 ** 300, 2), round(2 * 0.9 ** 10, 3), round(3 * 0.9 ** 60, 3)],
        "D visits": [round(s.visits(F, even, 1)[3], 2), round(even_q[3, 1] - even_v[3], 2), round(even_q[0, 3] - even_v[0], 2)], "third room": [round(1 - 2 * 0.81 + 3 * 0.9 ** 60, 2), bool(late < 0.01), bool(bare_late < 0.01)]}
if not smoke:                                                    # numbers of the long run, with the digits the text gives
    want |= {"steps": [1776, None, 3.94], "scatter": 60}
    real |= {"steps": [first["even"], first["habit"], round(paths["habit"][0][-1], 2)], "scatter": int(round(results["score sd"], -1))}
wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))
if not smoke:                                                    # 3000 steps cannot decide it
    check("prediction", "P1", (first["habit"] or STEPS) >= 20 * first["even"], f"{first['even']} steps from the even policy, {first['habit'] or f'more than {STEPS}'} from the habit")
check("prediction", "P2", len(crossing) == 1 and abs(crossing[0] - top) <= 0.02, f"{crossing[0]:.3f} against {top:.3f}")
check("prediction", "P3", cosines[0] >= 0.9, f"cosine {cosines[0]:.3f}")
results.update(first=first, best_value=best_value, cosines=[cosines[0], min(cosines)], crossing=float(crossing[0]), top=top)
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
