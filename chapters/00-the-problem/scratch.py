"""The code of chapter 00, in the order of the text. Standard library only.

    python scratch.py            # runs every example and writes data/world.json and data/learning.json
"""
import json
import random
from pathlib import Path

# ---------------------------------------------------------------- the environment
# s: weak socket, x: stairs, c: charger, #: wall
MAP = ["ABCs",
       "D#Ex",
       "FGHc"]
ENDS = {"s": 3, "x": -10, "c": 10}   # entering one ends the episode
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
PLACE = {name: (r, c) for r, row in enumerate(MAP)
         for c, name in enumerate(row)}
ROOMS = "ABCDEFGH"


def step(room, action):
    """One move: the next room, the reward, whether the episode ended."""
    r, c = PLACE[room]
    dr, dc = MOVES[action]
    r, c = r + dr, c + dc
    inside = 0 <= r < len(MAP) and 0 <= c < len(MAP[0])
    if not inside or MAP[r][c] == "#":
        return room, -1, False       # bumped: stay, and pay for it
    new = MAP[r][c]
    if new in ENDS:
        return new, ENDS[new], True
    return new, -1, False


# ---------------------------------------------------------------- the loop
def run(policy, start="A", limit=50, rule=step):
    """Let `policy` act until an end, or for at most `limit` moves."""
    room, history = start, []
    for _ in range(limit):
        action = policy(room)
        new, reward, ended = rule(room, action)
        history.append((room, action, reward))
        room = new
        if ended:
            break
    return history, room


def total(history):
    return sum(reward for _, _, reward in history)


# ---------------------------------------------------------------- learning from what followed
def best(memory, room, rng):
    """The action with the highest average so far."""
    average = {a: memory[room, a][0] / max(memory[room, a][1], 1)
               for a in MOVES}
    top = max(average.values())
    return rng.choice([a for a in MOVES if average[a] == top])


def remember(memory, history):
    """Credit each choice with all rewards from there to the end."""
    after = 0
    for room, action, reward in reversed(history):
        after += reward
        memory[room, action][0] += after
        memory[room, action][1] += 1


def learn(episodes, explore, seed):
    rng = random.Random(seed)
    # the sum and the count for every room and action
    memory = {(room, a): [0, 0] for room in ROOMS for a in MOVES}

    def policy(room):
        if rng.random() < explore:
            return rng.choice(list(MOVES))
        return best(memory, room, rng)

    totals = []
    for _ in range(episodes):
        history, _ = run(policy)
        remember(memory, history)
        totals.append(total(history))
    return memory, totals


def test_run(memory):
    """Follow the best averages without exploring. Returns the total and where it ended."""
    history, end = run(lambda room: best(memory, room, random.Random(0)))
    return total(history), end


# ---------------------------------------------------------------- examples used in the text
def follow(*actions):
    plan = iter(actions)
    return run(lambda room: next(plan), limit=len(actions))


def step_with_bonus(room, action):
    """The same world, but someone pays 2 for every visit to room B."""
    new, reward, ended = step(room, action)
    return (new, 2, ended) if new == "B" and room != "B" else (new, reward, ended)


def snapshots(explore, seed, episodes=60):
    """Memory and path after every episode of one run, for the player on the page."""
    frames = []
    for n in range(episodes + 1):
        memory, totals = learn(n, explore, seed)       # the same seed repeats the same first n episodes
        average = {room: [round(memory[room, a][0] / memory[room, a][1], 2) if memory[room, a][1] else None for a in MOVES]
                   for room in ROOMS}
        history, end = run(lambda room: best(memory, room, random.Random(0)))
        frames.append({"average": average, "total": totals[-1] if totals else None,
                       "greedy": [h[0] for h in history][:12] + [end], "end": end})
    return frames


if __name__ == "__main__":
    here = Path(__file__).parent / "data"
    for name, actions in {"socket": ["right"] * 3, "charger": ["down", "down", "right", "right", "right"],
                          "stairs": ["right", "right", "down", "right"]}.items():
        history, end = follow(*actions)
        print(f"{name:8s} rewards {[r for _, _, r in history]} total {total(history)} ends at {end}")
    here.joinpath("world.json").write_text(json.dumps(
        {"map": MAP, "moves": list(MOVES), "step": {r: {a: step(r, a) for a in MOVES} for r in ROOMS}}))
    here.joinpath("learning.json").write_text(json.dumps(
        {"explores": snapshots(0.1, 12), "never explores": snapshots(0.0, 1)}, separators=(",", ":")))
    print("random agent, seeds 0 to 4:", [total(run(lambda room, g=random.Random(s): g.choice(list(MOVES)))[0]) for s in range(5)])
    for explore in (0.0, 0.1):
        ends = [test_run(learn(200, explore, seed)[0])[1] for seed in range(20)]
        print(f"explore {explore}: 20 runs end at", {e: ends.count(e) for e in sorted(set(ends))})
