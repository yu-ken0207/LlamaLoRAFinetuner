"""Build training data for the interactive SubTaskPlanner from ALFWorld's hand-coded expert.

The PDDL planner behind the original SubTaskPlanner data knows the whole room, so it walks
straight to the object and never searches. ALFWorld's hand-coded expert only knows what it has
seen: it opens drawers and visits receptacles until it finds the object. This script plays
train-split games with that expert and writes one example per expert command:

    input  = task, plan (the human high-level steps), room, recent commands and the game's
             replies (the last one is the current state), commands the game accepts now
    output = the expert's next command

Only the ALFRED train split is used, only games the expert finishes are kept, and each game
uses one randomly chosen human annotation (task description + its steps). Games are chosen so:
  - dev: 50 train games set aside (never trained on) to pick a checkpoint;
  - a random sample of the other train games (--games);
  - plus every other "pick two objects" game, because the expert finishes only about 1 in 5
    of them and they would otherwise be rare in the data.
"look" is kept in the history but never used as an answer: it shows nothing new.

--no-list writes interactive_planner_nolist.jsonl from interactive_planner.jsonl in --out: the same
examples without the "Commands you can use" line, for a planner that writes each command itself.

Usage:
    python interactive/build_data.py --games 1000 --out ~/data/alfworld-interactive
    python interactive/build_data.py --no-list --out ~/data/alfworld-interactive
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import random
import time
import zlib

HISTORY = 6       # recent (command, reply) pairs shown to the model
MAX_STEPS = 50    # ALFWorld's usual per-episode limit
GAME_TIMEOUT = 180


def list_games(root):
    games = []
    for path in sorted(glob.glob(os.path.join(root, "train", "*", "*", "game.tw-pddl"))):
        folder = os.path.dirname(path)
        if "movable" in folder or "Sliced" in folder:
            continue
        with open(path, encoding="utf-8") as f:
            if not json.load(f).get("solvable"):
                continue
        games.append(path)
    return games


def format_input(task, plan, room, history, admissible):
    """admissible=None leaves out the command list (used by the no-list evaluation)."""
    lines = [f"Task: {task}", "Plan:"] + [f"{i}. {s}" for i, s in enumerate(plan, 1)]
    lines += [f"Room: {room}", "Recent:"]
    lines += [f"> {c}\n{o}" for c, o in history[-HISTORY:]] or ["(none)"]
    if admissible is not None:
        lines += ["Commands you can use: " + ", ".join(admissible)]
    return "\n".join(lines)


def split_first_obs(obs):
    """The first reply holds the room description and the env's own task text; keep the room."""
    parts = [p.strip() for p in obs.split("\n") if p.strip()]
    room = next((p for p in parts if p.startswith("You are in the middle of a room")), parts[0])
    return room


def play(path, seed, out_file):
    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import (AlfredDemangler, AlfredExpert,
                                                           AlfredExpertType, AlfredInfos)
    rng = random.Random(seed)
    with open(os.path.join(os.path.dirname(path), "traj_data.json"), encoding="utf-8") as f:
        traj = json.load(f)
    ann = rng.choice(traj["turk_annotations"]["anns"])
    task, plan = ann["task_desc"].strip(), [s.strip() for s in ann["high_descs"]]
    infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile", "expert_plan"])
    env = textworld.gym.make(textworld.gym.register_games(
        [path], infos, batch_size=1, asynchronous=False, max_episode_steps=MAX_STEPS,
        wrappers=[AlfredDemangler(), AlfredInfos, AlfredExpert(AlfredExpertType.HANDCODED)]))
    obs, info = env.reset()
    room, history, rows, won = split_first_obs(obs[0]), [], [], False
    for _ in range(MAX_STEPS):
        cmd = info["extra.expert_plan"][0][0]
        admissible = [a for a in info["admissible_commands"][0] if a != "help"]
        if cmd not in ("help", "look"):
            rows.append({"input": format_input(task, plan, room, history, admissible),
                         "action": cmd})
        obs, _, done, info = env.step([cmd])
        history.append((cmd, obs[0].strip()))
        won = bool(info["won"][0])
        if won or done[0]:
            break
    env.close()
    result = {"game": path, "won": won, "steps": len(history), "task_type": traj["task_type"],
              "rows": rows if won else []}
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


def write_no_list(out):
    src, dst = (os.path.join(out, n) for n in ("interactive_planner.jsonl", "interactive_planner_nolist.jsonl"))
    n = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            head, last = r["input"].rsplit("\n", 1)
            assert last.startswith("Commands you can use: ")
            g.write(json.dumps({**r, "input": head}, ensure_ascii=False) + "\n")
            n += 1
    print(dst, n, "examples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alfworld-data", default=os.path.expanduser("~/data/alfworld/json_2.1.1"))
    ap.add_argument("--out", default=os.path.expanduser("~/data/alfworld-interactive"))
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--dev", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-list", action="store_true", help="only write the no-list copy of existing data")
    args = ap.parse_args()
    if args.no_list:
        write_no_list(args.out)
        return

    games = list_games(args.alfworld_data)
    rng = random.Random(args.seed)
    dev = sorted(rng.sample(games, args.dev))
    rest = [g for g in games if g not in set(dev)]
    sample = set(rng.sample(rest, min(args.games, len(rest))))
    sample |= {g for g in rest if "/pick_two_obj_and_place-" in g}
    picked = sorted(sample)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "dev_games.txt"), "w", encoding="utf-8") as f:
        f.write("".join(os.path.relpath(g, args.alfworld_data) + "\n" for g in dev))
    parts = os.path.join(args.out, "parts")
    os.makedirs(parts, exist_ok=True)
    print(f"{len(games)} train games: {len(dev)} dev, playing {len(picked)}", flush=True)

    def key(g):
        return zlib.crc32(os.path.relpath(g, args.alfworld_data).encode())

    def part(g):
        return os.path.join(parts, f"{key(g):08x}.json")

    # One process per game with a hard timeout: the planner code can hang inside C.
    todo = [g for g in picked if not os.path.exists(part(g))]
    running, timeouts, finished = {}, [], 0
    while todo or running:
        while todo and len(running) < args.workers:
            g = todo.pop(0)
            p = mp.Process(target=play, args=(g, args.seed * 100003 + key(g), part(g)))
            p.start()
            running[g] = (p, time.time())
        for g, (p, t0) in list(running.items()):
            if not p.is_alive():
                running.pop(g)
                finished += 1
                if finished % 200 == 0:
                    print(f"  {finished} played", flush=True)
            elif time.time() - t0 > GAME_TIMEOUT:
                p.kill()
                p.join()
                running.pop(g)
                timeouts.append(g)
        time.sleep(0.2)

    rows, stats = [], {"dev_games": len(dev), "games": len(picked), "won": 0, "lost": 0,
                       "timeout": len(timeouts), "errors": 0, "won_by_type": {}}
    for g in picked:
        if not os.path.exists(part(g)):
            stats["errors"] += g not in timeouts
            continue
        with open(part(g), encoding="utf-8") as f:
            r = json.load(f)
        stats["won" if r["won"] else "lost"] += 1
        t = stats["won_by_type"].setdefault(r["task_type"], [0, 0])
        t[0] += r["won"]
        t[1] += 1
        rows += [{"game": os.path.relpath(r["game"], args.alfworld_data), **x} for x in r["rows"]]
    with open(os.path.join(args.out, "interactive_planner.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["examples"] = len(rows)
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
