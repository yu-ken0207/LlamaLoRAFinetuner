"""Build held-out evaluation sets for the three agents from ALFWorld valid splits.

The training data (data_process/*.py) was extracted only from json_2.1.1/train.
This script applies the same extraction rules to valid_seen and valid_unseen:

- action_classifier.jsonl.gz: one high-level step description -> planner action class
- decomposer.jsonl.gz: task description -> list of step descriptions
                       (refs = step lists from every annotator of the same trajectory)
- subtask_planner.jsonl.gz: one step description -> ALFWorld expert command

The sub-task planner targets need the ALFWorld expert planner (alfworld + textworld).
On ARM64, textworld's installer fails because Inform7 has no ARM64 build; ALFWorld's
PDDL games don't use Inform7, so skipping that step in textworld's setup.sh is enough.

Usage:
    python eval/build_eval_data.py --alfworld-json /path/to/json_2.1.1 --out eval/data
"""
import argparse
import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

SPLITS = ["valid_seen", "valid_unseen"]


def load_traj(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def high_pddl_actions(traj):
    return [
        p["planner_action"]["action"]
        for p in traj.get("plan", {}).get("high_pddl", [])
        if p.get("planner_action", {}).get("action") != "End"
    ]


def classifier_records(traj, traj_id):
    actions = high_pddl_actions(traj)
    out = []
    for ann in traj.get("turk_annotations", {}).get("anns", []):
        descs = ann.get("high_descs", [])
        if not actions or len(descs) != len(actions):
            continue
        for d, a in zip(descs, actions):
            out.append({"traj": traj_id, "high_desc": d, "action": a})
    return out


def decomposer_records(traj, traj_id):
    anns = traj.get("turk_annotations", {}).get("anns", [])
    refs = [a.get("high_descs", []) for a in anns]
    return [
        {"traj": traj_id, "task_desc": a.get("task_desc", ""), "high_descs": a.get("high_descs", []), "refs": refs}
        for a in anns
    ]


def expert_commands(problem_dir):
    """Same procedure as data_process/task_extract_policy_commands.py, but the game
    file is written to a temp dir instead of overwriting the official game.tw-pddl."""
    import textworld
    import textworld.gym
    import alfworld
    from alfworld.agents.utils.misc import add_task_to_grammar
    from alfworld.agents.environment.alfred_tw_env import AlfredExpert, AlfredDemangler, AlfredExpertType

    data_dir = os.path.join(os.path.dirname(alfworld.__file__), "data")
    domain = os.path.join(data_dir, "alfred.pddl")
    grammar = os.path.join(data_dir, "alfred.twl2")
    traj = load_traj(os.path.join(problem_dir, "traj_data.json"))
    with open(os.path.join(problem_dir, "initial_state.pddl")) as f:
        problem = f.read()
    game_logic = {
        "pddl_domain": open(domain).read(),
        "grammar": add_task_to_grammar(open(grammar).read(), traj),
        "pddl_problem": problem,
    }
    with tempfile.TemporaryDirectory() as tmp:
        # the expert wrapper reads traj_data.json next to the game file
        shutil.copy(os.path.join(problem_dir, "traj_data.json"), tmp)
        gamefile = os.path.join(tmp, "game.tw-pddl")
        with open(gamefile, "w") as f:
            json.dump(game_logic, f)
        request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["expert_plan"])
        env_id = textworld.gym.register_game(
            gamefile, request_infos, max_episode_steps=1000000,
            wrappers=[AlfredDemangler(), AlfredExpert(expert_type=AlfredExpertType.PLANNER)],
        )
        try:
            env = textworld.gym.make(env_id)
            _, infos = env.reset()
            cmds = infos["policy_commands"]
            env.close()
            return cmds
        except KeyError:
            return None


def planner_job(args):
    """Run the expert planner in a child process so a stuck search can be killed."""
    traj_path, traj_id, timeout = args
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--one", os.path.dirname(traj_path)],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return traj_id, None, f"planner timeout ({timeout}s)"
    lines = [l for l in proc.stdout.splitlines() if l.startswith("CMDS ")]
    if proc.returncode != 0 or not lines:
        return traj_id, None, (proc.stderr.strip().splitlines() or ["planner error"])[-1]
    cmds = json.loads(lines[-1][5:])
    if not cmds:
        return traj_id, None, "no policy_commands"
    # alfworld 0.4 renamed "put {o} in/on {r}" to "move {o} to {r}"; the training data
    # was generated with the older grammar, so convert back to the wording it was trained on.
    cmds = [re.sub(r"^move (.+) to (.+)$", r"put \1 in/on \2", c) for c in cmds]
    traj = load_traj(traj_path)
    out = []
    for ann in traj.get("turk_annotations", {}).get("anns", []):
        descs = ann.get("high_descs", [])
        if len(descs) != len(cmds):
            continue
        for d, c in zip(descs, cmds):
            out.append({"traj": traj_id, "subTask_descs": d, "action": c})
    return traj_id, out, None


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        print("CMDS " + json.dumps(expert_commands(sys.argv[2])))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--alfworld-json", required=True, help="path to json_2.1.1")
    ap.add_argument("--out", default="eval/data")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=120, help="seconds per trajectory for the expert planner")
    args = ap.parse_args()

    for split in SPLITS:
        paths = sorted(glob.glob(os.path.join(args.alfworld_json, split, "*", "*", "traj_data.json")))
        ids = [os.path.relpath(os.path.dirname(p), args.alfworld_json) for p in paths]
        cls, dec = [], []
        for p, i in zip(paths, ids):
            t = load_traj(p)
            cls += classifier_records(t, i)
            dec += decomposer_records(t, i)
        jobs = [(p, i, args.timeout) for p, i in zip(paths, ids)]
        results = []
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(planner_job, j) for j in jobs]
            for k, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if k % 25 == 0 or k == len(jobs):
                    print(f"  {split} planner {k}/{len(jobs)}", flush=True)
        order = {i: n for n, i in enumerate(ids)}
        results.sort(key=lambda r: order[r[0]])
        plan = [r for _, rows, _ in results if rows for r in rows]
        failed = [(i, err) for i, rows, err in results if rows is None]
        write_jsonl(os.path.join(args.out, split, "action_classifier.jsonl.gz"), cls)
        write_jsonl(os.path.join(args.out, split, "decomposer.jsonl.gz"), dec)
        write_jsonl(os.path.join(args.out, split, "subtask_planner.jsonl.gz"), plan)
        print(f"{split}: trajectories={len(paths)} classifier={len(cls)} decomposer={len(dec)} "
              f"planner={len(plan)} (planner failed on {len(failed)} trajectories)")
        for i, err in failed[:5]:
            print("  planner failed:", i, err)


if __name__ == "__main__":
    main()
