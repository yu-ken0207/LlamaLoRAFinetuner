"""Run TaskDecomposer + SubTaskPlanner end to end in ALFWorld and count finished tasks.

For each standard evaluation game (valid_unseen 134, valid_seen 140; ALFWorld skips the
movable and sliced tasks):
  1. take the first human task description in traj_data.json, e.g. "Put a clean mug on the desk.";
  2. TaskDecomposer turns it into high-level steps;
  3. SubTaskPlanner turns each step into one command, which is run in the TextWorld game.
The two agents never see the game's observations: the commands depend only on the task text,
so this is an open-loop pipeline, and object instance numbers ("desk 1" or "desk 2") are guesses.
TaskActionClassifier is not used, because nothing in the loop needs its label.

Scores, for each variant (prompted base model vs. LoRA adapters; the base model with the
training prompt answers nothing usable, see RESULTS.md):
- success, raw: the game reports the task done, running the commands as written
  (only "put X in/on Y" is rewritten to ALFWorld 0.4's "move X to Y");
- success, mapped: same, but a command the game does not accept at that moment is replaced
  with the most similar accepted command (difflib ratio), a common ALFWorld practice;
- admissible rate: share of commands, in the raw run, that the game accepted as written.
"go to" the place the agent already stands at is skipped and counted as accepted (ALFWorld
does not list it, but the step is already done).

Usage:
    python eval/closed_loop.py --split valid_unseen
    python eval/closed_loop.py --split valid_seen --limit 5
"""
import argparse
import difflib
import glob
import gzip
import json
import os
import re
import time

import textworld
import textworld.gym
import torch
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompted import prompted_prompts
from run_eval import (BASE_MODEL, TASKS, clean_label, first_line, generate, inference_prompt,
                      parse_steps, training_template)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_STEPS = 50  # ALFWorld's usual per-episode limit; the pipeline never gets close


def load_games(data_root, split):
    games = []
    for path in sorted(glob.glob(os.path.join(data_root, split, "*", "*", "game.tw-pddl"))):
        folder = os.path.dirname(path)
        if "movable" in folder or "Sliced" in folder:
            continue
        with open(path, encoding="utf-8") as f:
            if not json.load(f).get("solvable"):
                continue
        with open(os.path.join(folder, "traj_data.json"), encoding="utf-8") as f:
            traj = json.load(f)
        games.append({"game": os.path.relpath(path, data_root), "path": path,
                      "task_type": traj["task_type"],
                      "task_desc": traj["turk_annotations"]["anns"][0]["task_desc"].strip()})
    return games


def to_env_command(cmd):
    cmd = re.sub(r"\s+", " ", cmd.strip().lower())
    m = re.match(r"^put (.+?) (?:in/on|in|on|into|onto) (.+)$", cmd)
    return f"move {m.group(1)} to {m.group(2)}" if m else cmd


def run_variant(model, tok, games, variant, batch_size):
    """Return the decomposer steps and planner commands for every game (no env needed)."""
    inputs = [g["task_desc"] for g in games]
    dec, pla = TASKS["decomposer"], TASKS["planner"]

    def gen(task, xs, cfg):
        if variant == "prompted":
            with model.disable_adapter():
                return generate(model, tok, prompted_prompts(task, tok, xs), cfg["max_new_tokens"],
                                batch_size, add_special_tokens=False)
        model.set_adapter(task)
        tmpl = training_template(cfg["instruction"])
        return generate(model, tok, [inference_prompt(tmpl, x) for x in xs], cfg["max_new_tokens"],
                        batch_size)

    dec_out = gen("decomposer", inputs, dec)
    steps = [parse_steps(t)[0] for t in dec_out]
    flat = [s for ss in steps for s in ss]
    pla_out = gen("planner", flat, pla) if flat else []
    commands, i = [], 0
    for ss in steps:
        commands.append([clean_label(first_line(t)) for t in pla_out[i:i + len(ss)]])
        i += len(ss)
    return dec_out, steps, commands


def closest(cmd, admissible):
    return max(admissible, key=lambda a: difflib.SequenceMatcher(None, cmd, a).ratio())


def rollout(path, commands, mapped):
    infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
    env = textworld.gym.make(textworld.gym.register_games(
        [path], infos, batch_size=1, asynchronous=False, max_episode_steps=MAX_STEPS,
        wrappers=[AlfredDemangler(), AlfredInfos]))
    obs, info = env.reset()
    trace, won, here = [], False, None
    for cmd in commands:
        sent = to_env_command(cmd)
        if here and sent == f"go to {here}":
            # ALFWorld drops "go to" the current place from the accepted commands; the step is
            # already done, so skip it instead of letting the mapped run walk somewhere else.
            trace.append({"command": cmd, "sent": None, "admissible": True, "obs": "(already there)"})
            continue
        admissible = info["admissible_commands"][0]
        ok = sent in admissible
        if mapped and not ok:
            sent = closest(sent, admissible)
        obs, _, done, info = env.step([sent])
        won = bool(info["won"][0])
        m = re.match(r"You arrive at (.+?)\.", obs[0])
        here = m.group(1) if m else here
        trace.append({"command": cmd, "sent": sent, "admissible": ok, "obs": obs[0]})
        if won or done[0]:
            break
    env.close()
    return won, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["valid_seen", "valid_unseen"], required=True)
    ap.add_argument("--alfworld-data", default=os.path.expanduser("~/data/alfworld/json_2.1.1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "results"))
    ap.add_argument("--variants", default="prompted,lora")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    games = load_games(args.alfworld_data, args.split)
    if args.limit:
        games = games[:args.limit]
    print(f"{args.split}: {len(games)} games", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="cuda", dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, TASKS["decomposer"]["adapter"], adapter_name="decomposer")
    model.load_adapter(TASKS["planner"]["adapter"], adapter_name="planner")
    model.eval()
    os.makedirs(os.path.join(args.out, args.split), exist_ok=True)

    for variant in args.variants.split(","):
        t0 = time.time()
        print(f"[closed_loop/{args.split}/{variant}]", flush=True)
        dec_out, steps, commands = run_variant(model, tok, games, variant, args.batch_size)
        records = []
        for g, d, ss, cs in zip(games, dec_out, steps, commands):
            won_raw, tr_raw = rollout(g["path"], cs, mapped=False)
            won_map, tr_map = rollout(g["path"], cs, mapped=True)
            records.append({"game": g["game"], "task_type": g["task_type"], "task_desc": g["task_desc"],
                            "decomposer_output": d, "steps": ss, "commands": cs,
                            "success_raw": won_raw, "success_mapped": won_map,
                            "trace_raw": tr_raw, "trace_mapped": tr_map})
        n = len(records)
        sent = [t for r in records for t in r["trace_raw"]]
        summary = {
            "split": args.split, "variant": variant, "n": n,
            "success_raw": sum(r["success_raw"] for r in records) / n,
            "success_mapped": sum(r["success_mapped"] for r in records) / n,
            "admissible_rate": sum(t["admissible"] for t in sent) / max(len(sent), 1),
            "mean_steps": sum(len(r["steps"]) for r in records) / n,
            "by_task_type": {},
            "base_model": BASE_MODEL,
            "adapters": None if variant == "prompted" else [TASKS["decomposer"]["adapter"],
                                                             TASKS["planner"]["adapter"]],
            "seconds": round(time.time() - t0, 1),
        }
        for tt in sorted({r["task_type"] for r in records}):
            rs = [r for r in records if r["task_type"] == tt]
            summary["by_task_type"][tt] = {"n": len(rs),
                                           "success_raw": sum(r["success_raw"] for r in rs) / len(rs),
                                           "success_mapped": sum(r["success_mapped"] for r in rs) / len(rs)}
        stem = os.path.join(args.out, args.split, f"closed_loop_{variant}")
        if args.limit:
            stem += f"_limit{args.limit}"
        with gzip.open(stem + ".jsonl.gz", "wt", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if not args.limit:
            with open(stem + ".summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps({k: v for k, v in summary.items() if k != "by_task_type"}, ensure_ascii=False),
              flush=True)


if __name__ == "__main__":
    main()
