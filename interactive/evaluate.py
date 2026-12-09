"""Play ALFWorld games with TaskDecomposer + the interactive SubTaskPlanner and count finished tasks.

Unlike eval/closed_loop.py, the planner reads the game: before every command it gets the task,
the plan, the room, its recent commands with the game's replies, and the commands the game
accepts now (the same input as in interactive/build_data.py). It plays until the game reports
the task done or 50 commands have been sent (ALFWorld's usual limit).

Variants (greedy decoding):
- lora: plan from the TaskDecomposer adapter, commands from the interactive planner adapter;
- lora_noplan: the same planner with "(none)" as the plan, to see whether the plan matters;
- lora_nolist: the same planner without the "Commands you can use" line, so it has to write
  each command itself (as ReAct-style agents do); commands are sent as written;
- lora_nolist_mapped: as lora_nolist, but a command the game doesn't accept is replaced with the
  most similar accepted one (difflib), as in eval/closed_loop.py;
- writer, writer_mapped: an adapter trained without the list (--adapter, data from
  build_data.py --no-list), played like lora_nolist and lora_nolist_mapped;
- prompted: the base model without adapters for both steps, with its chat template, the answer
  rules and two worked examples from the training data (the plan comes from the prompted
  decomposer in eval/prompted.py).

Usage:
    python interactive/evaluate.py --split valid_unseen --adapter <folder or Hub id>
    python interactive/evaluate.py --dev --adapter <checkpoint folder> --variants lora
"""
import argparse
import gzip
import json
import os
import random
import sys
import time

import textworld
import textworld.gym
import torch
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "eval"))
from build_data import MAX_STEPS, format_input, split_first_obs  # noqa: E402
from closed_loop import closest, load_games  # noqa: E402
from prompted import prompted_prompts  # noqa: E402
from run_eval import (BASE_MODEL, TASKS, clean_label, first_line, generate, inference_prompt,  # noqa: E402
                      parse_steps, training_template)

INSTRUCTION = ("你是居家機器人的執行助手。請根據任務、計畫、房間、最近的指令和遊戲回應，"
               "從可用的指令中選出下一條要執行的指令（action）")
WRITER_INSTRUCTION = ("你是居家機器人的執行助手。請根據任務、計畫、房間、最近的指令和遊戲回應，"
                      "寫出下一條要執行的指令（action）")
PROMPTED_SYSTEM = (
    "You control a household robot in a text game (ALFWorld). Each turn you get the task, a plan, "
    "the room, your recent commands with the game's replies, and the commands you can use now.\n"
    "Answer with the single next command, copied exactly from the list of commands you can use, "
    "and nothing else. If you have not found the object yet, go to places and open containers to "
    "search for it. To finish, carry out what the task asks (take, clean, heat, cool, use, move).\n"
)


def prompted_examples(path, n=2, seed=0):
    """Two worked examples from the training data: one search step, one other step."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    rng = random.Random(seed)
    go = rng.choice([r for r in rows if r["action"].startswith("go to")])
    other = rng.choice([r for r in rows if r["action"].split()[0] in ("take", "move")])
    return [go, other][:n]


def decompose(model, tok, games, variant, batch_size):
    tasks = [g["task_desc"] for g in games]
    cfg = TASKS["decomposer"]
    if variant == "prompted":
        with model.disable_adapter():
            out = generate(model, tok, prompted_prompts("decomposer", tok, tasks), cfg["max_new_tokens"],
                           batch_size, add_special_tokens=False)
    else:
        model.set_adapter("decomposer")
        tmpl = training_template(cfg["instruction"])
        out = generate(model, tok, [inference_prompt(tmpl, t) for t in tasks], cfg["max_new_tokens"], batch_size)
    return [parse_steps(t)[0] for t in out]


def play_chunk(model, tok, games, plans, variant, examples, batch_size):
    infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
    envs, states = [], []
    for g, plan in zip(games, plans):
        env = textworld.gym.make(textworld.gym.register_games(
            [g["path"]], infos, batch_size=1, asynchronous=False, max_episode_steps=MAX_STEPS,
            wrappers=[AlfredDemangler(), AlfredInfos]))
        obs, info = env.reset()
        envs.append(env)
        states.append({"room": split_first_obs(obs[0]), "history": [], "info": info, "won": False,
                       "done": False, "plan": plan if variant != "lora_noplan" else [],
                       "trace": []})
    no_list = variant.startswith(("lora_nolist", "writer"))
    tmpl = training_template(WRITER_INSTRUCTION if variant.startswith("writer") else INSTRUCTION)
    for _ in range(MAX_STEPS):
        active = [i for i, s in enumerate(states) if not s["done"]]
        if not active:
            break
        inputs = []
        for i in active:
            s, g = states[i], games[i]
            adm = [a for a in s["info"]["admissible_commands"][0] if a != "help"]
            s["admissible"] = adm
            shown = None if no_list else adm
            inputs.append(format_input(g["task_desc"], s["plan"] or ["(none)"], s["room"], s["history"], shown))
        if variant == "prompted":
            shots = []
            for ex in examples:
                shots += [{"role": "user", "content": ex["input"]}, {"role": "assistant", "content": ex["action"]}]
            prompts = [tok.apply_chat_template([{"role": "system", "content": PROMPTED_SYSTEM}, *shots,
                                                {"role": "user", "content": x}],
                                               add_generation_prompt=True, tokenize=False) for x in inputs]
            with model.disable_adapter():
                outs = generate(model, tok, prompts, 32, batch_size, add_special_tokens=False)
        else:
            model.set_adapter("planner")
            outs = generate(model, tok, [inference_prompt(tmpl, x) for x in inputs], 32, batch_size)
        for i, out in zip(active, outs):
            s = states[i]
            cmd = clean_label(first_line(out)).lower()
            ok = cmd in s["admissible"]
            sent = closest(cmd, s["admissible"]) if no_list and variant.endswith("_mapped") and not ok else cmd
            obs, _, done, info = envs[i].step([sent])
            reply = obs[0].strip()
            s["history"].append((sent, reply))
            s["trace"].append({"command": cmd, "sent": sent, "admissible": ok, "obs": reply})
            s["info"] = info
            s["won"] = bool(info["won"][0])
            s["done"] = s["won"] or bool(done[0])
    for env in envs:
        env.close()
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["valid_seen", "valid_unseen"])
    ap.add_argument("--dev", action="store_true", help="the 50 train games set aside by build_data.py")
    ap.add_argument("--adapter", required=True, help="interactive planner adapter: folder or Hub id")
    ap.add_argument("--variants", default="prompted,lora,lora_noplan")
    ap.add_argument("--alfworld-data", default=os.path.expanduser("~/data/alfworld/json_2.1.1"))
    ap.add_argument("--train-data", default=os.path.expanduser("~/data/alfworld-interactive"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--chunk", type=int, default=34)
    ap.add_argument("--batch-size", type=int, default=34)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if bool(args.split) == args.dev:
        raise SystemExit("give either --split or --dev")

    if args.dev:
        with open(os.path.join(args.train_data, "dev_games.txt"), encoding="utf-8") as f:
            dev = {l.strip() for l in f if l.strip()}
        games = [g for g in load_games(args.alfworld_data, "train") if g["game"] in dev]
        name, out_dir = "dev", args.out or os.path.join(args.train_data, "dev_results")
    else:
        games = load_games(args.alfworld_data, args.split)
        name, out_dir = args.split, args.out or os.path.join(ROOT, "eval", "results", args.split)
    if args.limit:
        games = games[:args.limit]
    os.makedirs(out_dir, exist_ok=True)
    print(f"{name}: {len(games)} games", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="cuda", dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, TASKS["decomposer"]["adapter"], adapter_name="decomposer")
    model.load_adapter(args.adapter, adapter_name="planner")
    model.eval()
    examples = prompted_examples(os.path.join(args.train_data, "interactive_planner.jsonl"))

    for variant in args.variants.split(","):
        t0 = time.time()
        print(f"[interactive/{name}/{variant}]", flush=True)
        plans = decompose(model, tok, games, "prompted" if variant == "prompted" else "lora", args.batch_size)
        states = []
        for c in range(0, len(games), args.chunk):
            states += play_chunk(model, tok, games[c:c + args.chunk], plans[c:c + args.chunk], variant,
                                 examples, args.batch_size)
            print(f"  played {len(states)}/{len(games)}", flush=True)
        n = len(states)
        cmds = [t for s in states for t in s["trace"]]
        summary = {
            "split": name, "variant": variant, "n": n,
            "success": sum(s["won"] for s in states) / n,
            "admissible_rate": sum(t["admissible"] for t in cmds) / max(len(cmds), 1),
            "mean_commands": len(cmds) / n,
            "mean_commands_when_won": (sum(len(s["trace"]) for s in states if s["won"])
                                       / max(sum(s["won"] for s in states), 1)),
            "by_task_type": {},
            "base_model": BASE_MODEL,
            "adapters": None if variant == "prompted" else [TASKS["decomposer"]["adapter"], args.adapter],
            "seconds": round(time.time() - t0, 1),
        }
        for tt in sorted({g["task_type"] for g in games}):
            idx = [i for i, g in enumerate(games) if g["task_type"] == tt]
            summary["by_task_type"][tt] = {"n": len(idx), "success": sum(states[i]["won"] for i in idx) / len(idx)}
        stem = os.path.join(out_dir, f"interactive_{variant}" + (f"_limit{args.limit}" if args.limit else ""))
        with gzip.open(stem + ".jsonl.gz", "wt", encoding="utf-8") as f:
            for g, p, s in zip(games, plans, states):
                f.write(json.dumps({"game": g["game"], "task_type": g["task_type"], "task_desc": g["task_desc"],
                                    "plan": s["plan"], "success": s["won"], "trace": s["trace"]},
                                   ensure_ascii=False) + "\n")
        if not args.limit:
            with open(stem + ".summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps({k: v for k, v in summary.items() if k != "by_task_type"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
