"""Evaluate one agent before and after fine-tuning on a held-out ALFWorld split.

Variants, all with greedy decoding:
- base: the base model without LoRA, given the exact prompt used in training (main.py)
- prompted: the same base model with its chat template, the answer format and a few training
  examples spelled out (see prompted.py) -- what you could get without fine-tuning
- lora: the base model with the agent's LoRA adapter, given the training prompt
Runs with transformers + peft (no Unsloth needed).

Usage:
    python eval/run_eval.py --task classifier --split valid_unseen
    python eval/run_eval.py --task planner --split valid_seen --limit 50
"""
import argparse
import ast
import gzip
import json
import os
import re
import time

import torch
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompted import prompted_prompts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

# Instructions copied from training_script.txt
TASKS = {
    "classifier": {
        "adapter": "yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA",
        "data": "action_classifier.jsonl.gz",
        "instruction": "請閱讀高階描述（high_desc），並執行相應的行為（action），如移動到某個位置或拾取物品",
        "input_key": "high_desc",
        "output_key": "action",
        "max_new_tokens": 16,
    },
    "planner": {
        "adapter": "yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA",
        "data": "subtask_planner.jsonl.gz",
        "instruction": "你是一個室內導航助手。請根據子任務描述（subTask_descs），決定下一步需要執行的動作（action）",
        "input_key": "subTask_descs",
        "output_key": "action",
        "max_new_tokens": 32,
    },
    "decomposer": {
        "adapter": "yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA",
        "data": "decomposer.jsonl.gz",
        "instruction": "以下是一個總體任務描述和其對應的高階步驟。請學習總體任務與高階步驟的關係，並根據高階步驟生成總體任務描述。",
        "input_key": "task_desc",
        "output_key": "high_descs",
        "max_new_tokens": 384,
    },
}

ACTION_CLASSES = {"GotoLocation", "PickupObject", "PutObject", "ToggleObject",
                  "HeatObject", "CleanObject", "CoolObject", "SliceObject"}

IND = " " * 8  # main.py's f-string keeps the source indentation inside the prompt


def training_template(instruction):
    """Byte-for-byte the alpaca_prompt that main.py builds for training."""
    return (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n"
        f"{IND}\n{IND}### Instruction:\n{IND}{instruction}\n{IND}\n{IND}### Input:\n{IND}{{}}\n"
        f"{IND}\n{IND}### Response:\n{IND}{{}}"
    )


def inference_prompt(template, inp):
    # In training, "\n" + 8 spaces + answer tokenizes as ":\n", 7 spaces, " <answer...>".
    # Ending the prompt with 7 spaces gives the model the same prefix tokens it saw in training.
    return template.format(inp, "")[:-1]


def first_line(text):
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def clean_label(s):
    s = re.sub(r"^(class|command)\s*:\s*", "", s.strip(), flags=re.I)
    return s.strip().strip("`'\"").rstrip(".").strip()


def norm_command(s):
    s = clean_label(s).lower()
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_steps(text):
    """The decomposer was trained to emit str(list); fall back to non-empty lines."""
    text = text.strip()
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            v = ast.literal_eval(m.group(0))
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                return [x.strip() for x in v if x.strip()], True
        except (ValueError, SyntaxError):
            pass
    # Base-model style answers: one step per line, or "1. ... 2. ..." on one line.
    parts = []
    for line in text.splitlines():
        parts += re.split(r"(?:^|\s)\d+[.)]\s+", line)
    steps = [re.sub(r"^\s*[-*•]\s*", "", p).strip() for p in parts]
    return [s for s in steps if s], False


_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def score(task, row, pred_text):
    if task == "classifier":
        p = clean_label(first_line(pred_text))
        return {"pred": p, "valid": p in ACTION_CLASSES, "correct": p == row["action"]}
    if task == "planner":
        p = clean_label(first_line(pred_text))
        return {"pred": p, "strict": p.lower() == row["action"].lower(),
                "normalized": norm_command(p) == norm_command(row["action"])}
    steps, is_list = parse_steps(pred_text)
    joined = " ".join(steps).lower()
    r = max(_rouge.score(" ".join(ref).lower(), joined)["rougeL"].fmeasure for ref in row["refs"])
    return {"pred": steps, "parsed_as_list": is_list, "rougeL": r,
            "step_count_match": len(steps) == len(row["high_descs"])}


def summarize(task, scored):
    n = len(scored)
    mean = lambda k: sum(float(s[k]) for s in scored) / n
    if task == "classifier":
        return {"n": n, "accuracy": mean("correct"), "invalid_rate": 1 - mean("valid")}
    if task == "planner":
        return {"n": n, "normalized_match": mean("normalized"), "strict_match": mean("strict")}
    return {"n": n, "rougeL_f1": mean("rougeL"), "step_count_match": mean("step_count_match"),
            "parsed_as_list": mean("parsed_as_list")}


@torch.inference_mode()
def generate(model, tok, prompts, max_new_tokens, batch_size, add_special_tokens=True):
    outs = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=add_special_tokens).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        print(f"  {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--split", choices=["valid_seen", "valid_unseen"], required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "eval", "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "results"))
    ap.add_argument("--variants", default="base,prompted,lora")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--adapter", help="local folder or Hub id; defaults to the agent's Hub repo")
    args = ap.parse_args()

    cfg = TASKS[args.task]
    with gzip.open(os.path.join(args.data, args.split, cfg["data"]), "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    if args.limit:
        rows = rows[:args.limit]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    template = training_template(cfg["instruction"])
    prompts = [inference_prompt(template, r[cfg["input_key"]]) for r in rows]

    # Check the prompt tokens equal the prefix of the training text's tokens.
    gold = rows[0][cfg["output_key"]]
    full_ids = tok(template.format(rows[0][cfg["input_key"]], gold)).input_ids
    prompt_ids = tok(prompts[0]).input_ids
    assert full_ids[:len(prompt_ids)] == prompt_ids, "inference prompt does not match training tokenization"

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="cuda", dtype=torch.bfloat16)
    adapter = args.adapter or cfg["adapter"]
    os.makedirs(os.path.join(args.out, args.split), exist_ok=True)

    for variant in args.variants.split(","):
        if variant != "lora" and isinstance(model, PeftModel):
            raise SystemExit("list base and prompted before lora in --variants")
        if variant == "lora" and not isinstance(model, PeftModel):
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        t0 = time.time()
        print(f"[{args.task}/{args.split}/{variant}] {len(rows)} examples", flush=True)
        if variant == "prompted":
            chat = prompted_prompts(args.task, tok, [r[cfg["input_key"]] for r in rows])
            texts = generate(model, tok, chat, cfg["max_new_tokens"], args.batch_size, add_special_tokens=False)
        else:
            texts = generate(model, tok, prompts, cfg["max_new_tokens"], args.batch_size)
        scored = [score(args.task, r, t) for r, t in zip(rows, texts)]
        summary = summarize(args.task, scored)
        summary.update({"task": args.task, "split": args.split, "variant": variant,
                        "base_model": BASE_MODEL,
                        "adapter": adapter if variant == "lora" else None,
                        "seconds": round(time.time() - t0, 1)})
        stem = os.path.join(args.out, args.split, f"{args.task}_{variant}")
        with gzip.open(stem + ".jsonl.gz", "wt", encoding="utf-8") as f:
            for r, t, s in zip(rows, texts, scored):
                rec = {k: v for k, v in r.items() if k != "refs"}
                f.write(json.dumps({**rec, "output": t, **s}, ensure_ascii=False) + "\n")
        if not args.limit:
            with open(stem + ".summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
