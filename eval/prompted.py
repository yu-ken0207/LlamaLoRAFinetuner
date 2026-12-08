"""A stronger baseline: the same base model, prompted the way you would use it without fine-tuning.

The plain "base" variant gets the training prompt, which never says what the answer should look
like, so it scores close to 0 on the one-line tasks. This variant uses the model's own chat
template, states the answer format (the 8 class names, the ALFWorld command forms and names, or
a Python list), and adds a few worked examples. The examples come only from the training data
on the Hugging Face Hub (ALFRED train split), never from the evaluation sets, and are the same
for every evaluated row.
"""
import json
import random
import re

from huggingface_hub import hf_hub_download

SEED = 0
TRAIN_DATA = {
    "classifier": "yu-ken0207/output_high_descs_with_actions",
    "planner": "yu-ken0207/output_high_descs_with_policy_commands",
    "decomposer": "yu-ken0207/output_high_descs_with_high_descs",
}

CLASSES = ["GotoLocation", "PickupObject", "PutObject", "ToggleObject",
           "HeatObject", "CleanObject", "CoolObject", "SliceObject"]

# The training data has some misaligned pairs; pick examples whose wording clearly fits the answer.
PLANNER_VERB_HINTS = {
    "go": r"\b(walk|go|turn|move|head)\b",
    "take": r"\b(pick|grab|take)\b",
    "put": r"\b(put|place|set)\b",
    "clean": r"\b(wash|rinse|clean)\b",
    "heat": r"\b(heat|microwave|cook)\b",
    "cool": r"\b(cool|chill|fridge|refrigerator)\b",
    "use": r"\bturn on\b",
    "slice": r"\b(slice|cut)\b",
}


def _train_rows(task):
    repo = TRAIN_DATA[task]
    path = hf_hub_download(repo, repo.split("/")[1] + ".jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def _short(rows, key, limit=110):
    return [r for r in rows if 10 <= len(r[key]) <= limit]


def _classifier_messages(rows, rng):
    shots = []
    for c in CLASSES:
        shots += rng.sample([r for r in _short(rows, "high_desc") if r["action"] == c], 2)
    rng.shuffle(shots)
    examples = "\n".join(f"Step: {r['high_desc']}\nClass: {r['action']}" for r in shots)
    system = (
        "You label one step of a household robot task with its action class.\n"
        f"The classes are: {', '.join(CLASSES)}.\n"
        "GotoLocation = walk or turn to a place; PickupObject = pick something up; PutObject = put it "
        "somewhere; ToggleObject = turn a device on or off; HeatObject, CleanObject, CoolObject, "
        "SliceObject = heat, clean, cool or slice an object.\n"
        "Answer with the class name only.\n\nExamples:\n" + examples
    )
    return system, lambda x: f"Step: {x}\nClass:"


def _planner_messages(rows, rng):
    receptacles, objects = set(), set()
    for r in rows:
        a = r["action"].split()
        if a[0] == "go":
            receptacles.add(a[2])
        elif a[0] in ("take", "put"):
            objects.add(a[1])
            receptacles.add(a[-2])
    shots = []
    for verb, pat in PLANNER_VERB_HINTS.items():
        cand = [r for r in _short(rows, "subTask_descs")
                if r["action"].split()[0] == verb and re.search(pat, r["subTask_descs"], re.I)]
        shots += rng.sample(cand, 2)
    rng.shuffle(shots)
    examples = "\n".join(f"Step: {r['subTask_descs']}\nCommand: {r['action']}" for r in shots)
    system = (
        "You turn one step of a household robot task into one ALFWorld text command.\n"
        "Command forms (N is an instance number, usually 1):\n"
        "  go to RECEPTACLE N\n  take OBJECT N from RECEPTACLE N\n  put OBJECT N in/on RECEPTACLE N\n"
        "  open RECEPTACLE N\n  clean OBJECT N with sinkbasin N\n  heat OBJECT N with microwave N\n"
        "  cool OBJECT N with fridge N\n  slice OBJECT N with knife N\n  use desklamp N  (or floorlamp N)\n"
        "Names are lowercase single words.\n"
        f"Receptacle names: {', '.join(sorted(receptacles))}.\n"
        f"Object names: {', '.join(sorted(objects))}.\n"
        "Answer with the command only.\n\nExamples:\n" + examples
    )
    return system, lambda x: f"Step: {x}\nCommand:"


def _decomposer_messages(rows, rng):
    shots = rng.sample([r for r in rows if 4 <= len(r["high_descs"]) <= 8
                        and all(len(s) <= 110 for s in r["high_descs"])], 3)
    examples = "\n\n".join(f"Task: {r['task_desc']}\nSteps: {r['high_descs']!r}" for r in shots)
    system = (
        "You break a household robot task into the short high-level steps a person would describe: "
        "walk somewhere, pick something up, put it somewhere, clean, heat, cool or slice it, "
        "or turn a device on.\n"
        "Answer with a Python list of strings, one string per step, and nothing else.\n\n"
        "Examples:\n" + examples
    )
    return system, lambda x: f"Task: {x}\nSteps:"


BUILDERS = {"classifier": _classifier_messages, "planner": _planner_messages,
            "decomposer": _decomposer_messages}


def prompted_prompts(task, tok, inputs):
    """Chat-formatted prompts (they already contain <|begin_of_text|>)."""
    system, user = BUILDERS[task](_train_rows(task), random.Random(SEED))
    return [tok.apply_chat_template([{"role": "system", "content": system},
                                     {"role": "user", "content": user(x)}],
                                    add_generation_prompt=True, tokenize=False)
            for x in inputs]
