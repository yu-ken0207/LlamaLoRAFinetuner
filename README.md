# Llama LoRA Finetuner

**English** | [繁體中文](README.zh-TW.md)

[![Checks](https://github.com/yu-ken0207/llama-lora-finetuner/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/llama-lora-finetuner/actions/workflows/check.yml)

LoRA fine-tuning of Llama 3.1 8B Instruct for household robot tasks in ALFWorld, a text game built on the ALFRED dataset. The main result: **InteractivePlanner**, an 8B LoRA adapter that reads the game's replies before every command and picks one from the commands the game accepts, finishes **72.4%** of the tasks in rooms never seen in training, against 11.2% for the same base model given a prompt and worked examples. A second adapter, trained on the same games without that list, writes each command itself and finishes **69.4%**, in the same range as published 7B fine-tuning results ([details](#a-planner-that-reads-the-game)). Training a 7–8B Llama on ALFWorld expert games is an established approach ([related work](#related-work)); this repo is a small, reproducible version: one LoRA adapter, 30 minutes of training on one GPU, and every game's commands published. It also has three earlier one-step agents (breaking a task into steps, turning a step into a command, classifying a step's action), each trained on about 800 examples.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/game-dark.png">
  <img alt="Tasks finished in ALFWorld valid_unseen, 134 games. This repo: InteractivePlanner (LoRA) picking from the game's command list, 72.4%; InteractivePlanner (LoRA) writing its own commands, 69.4%; base model prompted, reads the game, 11.2%; first agents chained without seeing the game, 9.7%. Published, different setups: ETO with Llama-2-7B 72.4%, ReAct with PaLM-540B 71.0%, SFT with Llama-2-7B 67.2%, BUTLER 37.0%." src="docs/game-light.png">
</picture>

**Built with Llama**: the five LoRA adapters on Hugging Face are fine-tuned from Meta Llama 3.1. See the license section at the bottom.

## Results

### A planner that reads the game

![Replay of a recorded valid_unseen game: the task is to put the salt shaker in the cabinet beside the fridge. The plan says the salt shaker is on the counter, but it isn't; InteractivePlanner checks the toaster, four stove burners, the sink and two shelves, finds it on shelf 2 and puts it in cabinet 1, in 11 commands.](docs/replay.gif)

A replay of one recorded `valid_unseen` game (drawn by `eval/make_replay.py` from the published results). The plan says the salt shaker is on the counter; it isn't, so the agent searches until it finds it on a shelf.

The first three agents, chained together in the game, finish at most 9.7% of the tasks, mostly because the planner never sees the game ([details below](#chained-together-in-the-alfworld-game)). InteractivePlanner is a new SubTaskPlanner trained to choose each command after reading the game. Before every command it gets:

* the task;
* the plan from TaskDecomposer;
* the room description;
* its last 6 commands with the game's replies;
* the commands the game accepts at that moment.

It plays until the game reports the task done or 50 commands have been sent (ALFWorld's usual limit). The games, task descriptions and TaskDecomposer are the same as in [Chained together in the ALFWorld game](#chained-together-in-the-alfworld-game).

| | Base, prompted (few-shot) | With LoRA | With LoRA, no plan |
|---|---:|---:|---:|
| Tasks finished, `valid_unseen` (134 games) | 15 (11.2%) | **97 (72.4%)** | 92 (68.7%) |
| Tasks finished, `valid_seen` (140 games) | 12 (8.6%) | **108 (77.1%)** | 94 (67.1%) |
| Commands the game accepted (`valid_unseen` / `valid_seen`) | 17.8% / 23.2% | 97.7% / 97.2% | 98.0% / 96.1% |

What these numbers show:

* **Reading the game makes the difference.**
  * With the same TaskDecomposer, `valid_unseen` success goes from 9.7% (the first agents chained without seeing the game, with mapping) to 72.4%.
  * Against the prompted base model, which gets the same input, LoRA alone finished 84 games and the base alone 2 (McNemar p < 1e-20); on `valid_seen` it is 96 against 0.
  * The prompted base often answers with a command that isn't on the list (only 18–23% are accepted), so most of its games run to the 50-command limit.
* **The plan helps only in rooms seen in training.** With "(none)" in place of the plan, `valid_seen` drops from 108 to 94 games (p = 0.013). On `valid_unseen` it goes from 97 to 92 (p = 0.47), too close to tell apart.
* **The adapter above depends on the command list, so a second one was trained without it.** Without the "Commands you can use" line, the adapter above has to write each command itself, which it was never trained to do. The no-list adapter was trained on the same examples with that line removed, with the same settings, and its checkpoint was chosen the same way:

  | No command list in the input | `valid_unseen` | `valid_seen` |
  |---|---:|---:|
  | Adapter above, commands sent as written | 0 (0%) | 0 (0%) |
  | Adapter above, an unaccepted command replaced with the closest accepted one | 30 (22.4%) | 43 (30.7%) |
  | **No-list adapter, commands sent as written** | **93 (69.4%)** | **107 (76.4%)** |
  | No-list adapter, an unaccepted command replaced | 94 (70.1%) | 98 (70.0%) |
  | Commands the game accepted as written: adapter above / no-list adapter | 4.5% / 94.0% | 0.8% / 94.9% |

  * **Trained without the list, it does about as well as with it.** Against the list version, paired by game: 4 games only it finished and 8 only the list version (p = 0.39) on `valid_unseen`; 12 against 13 (p = 1.0) on `valid_seen`.

  * The adapter above, as written: the commands are almost never in the game's format: "go to the shelf 1", or just "1".
  * The adapter above, with replacement: the replaced commands show up in the recent history, so the model soon copies the right format (80% accepted). It still finishes far fewer games than with the list (paired: 69 games only with the list, 2 and 4 only without; McNemar p < 1e-15).
  * The replacement is a plain text match ([`closest()`](eval/closed_loop.py)). It handles "go to" well but not commands with two objects: "take the bowl 1" can turn into "go to shelf 1". No `pick_clean_then_place_in_recep` game was finished this way.
  * For the no-list adapter, replacement doesn't help and costs games on `valid_seen` (107 against 98, p = 0.035). Most of its unaccepted commands are "go to" a place it can't go to. As written, the game replies "Nothing happens." and the model tries something else; replaced, the agent is sent somewhere else (`drawer 3` becomes `drawer 1`) and loses its search order.
* **Published results on the same games** use different setups; see [Related work](#related-work).
* **The checkpoint was chosen before the evaluation runs.** Training saved a checkpoint every 440 steps. Each was played on 50 train games set aside from the training data: 46%, 46%, 64% and 62% finished. The best one (step 1320) was then run once on the two splits. For the no-list adapter (commands as written): 38%, 44%, 60% and 62%, so step 1760.
* **Every unfinished game used up all 50 commands.** The harder task types finish less often: `pick_two_obj_and_place` reaches 64.7% on `valid_unseen` and 66.7% on `valid_seen`. Per-task-type numbers are in [`eval/RESULTS.md`](eval/RESULTS.md).

<details><summary>How it was trained, and how to rerun</summary>

How it was trained:

* **Data**: ALFWorld's hand-coded expert played train-split games and only the games it finished were kept.
  * Unlike the PDDL planner behind SubTaskPlanner's data, this expert doesn't know where things are: it visits places and opens containers until it finds the object.
  * It played 1566 games: a random 1000, plus every pick-two task, minus 50 dev games. It finished 917 of them, which gave 14,076 examples, one per command.
  * The expert finishes only 185 of 801 pick-two games, so that task type has less data.
  * The task text and plan for each game are one of its human annotations, picked at random. At evaluation time the plan comes from TaskDecomposer instead.
  * `look` stays in the history but is never a target answer; `help` is dropped.
  * Script: [`interactive/build_data.py`](interactive/build_data.py). Data: [yu-ken0207/ALFWorld-InteractivePlanner-ExpertSteps](https://huggingface.co/datasets/yu-ken0207/ALFWorld-InteractivePlanner-ExpertSteps).
* **Training**:
  * `main.py` with `--completion_only_loss` (the loss covers only the command), one epoch (1760 steps, batch size 8), with the same LoRA settings as the other adapters.
  * It took 30 minutes on one NVIDIA RTX PRO 6000 Blackwell (x86). The command is in `training_script.txt`.
* **Base, prompted**: the same input, the model's chat template, a system prompt that describes the game and asks for one command copied from the list, and 2 worked examples from the training data. The plan comes from the prompted TaskDecomposer.
* All variants use greedy decoding.

To rerun (needs `pip install alfworld` and the ALFWorld data in `~/data/alfworld/json_2.1.1`):

```bash
python interactive/build_data.py --games 1000 --out ~/data/alfworld-interactive
# train with the InteractivePlanner command in training_script.txt, then pick a checkpoint:
python interactive/evaluate.py --dev --variants lora --adapter <checkpoint folder>
python interactive/evaluate.py --split valid_unseen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA
python interactive/evaluate.py --split valid_seen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA
# without the command list (both splits):
python interactive/evaluate.py --split valid_unseen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA --variants lora_nolist,lora_nolist_mapped
# the no-list adapter: same data without the list line, trained with the InteractiveWriter command in training_script.txt
python interactive/build_data.py --no-list --out ~/data/alfworld-interactive
python interactive/evaluate.py --split valid_unseen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA --variants writer,writer_mapped
python eval/make_table.py
```

</details>

### Related work

All numbers below are on the same 134 `valid_unseen` games.

* **Fine-tuning a 7B Llama on ALFWorld expert games is not new.**
  * [ETO](https://arxiv.org/abs/2403.02502) (Song et al., ACL 2024) reports 67.2% for Llama-2-7B-Chat fine-tuned on expert trajectories, and 72.4% after its exploration-based training.
  * [AgentTuning](https://arxiv.org/abs/2310.12823) (Zeng et al., 2023) also trains Llama 2 on ALFWorld trajectories, together with other agent tasks.
* **Prompting and earlier agents**: the [ReAct paper](https://arxiv.org/abs/2210.03629) reports 71% for ReAct with PaLM-540B (best of 6 prompts) and 37% for BUTLER (best of 8), an agent trained in ALFWorld.
* **These are not like-for-like comparisons.**
  * ETO and ReAct write each action themselves after a short reasoning step ("Thought: … Action: …"). ETO's prompt describes the 9 command forms, and an invalid action only gets the reply "Nothing happened".
  * InteractivePlanner copies one command from the list the game gives at each turn. That is easier, so its 72.4% shouldn't be compared with ETO's.
  * The no-list adapter is the closer comparison: it writes each command itself, as ETO does. It finishes 69.4%, against 67.2% for ETO's plain fine-tuning and 72.4% after ETO's extra training.
  * It is still not like-for-like: Llama 3.1 8B against Llama 2 7B, no reasoning step, a different prompt and training data, and one training run each. Read it as "in the same range", not as better or worse.
* **What this repo adds** is small and practical:
  * a LoRA adapter that trains in 30 minutes on one GPU, with and without the command list;
  * a prompted baseline that gets the same input;
  * a check of whether the plan helps;
  * every game's commands, published.

### Scores per step for the first three agents

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval-dark.png">
  <img alt="Bar charts for ALFWorld valid_unseen. TaskActionClassifier accuracy: base with training prompt 0.0%, prompted base 94.2%, LoRA 95.8%. SubTaskPlanner command match: 0.0%, 57.0%, 65.3%. TaskDecomposer ROUGE-L F1: 0.207, 0.421, 0.528." src="docs/eval-light.png">
</picture>

Scored one step at a time against reference answers on `valid_unseen`, LoRA beats the prompted base model for all three agents: 95.8% against 94.2% accuracy, 65.3% against 57.0% command match, and ROUGE-L 0.528 against 0.421. Most of the jump from 0% comes from the prompt, not from fine-tuning.

<details><summary>Table, how it was measured, and what the numbers don't show</summary>

ALFWorld `valid_unseen` (4 rooms that never appear in training). Best value per row in bold.

| Agent | Metric | Base, training prompt | Base, prompted (few-shot) | With LoRA |
|---|---|---:|---:|---:|
| TaskActionClassifier (n = 5068) | Accuracy | 0.0% | 94.2% | **95.8%** |
| SubTaskPlanner (n = 1612) | Command match, ignoring instance numbers | 0.0% | 57.0% | **65.3%** |
| | Exact match, including numbers | 0.0% | 31.9% | **38.6%** |
| TaskDecomposer (n = 821) | ROUGE-L F1 (best of the 3 human annotations) | 0.207 | 0.421 | **0.528** |
| | Same number of steps as the annotation | 0.4% | 24.2% | **58.3%** |

`valid_seen` (rooms from training, different tasks) shows the same order: 93.8% → 97.1% accuracy, 51.6% → 55.2% command match, ROUGE-L 0.436 → 0.552 (prompted base → LoRA). Full tables: [`eval/RESULTS.md`](eval/RESULTS.md).

What this shows:

* **Most of the jump from 0% comes from telling the model what to answer**, not from fine-tuning. With the class list or command format and a few examples, the base model already gets 94.2% and 57.0%.
* **LoRA still adds a measurable gain**: +1.6 points accuracy, +8.3 points command match, and +0.107 ROUGE-L on `valid_unseen`. Resampling whole trajectories (rows from one trajectory are correlated), the 95% intervals are +0.8 to +2.4 points, +5.0 to +11.6 points, and +0.098 to +0.116. The one gain that is not clear is SubTaskPlanner on `valid_seen`: +3.7 points, with an interval of −0.8 to +8.3.
* **The decomposer gains the most.** The LoRA version splits a task the way the annotators did: it matches their number of steps 58.3% of the time, against 24.2% for the prompted base.

How it was measured:

* **Data**: training used only the ALFRED `train` split. Both evaluation splits are built with the same extraction rules as `data_process/`.
* **Base, training prompt**: the 4-bit Llama 3.1 8B Instruct without the adapter, given the exact prompt used in training. That prompt never lists the allowed classes or the command format, so the base model rewrites or explains the input and scores 0% on the one-line tasks.
* **Base, prompted**: the same model with its own chat template, a system prompt that states the answer format (the 8 classes; the ALFWorld command forms and the object and receptacle names from training; or a Python list), and fixed worked examples from the training data: 16 for the classifier, 16 for the planner, 3 for the decomposer. See [`eval/prompted.py`](eval/prompted.py).
* **With LoRA**: the adapter, given the training prompt.
* All three use greedy decoding.
* **SubTaskPlanner targets** come from the ALFWorld expert planner, as in training. The number in `desk 2` can't be known from the description alone, so the main metric ignores instance numbers. ALFWorld 0.4 writes `move X to Y`; the targets were converted back to `put X in/on Y`, the wording in the training data. The planner gave no commands for 91 (`valid_unseen`) and 69 (`valid_seen`) trajectories, which were skipped, as in training.

What the numbers don't show:

* The scores above are per step, against reference answers. How the agents do when chained together in the game is in the next section.
* About 85% of the LoRA SubTaskPlanner errors on `valid_unseen` have the right verb but the wrong object or receptacle name, for example `use lamp 1` instead of `use desklamp 1`. Both the LoRA and the prompted base score higher on `valid_unseen` than on `valid_seen`, so this looks like a property of the splits rather than of the fine-tuning; I haven't looked further.
* ROUGE-L only measures word overlap with how a person described the steps. It doesn't check whether the steps would work in the environment.
* A better prompt could narrow the gap further. The prompted baseline is one reasonable attempt, not a search over prompts.

Scripts, data and every prediction are in [`eval/`](eval/). To rerun (needs `pip install rouge-score==0.1.2`; rebuilding the data also needs `alfworld`):

```bash
bash eval/run_all.sh
```

</details>

### Chained together in the ALFWorld game

Chained in the game without reading its replies, the first agents finish at most 13 of 134 `valid_unseen` tasks (9.7%) and 17 of 140 `valid_seen` tasks (12.1%), even when unaccepted commands are mapped to accepted ones. [InteractivePlanner](#a-planner-that-reads-the-game) was built to fix this.

<details><summary>Table and notes</summary>

The standard ALFWorld evaluation games: 134 in `valid_unseen`, 140 in `valid_seen`. For each game, TaskDecomposer splits the first human task description (for example "Put a clean mug on the desk.") into steps, SubTaskPlanner turns each step into one command, and the command is run in the game. A task counts as finished when the game says so. TaskActionClassifier isn't used, because nothing in this loop needs its label.

| Split | Metric | Base, prompted (few-shot) | With LoRA | Paired test (McNemar) |
|---|---|---:|---:|---|
| `valid_unseen` | Tasks finished, commands as written | 1/134 (0.7%) | **6/134 (4.5%)** | p = 0.125 |
| | Tasks finished, unaccepted commands mapped to the closest accepted one | 2/134 (1.5%) | **13/134 (9.7%)** | p = 0.003 |
| | Commands the game accepted as written | 42.0% | **48.3%** | |
| `valid_seen` | Tasks finished, commands as written | 1/140 (0.7%) | **3/140 (2.1%)** | p = 0.625 |
| | Tasks finished, unaccepted commands mapped to the closest accepted one | 7/140 (5.0%) | **17/140 (12.1%)** | p = 0.013 |
| | Commands the game accepted as written | 38.5% | **48.7%** | |

* **Both pipelines finish very few tasks.** Neither agent sees the game: the commands depend only on the task text, so the pipeline has to guess where things are and which instance number they have (`mug 1` or `mug 2`, `countertop 1` or `drawer 3`). Agents that do well in ALFWorld read the game's replies and search; these two were never trained to ([InteractivePlanner](#a-planner-that-reads-the-game) does). For scale, on the same 134 `valid_unseen` games the [ReAct paper](https://arxiv.org/abs/2210.03629) reports 37% for BUTLER, an agent trained in ALFWorld (best of 8 runs), and 71% for ReAct prompting PaLM-540B (best of 6 prompts). Both see the game's reply after every command, and ReAct uses a much larger model, so these numbers show what reading the game makes possible, not a like-for-like comparison.
* **LoRA finishes more tasks when unaccepted commands are mapped** (13 against 2, and 17 against 7; p = 0.003 and 0.013). With commands as written, the difference is too small to tell apart (6 against 1, 3 against 1).
* **Some wins are luck.** All 6 `valid_unseen` wins with commands as written are kitchen tasks where the object happened to be `… 1` on `countertop 1`, the planner's usual guess.
* **Mapping** replaces a command the game doesn't accept at that moment with the most similar accepted one (`difflib` string similarity), a common practice in ALFWorld papers. It also turns wrong guesses into other actions, such as picking up the laptop instead of the alarm clock.
* `put X in/on Y` is rewritten to ALFWorld 0.4's `move X to Y`. "Go to" the place the agent already stands at is skipped and counted as accepted, because ALFWorld doesn't list it.
* The base model with the training prompt isn't included: it produces no usable steps or commands (see the table above).

To rerun (needs `pip install alfworld` and the ALFWorld data in `~/data/alfworld/json_2.1.1`):

```bash
python eval/closed_loop.py --split valid_unseen
python eval/closed_loop.py --split valid_seen
python eval/make_table.py
```

</details>

## Models

| Agent | Input → output | Hugging Face |
|---|---|---|
| TaskDecomposer | a household task → a list of step descriptions | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) |
| SubTaskPlanner | one step description → an ALFWorld command, e.g. `take soapbottle 4 from countertop 1` | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) |
| TaskActionClassifier | one step description → one of 8 action classes, e.g. `PickupObject` | [Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA) |
| InteractivePlanner | task, plan, room, recent commands with the game's replies, and the accepted commands → the next command | [Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA) |
| InteractivePlanner, no list | the same without the accepted commands → the next command, written by the model | [Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA) |

All five are LoRA adapters (r=16 on q/k/v/o) for [unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit). The first three were trained for 100 steps with batch size 8, so each saw about 800 examples from the ALFRED `train` split. The two InteractivePlanner adapters were each trained for one epoch over 14,076 examples (1760 steps); see [A planner that reads the game](#a-planner-that-reads-the-game). Its input format is built by `format_input` in [`interactive/build_data.py`](interactive/build_data.py), and their instructions are in `training_script.txt`.

## Use an adapter

Load an adapter from Hugging Face with transformers and peft (Unsloth isn't needed). The prompt must be the training template from `main.py`, character for character:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
ADAPTER = "yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA"
INSTRUCTION = "以下是一個總體任務描述和其對應的高階步驟。請學習總體任務與高階步驟的關係，並根據高階步驟生成總體任務描述。"

def prompt(instruction, input_text):
    # Same text as the training template in main.py, including its 8-space indentation.
    # The prompt ends with 7 spaces: the 8th is tokenized together with the first word of the answer.
    ind = " " * 8
    return ("Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n"
            f"{ind}\n{ind}### Instruction:\n{ind}{instruction}\n{ind}\n{ind}### Input:\n{ind}{input_text}\n"
            f"{ind}\n{ind}### Response:\n{ind[:-1]}")

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, device_map="cuda", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, ADAPTER)

inputs = tokenizer(prompt(INSTRUCTION, "Put a clean mug on the desk."), return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# ['Turn around and walk to the desk.', 'Pick up the mug on the desk.', ...]
```

The instructions are in Chinese because the agents were trained with Chinese instructions and English ALFWorld inputs; the instruction for each agent is in `training_script.txt`. `inference_test_TextStreamer.py` and `inference_test_apply_chat_template.py` are older test scripts that use Unsloth. Their prompts differ from the training template (4-space indentation, or Llama's chat template), so their answers can differ from the evaluation.

## Train your own adapter

`main.py` is a reusable pipeline: name a Hugging Face dataset and its input and output fields, and it trains a LoRA adapter with an instruction template (4-bit, Unsloth), then saves it and can push it to the Hugging Face Hub.

### Prerequisites

* Python 3.11+ (tested with 3.12)
* An NVIDIA GPU (CUDA)
* Conda (optional; venv also works)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yu-ken0207/llama-lora-finetuner.git
   cd llama-lora-finetuner
   ```
2. Create the environment:
   ```bash
   conda env create -f environment.yml
   conda activate LlamaLoRAFinetuner
   ```
3. Install torch for your GPU's CUDA version (commands for other versions are on the [PyTorch website](https://pytorch.org/get-started/locally/)). For CUDA 13.0:
   ```bash
   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
   ```
4. Install the other dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Train

This example translates modern Chinese into Classical Chinese:

```bash
python main.py \
  --model_name "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit" \
  --dataset_name "AISPIN/shiji-70liezhuan" \
  --instruction "將現代漢語翻譯成文言文。" \
  --input_key "input" \
  --output_key "output" \
  --local_path "outputs" \
  --hub_path "your-hf-username/test-model" \
  --token "your_hf_token" \
  --task_name "translation_task"
```

The commands used to train the five adapters are in `training_script.txt`. Other options:

* `--dataset_name` also takes a local `.jsonl` file.
* `--max_steps` sets the number of training steps (default 100, batch size 8).
* `--save_steps N` also saves a checkpoint every N steps under `<local_path>/checkpoints`.
* `--completion_only_loss` computes the loss on the response only.
* Without `--hub_path` the adapter is only saved locally; `--token` defaults to the one saved by `hf auth login`.

### Push to the Hugging Face Hub

```python
llama.save_model(local_path="outputs", hub_path="your-hf-username/test-model", token="your_hf_token", task_name="translation_task")
```

## Files

* **`main.py`**: entry point for training
* **`llama_model.py`**: loads, fine-tunes, and saves the model
* **`dataset_loader.py`**: loads and preprocesses datasets
* **`trainer_utils.py`**: training settings
* **`environment.yml`**: Conda environment
* **`requirements.txt`**: Python dependencies for pip
* **`inference_test_TextStreamer.py`**, **`inference_test_apply_chat_template.py`**: inference test scripts (two prompt styles)
* **`training_script.txt`**: training commands and data samples for the five adapters
* **`data_process/`**: scripts that build the training data from ALFWorld, plus the resulting jsonl files
* **`eval/`**: evaluation on the ALFWorld validation splits (scripts, data, predictions, results)
* **`interactive/`**: InteractivePlanner's training data builder (`build_data.py`) and game evaluation (`evaluate.py`)
* **`docs/`**: the two charts, drawn by `eval/make_chart.py` (needs matplotlib), and the game replay, drawn by `eval/make_replay.py` (needs Pillow)

## Tested environment

`requirements.txt` lists versions tested in November 2026 (torch 2.14.1, transformers 5.17.0, trl 1.15.0, unsloth 2026.10.11) on Linux ARM64 with an NVIDIA Blackwell GPU, CUDA 13.0, and Python 3.12:

* Training with the `main.py` flow for 30 steps brought the loss from 3.47 to 0.37, and the trained adapter outputs the correct action classes.
* Both `inference_test_*.py` scripts worked with the three adapters when they were stored in this repo. The files on Hugging Face are the same (same SHA-256).

On x86, follow the same steps with the torch install command for your CUDA version. In December 2026 these steps installed and trained InteractivePlanner on x86 Linux with an NVIDIA RTX PRO 6000 Blackwell (driver for CUDA 13, torch 2.14.1 cu130, Python 3.12). GitHub Actions also checks that the dependency versions resolve on x86 with Python 3.11 and 3.12.

Remaining known vulnerabilities: unsloth currently supports only datasets versions before 5.0. datasets 4.8.5 and the fsspec version it pins each have one known vulnerability (in folder-based dataset builders and in Kerchunk reference files). This project uses neither. They will be fixed by upgrading once unsloth supports datasets 5.

The scripts in `data_process/` also need an ALFWorld environment; see the [ALFWorld](https://github.com/alfworld/alfworld) installation guide. On Linux ARM64, `pip install alfworld` fails while building TextWorld, because its `setup.sh` downloads Inform 7 binaries that exist only for x86. ALFWorld's games don't need Inform 7: download the TextWorld source, let `setup.sh` skip the two missing archives, and install it with `pip install ".[pddl]"` before `alfworld` (tested with TextWorld 1.8.0 and alfworld 0.4.2).

The three adapters were trained in January 2025 with torch 2.5.1, transformers 4.47.1, and unsloth 2024.12. The full package list from that time is in the git history.

## License

- Code: Apache-2.0, see [LICENSE](LICENSE).
- `data_process/alfworld/` is code from [ALFWorld](https://github.com/alfworld/alfworld) (MIT License, Copyright (c) 2020 Mohit Shridhar and others); see [data_process/alfworld/LICENSE](data_process/alfworld/LICENSE).
- The LoRA adapters on Hugging Face: derived from Meta Llama 3.1 and distributed under the [Llama 3.1 Community License](LICENSE-LLAMA-3.1). Use must follow the [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md); see also [NOTICE](NOTICE).
- `eval/data/` and the predictions in `eval/results/` contain text from ALFRED / ALFWorld (MIT License), as does the InteractivePlanner training data on Hugging Face.

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
