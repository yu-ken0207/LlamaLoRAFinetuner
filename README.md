# Llama LoRA Finetuner

**English** | [繁體中文](README.zh-TW.md)

[![Checks](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml)

LoRA fine-tuning of Llama 3.1 8B Instruct for three small planning agents for household robot tasks (ALFRED / ALFWorld): breaking a task into steps, turning a step into a command, and classifying a step's action. Each adapter saw about 800 training examples. In rooms never seen in training, all three beat the same base model, also when the base model is given the answer format and worked examples, though on the one-line tasks the margin is small. Chained together in the ALFWorld game without seeing it, they finish few tasks: 9.7% with LoRA against 1.5% for the prompted base, at best.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval-dark.png">
  <img alt="Bar charts for ALFWorld valid_unseen. TaskActionClassifier accuracy: base with training prompt 0.0%, prompted base 94.2%, LoRA 95.8%. SubTaskPlanner command match: 0.0%, 57.0%, 65.3%. TaskDecomposer ROUGE-L F1: 0.207, 0.421, 0.528." src="docs/eval-light.png">
</picture>

**Built with Llama**: the three LoRA adapters on Hugging Face are fine-tuned from Meta Llama 3.1. See the license section at the bottom.

## Results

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

### Chained together in the ALFWorld game

The standard ALFWorld evaluation games: 134 in `valid_unseen`, 140 in `valid_seen`. For each game, TaskDecomposer splits the first human task description (for example "Put a clean mug on the desk.") into steps, SubTaskPlanner turns each step into one command, and the command is run in the game. A task counts as finished when the game says so. TaskActionClassifier isn't used, because nothing in this loop needs its label.

| Split | Metric | Base, prompted (few-shot) | With LoRA | Paired test (McNemar) |
|---|---|---:|---:|---|
| `valid_unseen` | Tasks finished, commands as written | 1/134 (0.7%) | **6/134 (4.5%)** | p = 0.125 |
| | Tasks finished, unaccepted commands mapped to the closest accepted one | 2/134 (1.5%) | **13/134 (9.7%)** | p = 0.003 |
| | Commands the game accepted as written | 42.0% | **48.3%** | |
| `valid_seen` | Tasks finished, commands as written | 1/140 (0.7%) | **3/140 (2.1%)** | p = 0.625 |
| | Tasks finished, unaccepted commands mapped to the closest accepted one | 7/140 (5.0%) | **17/140 (12.1%)** | p = 0.013 |
| | Commands the game accepted as written | 38.5% | **48.7%** | |

* **Both pipelines finish very few tasks.** Neither agent sees the game: the commands depend only on the task text, so the pipeline has to guess where things are and which instance number they have (`mug 1` or `mug 2`, `countertop 1` or `drawer 3`). Agents that do well in ALFWorld read the game's replies and search; these two were never trained to. For scale, on the same 134 `valid_unseen` games the [ReAct paper](https://arxiv.org/abs/2210.03629) reports 37% for BUTLER, an agent trained in ALFWorld (best of 8 runs), and 71% for ReAct prompting PaLM-540B (best of 6 prompts). Both see the game's reply after every command, and ReAct uses a much larger model, so these numbers show what reading the game makes possible, not a like-for-like comparison.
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

## Models

| Agent | Input → output | Hugging Face |
|---|---|---|
| TaskDecomposer | a household task → a list of step descriptions | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) |
| SubTaskPlanner | one step description → an ALFWorld command, e.g. `take soapbottle 4 from countertop 1` | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) |
| TaskActionClassifier | one step description → one of 8 action classes, e.g. `PickupObject` | [Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA) |

All three are LoRA adapters (r=16 on q/k/v/o) for [unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit). Each was trained for 100 steps with batch size 8, so it saw about 800 examples from the ALFRED `train` split.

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
   git clone https://github.com/yu-ken0207/LlamaLoRAFinetuner.git
   cd LlamaLoRAFinetuner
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

The commands used to train the three agents are in `training_script.txt`.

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
* **`training_script.txt`**: training commands and data samples for the three agents
* **`data_process/`**: scripts that build the training data from ALFWorld, plus the resulting jsonl files
* **`eval/`**: evaluation on the ALFWorld validation splits (scripts, data, predictions, results)
* **`docs/`**: the results chart, drawn by `eval/make_chart.py` (needs matplotlib)

## Tested environment

`requirements.txt` lists versions tested in November 2026 (torch 2.14.1, transformers 5.17.0, trl 1.15.0, unsloth 2026.10.11) on Linux ARM64 with an NVIDIA Blackwell GPU, CUDA 13.0, and Python 3.12:

* Training with the `main.py` flow for 30 steps brought the loss from 3.47 to 0.37, and the trained adapter outputs the correct action classes.
* Both `inference_test_*.py` scripts worked with the three adapters when they were stored in this repo. The files on Hugging Face are the same (same SHA-256).

On x86, follow the same steps with the torch install command for your CUDA version; this was not tested on real hardware, but GitHub Actions checks that the dependency versions resolve on x86 with Python 3.11 and 3.12.

Remaining known vulnerabilities: unsloth currently supports only datasets versions before 5.0. datasets 4.8.5 and the fsspec version it pins each have one known vulnerability (in folder-based dataset builders and in Kerchunk reference files). This project uses neither. They will be fixed by upgrading once unsloth supports datasets 5.

The scripts in `data_process/` also need an ALFWorld environment; see the [ALFWorld](https://github.com/alfworld/alfworld) installation guide. On Linux ARM64, `pip install alfworld` fails while building TextWorld, because its `setup.sh` downloads Inform 7 binaries that exist only for x86. ALFWorld's games don't need Inform 7: download the TextWorld source, let `setup.sh` skip the two missing archives, and install it with `pip install ".[pddl]"` before `alfworld` (tested with TextWorld 1.8.0 and alfworld 0.4.2).

The three adapters were trained in January 2025 with torch 2.5.1, transformers 4.47.1, and unsloth 2024.12. The full package list from that time is in the git history.

## License

- Code: Apache-2.0, see [LICENSE](LICENSE).
- `data_process/alfworld/` is code from [ALFWorld](https://github.com/alfworld/alfworld) (MIT License, Copyright (c) 2020 Mohit Shridhar and others); see [data_process/alfworld/LICENSE](data_process/alfworld/LICENSE).
- The LoRA adapters on Hugging Face: derived from Meta Llama 3.1 and distributed under the [Llama 3.1 Community License](LICENSE-LLAMA-3.1). Use must follow the [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md); see also [NOTICE](NOTICE).
- `eval/data/` and the predictions in `eval/results/` contain text from ALFRED / ALFWorld (MIT License).

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
