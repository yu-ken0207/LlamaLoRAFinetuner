# Llama LoRA Finetuner

**English** | [繁體中文](README.zh-TW.md)

[![Checks](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml)

A reusable pipeline for LoRA fine-tuning Llama 3.1 8B Instruct (4-bit, with Unsloth): load a Hugging Face dataset by naming its input and output fields, train with an instruction template, run inference, and push the result to the Hugging Face Hub. Used to train three small planning agents for household robot tasks from ALFRED / ALFWorld data: task decomposition, step-to-command planning, and action classification. The three LoRA adapters are on Hugging Face, with a before/after evaluation below.

**Built with Llama**: the three LoRA adapters on Hugging Face are fine-tuned from Meta Llama 3.1. See the license section at the bottom.

## Overview

The pipeline covers training, fine-tuning, and inference:

1. **Training**: efficient fine-tuning of Llama with LoRA (low-rank adaptation)
2. **Datasets**: load and preprocess datasets with configurable input and output fields
3. **Inference**: generate predictions with the same prompt template used in training
4. **Hugging Face integration**: save the model and push it to the Hugging Face Hub

## Features

* **LoRA fine-tuning**: lower resource needs
* **Flexible datasets**: name the input and output fields to fit different formats
* **Instruction tuning**: an instruction-following template for training and inference
* **Fast inference**: 4-bit quantization and FP16
* **Hugging Face Hub**: save and share models

## Models

| Agent | Input → output | Hugging Face |
|---|---|---|
| TaskDecomposer | a household task → a list of step descriptions | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) |
| SubTaskPlanner | one step description → an ALFWorld command, e.g. `take soapbottle 4 from countertop 1` | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) |
| TaskActionClassifier | one step description → one of 8 action classes, e.g. `PickupObject` | [Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA) |

All three are LoRA adapters (r=16 on q/k/v/o) for [unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit). Each was trained for 100 steps with batch size 8, so it saw about 800 examples from the ALFRED `train` split.

## Evaluation: before and after fine-tuning

| Agent | Metric | valid_unseen: base → LoRA | valid_seen: base → LoRA |
|---|---|---:|---:|
| TaskActionClassifier (n = 5068 / 5570) | Accuracy | 0.0% → **95.8%** | 0.0% → **97.1%** |
| SubTaskPlanner (n = 1612 / 2058) | Command match, ignoring instance numbers | 0.0% → **65.3%** | 0.0% → **55.2%** |
| | Exact match, including numbers | 0.0% → 38.6% | 0.0% → 35.9% |
| TaskDecomposer (n = 821 / 820) | ROUGE-L F1 (best of the 3 human annotations) | 0.207 → **0.528** | 0.211 → **0.552** |
| | Same number of steps as the annotation | 0.4% → 58.3% | 0.2% → 55.4% |

How it was measured:

* **Data**: training used only the ALFRED `train` split. `valid_unseen` is in 4 rooms that never appear in `train`; `valid_seen` uses rooms from `train` with different tasks. Both are built with the same extraction rules as `data_process/`.
* **Base**: the same 4-bit Llama 3.1 8B Instruct without the adapter. Both get the exact prompt used in training and greedy decoding.
* **SubTaskPlanner targets** come from the ALFWorld expert planner, as in training. The number in `desk 2` can't be known from the description alone, so the main metric ignores instance numbers. ALFWorld 0.4 writes `move X to Y`; the targets were converted back to `put X in/on Y`, the wording in the training data. The planner gave no commands for 91 (`valid_unseen`) and 69 (`valid_seen`) trajectories, which were skipped, as in training.

What the numbers don't show:

* The base model scores 0% on both one-line tasks because the instruction doesn't list the allowed classes or the command format. It rewrites or explains the input instead. This measures the base model with the training prompt, not its best possible prompt.
* About 85% of the remaining SubTaskPlanner errors on `valid_unseen` have the right verb but the wrong object or receptacle name, for example `use lamp 1` instead of `use desklamp 1`. It scores higher on `valid_unseen` than on `valid_seen`; I haven't looked into why.
* ROUGE-L only measures word overlap with how a person described the steps. It doesn't check whether the steps would work in the environment.

Scripts, data, every prediction, and the full table are in [`eval/`](eval/). To rerun (needs `pip install rouge-score==0.1.2`; rebuilding the data also needs `alfworld`):

```bash
bash eval/run_all.sh
```

## Installation

### Prerequisites

* Python 3.11+ (tested with 3.12)
* An NVIDIA GPU (CUDA)
* Conda (optional; venv also works)

### Steps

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

## Usage

### Train

Train on your own dataset (this example translates modern Chinese into Classical Chinese):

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

The commands used to train the three included agents are in `training_script.txt`.

### Inference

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
* **`eval/`**: before/after evaluation on the ALFWorld validation splits (scripts, data, predictions, results)

## Tested environment

`requirements.txt` lists versions tested in November 2026 (torch 2.14.1, transformers 5.17.0, trl 1.15.0, unsloth 2026.10.11) on Linux ARM64 with an NVIDIA Blackwell GPU, CUDA 13.0, and Python 3.12:

* Training with the `main.py` flow for 30 steps brought the loss from 3.47 to 0.37, and the trained adapter outputs the correct action classes.
* Both `inference_test_*.py` scripts worked with the three adapters when they were stored in this repo. The files on Hugging Face are the same (same SHA-256).

On x86, follow the same steps with the torch install command for your CUDA version; this was not tested on real hardware, but GitHub Actions checks that the dependency versions resolve on x86 with Python 3.11 and 3.12.

Remaining known vulnerabilities: unsloth currently supports only datasets versions before 5.0. datasets 4.8.5 and the fsspec version it pins each have one known vulnerability (in folder-based dataset builders and in Kerchunk reference files). This project uses neither. They will be fixed by upgrading once unsloth supports datasets 5.

The scripts in `data_process/` also need an ALFWorld environment; see the [ALFWorld](https://github.com/alfworld/alfworld) installation guide.

The three adapters were trained in January 2025 with torch 2.5.1, transformers 4.47.1, and unsloth 2024.12. The full package list from that time is in the git history.

## Contributing

1. Fork this repository.
2. Create a feature branch:
   ```bash
   git checkout -b feature/new-feature
   ```
3. Commit your changes:
   ```bash
   git commit -m "Add new feature"
   ```
4. Push the branch:
   ```bash
   git push origin feature/new-feature
   ```
5. Open a pull request.

## License

- Code: Apache-2.0, see [LICENSE](LICENSE).
- `data_process/alfworld/` is code from [ALFWorld](https://github.com/alfworld/alfworld) (MIT License, Copyright (c) 2020 Mohit Shridhar and others); see [data_process/alfworld/LICENSE](data_process/alfworld/LICENSE).
- The LoRA adapters on Hugging Face: derived from Meta Llama 3.1 and distributed under the [Llama 3.1 Community License](LICENSE-LLAMA-3.1). Use must follow the [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md); see also [NOTICE](NOTICE).
- `eval/data/` and the predictions in `eval/results/` contain text from ALFRED / ALFWorld (MIT License).

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
