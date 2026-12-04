# Llama LoRA 微調工具

[English](README.md) | **繁體中文**

[![Checks](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml)

**Built with Llama**：放在 Hugging Face 的三個 LoRA 權重由 Meta Llama 3.1 微調而來，授權見最下方。

## 概述

可以重複使用的 Llama 3.1 8B Instruct LoRA 微調流程（4-bit、Unsloth）：指定 Hugging Face 資料集的輸入和輸出欄位就能載入，用指令模板訓練、推論，再推送到 Hugging Face Hub。我用它訓練了三個居家機器人任務的小型規劃 Agent（資料來自 ALFWorld）：任務拆解、步驟轉指令、動作分類。三個 LoRA 權重放在 Hugging Face，微調前後的評估在下面。

## 功能特點

* **LoRA 微調**：比完整微調需要的資源少
* **資料集格式彈性**：指定輸入和輸出欄位的名稱，就能用不同格式的資料集
* **指令模板**：訓練和推論用同一套指令模板
* **推論**：4-bit 量化加 FP16，省記憶體也比較快
* **Hugging Face Hub**：儲存模型並分享

## 模型

| Agent | 輸入 → 輸出 | Hugging Face |
|---|---|---|
| TaskDecomposer | 一件家事 → 一串步驟描述 | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) |
| SubTaskPlanner | 一句步驟描述 → 一條 ALFWorld 指令，例如 `take soapbottle 4 from countertop 1` | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) |
| TaskActionClassifier | 一句步驟描述 → 8 種動作之一，例如 `PickupObject` | [Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA) |

三個都是 [unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit) 的 LoRA 權重（r=16，加在 q/k/v/o）。每個只訓練 100 步、每步 8 筆，大約只看過 ALFRED `train` 裡的 800 筆。

## 評估：微調前後比較

| Agent | 指標 | valid_unseen：底模 → LoRA | valid_seen：底模 → LoRA |
|---|---|---:|---:|
| TaskActionClassifier（n = 5068 / 5570） | 準確率 | 0.0% → **95.8%** | 0.0% → **97.1%** |
| SubTaskPlanner（n = 1612 / 2058） | 指令吻合（不比物件編號） | 0.0% → **65.3%** | 0.0% → **55.2%** |
| | 完全吻合（連編號） | 0.0% → 38.6% | 0.0% → 35.9% |
| TaskDecomposer（n = 821 / 820） | ROUGE-L F1（取 3 位標註者中最高的） | 0.207 → **0.528** | 0.211 → **0.552** |
| | 步驟數跟標註一樣 | 0.4% → 58.3% | 0.2% → 55.4% |

評估方式：

* **資料**：訓練只用了 ALFRED 的 `train`。`valid_unseen` 的 4 個房間沒在 `train` 出現過；`valid_seen` 的房間在 `train` 出現過，但任務不同。兩份都用跟 `data_process/` 一樣的規則整理。
* **底模**：同一個 4-bit Llama 3.1 8B Instruct，不加 LoRA。兩邊用的提示詞都跟訓練時一字不差，用貪婪解碼。
* **SubTaskPlanner 的正確答案**跟訓練時一樣，由 ALFWorld 的規劃器產生。`desk 2` 的編號光看描述猜不出來，所以主要指標不比編號。ALFWorld 0.4 把指令寫成 `move X to Y`，這裡改回訓練資料的寫法 `put X in/on Y`。規劃器在 91 條（`valid_unseen`）和 69 條（`valid_seen`）軌跡上給不出指令，這些跳過不算，跟訓練時的做法一樣。

要注意的地方：

* 底模在兩個單行任務都是 0%，因為指令裡沒寫有哪些類別、指令長什麼樣子，底模會改寫或解釋輸入。這是「用訓練時的提示詞」的成績，不是底模在最好提示詞下的成績。
* SubTaskPlanner 在 `valid_unseen` 剩下的錯誤裡，約 85% 動詞對了、但物件或容器的名稱錯了，例如答 `use lamp 1`、正解是 `use desklamp 1`。它在 `valid_unseen` 的分數比 `valid_seen` 高，原因還沒查。
* ROUGE-L 只看用字跟人寫的步驟重疊多少，不檢查這些步驟在環境裡做不做得到。

程式、資料、每一筆預測和完整表格都在 [`eval/`](eval/)。重跑的方法（要先 `pip install rouge-score==0.1.2`；重新產生資料還要裝 `alfworld`）：

```bash
bash eval/run_all.sh
```

## 安裝與設定

### 需要準備

* Python 3.11+（實測 3.12）
* NVIDIA 顯示卡（CUDA）
* Conda（可選，用 venv 也可以）

### 安裝

1. 下載這個 repo：
   ```bash
   git clone https://github.com/yu-ken0207/LlamaLoRAFinetuner.git
   cd LlamaLoRAFinetuner
   ```
2. 建立虛擬環境：
   ```bash
   conda env create -f environment.yml
   conda activate LlamaLoRAFinetuner
   ```
3. 依顯示卡的 CUDA 版本安裝 torch（其他 CUDA 版本的指令見 [PyTorch 官網](https://pytorch.org/get-started/locally/)），例如 CUDA 13.0：
   ```bash
   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
   ```
4. 安裝其他套件：
   ```bash
   pip install -r requirements.txt
   ```

## 使用方法

### 訓練模型

用自己的資料集訓練 Llama 模型（這個例子是把現代漢語翻成文言文）：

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

repo 附的三個 Agent 是用 `training_script.txt` 裡的指令訓練的。

### 推論

用 transformers 和 peft 從 Hugging Face 載入權重（不需要 Unsloth）。提示詞要跟 `main.py` 的訓練模板一字不差：

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
ADAPTER = "yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA"
INSTRUCTION = "以下是一個總體任務描述和其對應的高階步驟。請學習總體任務與高階步驟的關係，並根據高階步驟生成總體任務描述。"

def prompt(instruction, input_text):
    # 跟 main.py 的訓練模板相同，包含 8 個空白的縮排。
    # 結尾只放 7 個空白：第 8 個空白在訓練時會跟答案的第一個字切在一起。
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

指令是中文，因為訓練時用中文指令搭配 ALFWorld 的英文輸入；每個 Agent 的指令在 `training_script.txt`。`inference_test_TextStreamer.py` 和 `inference_test_apply_chat_template.py` 是較早用 Unsloth 寫的測試程式，提示詞跟訓練模板不同（縮排 4 個空白，或用 Llama 的對話模板），回答可能跟評估結果不一樣。

### 推送到 Hugging Face Hub

把訓練好的模型存下來並推送到 Hugging Face Hub：

```python
llama.save_model(local_path="outputs", hub_path="your-hf-username/test-model", token="your_hf_token", task_name="translation_task")
```

## 檔案說明

* **`main.py`**：訓練的進入點
* **`llama_model.py`**：載入、微調和儲存模型
* **`dataset_loader.py`**：載入資料集並做前處理
* **`trainer_utils.py`**：訓練設定
* **`environment.yml`**：Conda 環境設定檔
* **`requirements.txt`**：pip 套件清單
* **`inference_test_TextStreamer.py`**、**`inference_test_apply_chat_template.py`**：測試推論的程式（兩種提示寫法）
* **`training_script.txt`**：三個 Agent 的訓練指令與資料範例。
* **`data_process/`**：從 ALFWorld 資料整理出訓練資料的程式，以及整理好的 jsonl。
* **`eval/`**：在 ALFWorld 驗證集上的微調前後評估（程式、資料、每筆預測、結果）。

## 實測環境

`requirements.txt` 是 2026 年 11 月實測過的版本（torch 2.14.1、transformers 5.17.0、trl 1.15.0、unsloth 2026.10.11），實測環境是 Linux ARM64、NVIDIA Blackwell 顯示卡、CUDA 13.0、Python 3.12：

* 照 `main.py` 的流程訓練 30 步，loss 從 3.47 降到 0.37；訓練出的權重載入後能輸出正確的動作類別。
* 三個權重還放在這個 repo 時，兩支 `inference_test_*.py` 載入推論正常。Hugging Face 上的檔案跟當時相同（SHA-256 一樣）。

x86 電腦照同樣步驟、把 torch 換成自己 CUDA 版本的安裝指令即可，但沒有實機測過；GitHub 自動檢查會確認套件版本在 x86、Python 3.11 和 3.12 都裝得起來（版本不衝突）。

已知還剩的漏洞：unsloth 目前只支援 datasets 5.0 以前的版本，datasets 4.8.5 與它限定版本的 fsspec 各有一個已知漏洞，分別出在「資料夾型資料集」與「Kerchunk 參考檔」，這個專案都沒有用到；等 unsloth 支援 datasets 5 再升級。

`data_process/` 的整理程式另外需要 ALFWorld 的環境，見 [ALFWorld](https://github.com/alfworld/alfworld) 的安裝說明。

三個權重是 2025 年 1 月用 torch 2.5.1、transformers 4.47.1、unsloth 2024.12 訓練的，當時完整的套件清單在 git 歷史裡。

## 貢獻指南

1. Fork 這個 repo。
2. 建立新的功能分支：
   ```bash
   git checkout -b feature/new-feature
   ```
3. commit 你的修改：
   ```bash
   git commit -m "Add new feature"
   ```
4. 推送到分支：
   ```bash
   git push origin feature/new-feature
   ```
5. 開啟 Pull Request。

## License

- 程式碼：Apache-2.0，見 [LICENSE](LICENSE)。
- `data_process/alfworld/` 是 [ALFWorld](https://github.com/alfworld/alfworld) 的程式（MIT License，Copyright (c) 2020 Mohit Shridhar and others），授權見 [data_process/alfworld/LICENSE](data_process/alfworld/LICENSE)。
- 放在 Hugging Face 的 LoRA 權重：由 Meta Llama 3.1 衍生，依 [Llama 3.1 Community License](LICENSE-LLAMA-3.1) 散布，使用時要遵守 [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md)，另見 [NOTICE](NOTICE)。
- `eval/data/` 和 `eval/results/` 的預測裡有 ALFRED／ALFWorld 的文字（MIT License）。

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
