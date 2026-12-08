# Llama LoRA 微調工具

[English](README.md) | **繁體中文**

[![Checks](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/LlamaLoRAFinetuner/actions/workflows/check.yml)

用 LoRA 微調 Llama 3.1 8B Instruct，做出三個居家機器人任務的小型規劃 Agent（資料來自 ALFRED／ALFWorld）：把任務拆成步驟、把步驟轉成指令、判斷步驟屬於哪種動作。每個只看過約 800 筆訓練資料。在訓練沒看過的房間裡，三個都贏過同一個底模，就算給底模寫明答案格式、附上範例也一樣；不過兩個單行任務贏得不多。串起來在 ALFWorld 遊戲裡做任務時，因為它們看不到遊戲畫面，能做完的很少：LoRA 最多 9.7%，有提示的底模最多 1.5%。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval-dark.png">
  <img alt="ALFWorld valid_unseen 的長條圖。TaskActionClassifier 準確率：底模用訓練提示詞 0.0%、有提示的底模 94.2%、LoRA 95.8%。SubTaskPlanner 指令吻合：0.0%、57.0%、65.3%。TaskDecomposer ROUGE-L F1：0.207、0.421、0.528。" src="docs/eval-light.png">
</picture>

**Built with Llama**：放在 Hugging Face 的三個 LoRA 權重由 Meta Llama 3.1 微調而來，授權見最下方。

## 結果

ALFWorld `valid_unseen`（4 個訓練時沒出現過的房間），每列最好的數字用粗體。

| Agent | 指標 | 底模，用訓練提示詞 | 底模，有提示（附範例） | 加 LoRA |
|---|---|---:|---:|---:|
| TaskActionClassifier（n = 5068） | 準確率 | 0.0% | 94.2% | **95.8%** |
| SubTaskPlanner（n = 1612） | 指令吻合（不比物件編號） | 0.0% | 57.0% | **65.3%** |
| | 完全吻合（連編號） | 0.0% | 31.9% | **38.6%** |
| TaskDecomposer（n = 821） | ROUGE-L F1（取 3 位標註者中最高的） | 0.207 | 0.421 | **0.528** |
| | 步驟數跟標註一樣 | 0.4% | 24.2% | **58.3%** |

`valid_seen`（訓練看過的房間、不同任務）的高低順序一樣：準確率 93.8% → 97.1%、指令吻合 51.6% → 55.2%、ROUGE-L 0.436 → 0.552（有提示的底模 → LoRA）。完整表格在 [`eval/RESULTS.md`](eval/RESULTS.md)。

從這些數字看得出來：

* **從 0% 跳上來的大部分，靠的是告訴模型要答什麼，不是微調。** 給底模類別清單或指令格式、再附幾個範例，就已經有 94.2% 和 57.0%。
* **LoRA 還是有量得出來的進步**：在 `valid_unseen`，準確率多 1.6 個百分點、指令吻合多 8.3 個百分點、ROUGE-L 多 0.107。同一條軌跡的幾筆資料彼此相關，所以用整條軌跡重抽樣，95% 信賴區間分別是 +0.8～+2.4 個百分點、+5.0～+11.6 個百分點、+0.098～+0.116。唯一看不出差別的是 `valid_seen` 的 SubTaskPlanner：多 3.7 個百分點，區間 −0.8～+8.3。
* **TaskDecomposer 進步最多。** LoRA 版拆任務的方式比較像標註者：步驟數跟標註一樣的比例是 58.3%，有提示的底模只有 24.2%。

評估方式：

* **資料**：訓練只用了 ALFRED 的 `train`。兩份評估資料都用跟 `data_process/` 一樣的規則整理。
* **底模，用訓練提示詞**：4-bit 的 Llama 3.1 8B Instruct 不加 LoRA，提示詞跟訓練時一字不差。這份提示詞沒寫有哪些類別、指令長什麼樣子，底模會改寫或解釋輸入，所以兩個單行任務都是 0%。
* **底模，有提示**：同一個模型，用它自己的對話模板，系統提示寫明答案格式（8 個類別；ALFWorld 的指令格式，以及訓練資料裡出現過的物件和容器名稱；或 Python 清單），再附固定的訓練資料範例：分類 16 個、規劃 16 個、拆解 3 個。見 [`eval/prompted.py`](eval/prompted.py)。
* **加 LoRA**：加上權重，用訓練時的提示詞。
* 三種都用貪婪解碼。
* **SubTaskPlanner 的正確答案**跟訓練時一樣，由 ALFWorld 的規劃器產生。`desk 2` 的編號光看描述猜不出來，所以主要指標不比編號。ALFWorld 0.4 把指令寫成 `move X to Y`，這裡改回訓練資料的寫法 `put X in/on Y`。規劃器在 91 條（`valid_unseen`）和 69 條（`valid_seen`）軌跡上給不出指令，這些跳過不算，跟訓練時的做法一樣。

要注意的地方：

* 上面是逐步跟標準答案比的分數。串起來在遊戲裡做任務的結果見下一段。
* LoRA 版 SubTaskPlanner 在 `valid_unseen` 剩下的錯誤裡，約 85% 動詞對了、但物件或容器的名稱錯了，例如答 `use lamp 1`、正解是 `use desklamp 1`。LoRA 和有提示的底模都是 `valid_unseen` 比 `valid_seen` 高，看起來是兩份資料本身的差異、不是微調造成的，沒有再細查。
* ROUGE-L 只看用字跟人寫的步驟重疊多少，不檢查這些步驟在環境裡做不做得到。
* 提示詞再改好一點，差距可能還會縮小。這裡的有提示底模是一個合理的寫法，沒有去試很多種提示詞。

程式、資料和每一筆預測都在 [`eval/`](eval/)。重跑的方法（要先 `pip install rouge-score==0.1.2`；重新產生資料還要裝 `alfworld`）：

```bash
bash eval/run_all.sh
```

### 串起來在 ALFWorld 遊戲裡做任務

用 ALFWorld 標準評估的遊戲：`valid_unseen` 134 場、`valid_seen` 140 場。每一場先由 TaskDecomposer 把第 1 位標註者寫的任務描述（例如「Put a clean mug on the desk.」）拆成步驟，再由 SubTaskPlanner 把每一步轉成一條指令，送進遊戲執行。遊戲判定完成才算做完。這個流程用不到 TaskActionClassifier 的結果，所以沒放進來。

| 資料 | 指標 | 底模，有提示（附範例） | 加 LoRA | 成對檢定（McNemar） |
|---|---|---:|---:|---|
| `valid_unseen` | 做完的任務，指令照原樣送 | 1/134（0.7%） | **6/134（4.5%）** | p = 0.125 |
| | 做完的任務，不被接受的指令換成最接近的合法指令 | 2/134（1.5%） | **13/134（9.7%）** | p = 0.003 |
| | 遊戲直接接受的指令比例 | 42.0% | **48.3%** | |
| `valid_seen` | 做完的任務，指令照原樣送 | 1/140（0.7%） | **3/140（2.1%）** | p = 0.625 |
| | 做完的任務，不被接受的指令換成最接近的合法指令 | 7/140（5.0%） | **17/140（12.1%）** | p = 0.013 |
| | 遊戲直接接受的指令比例 | 38.5% | **48.7%** | |

* **兩種都很少做得完。** 兩個 Agent 都看不到遊戲的回應，指令只根據任務描述產生，所以東西放在哪、編號是幾號（`mug 1` 還是 `mug 2`、`countertop 1` 還是 `drawer 3`）都只能用猜的。在 ALFWorld 表現好的 Agent 會讀遊戲的回應、到處找；這兩個沒有被訓練成這樣。對照一下：同樣這 134 場 `valid_unseen`，[ReAct 論文](https://arxiv.org/abs/2210.03629)列出 BUTLER（在 ALFWorld 裡訓練的 Agent，8 次取最好）是 37%，ReAct 用 PaLM-540B 加提示詞（6 種提示詞取最好）是 71%。這兩個每送一條指令都會看到遊戲的回應，ReAct 用的模型也大很多，所以這些數字是說明「看得到遊戲」能做到多少，不是條件相同的比較。
* **換成合法指令後，LoRA 做完的比較多**（13 比 2、17 比 7，p = 0.003 和 0.013）。指令照原樣送的話差距太小，分不出來（6 比 1、3 比 1）。
* **有些是猜中的。** `valid_unseen` 照原樣送做完的 6 場都是廚房任務，東西剛好是放在 `countertop 1` 上的 `… 1`，也就是規劃器最常猜的位置。
* **換成合法指令**：遊戲當下不接受的指令，換成接受的指令裡字面最接近的一條（`difflib` 字串相似度），這是 ALFWorld 論文常見的做法。它也會把猜錯的指令換成別的動作，例如本來要拿鬧鐘，結果拿了筆電。
* `put X in/on Y` 會改成 ALFWorld 0.4 的 `move X to Y`。要「go to」的地方就是目前所在位置時，ALFWorld 不把它列為合法指令，這一步就跳過、算作接受。
* 沒有放「底模，用訓練提示詞」：它產生不出可用的步驟或指令（見上表）。

重跑的方法（要先 `pip install alfworld`，ALFWorld 資料放在 `~/data/alfworld/json_2.1.1`）：

```bash
python eval/closed_loop.py --split valid_unseen
python eval/closed_loop.py --split valid_seen
python eval/make_table.py
```

## 模型

| Agent | 輸入 → 輸出 | Hugging Face |
|---|---|---|
| TaskDecomposer | 一件家事 → 一串步驟描述 | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) |
| SubTaskPlanner | 一句步驟描述 → 一條 ALFWorld 指令，例如 `take soapbottle 4 from countertop 1` | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) |
| TaskActionClassifier | 一句步驟描述 → 8 種動作之一，例如 `PickupObject` | [Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA) |

三個都是 [unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit) 的 LoRA 權重（r=16，加在 q/k/v/o）。每個只訓練 100 步、每步 8 筆，大約只看過 ALFRED `train` 裡的 800 筆。

## 使用權重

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

## 訓練自己的權重

`main.py` 是可以重複使用的流程：指定 Hugging Face 資料集和它的輸入、輸出欄位，就會用指令模板訓練 LoRA 權重（4-bit、Unsloth），存下來，也可以推送到 Hugging Face Hub。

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

### 訓練

這個例子是把現代漢語翻成文言文：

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

三個 Agent 是用 `training_script.txt` 裡的指令訓練的。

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
* **`eval/`**：在 ALFWorld 驗證集上的評估（程式、資料、每筆預測、結果）。
* **`docs/`**：結果圖，由 `eval/make_chart.py` 產生（要裝 matplotlib）。

## 實測環境

`requirements.txt` 是 2026 年 11 月實測過的版本（torch 2.14.1、transformers 5.17.0、trl 1.15.0、unsloth 2026.10.11），實測環境是 Linux ARM64、NVIDIA Blackwell 顯示卡、CUDA 13.0、Python 3.12：

* 照 `main.py` 的流程訓練 30 步，loss 從 3.47 降到 0.37；訓練出的權重載入後能輸出正確的動作類別。
* 三個權重還放在這個 repo 時，兩支 `inference_test_*.py` 載入推論正常。Hugging Face 上的檔案跟當時相同（SHA-256 一樣）。

x86 電腦照同樣步驟、把 torch 換成自己 CUDA 版本的安裝指令即可，但沒有實機測過；GitHub 自動檢查會確認套件版本在 x86、Python 3.11 和 3.12 都裝得起來（版本不衝突）。

已知還剩的漏洞：unsloth 目前只支援 datasets 5.0 以前的版本，datasets 4.8.5 與它限定版本的 fsspec 各有一個已知漏洞，分別出在「資料夾型資料集」與「Kerchunk 參考檔」，這個專案都沒有用到；等 unsloth 支援 datasets 5 再升級。

`data_process/` 的整理程式另外需要 ALFWorld 的環境，見 [ALFWorld](https://github.com/alfworld/alfworld) 的安裝說明。Linux ARM64 上 `pip install alfworld` 會在建置 TextWorld 時失敗，因為它的 `setup.sh` 會下載只有 x86 版的 Inform 7 執行檔。ALFWorld 的遊戲用不到 Inform 7：下載 TextWorld 原始碼，讓 `setup.sh` 跳過找不到的兩個壓縮檔，先用 `pip install ".[pddl]"` 裝好再裝 `alfworld`（實測 TextWorld 1.8.0、alfworld 0.4.2）。

三個權重是 2025 年 1 月用 torch 2.5.1、transformers 4.47.1、unsloth 2024.12 訓練的，當時完整的套件清單在 git 歷史裡。

## License

- 程式碼：Apache-2.0，見 [LICENSE](LICENSE)。
- `data_process/alfworld/` 是 [ALFWorld](https://github.com/alfworld/alfworld) 的程式（MIT License，Copyright (c) 2020 Mohit Shridhar and others），授權見 [data_process/alfworld/LICENSE](data_process/alfworld/LICENSE)。
- 放在 Hugging Face 的 LoRA 權重：由 Meta Llama 3.1 衍生，依 [Llama 3.1 Community License](LICENSE-LLAMA-3.1) 散布，使用時要遵守 [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md)，另見 [NOTICE](NOTICE)。
- `eval/data/` 和 `eval/results/` 的預測裡有 ALFRED／ALFWorld 的文字（MIT License）。

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
