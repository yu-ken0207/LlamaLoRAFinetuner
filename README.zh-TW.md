# Llama LoRA 微調工具

[English](README.md) | **繁體中文**

[![Checks](https://github.com/yu-ken0207/llama-lora-finetuner/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/llama-lora-finetuner/actions/workflows/check.yml)

用 LoRA 微調 Llama 3.1 8B Instruct，做居家機器人任務（ALFWorld，建立在 ALFRED 資料集上的文字遊戲）。主要結果：**InteractivePlanner** 是一個 8B 的 LoRA 權重，每送一條指令前先看遊戲的回應，再從遊戲接受的指令裡挑一條，在訓練沒看過的房間做完 **72.4%** 的任務；同一個底模給了提示和範例只有 11.2%。另外用同樣的遊戲、拿掉那份清單訓練第二個權重，讓它自己寫指令，做完 **69.4%**，跟已發表的 7B 微調結果差不多（見[說明](#每一步都看遊戲回應的規劃器)）。用 ALFWorld 專家的遊戲紀錄訓練 7～8B 的 Llama，已經有人做過（見[跟同類研究比較](#跟同類研究比較)）；這個 repo 是可以重現的小規模版本：一個 LoRA 權重、一張顯示卡訓練 30 分鐘，每場遊戲的指令都公開。另外還有三個較早的單步 Agent（把任務拆成步驟、把步驟轉成指令、判斷步驟屬於哪種動作），每個只看過約 800 筆訓練資料。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/game-dark.png">
  <img alt="ALFWorld valid_unseen 134 場做完的比例。這個 repo：InteractivePlanner（LoRA）從遊戲的指令清單挑 72.4%；InteractivePlanner（LoRA）自己寫指令 69.4%；有提示的底模（看得到遊戲）11.2%；前幾個 Agent 串起來、看不到遊戲 9.7%。已發表、條件不同：ETO（Llama-2-7B）72.4%、ReAct（PaLM-540B）71.0%、SFT（Llama-2-7B）67.2%、BUTLER 37.0%。" src="docs/game-light.png">
</picture>

**Built with Llama**：放在 Hugging Face 的五個 LoRA 權重由 Meta Llama 3.1 微調而來，授權見最下方。

## 結果

### 每一步都看遊戲回應的規劃器

![重播一場 valid_unseen 遊戲的紀錄：任務是把鹽罐放進冰箱旁的櫃子。計畫說鹽罐在流理台上，實際上不在；InteractivePlanner 依序看了烤麵包機、四個爐子、水槽和兩個架子，在 shelf 2 找到，放進 cabinet 1，共 11 條指令。](docs/replay.gif)

重播一場 `valid_unseen` 遊戲的紀錄（由 `eval/make_replay.py` 從公開的結果畫出）。計畫說鹽罐在流理台上，實際上不在，Agent 就一直找，最後在架子上找到。

前三個 Agent 串起來在遊戲裡做任務，最多只做完 9.7%，主要是因為規劃器看不到遊戲（[細節在後面](#串起來在-alfworld-遊戲裡做任務)）。InteractivePlanner 是重新訓練的 SubTaskPlanner，每送一條指令前會先看遊戲，拿到這些資訊：

* 任務；
* TaskDecomposer 拆出來的計畫；
* 房間的描述；
* 最近 6 條指令和遊戲的回應；
* 遊戲當下接受的指令。

它會一直玩，直到遊戲判定完成，或已經送了 50 條指令（ALFWorld 常用的上限）。遊戲、任務描述和 TaskDecomposer 都跟[串起來在 ALFWorld 遊戲裡做任務](#串起來在-alfworld-遊戲裡做任務)相同。

| | 底模，有提示（附範例） | 加 LoRA | 加 LoRA，不給計畫 |
|---|---:|---:|---:|
| 做完的任務，`valid_unseen`（134 場） | 15（11.2%） | **97（72.4%）** | 92（68.7%） |
| 做完的任務，`valid_seen`（140 場） | 12（8.6%） | **108（77.1%）** | 94（67.1%） |
| 遊戲接受的指令比例（`valid_unseen`／`valid_seen`） | 17.8%／23.2% | 97.7%／97.2% | 98.0%／96.1% |

從這些數字看得出來：

* **差別在看不看得到遊戲。**
  * 同一個 TaskDecomposer，`valid_unseen` 做完的比例從 9.7%（前幾個 Agent 串起來、看不到遊戲，換成合法指令）升到 72.4%。
  * 跟拿到相同輸入的有提示底模比，只有 LoRA 做完的有 84 場，只有底模做完的 2 場（McNemar p < 1e-20）；`valid_seen` 是 96 比 0。
  * 有提示的底模常回答清單上沒有的指令（只有 18～23% 被接受），所以多數場次都用完 50 條指令。
* **計畫只在訓練看過的房間有幫助。** 把計畫換成「(none)」，`valid_seen` 從 108 場降到 94 場（p = 0.013）；`valid_unseen` 從 97 場變 92 場（p = 0.47），差距太小、分不出來。
* **上面這份權重很依賴指令清單，所以另外訓練了不給清單的版本。** 拿掉「Commands you can use」那一行，上面這份權重就得自己寫指令，但它沒練過這件事。不給清單的權重用同一批資料、只拿掉那一行，設定和挑存檔點的方法都一樣：

  | 輸入裡沒有指令清單 | `valid_unseen` | `valid_seen` |
  |---|---:|---:|
  | 上面這份權重，指令照原樣送 | 0（0%） | 0（0%） |
  | 上面這份權重，不被接受的指令換成最接近的合法指令 | 30（22.4%） | 43（30.7%） |
  | **不給清單訓練的權重，指令照原樣送** | **93（69.4%）** | **107（76.4%）** |
  | 不給清單訓練的權重，不被接受的指令換掉 | 94（70.1%） | 98（70.0%） |
  | 遊戲直接接受的指令比例：上面這份／不給清單訓練的 | 4.5%／94.0% | 0.8%／94.9% |

  * **不給清單訓練，做得跟有清單差不多。** 跟有清單版逐場配對：`valid_unseen` 只有它做完的 4 場、只有清單版做完的 8 場（p = 0.39）；`valid_seen` 是 12 比 13（p = 1.0）。

  * 上面這份權重照原樣送時，指令幾乎都不合遊戲格式，例如「go to the shelf 1」，或只寫「1」。
  * 上面這份權重換指令時，換過的指令會出現在最近的指令裡，模型很快就照著正確格式寫（八成被接受）。但做完的場次還是比有清單少很多（配對比較：只有清單版做完的 69 場，只有沒清單版做完的 2 場和 4 場；McNemar p < 1e-15）。
  * 換指令用的是單純的文字比對（[`closest()`](eval/closed_loop.py)）。「go to」換得準，有兩個物件的指令就容易換錯：「take the bowl 1」可能變成「go to shelf 1」。這樣跑下來，`pick_clean_then_place_in_recep` 一場都沒做完。
  * 對不給清單訓練的權重，換指令沒有幫助，在 `valid_seen` 還少做完幾場（107 比 98，p = 0.035）。它不被接受的指令多半是「go to」一個去不了的地方。照原樣送，遊戲回「Nothing happens.」，模型會改做別的事；換掉的話會被送到別的地方（`drawer 3` 變成 `drawer 1`），打亂了搜尋順序。
* **同樣這些遊戲上已發表的結果**條件都不同，見[跟同類研究比較](#跟同類研究比較)。
* **存檔點在正式評估前就選好了。** 訓練每 440 步存一次，每個存檔點先在 50 場從訓練資料留下來的 train 遊戲上玩：做完 46%、46%、64%、62%。選最好的（第 1320 步），再在兩份評估資料上各跑一次。不給清單的權重（照原樣送）是 38%、44%、60%、62%，所以選第 1760 步。
* **沒做完的場次都用完了 50 條指令。** 比較難的任務類型做完得比較少：`pick_two_obj_and_place` 在 `valid_unseen` 是 64.7%、`valid_seen` 是 66.7%。各任務類型的數字在 [`eval/RESULTS.md`](eval/RESULTS.md)。

<details><summary>怎麼訓練的、怎麼重跑</summary>

怎麼訓練的：

* **資料**：讓 ALFWorld 手寫的專家程式玩 train 的遊戲，只留它做完的場次。
  * 跟 SubTaskPlanner 資料用的 PDDL 規劃器不同，這個專家不知道東西在哪，會一個一個地方走過去、打開容器找。
  * 一共玩了 1566 場：隨機 1000 場，加上所有「拿兩個東西」的任務，再扣掉 50 場 dev。做完 917 場，整理出 14,076 筆，每條指令一筆。
  * 「拿兩個東西」的任務專家只做完 801 場裡的 185 場，所以這類資料比較少。
  * 每場的任務描述和計畫，從該場的人工標註裡隨機挑一份。評估時的計畫則改由 TaskDecomposer 產生。
  * `look` 留在最近的指令裡，但不當成要回答的指令；`help` 拿掉。
  * 程式：[`interactive/build_data.py`](interactive/build_data.py)。資料：[yu-ken0207/ALFWorld-InteractivePlanner-ExpertSteps](https://huggingface.co/datasets/yu-ken0207/ALFWorld-InteractivePlanner-ExpertSteps)。
* **訓練**：
  * 用 `main.py` 加 `--completion_only_loss`（loss 只算指令的部分），訓練一輪（1760 步，每步 8 筆），LoRA 設定跟另外三個一樣。
  * 在一張 NVIDIA RTX PRO 6000 Blackwell（x86）上跑了 30 分鐘，指令在 `training_script.txt`。
* **底模，有提示**：同樣的輸入，用模型自己的對話模板，系統提示說明遊戲、要求從清單抄一條指令回答，再附 2 個訓練資料範例；計畫由有提示的 TaskDecomposer 產生。
* 全部用貪婪解碼。

重跑的方法（要先 `pip install alfworld`，ALFWorld 資料放在 `~/data/alfworld/json_2.1.1`）：

```bash
python interactive/build_data.py --games 1000 --out ~/data/alfworld-interactive
# 用 training_script.txt 裡 InteractivePlanner 的指令訓練，再挑存檔點：
python interactive/evaluate.py --dev --variants lora --adapter <存檔點資料夾>
python interactive/evaluate.py --split valid_unseen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA
python interactive/evaluate.py --split valid_seen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA
# 沒有指令清單（兩份資料都要跑）：
python interactive/evaluate.py --split valid_unseen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA --variants lora_nolist,lora_nolist_mapped
# 不給清單的權重：同一批資料拿掉清單那一行，用 training_script.txt 裡 InteractiveWriter 的指令訓練
python interactive/build_data.py --no-list --out ~/data/alfworld-interactive
python interactive/evaluate.py --split valid_unseen --adapter yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA --variants writer,writer_mapped
python eval/make_table.py
```

</details>

### 跟同類研究比較

下面的數字都是同樣那 134 場 `valid_unseen`。

* **用 ALFWorld 專家紀錄微調 7B 的 Llama，已經有人做過。**
  * [ETO](https://arxiv.org/abs/2403.02502)（Song et al.，ACL 2024）：Llama-2-7B-Chat 用專家軌跡微調後是 67.2%，再加上它的探索式訓練是 72.4%。
  * [AgentTuning](https://arxiv.org/abs/2310.12823)（Zeng et al.，2023）也用 ALFWorld 的軌跡訓練 Llama 2，同時還訓練了其他 Agent 任務。
* **提示詞和較早的 Agent**：[ReAct 論文](https://arxiv.org/abs/2210.03629)列出 ReAct 用 PaLM-540B（6 種提示詞取最好）是 71%，在 ALFWorld 裡訓練的 BUTLER（8 次取最好）是 37%。
* **這些都不是條件相同的比較。**
  * ETO 和 ReAct 每一步都先寫一段想法再自己寫指令（「Thought: … Action: …」）。ETO 的提示詞列出 9 種指令格式，指令不合法時遊戲只回「Nothing happened」。
  * InteractivePlanner 每一步從遊戲給的清單裡抄一條。這比較容易，所以它的 72.4% 不該拿來跟 ETO 比。
  * 不給清單的權重比較接近 ETO 的條件：跟 ETO 一樣自己寫指令。它做完 69.4%，ETO 單純微調是 67.2%，加上 ETO 的額外訓練是 72.4%。
  * 這還是不算條件相同：底模是 Llama 3.1 8B 對 Llama 2 7B、沒有先寫想法、提示詞和訓練資料不同，而且雙方都只訓練一次。只能說「差不多」，不能說誰比較好。
* **這個 repo 多做的事**很小、偏實用：
  * 一張顯示卡 30 分鐘就訓練得完的 LoRA 權重，有清單、沒清單各一份；
  * 拿到相同輸入的有提示底模基線；
  * 檢查計畫到底有沒有幫助；
  * 每場遊戲的指令都公開。

### 前三個 Agent 的逐步分數

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval-dark.png">
  <img alt="ALFWorld valid_unseen 的長條圖。TaskActionClassifier 準確率：底模用訓練提示詞 0.0%、有提示的底模 94.2%、LoRA 95.8%。SubTaskPlanner 指令吻合：0.0%、57.0%、65.3%。TaskDecomposer ROUGE-L F1：0.207、0.421、0.528。" src="docs/eval-light.png">
</picture>

在 `valid_unseen` 一步一步跟參考答案比，三個 Agent 加 LoRA 都比有提示的底模好：準確率 95.8% 比 94.2%、指令吻合 65.3% 比 57.0%、ROUGE-L 0.528 比 0.421。從 0% 往上跳的大部分來自提示詞，不是微調。

<details><summary>表格、怎麼量的、數字沒說明的部分</summary>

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

</details>

### 串起來在 ALFWorld 遊戲裡做任務

串起來在遊戲裡跑、但不看遊戲回應時，就算把不被接受的指令換成合法指令，`valid_unseen` 134 場最多也只做完 13 場（9.7%），`valid_seen` 140 場做完 17 場（12.1%）。[InteractivePlanner](#每一步都看遊戲回應的規劃器) 就是為了解決這個問題。

<details><summary>表格和說明</summary>

用 ALFWorld 標準評估的遊戲：`valid_unseen` 134 場、`valid_seen` 140 場。每一場先由 TaskDecomposer 把第 1 位標註者寫的任務描述（例如「Put a clean mug on the desk.」）拆成步驟，再由 SubTaskPlanner 把每一步轉成一條指令，送進遊戲執行。遊戲判定完成才算做完。這個流程用不到 TaskActionClassifier 的結果，所以沒放進來。

| 資料 | 指標 | 底模，有提示（附範例） | 加 LoRA | 成對檢定（McNemar） |
|---|---|---:|---:|---|
| `valid_unseen` | 做完的任務，指令照原樣送 | 1/134（0.7%） | **6/134（4.5%）** | p = 0.125 |
| | 做完的任務，不被接受的指令換成最接近的合法指令 | 2/134（1.5%） | **13/134（9.7%）** | p = 0.003 |
| | 遊戲直接接受的指令比例 | 42.0% | **48.3%** | |
| `valid_seen` | 做完的任務，指令照原樣送 | 1/140（0.7%） | **3/140（2.1%）** | p = 0.625 |
| | 做完的任務，不被接受的指令換成最接近的合法指令 | 7/140（5.0%） | **17/140（12.1%）** | p = 0.013 |
| | 遊戲直接接受的指令比例 | 38.5% | **48.7%** | |

* **兩種都很少做得完。** 兩個 Agent 都看不到遊戲的回應，指令只根據任務描述產生，所以東西放在哪、編號是幾號（`mug 1` 還是 `mug 2`、`countertop 1` 還是 `drawer 3`）都只能用猜的。在 ALFWorld 表現好的 Agent 會讀遊戲的回應、到處找；這兩個沒有被訓練成這樣（[InteractivePlanner](#每一步都看遊戲回應的規劃器) 就會）。對照一下：同樣這 134 場 `valid_unseen`，[ReAct 論文](https://arxiv.org/abs/2210.03629)列出 BUTLER（在 ALFWorld 裡訓練的 Agent，8 次取最好）是 37%，ReAct 用 PaLM-540B 加提示詞（6 種提示詞取最好）是 71%。這兩個每送一條指令都會看到遊戲的回應，ReAct 用的模型也大很多，所以這些數字是說明「看得到遊戲」能做到多少，不是條件相同的比較。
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

</details>

## 模型

| Agent | 輸入 → 輸出 | Hugging Face |
|---|---|---|
| TaskDecomposer | 一件家事 → 一串步驟描述 | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) |
| SubTaskPlanner | 一句步驟描述 → 一條 ALFWorld 指令，例如 `take soapbottle 4 from countertop 1` | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) |
| TaskActionClassifier | 一句步驟描述 → 8 種動作之一，例如 `PickupObject` | [Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskActionClassifier-LoRA) |
| InteractivePlanner | 任務、計畫、房間、最近的指令和遊戲回應、可用的指令 → 下一條指令 | [Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA) |
| InteractivePlanner，不給清單 | 同上但沒有可用指令 → 模型自己寫的下一條指令 | [Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA) |

五個都是 [unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit) 的 LoRA 權重（r=16，加在 q/k/v/o）。前三個只訓練 100 步、每步 8 筆，大約只看過 ALFRED `train` 裡的 800 筆。兩個 InteractivePlanner 都把 14,076 筆訓練一輪（1760 步），見[每一步都看遊戲回應的規劃器](#每一步都看遊戲回應的規劃器)；輸入格式由 [`interactive/build_data.py`](interactive/build_data.py) 的 `format_input` 產生，指令在 `training_script.txt`。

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
   git clone https://github.com/yu-ken0207/llama-lora-finetuner.git
   cd llama-lora-finetuner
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

五個權重是用 `training_script.txt` 裡的指令訓練的。其他選項：

* `--dataset_name` 也可以給本機的 `.jsonl` 檔。
* `--max_steps` 設定訓練步數（預設 100，每步 8 筆）。
* `--save_steps N` 每 N 步另存一個存檔點到 `<local_path>/checkpoints`。
* `--completion_only_loss` 只對回答的部分算 loss。
* 沒給 `--hub_path` 就只存在本機；`--token` 預設用 `hf auth login` 存的那個。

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
* **`training_script.txt`**：五個權重的訓練指令與資料範例。
* **`data_process/`**：從 ALFWorld 資料整理出訓練資料的程式，以及整理好的 jsonl。
* **`eval/`**：在 ALFWorld 驗證集上的評估（程式、資料、每筆預測、結果）。
* **`interactive/`**：InteractivePlanner 的訓練資料產生程式（`build_data.py`）和遊戲評估（`evaluate.py`）。
* **`docs/`**：兩張結果圖由 `eval/make_chart.py` 產生（要裝 matplotlib），遊戲重播動圖由 `eval/make_replay.py` 產生（要裝 Pillow）。

## 實測環境

`requirements.txt` 是 2026 年 11 月實測過的版本（torch 2.14.1、transformers 5.17.0、trl 1.15.0、unsloth 2026.10.11），實測環境是 Linux ARM64、NVIDIA Blackwell 顯示卡、CUDA 13.0、Python 3.12：

* 照 `main.py` 的流程訓練 30 步，loss 從 3.47 降到 0.37；訓練出的權重載入後能輸出正確的動作類別。
* 三個權重還放在這個 repo 時，兩支 `inference_test_*.py` 載入推論正常。Hugging Face 上的檔案跟當時相同（SHA-256 一樣）。

x86 電腦照同樣步驟、把 torch 換成自己 CUDA 版本的安裝指令即可。2026 年 12 月照這些步驟在 x86 Linux、NVIDIA RTX PRO 6000 Blackwell（CUDA 13 驅動、torch 2.14.1 cu130、Python 3.12）上裝好，並訓練了 InteractivePlanner。GitHub 自動檢查也會確認套件版本在 x86、Python 3.11 和 3.12 都裝得起來（版本不衝突）。

已知還剩的漏洞：unsloth 目前只支援 datasets 5.0 以前的版本，datasets 4.8.5 與它限定版本的 fsspec 各有一個已知漏洞，分別出在「資料夾型資料集」與「Kerchunk 參考檔」，這個專案都沒有用到；等 unsloth 支援 datasets 5 再升級。

`data_process/` 的整理程式另外需要 ALFWorld 的環境，見 [ALFWorld](https://github.com/alfworld/alfworld) 的安裝說明。Linux ARM64 上 `pip install alfworld` 會在建置 TextWorld 時失敗，因為它的 `setup.sh` 會下載只有 x86 版的 Inform 7 執行檔。ALFWorld 的遊戲用不到 Inform 7：下載 TextWorld 原始碼，讓 `setup.sh` 跳過找不到的兩個壓縮檔，先用 `pip install ".[pddl]"` 裝好再裝 `alfworld`（實測 TextWorld 1.8.0、alfworld 0.4.2）。

三個權重是 2025 年 1 月用 torch 2.5.1、transformers 4.47.1、unsloth 2024.12 訓練的，當時完整的套件清單在 git 歷史裡。

## License

- 程式碼：Apache-2.0，見 [LICENSE](LICENSE)。
- `data_process/alfworld/` 是 [ALFWorld](https://github.com/alfworld/alfworld) 的程式（MIT License，Copyright (c) 2020 Mohit Shridhar and others），授權見 [data_process/alfworld/LICENSE](data_process/alfworld/LICENSE)。
- 放在 Hugging Face 的 LoRA 權重：由 Meta Llama 3.1 衍生，依 [Llama 3.1 Community License](LICENSE-LLAMA-3.1) 散布，使用時要遵守 [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md)，另見 [NOTICE](NOTICE)。
- `eval/data/` 和 `eval/results/` 的預測裡有 ALFRED／ALFWorld 的文字（MIT License），放在 Hugging Face 的 InteractivePlanner 訓練資料也是。

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
