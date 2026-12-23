# 訓練，一步一步來

[English](training.md)

從什麼都沒有到一個檢查過的模型，共五步。所有指令都在 repo 資料夾裡執行，需要先裝好 PyTorch（`pip install -e ".[train]"`）。不需要取樣：訓練只用音符。

下面的數字來自做出 chordrizzle v0.1 的那一次。你的結果應該很接近，資料則應該完全相同。

| 步驟 | 指令 | 我們量到的時間 |
|---|---|---|
| 1. 做資料 | `scripts/make_dataset.py` | 約 1 分鐘（1 個程序） |
| 2. 基本檢查 | `scripts/train.py --overfit 32` | GPU 上 12 秒 |
| 3. 訓練 | `scripts/train.py` | 一張消費級 GPU 上 160 秒 |
| 4. 讓模型寫 | `scripts/write.py` | GPU 上每 1,000 段不到 1 分鐘 |
| 5. 檢查它寫的 | `evals/model_check.py` | 不到 1 分鐘 |

**沒有 GPU** 也都能跑，但訓練很慢：在單一 CPU 執行緒上，一步大約 8 秒，完整訓練是 3,120 步。請預留幾個小時，或用少一點的樂句訓練。用訓練好的模型寫少量樂句，CPU 沒問題（單一執行緒寫 8 段不到兩分鐘）。

## 1. 做資料

```
python scripts/make_dataset.py --out local/data
```

它一個 seed 一個 seed 地向規則要樂句，訓練和驗證從 seed 1,000,000 開始，測試從 2,000,000 開始，直到湊滿 10,000 段訓練、600 段驗證和 2,000 段測試。輸出 `train.jsonl`、`val.jsonl`、`test.jsonl` 和 `report.json`。

- `--version` 選規則版本。預設的 4 是鋼琴＋BASS；3 是只有鋼琴。
- `--train`、`--val`、`--test` 設定數量；`--workers` 是程序數（預設 3）。

`.jsonl` 檔的一行是一段樂句：seed、用來分組的規則選擇、速度、swing、移調，以及模型要學的 `key`、`chords`、`notes`。一個音是 `[開始, 長度, 音高, 力度, 聲部, 樂器]`，樂器 0 是鋼琴、1 是 BASS。

用預設值時，`report.json` 應該是：

```
"rules_version": 4, "form": ".ABE"
"count": {"seeds tried": 21000, "left out by the split": 5505}
"train": {"phrases": 10000, "different melodies": 9996, "harmony combinations": 324,
          "rhythm combinations": 779, "notes per phrase": 61.4, "bass notes per phrase": 11.0,
          "sha256": "a498839f714892d04e1caaf6d700473ca5bdfd696eb39f76649dd9f52843cba3"}
"val":   {"phrases": 600,  ... "sha256": "c4ca482002df97570854f267bde6349668cf21e94ba7575d0fc14505e2c2d046"}
"test":  {"phrases": 2000, ... "sha256": "cda9ea40248066bcf6a54022c27ce4da4eb14e3a4bcf5d3cf07059f9ec991ef6"}
```

規則是確定性的，所以三個檢查碼應該完全一樣。不一樣的話，代表你的資料跟我們的不同，下面的數字也會不同。

訓練和驗證怎麼分開，寫在 [how-it-works.zh-TW.md](how-it-works.zh-TW.md#把訓練和驗證分開)。如果兩邊共用了和聲或節奏組合，腳本會報錯停止。

## 2. 基本檢查：把幾段樂句背起來

```
python scripts/train.py --data local/data --out local/overfit --overfit 32 --epochs 400
```

加上 `--overfit N` 時，模型只看前 N 段訓練樂句，每一步一批，dropout 和 weight decay 都關掉。模型和訓練流程沒問題的話，一定背得起 32 段，所以訓練 loss 應該從大約 6.36（詞彙表大小的對數，也就是亂猜的代價）降到幾乎是零：我們看到 100 步後是 1.76，400 步後是 0.009。如果降不下來，就是哪裡壞了，不值得開始完整訓練。

## 3. 訓練

```
python scripts/train.py --data local/data --out local/model
```

預設值：20 輪、每批 64 段、AdamW、學習率 0.001、150 步暖身後照餘弦曲線下降、weight decay 0.1、dropout 0.1、梯度裁剪 1.0。在 GPU 上使用 bfloat16 autocast。

印出來的每一行也會寫進 `local/model/log.jsonl`：

```
{"parameters": 4967680, "phrases": 10000, "width": 384, "longest": 370, "steps": 3120, "per_epoch": 156, ...}
{"step": 0, "val": {"whole": 6.34, "fill": 6.35, "continue": 6.38, ...}}
{"step": 100, "train": ..., "norm": ..., "lr": ..., "s": ...}
...
{"step": 1872, "epoch": 12, "val": {"whole": 0.148, "fill": 0.141, "continue": 0.135, "kinds": {...}, "all": 0.143}, "best": true}
...
{"finished": true, "stopped": null, "step": 3120, "seconds": 160.2, ..., "gpu_memory_mib": 2228}
```

- `val` 是模型要寫的那些小節上，每個 token 的平均 loss，三種任務各算一次，每次用同一批驗證題目。`all` 照訓練時的比例 40/40/20 加權。`kinds` 把 loss 依 token 種類分開；音高最難。
- `all` 變好時就存 `best.pt`；`last.pt` 每五輪和結束時存一次。
- 我們這次最好的是第 12 輪（`all` = 0.143）。之後驗證 loss 沒有再進步，所以只增加輪數沒有用；要用的是 `best.pt`。

值得知道的選項：

- `--resume` 從同一個資料夾的 `last.pt` 接著跑。
- `--threads` 設定 PyTorch 能用的 CPU 執行緒數（預設 3）。
- `--heat-log 檔案` 可有可無，給容易過熱的機器用。`檔案`是由你自己的溫度監控程式持續寫入的 CSV，欄位是 `ts`、`cpu_pkg`、`cpu_max_core`、`gpu`。連續兩筆讀數 CPU 達到 85 °C 或 GPU 達到 80 °C，或檔案超過一分鐘沒有新讀數時，訓練會存檔並以離開碼 75 停止。之後用 `--resume` 再開始。

## 4. 讓模型寫

```
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task full --top-p 0.98 --out local/full.jsonl
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task fill --top-p 0.98 --out local/fill.jsonl
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task cont --top-p 0.98 --out local/cont.jsonl
```

對測試檔裡選定的每一行，模型拿到那段樂句的調和和弦，寫一次：

- `--task full`：全部 8 小節；
- `--task fill`：第 `--first` 到 `--last` − 1 小節（預設是第 3 到 5 小節，從 0 算起），前後的小節是給定的；
- `--task cont`：從第 `--first` 小節開始的全部。

每一行只抽一次。不修、不重抽、不丟掉。原始的 token 會存下來，讀不出來的序列會得到一個 `"error"` 而不是音符。因為模型不知道樂句會用哪個調播放，`transpose` 會被移到所有聲部都在音域內的最近一個調；`no_key` 表示沒有這樣的調。

腳本會印一行摘要。我們的 `--task full`：

```
{"task": "full", "written": 1000, "unreadable": 1, "moved to another key": 316, "no key fits": 2, ...}
```

## 5. 檢查它寫的

```
python evals/model_check.py --train local/data/train.jsonl --rules local/data/test.jsonl local/full.jsonl local/fill.jsonl local/cont.jsonl
```

每個檔會印兩行：第一行是測試資料裡 2,000 段規則樂句（模型沒看過）的量測，第二行是模型的。規則會重複自己，所以模型是跟第一行比，不是跟零比。加 `--out 檔案` 會把全部結果另存成 JSON。

我們的結果，每種任務 1,000 段：

| | 寫整段 | 補中間 | 接著寫 | 沒看過的規則樂句 |
|---|---|---|---|---|
| 讀不出來 | 1 | 2 | 1 | 0 |
| 違反至少一項限制 | 116（11.6%） | 136（13.6%） | 104（10.4%） | 0 |
| 和弦音合和弦 | 100% | 100% | 100% | 100% |
| 小節從根音開始 | 100% | 100% | 100% | 100% |
| 跟某段教材完全相同 | 0 | 0 | 0 | 0 |
| 旋律跟某段教材的旋律完全相同 | 0 | 1 | 0 | 2,000 段裡 3 段 |
| 旋律裡也出現在教材的最長連續音數（中位數） | 6 | 5 | 5 | 6／5／5 |

最常違反的限制是：旋律太呆板、大跳太多、BASS 太忙或每小節都一樣。限制的清單在 [how-it-works.zh-TW.md](how-it-works.zh-TW.md#檢查)。

這些數字說明了什麼、沒說明什麼：模型幾乎完全學會了格式和和聲，抄教材的程度沒有超過規則自己重複的程度。它大約每九段違反一次限制，規則則從不違反。這些都沒有說明一段樂句好不好聽。

## 聽聽結果

```
python -m chordrizzle.cli generate --seed 1 --model local/model/best.pt --out demo.wav
```

這需要取樣（見 README）。命令列讓模型寫的時候，違反限制的樂句會重寫，最多十次；都沒有通過的話會把問題印出來。`evals/audio_check.py demo.wav` 會找聲音檔的毛病：破音、空隙、音量突然跳動。

## 發佈權重

要分享的是 `best.pt`（不含 optimizer 狀態），約 20 MB。git 會忽略 `*.pt`；權重應該連同 SHA-256 放在 repo 的 Releases 頁面，不要放進 git 歷史。
