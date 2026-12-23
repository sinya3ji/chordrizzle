# chordrizzle

[English](README.md)

一個寫 lofi 鋼琴和 BASS 樂句的小模型，輸出的是音符。它從零開始訓練，教材只有自己的規則產生器寫出來的樂句。聲音來自 CC0 授權的錄音。

**狀態：實驗性質。** 這是一個範圍很小的學習專案，不是完成的音樂工具。請先看[能做什麼、不能做什麼](#能做什麼不能做什麼)。

## 試聽

兩段短範例，和弦、速度、調都相同，都是 seed 1，沒有從很多段裡挑。細節在 [examples/](examples/README.md)。

| 音符由誰寫 | 聲音 | 音符 |
|---|---|---|
| 規則（第 4 版） | [rules-seed1.mp3](examples/rules-seed1.mp3) | [rules-seed1.mid](examples/rules-seed1.mid) |
| 模型（chordrizzle v0.1） | [model-seed1.mp3](examples/model-seed1.mp3) | [model-seed1.mid](examples/model-seed1.mid) |

## 這是什麼

- **規則產生器**（`rulegen/`）：給一個 seed，寫出 8 小節的樂句，包含和弦、鋼琴和 BASS。同一個 seed 得到同樣的音符。
- **小型 transformer**（`chordrizzle/`，約 500 萬個參數）：只用上面那些樂句訓練。它能照指定的和弦寫一段、補上中間缺的小節，或接著寫下去。
- **演奏和出聲**（`render/`）：把音符演奏出來，用取樣的鋼琴、BASS 和可選的鼓播放，並在聲音檔旁邊寫一個 MIDI 檔。
- **檢查**（`evals/`、`tests/`）：檢查音符、模型寫的東西和聲音檔。

## 為什麼做

大部分音樂模型是用大量別人的音樂訓練的。這個專案問的是比較小的問題：如果每個來源都是自己的或公有領域的，可以做到哪裡？

- **從零訓練。** 沒有用任何預訓練的權重。
- **教材只來自自己的規則。** 沒有使用任何第三方的聲音、音符或量測數值當教材或素材。整份資料集可以用一個腳本從 seed 重新做出來。設計方向參考過對一般 lofi 音樂的聆聽和量測；那些音樂都不在資料裡。
- **聲音只用 CC0 錄音。** 鋼琴、BASS 和可選的鼓都是以 CC0 1.0 發佈的取樣，從原始網址下載並核對檢查碼。見 [CREDITS.md](CREDITS.md)。
- **小。** 模型有 4,967,680 個參數，權重是一個 20 MB 的檔。用 10,000 段樂句訓練，在一張消費級 GPU 上花了 160 秒，用了約 2.2 GB 顯示記憶體。沒有 GPU 會慢很多：要以小時計，不是幾分鐘。

## 能做什麼、不能做什麼

能做：

- 寫出 8 小節、慢而柔和的鋼琴＋BASS 樂句（音符）；
- 用 seed 和規則版本，一模一樣地重現任何一段規則樂句；
- 用訓練好的模型：照指定和弦寫一段、補上樂句中間缺的小節，或從前幾小節接著寫；
- 把音符轉成 MIDI 檔和聲音檔，需要的話加上鼓；
- 把六段樂句接成一首約兩分半鐘的簡單編排；
- 報告模型多常違反檢查、跟教材重複多少。

不能做，也不宣稱能做：

- **不是歌曲產生器。** 一段是 8 小節，約半分鐘。`track` 指令是把同一段樂句重複、變化，再照固定的安排決定哪些樂器出現；那是簡單的編排，不是作曲。
- **模型最多跟規則一樣好。** 它沒看過別的東西。規則無聊的地方，模型也一樣無聊。而且模型會出錯，規則不會：我們測試時，模型寫的樂句大約每九段有一段違反至少一項檢查，規則樂句則一定全部通過。
- **旋律是目前最弱的地方。** 它守得住合理的限制，但常常聽起來像練習，不像一首曲子。規則第 5、6 版試著改善，沒有明顯變好。
- **只有一種風格。** 20 組和弦進行、每分鐘 68–80 拍、一種伴奏方式。
- **不產生聲音。** 模型只寫音符，所有聲音都是錄音取樣。
- **鼓不是模型或規則寫的音符。** 鼓是程式做的固定律動，跟著鋼琴的時間走。
- **不衡量音樂好不好聽。** 檢查只能抓出錯誤。

## 安裝

只在 Linux、Python 3.12 上測試過。請 clone 之後在 repo 裡使用：

```
git clone https://github.com/sinya3ji/chordrizzle.git
cd chordrizzle
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

要訓練，或要用訓練好的模型寫音符，還需要 PyTorch 2.4 以上：

```
pip install -e ".[train]"
```

會用到兩個外部程式：輸出 `.wav` 時用 `ffmpeg` 量響度，解壓取樣檔用 `cmake`。下面的指令都在 repo 資料夾裡執行。

## 下載取樣

錄音不在這個 repo 裡。每個腳本從原始網址下載，核對收到的檔案的 SHA-256，放在 `local/` 底下（git 會忽略這個資料夾）。想放別的地方，把環境變數 `CHORDRIZZLE_SAMPLES` 設成那個資料夾。

```
python scripts/fetch_piano.py     # 33 MB；順便做好音量平均、輕柔版本的鋼琴設定
python scripts/fetch_bass.py      # 3 MB
python scripts/fetch_drums.py     # 7 MB，49 個檔；要鼓才需要
```

## 一個指令產生音樂

```
python -m chordrizzle.cli generate --seed 1 --out demo.wav
```

會寫出 `demo.wav`（約半分鐘的鋼琴＋BASS，響度 −20 LUFS）和音符相同的 `demo.mid`，並印出和弦和速度。換一個 seed 就是另一段。

| 選項 | 作用 |
|---|---|
| `--drums` | 加上鼓 |
| `--out demo.mid` | 只要音符：不需要取樣，也不需要 `ffmpeg` |
| `--version 1` … `6` | 規則版本（預設 4），見 [docs/rules.zh-TW.md](docs/rules.zh-TW.md) |
| `--tone clear`、`warm`、`felt`、`tape` | 鋼琴的音色（預設 `warm`） |
| `--model 檔案` | 由訓練好的模型寫音符 |
| `--temperature 1.0` | 只對模型有用：越低越保守 |
| `--device cpu` 或 `cuda` | 只對模型有用（預設 `cpu`） |

長一點的，約兩分半鐘：

```
python -m chordrizzle.cli track --seed 1 --out track.wav
```

同一組和弦上的六段、每段 8 小節：先只有鋼琴，再全部一起，中間有一段鼓休息。主題在開頭和結尾出現；中間幾段是把它中間的小節重寫。加 `--no-drums` 就不放鼓。

### 用訓練好的模型

chordrizzle v0.1 的權重預計放在 repo 的 [Releases 頁面](https://github.com/sinya3ji/chordrizzle/releases)供下載，檔名 `chordrizzle-v0.1.pt`（19,885,281 bytes，SHA-256 `212b9ed9e1526dd66979cc6d53e662efa87c15d3620b08df02703faab8772c7a`）。權重不在 git 歷史裡。

```
python -m chordrizzle.cli generate --seed 1 --model chordrizzle-v0.1.pt --out demo.wav
```

這個 seed 的和弦、速度、swing 和調仍由規則決定；音符全部由模型寫。模型寫的東西不會被修改。如果一段違反檢查，就讓模型再寫一段，最多十次；都沒有通過的，就用問題最少的那段，並把問題印出來。

## 訓練

用規則做資料、訓練、讓模型寫、檢查結果。每一步和預期的輸出寫在 [docs/training.zh-TW.md](docs/training.zh-TW.md)。

```
python scripts/make_dataset.py --out local/data
python scripts/train.py --data local/data --out local/model
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task full --top-p 0.98 --out local/full.jsonl
python evals/model_check.py --train local/data/train.jsonl --rules local/data/test.jsonl local/full.jsonl
```

chordrizzle v0.1 量到的結果（教材是規則第 4 版的 10,000 段；每種任務寫 1,000 段，不修、不挑）：

| | 寫整段 | 補中間 | 接著寫 | 沒看過的規則樂句 |
|---|---|---|---|---|
| 讀不出來 | 1 | 2 | 1 | 0 |
| 違反至少一項檢查 | 11.6% | 13.6% | 10.4% | 0% |
| 跟某段教材完全相同 | 0 | 0 | 0 | 0 |
| 旋律跟某段教材的旋律完全相同 | 0 | 1 | 0 | 2,000 段裡 3 段 |

## 測試

```
python -m unittest discover -s tests
```

需要取樣、`ffmpeg` 或 PyTorch 的測試，在缺少這些東西時會自動跳過；其他測試只要 Python 套件就能跑。

## 資料夾

```
rulegen/        規則：和弦、旋律、BASS、限制
chordrizzle/    tokenizer、模型、訓練範例、命令列
render/         演奏、取樣樂器、音色、響度、MIDI
scripts/        下載取樣、做資料、訓練、讓模型寫
evals/          檢查模型的輸出和聲音檔
tests/          單元測試
examples/       兩段短的試聽範例和它們的音符
docs/           運作方式、訓練、規則各版本、常見問題
CREDITS.md      每一個外部來源：網址、檢查碼、授權
```

## 文件

- [運作方式](docs/how-it-works.zh-TW.md)：規則、token 格式、模型、訓練任務、檢查
- [訓練](docs/training.zh-TW.md)：從資料到評估的每一步
- [規則各版本](docs/rules.zh-TW.md)
- [常見問題](docs/faq.zh-TW.md)

## 來源和授權

| 項目 | 來源 | 授權 |
|---|---|---|
| 程式 | 這個 repo | MIT（見 `LICENSE`） |
| 鋼琴、BASS、鼓的取樣 | 由 `scripts/fetch_*.py` 下載；不在 repo 裡 | CC0 1.0，見 [CREDITS.md](CREDITS.md) |
| Python 套件 | PyPI | 列在 [CREDITS.md](CREDITS.md) |
| 訓練資料 | `rulegen/` 寫的，用 `scripts/make_dataset.py` 重做 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| 產生的音符、試聽範例、模型權重 | 這個專案 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

資料集、規則或模型寫出的音符、`examples/` 裡的試聽範例，以及發佈的模型權重，都以 CC0 1.0 放進公有領域：可以用在任何地方，不必詢問，也不必標示出處。

## 限制

- 一次 8 小節，只有 4/4 拍，每小節 48 格。
- 移調前只有兩個調（C 大調和 A 小調）、11 種和弦、20 組和弦進行。
- 模型不知道樂句最後會用哪個調播放。它寫的整段樂句裡，大約三分之一要由程式換到另一個調，BASS 才會落在音域內。
- 只在一台機器上訓練和檢查。規則在哪裡都給出同樣的音符；模型在不同的 PyTorch 版本上可能選到不同的音。
- 只在 Linux、Python 3.12 上測試過。三個取樣下載腳本和 GitHub 上的測試流程都各實際跑過一次。

## 路線圖

以下都不是承諾，只是打算嘗試的順序。

1. 更好的旋律：最需要改進的部分。
2. 在規則樂句之外，再學習人挑選過的樂句。
3. 在 token 格式裡加入更多樂器；格式已經預留了位置。
4. 比 8 小節更長的形式，用寫的，而不是用編排接起來。

## 作者

[sinya3ji](https://github.com/sinya3ji)
