# Magic Mask Studio — 影片物件遮罩與 Alpha Matting 工具箱

**[English](README.md)** | 繁體中文

專為 Apple Silicon Mac（M1-M4）最佳化、**完全本機執行**的 VFX rotoscoping 工具。
結合 **SAM 2** 影片追蹤、**YOLOv8-seg** 即時選取、**ViTMatte** 學習式 alpha
matting 與 **CoreML GPU 加速**，是 DaVinci Resolve「Magic Mask」的免費、快速、
注重隱私的替代品 —— 而且多了一張 Resolve 沒有的牌：輸出路徑上真正的逐像素
matting 模型。

![Matte preview](docs/images/v5_matte_preview.png)

## 為什麼有 V5（它跟 DaVinci Magic Mask 差在哪）

我們實際研究了 Magic Mask 的運作原理（[完整筆記](docs/davinci_magic_mask_research.md)）。
結論：它是「提示式分割 + 追蹤 + 傳統 matte 後處理」——**不是**深度 matting——
髮絲、動態模糊、時序閃爍是它公認的弱點。所以 V5 做兩件事：

1. **複製它經過驗證的「Matte Finesse」控制面**：`EDGE WIDTH`、`IN/OUT RATIO`
   （收邊/外擴）、`CLEAN BLACK`、`CLEAN WHITE`、`BLUR`、`CONSISTENCY`
   （時序穩定）—— 全部做成即時滑桿。
2. **加上 Resolve 沒有的學習式 matting**：追蹤完的 SAM 2 遮罩自動轉成
   trimap（侵蝕/膨脹邊緣帶），由 **ViTMatte** 在不確定帶內預測真正的逐像素
   alpha —— 柔軟布料邊緣、動態模糊、飄散髮絲都會留在 matte 裡而不是被硬切。
   最後用 GPU 導向濾波把 alpha 吸附回原始解析度。

| | DaVinci Magic Mask | Magic Mask Studio V5 |
|---|---|---|
| 選取 | 點擊/筆畫 | YOLO 實例點選 + 筆刷 |
| 追蹤 | Neural Engine 追蹤器 | SAM 2 影片傳播 |
| 邊緣 alpha | 分割 + 模糊/收邊 | 分割 + **ViTMatte matting** + 導向濾波 |
| Matte 控制 | Matte Finesse 面板 | 同一組控制、即時滑桿 |
| 時序穩定 | Consistency 控制 | Consistency（光流 EMA） |
| 執行環境 | Resolve Studio（付費） | 100% 本機、免費、MIT |

## 🌟 功能總覽

### Magic Mask Studio（互動 GUI）— `scripts/sam2_magic_mask.py`

![Workspace](docs/images/v5_auto_tool.png)

* **零延遲 YOLO 實例點選（`AUTO`）**——滑鼠懸停即高亮游標下的物件；左鍵加入
  遮罩、右鍵剔除。點擊不呼叫 SAM。
* **精準筆刷（`BRUSH`）**——內建**游標跟隨放大鏡**（`Z` 循環 1x/2x/3x/5x），
  邊緣可以逐像素修。
* **純 SAM 傳播**——按 `SPACE` 時你組好的遮罩以 mask prompt 餵給 SAM 2，
  在 IN⇄OUT 範圍內雙向追蹤。
* **增量重追蹤**——第一次追完之後，`SPACE` 只從「最早修改幀 − 5」往後重算。
  千幀片尾修一筆只要幾秒。
* **跟丟自動偵測**——追蹤中即時監控遮罩面積與 SAM 2 的物件分數；疑似跟丟時
  自動暫停並跳到第一個壞幀。
* **Matte Finesse 面板**——上述六支 DaVinci 風格滑桿，輸出與即時預覽都套用。
* **即時 matte 預覽（`M`）**——循環切換綠幕合成 → 純 alpha → 關閉，先調好
  再輸出。
* **HUD 風格工作區**——1280×720 版面：960×540 檢視區、右側工具欄、底部時間軸。

### 輸出（原始解析度、幀數對齊）

matte 有三種格式，OUTPUT 區的格式鈕可即時循環切換（開機預設值：
`EXPORT_FORMAT`）：

* **MP4**（預設）——`masked/matte_<clip>.mp4`，8-bit 灰階軟 alpha matte。
  通用但有損。
* **ProRes 4444**——`masked/rgba_<clip>.mov`，單一合成級 10-bit 檔案：
  RGB＝未動過的原始畫面、alpha＝matte，直接丟進 Resolve / Premiere /
  AE / Nuke。需要 PATH 上有 `ffmpeg`（`brew install ffmpeg`）；沒裝會
  提示並自動退回 MP4，絕不會當掉。
* **PNG 16-bit**——`masked/<clip>_matte/%05d.png`，無損 16-bit 灰階序列，
  檔名＝原片幀號。

另一顆 OUTPUT 鈕（`EXPORT_OUTPUTS`）決定每次輸出什麼：只出 matte、
只出綠幕合成預覽（`masked/comp_<clip>.mp4`，固定 8-bit MP4）、或兩者都出。

* 所有輸出都與原片幀數對齊——IN⇄OUT 範圍外為透明／全黑。
* 引擎：ViTMatte 可用時自動採用；否則無縫退回傳統導向濾波
  （除 `EDGE WIDTH`/`CONSISTENCY` 外滑桿照常生效）。

### 全自動批次 CLI — `scripts/process_video_yolo_seg_flow.py`

無 GUI 的 YOLOv8-seg 逐幀遮罩 + 光流時序平滑 + GPU 導向濾波放大。

## ⚡ 效能與 CoreML 加速

* **1.52 倍端到端加速**（0.79 → 1.20 it/s）：fp16 CoreML encoder
  （`CPU_AND_GPU`）+ fp16 autocast，逐幀遮罩 IoU ≥ 0.9948。
* **精度**：對 PyTorch fp32 的 cosine 相似度 0.99998。
* **Apple ANE 編譯器 bug（已解決並記錄）**：ANE 會算錯 SAM 2 的 4096-token
  融合注意力（相似度掉到 0.57）。把注意力拆成 1024-query 精確分塊後 ANE 也對了
  （0.9999），但 ANE 每次載入要重編譯約 4 分鐘，所以 GPU 路徑仍是預設。
  完整故事見 [RESULTS.md](RESULTS.md)。
* **ViTMatte 成本**：預設 1024px 上限時約 0.7 秒/幀（僅 IN⇄OUT 範圍內）。
  想要更細的髮絲可調高 `MATTE_MAX_SIDE`（成本線性增加）。

## 📦 安裝

```bash
git clone <this-repo> && cd video_magic_mask
chmod +x setup.sh
./setup.sh
```

安裝器會建立 `venv/`、安裝 `requirements.txt`（torch、ultralytics、opencv、
transformers、coremltools…）、以 editable 模式安裝 vendored 的 `sam2/`、
編譯 macOS 輸入法切換小工具，並建立執行目錄。

模型權重首次執行自動下載：啟動時抓 SAM 2 tiny + YOLOv8m-seg（約 200 MB 到
`models/`），首次使用 matte 時抓 ViTMatte（約 100 MB 到 Hugging Face 快取）。

## 🚀 快速開始

1. 把素材丟進 `original/`。
2. *（建議）*編譯一次 CoreML encoder：
   `./venv/bin/python scripts/export_coreml.py --eval`
3. 啟動：Finder 雙擊 `Start_Magic_Mask.command`，或
   `./venv/bin/python scripts/sam2_magic_mask.py`

### 建議工作流程

1. **找關鍵幀**（`,`/`.`/時間軸/`P`）——目標清楚可見的一幀。
2. **選取**——`AUTO`：懸停到物件亮起，左鍵加入（右鍵剔除）；`BRUSH` 補
   YOLO 沒偵測到的部分（`Z` 開放大鏡修邊）。
3. **追蹤**——按 `SPACE`。跟丟時播放頭會自動跳到第一個壞幀——修一修再
   `SPACE`（只重追尾段）。
4. **調 matte**——按 `M` 開綠幕預覽、調 Matte Finesse 滑桿。邊緣有背景色暈
   就把 `IN/OUT RATIO` 拉負一點；雜點用 `CLEAN BLACK/WHITE` 清；輸出會閃就
   加 `CONSISTENCY`。
5. **輸出**——`I`/`O` 設範圍、按 `ENTER`。OUTPUT 區兩顆鈕可先選 matte 格式
   （MP4 / ProRes 4444 / 16-bit PNG 序列）與要出 matte、綠幕預覽還是兩者；
   檔案落在 `masked/`。

**📖 詳細教學（含逐症狀調校表與疑難排解）：[docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md)**

## 🎮 快捷鍵表

| 按鍵 / 滑鼠 | 情境 | 動作 |
| :--- | :--- | :--- |
| `Tab` | — | 切換工具 AUTO ⇄ BRUSH |
| 左/右鍵點擊 | AUTO | 加入 / 剔除游標下的 YOLO 實例 |
| 左/右鍵拖曳 | BRUSH | 塗抹 / 擦除遮罩 |
| 滾輪或 `[` `]` | BRUSH | 筆刷大小 |
| `Z` | — | 放大鏡 1x→2x→3x→5x（任何模式都能用，含 matte 預覽） |
| `M` | — | matte 預覽：關 → 綠幕 → alpha |
| 滑桿（滑鼠） | — | Matte Finesse 六參數 |
| `I` / `O` | — | 在播放頭設 IN / OUT |
| `Space` | — | 執行 / 重跑 SAM 2 追蹤（可增量） |
| `S` | — | 關鍵幀 stride 1→2→3→4 |
| `C` | — | 清除目前幀的編輯 |
| `,` / `.` | — | 逐幀前後 |
| `P` | — | 播放 / 暫停 |
| `Enter` | — | 輸出 matte（+ 綠幕預覽） |
| `R` | — | 全部重設（小心） |
| `Esc` | — | 離開 |

## 🧠 模型切換（Tiny ⇄ Large、SAM 2 ⇄ SAM 2.1）

預設 **SAM 2 Tiny** 讓基本款 M 系列也能順跑。強機（M3 Max 級）想要最佳品質，
改 `scripts/sam2_magic_mask.py` 開頭兩個常數即可，例如 SAM 2.1 Large：

```python
SAM2_CHECKPOINT = "models/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
```

vendored 的 `sam2/` 已內含兩代 × 四種尺寸的設定檔；對應權重下載網址見
`sam2/checkpoints/download_ckpts.sh`（內建自動下載只涵蓋預設 tiny）。
換模型後若使用 CoreML encoder，記得重跑 `scripts/export_coreml.py --eval`。
matting 端同理：`MATTE_MODEL_ID` / `MATTE_MAX_SIDE`。

## ⚙️ 批次模式（CLI）

```bash
./venv/bin/python scripts/process_video_yolo_seg_flow.py \
    --video-path original/my_clip.mp4 \
    --classes 0,28 --conf 0.15 --alpha 0.70
```
*（COCO 類別：`0` 人、`24` 後背包、`26` 手提包、`28` 行李箱）*

## 📝 授權

工具程式碼採 **MIT**（見 [LICENSE](LICENSE)）。第三方元件維持各自授權：

* **SAM 2**（vendored 於 `sam2/`）：Apache 2.0，© Meta。
* **Ultralytics YOLOv8**（函式庫 + 權重）：**AGPL-3.0**——個人/開源使用沒問題；
  商業產品可能需要 Ultralytics 授權。
* **ViTMatte** 權重（`hustvl/vitmatte-small-composition-1k`）：程式碼 MIT，
  但訓練資料含非商用來源——商用前請自行確認，或關閉 `VITMATTE`
  改走導向濾波路徑。
