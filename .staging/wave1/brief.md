# Wave 1 Master Brief — Grafting Pretrained DINOv2 onto Frozen VLM LLM via 2-Layer MLP Projector for Industrial Defect Captioning & Detection

## 0. 核心研究架構大轉向（必讀！100% 鎖定此主軸）
使用者已拍板決定**直接用「架構拼貼（Model Stitching / Modality Alignment）」取代原本「直接微調 VLM 原生 Vision Encoder」的主線**！

### 為什麼走這條線（科學假設與故事脈絡）
1. **背景對齊**：
   - 參考 TSMC × NVIDIA 合著之 SPIE 2025（`https://doi.org/10.1117/12.3064772`）與 NVIDIA 技術部落格（`https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/`）：他們一條線用 DINOv2 做純視覺分類（只能吐封閉類別 ID），另一條線微調 VLM 做 few-shot 判讀與大量檢測結果的批次摘要（Root-Cause Triage）。
   - 主流 VLM 內建的視覺編碼器（CLIP / SigLIP）為全域語意對比學習訓練，會抹平微米級刮痕與細微幾何異常（*Eyes Wide Shut?*, Tong et al., CVPR 2024）；反之，**公開預訓練好的 `DINOv2`（`facebook/dinov2-base` 或 `facebook/dinov2-with-registers-base`）**天生具備極強的局部幾何與細粒度紋理特徵，且**完全省掉自己先跑高成本 SSL 預訓練的步驟**！
   - 使用者先前在另一專案（`Edge-yolo-lm`）曾將 `YOLO11n` 特徵透過**單層線性投影頭**嫁接進凍結的 `Qwen3-VL-2B`，發現單層線性投影在開放問答與細粒度分類語意嚴重掉點（僅保留 27%），且受限於 $20\times 20$ 低解析度網格。
2. **本次核心架構（做法 1：Pretrained DINOv2 + Trainable 2-Layer MLP Projector + Frozen LLM）**：
   - **視覺端（100% 凍結，直接用現成預訓練權重，不跑前面 SSL）**：直接載入 HuggingFace 公開預訓練 `facebook/dinov2-with-registers-base`（或 `facebook/dinov2-base`，支援 Config 切換 `nvidia/RADIO` 等公開視覺骨幹），抽取高解析度細粒度 patch tokens（捨棄或可選保留 `[CLS]` 與 register tokens，保留完整空間網格 patch tokens `[B, N_patches, D_vis]`）。**全程 `requires_grad = False`**！
   - **對齊端（唯一訓練模組！Trainable 2-Layer MLP Projector）**：採用 LLaVA-1.5 式 2 層非線性 MLP（`Linear(D_vis, D_llm) -> GELU -> Linear(D_llm, D_llm)`，可選 LayerNorm，另於 Config 保留 `linear` 1-layer 選項供消融對照，驗證非線性 MLP 相對於先前 `Edge-yolo-lm` 單層線性投影的提升！）。**全模型只有這顆幾百萬參數的 Projector 開啟 `requires_grad = True`**，在 Colab 免費 T4（16GB）/ L4（24GB）上極度省顯存、訓練極快！
   - **語言端（100% 凍結，Frozen Open-Weight LLM / VLM Language Backbone）**：抽取出開源 VLM 或對應同源 Instruct LLM 的語言骨幹（優先支援 **NVIDIA 體系**開源權重如 `nvidia/Eagle2-2B` 的語言端 / `Qwen/Qwen2.5-1.5B-Instruct` / `Qwen/Qwen2.5-3B-Instruct` 或 `Qwen/Qwen2.5-VL-3B-Instruct` 拆下的純 `language_model`，支援 bf16/fp16 或 4-bit 載入），將過完 MLP Projector 的視覺 embeddings `[B, N_patches, D_llm]` 直接拼入 `<image>` 佔位符位置，與文字 Prompt embeddings 串接送入 **100% 凍結（`requires_grad = False`）** 的 LLM，僅對 Assistant 回答區段計算 Autoregressive Cross-Entropy Loss（Prompt 與視覺 tokens 的 label 皆 mask 為 `-100`）。
3. **實驗成敗皆有價值（Honest Failure Mode & Bottleneck Diagnostics）**：
   - 做不出來或掉點完全沒關係！重點是**把思路、對齊機制與「卡關點診斷（Diagnostic Instrumentation）」做紮實**！
   - 因此除了標準 Caption / 缺陷分類指標外，評估器必須內建**「表徵對齊與卡關診斷器（Alignment & Failure Mode Diagnostics）」**：
     1. **Visual Token Norm & Cosine Collapse 檢查**：量測過完 MLP Projector 後的視覺 token L2 norm 是否與目標 LLM word token embedding 的 L2 norm 落在同一數量級（常見卡關點：norm 差 10 倍導致 LLM attention 完全忽略視覺 token 或爆炸），以及不同瑕疵圖過完 Projector 後的跨圖 cosine similarity（檢查是否像先前 `Edge-yolo-lm` 出現「換錯圖 cosine 也高達 0.71」的表徵坍縮 / Shortcut 現像！）。
     2. **Image-Swap Sensitivity Test（換圖敏感度診斷 / Blind LLM Check）**：推論時自動加測一組「把輸入圖片換成隨機另一張正常/不同類瑕疵圖」，比較生成 log-likelihood 與預測結果的變化率，量化 LLM 到底是真的在看 DINOv2 傳過來的視覺特徵，還是只靠語言先驗瞎猜！
     3. **Linear Probe Upper-Bound 對照**：在同一批凍結 DINOv2 patch 特徵上直接跑一個極輕量 Closed-form Ridge / Linear Probe 分類器，算出「DINOv2 本身到底有沒有抓到這個瑕疵訊號」的上界——如果 Linear Probe 分數高但接上 LLM 掉點，100% 證明卡在 Projector 模態對齊；如果連 Linear Probe 都低，證明卡在 DINOv2 解析度或領域落差！這個三方定位診斷超級關鍵！

---

## 1. 資料集優先順序（先查證公開工業瑕疵+Caption；有就 100% 主攻瑕疵檢測）
1. 請用 `WebSearch` / `WebFetch` 核實 HuggingFace 上**真實存在、可免人工審核直接用腳本下載**的工業/電子瑕疵檢測 + 文字描述（Caption / VQA / Defect Description）資料集（每個寫進文件與程式碼的 HuggingFace Repo ID 都必須上網實證確認存在，嚴禁憑記憶瞎編！）：
   - 重點查證 **`jiang-cc/MMAD`**（Multi-Modal Anomaly Detection，涵蓋 MVTec-AD、VisA、GoodsAD、PCB/電子元件等，附細粒度缺陷位置、外觀形態描述與多選/開放問答）或其他公開工業瑕疵描述集。
   - **決策規則**：只要核實有公開可自動拉取的工業瑕疵+描述資料集（如 `MMAD` 或 MVTec/VisA 衍生 caption 集），**主實驗 100% 鎖定工業瑕疵檢測與缺陷描述**！（醫療病理切片如 `Quilt-1M` / `PathCap` 僅在文獻整理列一小段備註與預留乾淨 Config 介面即可，不要分散火力）。
   - 注意資料集容量：Colab 磁碟有限，下載腳本必須支援「按子集 / 類別篩選下載或 HuggingFace Streaming 轉存指定數量樣本快取至 Google Drive」，避免一次拉幾十 GB 塞爆 Colab！

---

## 2. 嚴格遵守之個人規範（`writing-style` 與 `coding-workflow`）
動筆寫任何 `.md` 與 `.py` 前，**必須先用 Read 讀取**：
1. `D:\Github\work-style\writing-style\SKILL.md`、`banned.md`、`lexicon.md`、`genres/paper.md`、`genres/blog-report.md`：
   - **零廢話、零 AI 浮水印**：嚴禁 `delve into`, `leverage`, `pivotal`, `crucial`, `seamless`, `zero-shot`（若實為 few-shot 或 cross-modal alignment）, `paradigm shift`, `Furthermore,`, `Moreover,` 與段尾昇華廢話。直接切入工程矛盾、物理/數學機制與卡關點。
   - **中文排版鐵律**：中文與英文單字、縮寫、數字之間**一律不加空格**（不要盤古之白！例如寫 `把預訓練DINOv2透過2層MLP接上凍結的LLM`、`在Colab的T4上訓練Projector`，絕不寫 `在 Colab 的 T4 上`），括號緊貼。
2. `D:\Github\work-style\coding-workflow\SKILL.md`、`research.md`、`lessons.md`：
   - **外部 Config 抽離**：所有影響實驗結果的參數（vision backbone ID、LLM ID、projector 層數/hidden dim/activation、是否保留 CLS/register tokens、few-shot $k$、split 單位、影像解析度、LR、metric、seed）一律放在 `configs/*.yaml`，程式碼內嚴禁硬編碼預設值。
   - **禁止靜默吞錯（No Silent Fallback）**：嚴禁在資料處理、訓練或評估迴圈內用 `try...except` 跳過壞樣本或回傳預設值。若 DINOv2 或 LLM 任何一個參數 `requires_grad == True`、或只有 Projector 以外的權重發生變動、或出現 `NaN`/`Inf`，必須直接 `raise` / `assert` 失敗！
   - **防洩漏切分**：嚴格依原始物件/母圖/產品批號 `group_id` 切分 Train / Val / Test，嚴禁同一母圖的不同 QA 或裁切跨集洩漏。
   - **Run 自報帳（`run_manifest.json`）**：記錄完整 Config、Vision 與 LLM 模型 ID、Projector checkpoint SHA256、訓練前後 Vision 與 LLM 凍結權重指紋驗證結果、Git Commit、預期與實際處理樣本數（`assert actual == expected`）、以及 `deviations` 欄位。

---

## 3. 目標專案結構（`D:\Github\Finetune_VLM`）
請在 `D:\Github\Finetune_VLM` 建立並驗證完整程式碼與文件：
```text
D:\Github\Finetune_VLM\
├── README.md                      # 精簡無廢話操作手冊（本地打包 → Colab GPU 開跑 → 拉回診斷結果，中英無空格）
├── requirements.txt
├── docs/
│   ├── literature_review.md       # 精簡深度文獻整理：(1) SPIE 2025 TSMC×NV 雙軌拆解；(2) CLIP/SigLIP vs DINOv2 細粒度幾何盲區 (Eyes Wide Shut/MMVP)；(3) Model Stitching 四種接法比較（2-layer MLP vs Dual-Encoder Eagle2/Cambrian vs Pixel-Shuffle vs Resampler）與為何鎖定做法1；(4) 預期卡關點（Norm mismatch、Shortcut collapse、解析度瓶頸）；(5) 公開瑕疵+Caption 資料集實證表
│   └── research_brief.md          # 依 research.md 模板撰寫之 1 頁規格（含 3 題反吹捧壓力測試：最簡 Baseline、Negative Results、Kill Shot）
├── .staging/
│   ├── design_brief.md            # Phase 1 架構、資料流、Tensor Shape 契約（含 <image> token 拼接細節）、5 項實驗盲點檢核
│   └── ledger.jsonl               # 模組實作與測試通過紀錄
├── configs/
│   ├── stitch_dinov2_mlp_qwen.yaml       # 主力實驗：Frozen DINOv2-with-registers + 2-Layer MLP + Frozen Qwen2.5/Eagle LLM
│   ├── stitch_dinov2_linear_ablation.yaml # 對照消融：1-Layer Linear Projector（直接對照 Edge-yolo-lm 線性瓶頸）
│   ├── baseline_native_vlm_zero.yaml     # 基線 1：原生預訓練 VLM（如 Eagle2-2B / Qwen2.5-VL-3B）未微調直接推論
│   ├── baseline_dinov2_linear_probe.yaml # 基線 2：同一顆 Frozen DINOv2 特徵跑 Closed-form Ridge 分類上界診斷
│   └── sanity_permuted_captions.yaml     # Sanity Check：訓練集圖文配對打亂（驗證指標退化與 Image-Swap 敏感度歸零）
├── src/
│   ├── __init__.py
│   ├── config.py                  # 嚴格 YAML Schema 驗證器（缺必要欄位即報錯）
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download_mmad.py       # 從 HuggingFace 按指定子集/數量流式或定點下載工業瑕疵+描述資料並產出快取清單與 SHA256
│   │   ├── split_guard.py         # 群組防洩漏切分器 + Few-shot k-shot 取樣器 + 確定性圖文配對打亂器
│   │   └── defect_dataset.py      # 輸出影像 Tensor、帶 <image> 標記之 Prompt ids、Assistant-only Loss Mask (-100) 與結構化缺陷標籤
│   ├── models/
│   │   ├── __init__.py
│   │   ├── projector.py           # 支援 2-Layer MLP (Linear-GELU-Linear + 可選 Pre-LN / Norm Scaling) 與 1-Layer Linear 對照頭
│   │   ├── stitched_vlm.py        # 核心拼貼架構：Frozen DINOv2 Patch Extractor + Trainable Projector + Frozen CausalLM (<image> embedding 精準替換與 attention_mask/labels 對齊！支援真實 HF 模型與本地 CPU 測試用 TinyStitchedStub)
│   │   ├── freeze_guard.py        # 雙端凍結守門員：強制鎖死 Vision 與 LLM，僅放行 Projector，並提供訓練前後 SHA256 權重指紋零變動斷言
│   │   └── dinov2_probe.py        # 同一 DINOv2 特徵之 Closed-form Ridge / Logistic Few-shot Probe（切離「視覺沒抓到」vs「Projector 沒對齊」）
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── trainer.py             # 只存輕量 Projector 權重（幾 MB！極適合 Colab 同步 GDrive！）、支援 bf16/fp16、grad clip、NaN 即停斷言、訓練前後雙端凍結 Hash 檢查
│   │   ├── evaluator.py           # 缺陷分類 Macro-F1 / Accuracy + Caption 指標 (ROUGE-L, BLEU-4, 缺陷部位與型態關鍵詞命中率)
│   │   ├── diagnostics.py         # 核心卡關診斷器：(1) Visual vs Text Embedding Norm Ratio；(2) 跨圖 Projector Token Cosine Similarity（抓表徵坍縮）；(3) Image-Swap ΔLoss / 預測翻轉率（抓盲猜 Shortcut）
│   │   └── batch_summarizer.py    # 將整批檢測結果聚合成產線異常摘要與高頻缺陷部位統計
│   └── utils/
│       ├── __init__.py
│       └── manifest.py            # Run 自報帳器（含樣本數斷言、雙端凍結稽核、診斷指標摘要與 deviations）
├── colab/
│   ├── pack_for_colab.py          # 本地檢查並打包程式碼+Config 至壓縮檔（或直拷 Google Drive 同步資料夾）
│   ├── colab_runner.py            # Colab GPU 一鍵執行腳本（自動掛載 GDrive、拉取子集資料、跑 Projector 訓練 + Linear Probe 上界 + Image-Swap 卡關診斷 + Sanity Run，因只存幾 MB 的 Projector 權重所以秒級寫回 GDrive！）
│   ├── run_colab_gpu.ipynb        # 合法 nbformat v4 Notebook，上傳 Colab 點擊 Run All 即可執行全套實驗與診斷
│   └── pull_from_colab.py         # 本地拉回 GDrive 結果包、驗證 manifest 並自動匯出「實驗結果與卡關點診斷對照表 (`results_summary.md`)」
└── tests/                         # 完整本地 CPU Pytest 測試套件（測雙端權重 100% 零變動、`<image>` token 序列拼接與 `-100` label 對齊偏移零誤差、Image-Swap 診斷器、防洩漏切分、NaN 攔截、Colab 打包拉回閉環）
```

---

## 4. 執行要求（一次推進到底，無須停頓等確認）
1. 先讀 `writing-style` 與 `coding-workflow` 規範檔，並用 `WebSearch` / `WebFetch` 查證 SPIE 2025 論文、Model Stitching 關鍵文獻（LLaVA-1.5、Eyes Wide Shut CVPR 2024、NVIDIA Eagle2 Mixture-of-Encoders、Cambrian-1）與 HuggingFace 上真實可拉取的工業瑕疵描述資料集（如 `jiang-cc/MMAD` 的確切結構與載入方式）與模型 ID（`facebook/dinov2-with-registers-base`、NVIDIA Eagle2 / Qwen2.5-Instruct）。
2. 完成所有 `docs/`、`.staging/`、`configs/`、`src/`、`colab/`、`tests/`、`README.md` 與 `requirements.txt`。
3. 在本地用 `KMP_DUPLICATE_LIB_OK=TRUE` 搭配 `D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 執行全套測試與端對端 Toy Pipeline 冒煙測試，確保 **100% 通過零警告錯誤**，最後 `git add` & `git commit` 留下乾淨紀錄！
