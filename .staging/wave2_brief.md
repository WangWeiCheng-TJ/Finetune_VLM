# Wave 2 Master Brief (05:51 Reset Window) — Complete Docs, Full Pytest Suite, Colab Notebook, Deep Audit & Quota-Maximization Extensions

## 0. 現況交接（Wave 1 已完成核心骨架，在寫測試與文件前撞到 05:50 額度上限）
目前 `D:\Github\Finetune_VLM` 已有 Wave 1 產出的核心檔案：
- `.staging/design_brief.md`
- `configs/*.yaml`（5 組配置）
- `src/config.py`, `src/data/*`, `src/models/*`, `src/engine/*`, `src/utils/manifest.py`
- `colab/pack_for_colab.py`, `colab/colab_runner.py`, `colab/pull_from_colab.py`
- `tests/conftest.py`

**但以下關鍵產物尚未完成或尚未驗證**：
1. `docs/literature_review.md` 與 `docs/research_brief.md` 尚未建立！
2. `README.md`、`requirements.txt`、`.gitignore` 尚未建立！
3. `colab/run_colab_gpu.ipynb`（合法 nbformat v4，可直接上傳 Colab 點擊 Run All）尚未建立！
4. `tests/` 底下的完整單元測試與端對端冒煙測試（`test_config.py`, `test_split_guard.py`, `test_stitched_vlm_and_freeze.py`, `test_diagnostics_and_probe.py`, `test_colab_roundtrip.py`, `test_e2e_pipeline.py`）尚未寫完並跑過！

---

## 1. 本波（05:51 視窗）必做清單（依序徹底執行，把這輪 5 小時 `opus max` 額度榨出最高工程與學術價值！）

### Phase A：先讀規範與現有程式碼盤點
1. 讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`lexicon.md`、`genres/paper.md`、`genres/blog-report.md`，以及 `D:/Github/work-style/coding-workflow/SKILL.md`、`research.md`、`lessons.md`。
2. 讀取 `.staging/wave1/brief.md` 與目前 `D:/Github/Finetune_VLM/src/`、`configs/`、`colab/` 下所有既有檔案，檢查是否有半成品、語法疏漏、潛在型別/Shape 對齊 Bug 或違反 `lessons.md`（例如硬編碼參數、`try/except` 吞錯）的地方，直接修補到位！

### Phase B：完成全套嚴格單元測試與本地 CPU 冒煙測試（100% 綠燈）
撰寫完整的 `tests/` 並用 `KMP_DUPLICATE_LIB_OK=TRUE` + `D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 實跑通過：
1. **雙端凍結與唯一可訓練 Projector 斷言**：跑 3 步真實 backward + optimizer.step()，逐 Tensor SHA256 比對確認 Vision Encoder（DINOv2 stub）與 Language Model 權重 **100% 零變動**，而 2-layer MLP Projector 權重確實改變；若故意解凍 LLM 一層，`freeze_guard` 必須立刻 raise Error！
2. **`<image>` Token 拼接與 `-100` Loss Mask 對齊精準度測試**：驗證當輸入序列含 `<image>` 佔位符並展開為 $N$ 個視覺 patch embeddings 時，`inputs_embeds`、`attention_mask` 與 `labels` 的長度與偏移位置 **1-to-1 精準對齊**，Prompt 與所有視覺 patch 位置的 `labels` 均為 `-100`，僅 Assistant 回答文字位置保留真實 token ID。
3. **防洩漏切分與 Few-shot / Permutation 測試**：驗證同一 `group_id`（同一母圖/樣本源）絕不跨 Train/Val/Test；驗證 `sanity_permuted_captions` 僅打亂訓練集配對且可重現。
4. **三大卡關點診斷器測試（`diagnostics.py` & `dinov2_probe.py`）**：
   - Visual vs Text Embedding L2 Norm Ratio 計算正確；
   - 跨圖 Cosine Similarity 能正確抓出常數/坍縮輸出（Cosine $\approx 1.0$）；
   - Image-Swap Sensitivity Test（換錯圖重算 NLL Loss 與預測翻轉率）運作無誤；
   - Closed-form Ridge Linear Probe 在合成可分特徵上準確率高、在隨機雜訊上退化至隨機水準。
5. **Fail-fast 防呆測試**：遇到 `NaN`/`Inf` loss、Config 缺欄位、或 `run_manifest` 實際處理樣本數不等於預期樣本數時，確認直接 raise 異常絕不吞錯。
6. **Colab 打包 → 執行 → 拉回匯總閉環測試**：在 `tmp_path` 實測 `pack_for_colab.py` 打包、`colab_runner.py` 以 toy 模式跑完主實驗 + 1-layer linear 消融 + permuted sanity run、再由 `pull_from_colab.py` 驗證 `run_manifest.json` 並自動產出 Markdown 對照報告！

### Phase C：撰寫零廢話深度文獻整理與 1 頁 `research_brief.md`（嚴守 `writing-style`）
**排版鐵律**：中文與英文/數字之間**絕對不加空格**（無盤古之白，例如寫 `將預訓練DINOv2透過2層MLP嫁接至凍結的LLM`），禁用所有 `banned.md` 黑名單 AI 詞彙與段尾昇華廢話！所有模型 Repo ID、論文名稱、年份與資料集資訊若不確定請用 `WebSearch`/`WebFetch` 查證：
1. **`docs/literature_review.md`**：
   - **SPIE 2025 (`10.1117/12.3064772`, TSMC × NVIDIA) 與 NV-DINOv2 雙軌拆解**：釐清純視覺 SSL + Linear Probe（封閉類別、省標註但無文字解釋力）與 VLM 微調 + 批次結果摘要（Root-cause triage）的分工與斷層。
   - **視覺編碼器結構性矛盾（CLIP/SigLIP vs DINOv2 vs ViT+ConvNeXt Hybrid）**：引用 *Eyes Wide Shut?* (Tong et al., CVPR 2024)、*Cambrian-1* (NeurIPS 2024) 與 *NVIDIA Eagle / Eagle2* (*Mixture of Encoders*)，剖析為何網路圖文對比訓練的 ViT 會抹平微米級刮痕與局部幾何紋理，而自監督 DINOv2（含 registers 消除高範數背景偽影，Darcet et al., ICLR 2024）能保留細粒度空間結構；同時說明公開 `facebook/dinov2-with-registers-base` 如何直接替代 NGC 上的商業封裝版 `NV-DINOv2`。
   - **Model Stitching（跨模態嫁接）四種接法與成本權衡**：比較 (1) 2-Layer MLP (`Linear-GELU-Linear`, LLaVA-1.5) vs 1-Layer Linear（連結先前 `Edge-yolo-lm` 在 YOLO11n 上單層線性投影僅留 27% 分類語意的實證教訓）、(2) Dual-Encoder 並聯（SigLIP + DINOv2）、(3) $2\times 2$ Spatial Pixel-Shuffle Merger（高解析度省 Token）、(4) Cross-Attention Resampler / Q-Former（少樣本易掉空間細節），說明為何 PoC 第一階段鎖定最便宜且保留全空間 Token 的 2-Layer MLP。
   - **預期三大卡關點與診斷設計**：(a) Embedding Norm 數量級失配導致 Frozen LLM Attention 忽略或飽和；(b) Projector 表徵坍縮與語言先驗盲猜 Shortcut（跨圖高 Cosine、Image-Swap 無感）；(c) Patch 網格解析度上限對極微小缺陷的物理限制。
   - **公開工業瑕疵+描述資料集實證核對表**：詳列 `jiang-cc/MMAD`（MVTec-AD / VisA / GoodsAD / PCB 等細粒度缺陷問答與描述）等經查證可直接從 HuggingFace 拉取的資料集欄位、規模、授權與防洩漏切分單位（另附 1 小段醫療病理切片 `Quilt-1M` / `PathCap` 備援說明）。
2. **`docs/research_brief.md`**：依 `research.md` 單題模板撰寫 1 頁以內精簡規格，正面回答 3 題反吹捧壓力測試（最簡 Baseline、Negative Results、Kill Shot）。

### Phase D：建立可直接上 Colab GPU 實戰的 `colab/run_colab_gpu.ipynb`、`README.md`、`requirements.txt`、`.gitignore`
1. `colab/run_colab_gpu.ipynb`：必須是結構嚴謹、通過 `nbformat` 結構檢查的 Notebook，包含：
   - GPU 與 VRAM 自動偵測（T4 16GB 自動選 fp16 + SDPA；L4/A100 自動開 bf16）；
   - Google Drive 掛載與實驗目錄設定；
   - 解壓本地上傳的程式碼包並安裝 `requirements.txt`；
   - 從 HuggingFace 定點下載 `MMAD`（支援先抓精簡子集快速驗證 15 分鐘跑通，再擴充全量）並快取至 Drive；
   - 依序執行：(1) Frozen DINOv2 Linear Probe 上界診斷 → (2) 主實驗 `stitch_dinov2_mlp_qwen.yaml` → (3) 消融 `stitch_dinov2_linear_ablation.yaml` → (4) 防洩漏檢驗 `sanity_permuted_captions.yaml`；
   - 自動執行 `diagnostics.py` 輸出 Norm Ratio、Cross-Image Cosine、Image-Swap $\Delta\text{Loss}$ 與批次異常摘要，將幾 MB 的 Projector 權重與完整 `run_manifest.json` 打包存回 Google Drive。
2. `README.md`：極簡實戰步驟（本地跑測試 → 打包上傳 → Colab 執行 → 拉回產出圖表報告），嚴守中英無空格規範。

### Phase E：深度加值擴充（若額度還夠，繼續往下把專案打磨到極致！）
完成 Phase A～D 並 `git commit` 後，若尚未撞到 5 小時額度上限，請**不要停下來**，繼續執行以下高價值擴充並逐項補齊單元測試與 Commit：
1. **新增 `2x2 Spatial Pixel-Shuffle Merger + 2-Layer MLP` 可選對齊頭（`projector_type: pixel_shuffle_mlp`）**：當瑕疵圖拉高解析度（如 $518\times 518$ 產生 $37\times 37=1369$ 個 patch，補零至偶數網格後 $2\times 2$ 摺疊成 $\approx 361$ 個 token）時，能在不丟失局部瑕疵資訊的前提下將送入 Frozen LLM 的視覺序列長度砍成 $1/4$，大幅降低 Colab T4 VRAM 峰值！新增對應 Config `configs/stitch_dinov2_pixelshuffle_hires.yaml` 與維度不變量單元測試。
2. **新增 `Pre-Alignment Norm Calibration / Learnable Scale Gate` 選項**：針對「Frozen DINOv2 投影後 Norm 與 Frozen LLM Word Embedding Norm 差一個數量級」這個最常見的 Model Stitching 死因，在 `projector.py` 提供可由 Config 開關的 RMSNorm / LayerNorm + 初始對齊 LLM embedding 平均範數的縮放因子，並寫測試驗證初始輸出範數自動貼齊目標空間。
3. **新增結果視覺化與失敗案例解剖腳本 `colab/plot_diagnostics.py`**：讀取拉回的實驗紀錄，自動繪製（標註實際樣本數 $N$，嚴禁靜默過濾異常點）：(a) 訓練曲線與 Val 指標、(b) Linear Probe vs 1-Layer Linear vs 2-Layer MLP vs Permuted 對照長條圖、(c) Visual-to-Text Norm Ratio 與跨圖 Cosine 分佈圖、(d) DINOv2 Patch Attention / Norm Heatmap 疊合原圖的視覺化診斷工具（一眼看出 DINOv2 有沒有亮在刮痕/瑕疵位置上！）。
4. **執行 `coding-workflow` 2.7 深度自我交叉審查與詳細人類可讀註解補齊**：為所有 `src/` 正式模組補上清晰說明每個 Function 數學意義、Tensor Shape 變化與防呆設計的 Docstring 與 `#` 註解，重跑全套 `pytest` 確保 100% 通過，將審查摘要寫入 `.staging/wave2_review.md` 並做乾淨的 `git commit`！
