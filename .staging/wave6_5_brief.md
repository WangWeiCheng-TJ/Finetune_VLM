# Wave 6.5 Brief — 補齊 Round 3 三刀（VLM OR Probe、Val Temperature Scaling、3-Shot 新瑕疵導入）與完整對攻報告

## 0. 任務背景
Wave 6（`7734958`，496 passed）已完成 0-shot 未見瑕疵漏檢測試。現在針對 Round 3 對攻指出的三個關鍵缺口進行補強與實證，同時將完整三輪對攻報告收進 `docs/tsmc_vlm_debate_report.md`：
1. **補刀 1（`E: VLM OR Probe` 級聯 ＋ Logical Unseen 對照）**：Wave 6 的 `seed=0` 抽出的 14 個 held-out 全是 structural，且原本只建了 `D = A OR C (VLM OR kNN)`，沒納入 Round 2 §0.2 算出來互補性最強的 `E = A OR B (VLM OR Probe)`。
2. **補刀 2（Val Temperature Scaling 校準 `A_cal`）**：檢驗 LoRA 冠軍的過自信（`p ≥ 0.9` 暴增與低漏檢高誤報）是否只需在 `val` 上擬合單一純量溫度 `T > 0`（不碰 `test`）即可修復。
3. **補刀 3（Few-Shot Onboarding：每種新瑕疵只給 3 張樣本）**：模擬晶圓廠新瑕疵剛出現時有 3 張工程師標註圖的導入情境，對比 VLM vs DINOv2 Probe 在 3-shot 新瑕疵上的表現。

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`C:/Users/tienj/.gemini/antigravity/brain/4cc6c583-7303-4cc3-9a5b-ebd672f6d31e/scratch/tsmc_debate_r2_claude.md`、`C:/Users/tienj/.gemini/antigravity/brain/4cc6c583-7303-4cc3-9a5b-ebd672f6d31e/tsmc_vlm_debate_report.md` 與 `src/engine/unseen_eval.py`。**不可改壞既有 18 份 config 與 496 項測試！**

## 1. 必做實作項目

### 項目 A：`unseen_eval.py` 補上 `E (VLM OR Probe)` 級聯 ＋ Val Temperature Scaling 校準
1. **判定器 `E = A OR B`**：
   - 在 `src/engine/unseen_eval.py` 同步計算 `E`（`VLM OR Probe`，各自使用在 `val` 正常圖 10% FPR 預算下鎖定的門檻），輸出漏檢率（Clopper-Pearson 95% CI）、誤報率，並加入 `D (VLM OR kNN)` vs `E (VLM OR Probe)` 的成對 McNemar 檢定。
2. **Val Temperature Scaling（`calibrate_temperature`）**：
   - 在 `src/engine/unseen_eval.py` 實作純 PyTorch / SciPy 單純量溫度擬合：給定 `val` 的 `classify` `letter_logprobs`（或 logits）與 GT 答案索引，找最小化 `val` NLL 的 `T > 0`（範圍 `[0.05, 20.0]`），把 `T` 凍結套用到 `test` 上產生 `A_cal`（計算校正前後的 **ECE (Expected Calibration Error, 10 bins)**、`p ≥ 0.9` 預測數與答對率、異常偵測 AUROC 與漏檢率）。
   - 提供 CLI 子命令 `python -m src.engine.unseen_eval calibrate --run-dir <RUN_DIR>`，並**實際對現有 `results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16` 與 `results/20261206-053428-full/stitch_dinov2_resampler_hires518_2stage__bf16` 各跑一次**，把真實校正前後數字寫進 `docs/tsmc_vlm_debate_report.md`！（若既有 run 沒有存 `val` `letter_logprobs`，請誠實註明並只報現有 test ECE／改由新 run 寫出 `val_classify_logprobs.jsonl` 供未來全自動 val 擬合！）
   - 在 `src/engine/pipeline.py`（當 `split.holdout_defects` 啟用時）確保 `val` `classify` logprobs 直接送進 `calibrate_temperature` 並記錄於 `unseen_report.json`（含擬合出的 `T`、val/test ECE 前後對比）。

### 項目 B：Explicit Logical-Unseen Config ＋ 3-Shot New-Defect Onboarding
1. **新增 Explicit Logical-Unseen Config**（驗證 `kNN` vs `Probe` 在 logical anomaly 的真正差異）：
   - `configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml`：以 `mode: explicit` 顯式鎖定 `DS-MVTec` 的 logical anomalies（例如 `cable/cable_swap`, `cable/missing_cable`, `cable/missing_wire`, `capsule/faulty_imprint`, `metal_nut/flip`, `pill/faulty_imprint`, `transistor/misplaced`——請先核實這幾個標籤在 `DS-MVTec` 皆存在且所屬 category 仍有其他已見標籤！）作為 held-out。
2. **3-Shot New-Defect Onboarding（`split.holdout_defects.train_k_shot`）**：
   - 在 `src/config.py` 與 `src/data/split_guard.py` 支援選用欄位 `train_k_shot: int | null`（預設既有 Wave 6 config 設為 `null` 或 `0` 維持 0-shot；當 `train_k_shot: 3` 時，每個目標新瑕疵類僅抽 3 個 `source_image` group 進 `train`、0 張進 `val`，其餘全進 `test` 評估新瑕疵分類 Macro-F1 與漏檢率，並對照 DINOv2 Probe 的 3-shot 分數！）。
   - 新增 `configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml`（與 `unseen_dinov2_resampler_hires518_2stage_lora.yaml` 只差開啟 `train_k_shot: 3`）。

### 項目 C：正式收錄 `docs/tsmc_vlm_debate_report.md`、Colab 更新與完整測試
1. 撰寫 `docs/tsmc_vlm_debate_report.md`（納入 `tests/test_notebook_and_docs.py` 的中英無空格與禁用詞檢查！）：
   - 完整保留 Round 1（Gemini 主張）→ Round 2（Claude 逐題重算反駁 4 大真相）→ Round 3（Gemini 反擊 3 刀：`VLM OR Probe` 矛盾、1 張 outlier 判 LoRA 死刑 vs Temperature Scaling、Few-shot 新瑕疵導入）→ 最終 TSMC 產線架構共識與 Wave 6 / 6.5 實驗設計。
2. 更新 `colab/run_colab_gpu.ipynb`：將新增的 `unseen_logical` 與 `fewshot3` 納入 `RUN_WAVE6`（或 `RUN_WAVE6_5`）與 toy preflight。
3. 擴充 `tests/test_unseen_defect_escape.py` 與 `tests/test_config.py`：
   - 測試 `E (VLM OR Probe)` 級聯、McNemar `D vs E`、`calibrate_temperature`（對過自信合成 logits 確實降 ECE 且不碰 test）、`explicit` logical holdout、以及 `train_k_shot: 3` 切分（每種新瑕疵恰好 3 個 group 進 train、0 個進 val、其餘進 test，且端對端 tiny-random 通過 `verify_manifest` 與凍結稽核）。
4. 執行 `$env:KMP_DUPLICATE_LIB_OK="TRUE"; D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認 **100% 全綠、0 warnings**，乾淨 `git add` & `git commit`！
