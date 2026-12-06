# Wave 6 Brief — Unseen-Defect Escape Test（未見瑕疵類型的漏檢與解釋測試）

## 0. 任務目標（Gemini vs Claude 對攻共識拍板）
依據 `C:/Users/tienj/.gemini/antigravity/brain/4cc6c583-7303-4cc3-9a5b-ebd672f6d31e/scratch/tsmc_debate_r2_claude.md` §5 與 `C:/Users/tienj/.gemini/antigravity/brain/4cc6c583-7303-4cc3-9a5b-ebd672f6d31e/tsmc_vlm_debate_report.md` 的最終共識，實作 **Wave 6：未見瑕疵類型的漏檢與解釋測試（Unseen-Defect Escape Test）**，直接回答晶圓廠最核心的兩題：
1. 當製程／機台變更冒出**訓練集從未見過的新瑕疵形態**時，四種判定器（VLM `p(good)`、DINOv2 Ridge Probe、類型無關的 kNN-to-normal memory bank、事前鎖定的 `VLM OR kNN` 級聯）在 **val 正常圖 10% 誤報預算下鎖門檻** 後，誰在未見瑕疵上的漏檢率最低？
2. 在被攔下的未見瑕疵圖上，VLM 的自由文字描述是真的在描述新形態（型態詞 Recall 贏過 `knn_captions` 檢索基線、且方位詞命中 **GT Mask** 所在九宮格），還是只是在套訓練集的舊句型？

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`D:/Github/work-style/coding-workflow/SKILL.md`、`lessons.md` 與現有 `src/` 程式碼。**不可改壞既有 16 份 config 與 385 項測試！**

## 1. 必做實作項目

### 項目 A：未見瑕疵類型切分（`split.holdout_defects`）
1. 在 `src/config.py` 的 `split` 底下新增**選用**欄位 `holdout_defects`（既有 16 份 config 不加也不壞）：
   - 支援 `null`（既有行為）或設定區塊，例如：
     - `mode: one_per_category`（瑕疵類型 ≥ `min_defects_in_category`（預設 3）的每個 category 以 `seed` 隨機抽 1 種瑕疵當未見類型；也可顯式指定 `explicit: ["bottle/broken_large", ...]` 供完全可重現鎖定）。
     - `logical_labels`: 列出屬於 logical anomaly 的標籤清單（供評估時拆分 `structural` vs `logical` 子集）。
2. 在 `src/data/split_guard.py` 實作 `holdout_defect_split(...)`：
   - 抽出的未見瑕疵類型的**所有影像只進 `test`**，嚴禁出現在 `train` 或 `val`（`assert` 雙重檢查零外洩！）。
   - 其餘已見瑕疵與正常圖照原本 `source_image` group split 切分進 `train / val / test`。
   - 在 `run_manifest.json` 記錄 `held_out_defects` 清單、每個 split 的預期與實際張數（含 `test_seen` 與 `test_unseen` 張數），數量不符即 `assert` 失敗。
3. 在 `src/data/defect_dataset.py`：
   - 當 `split.holdout_defects` 啟用時，`classify` 題的選項**只包含該 category 的已見標籤（含 `good`）**（確保未見類型不會從選項文字洩漏名稱！）；未見類型影像在異常偵測判定上的正確行為是「不選 `good`」（即 `p(good) < threshold`）。

### 項目 B：四種判定器（Val 鎖門檻）＋ GT Mask 九宮格定位評估（`src/engine/unseen_eval.py`）
新增 `src/engine/unseen_eval.py` 並整合進 `src/engine/pipeline.py`（當 `split.holdout_defects` 存在時自動執行並寫入 `unseen_report.json`、`unseen_predictions.jsonl` 與 `run_manifest.json`）：
1. **四種異常分數（全在 `val` 正常圖上依 `fpr_budget`（預設 `0.10`）鎖定門檻，`test` 唯讀絕不調門檻）**：
   - **(A) VLM**：`1 - p(good)`（從 `classify` 題的 `letter_logprobs` 計算，並在 `val` 與 `test` 上評估）。
   - **(B) DINOv2 Ridge Probe**：`max_{d != good} score(d) - score(good)`（來自凍結 DINOv2 ridge probe）。
   - **(C) kNN-to-Normal Memory Bank**：複用現有 patch-level kNN-to-normal 距離邏輯，對每張圖取 patch 到 `train` 正常圖庫的最大距離（`max_patch_dist`）。
   - **(D) 事前鎖定的級聯 `A OR C`**：任一超過各自在 `val` 鎖定的門檻即攔截。
2. **嚴格統計指標（含 `seen` / `unseen` / `structural` / `logical` 拆分）**：
   - 漏檢率（Miss / Escape Rate）與 **Clopper-Pearson 95% 信賴區間**；
   - `test` 正常圖誤報率（FPR）與各判定器的異常偵測 **AUROC**；
   - `A` 與 `C` 在未見瑕疵上的成對 **McNemar 檢定 p-value**。
3. **解釋忠實度驗證（在被攔下的未見瑕疵圖上）**：
   - **型態詞 Recall**：VLM 生成的 caption vs `knn_captions`（從 `train` 檢索最近鄰 caption）對照；
   - **GT Mask 九宮格方位驗證**：利用已解壓的 `mask_path`（`rbg_mask`），計算 GT Mask 質心落在 3×3 九宮格的區域（如 `upper left`、`center`、`lower right` 等），比對 VLM 生成 caption 的位置詞是否命中 GT Mask 所在九宮格（對照盲猜下限）！
   - **錯誤歸類分佈**：記錄 VLM 在 `classify` 題把每個未見瑕疵歸進哪個已見標籤。
4. **事前鎖定的 5 條裁決準則自動判讀**：依 `tsmc_debate_r2_claude.md` §5.3 的 5 條規則輸出明確 `verdicts` 寫入 `unseen_report.json`。

### 項目 C：Wave 6 Configs、Colab 整合、文件與完整單元測試
1. 新增 2 份 Wave 6 實驗 Config（皆鎖定同一組 `holdout_defects`、可配不同 `--seed` 或固定 seed 0，並註明支援 3-seed 重複跑）：
   - `configs/unseen_dinov2_resampler_hires518_2stage.yaml`（518px 凍結 LLM，AUROC `0.986` 冠軍版）
   - `configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml`（518px + 2-stage + LLM-LoRA 版，直接對打看 LoRA 在未見瑕疵上會不會過自信漏檢！）
2. 在 `docs/wave6_unseen_protocol.md` 事先鎖定本次 `DS-MVTec` `seed=0` 抽出的未見瑕疵清單（含 `structural` vs `logical` 標記）與 5 條裁決準則（中英無空格、無禁用詞）。
3. 更新 `colab/run_colab_gpu.ipynb` 加入 `RUN_WAVE6 = False` 開關（與 toy preflight 支援）。
4. 更新 `tests/test_config.py` 並新增 `tests/test_unseen_defect_escape.py`：
   - 測試 `holdout_defect_split` 零外洩（held-out 瑕疵 0 張出現在 train/val）、manifest 報帳正確；
   - 測試 `classify` 選項不含 held-out 標籤；
   - 測試 4 種判定器在 val 鎖門檻、Clopper-Pearson CI、McNemar p-value、GT Mask 九宮格方位比對、以及 `unseen_dinov2_resampler_hires518_2stage.yaml` 在 tiny random 上端對端跑通且通過 `verify_manifest` 與凍結 SHA256 稽核。
5. 執行 `$env:KMP_DUPLICATE_LIB_OK="TRUE"; D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認 **100% 全部綠燈、0 warnings**，乾淨 `git add` & `git commit`（不要 commit `dist/` 或 `results/`）。
