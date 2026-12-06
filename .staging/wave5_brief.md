# Wave 5 Brief — Controlled LLM-LoRA Ablation + Cross-Session Leaderboard & Failure-Case Inspector

## 0. 任務目標
在 `D:\Github\Finetune_VLM`（目前已完成Wave 1–4、334項pytest全綠）之上，補齊論文／面試最具說服力的最後兩塊拼圖：
1. **受控LLM-LoRA消融（`llm.lora`）**：回答「凍結LLM改用輕量LoRA（只訓`q_proj/v_proj`低秩分支，base權重仍100% SHA256凍結稽核）能再把`0.328`拉近`0.765` Probe上界多少？」
2. **跨Session總排行與錯誤案例分析工具（`colab/compare_sessions.py`）**：可整合多份已拉回的`results/<session>/`（例如Wave 3全量10組＋未來的Wave 4／Wave 5），輸出統一總表、15類別Per-Category F1 Heatmap與定性錯誤案例畫廊（`error_cases.md`），並立刻在現有的`results/20261201-071440-full/`上實跑產出分析報告驗證。

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`D:/Github/work-style/coding-workflow/SKILL.md`、`lessons.md`，以及 `src/config.py`、`src/models/stitched_vlm.py`、`src/models/freeze_guard.py`、`src/engine/trainer.py`、`src/engine/pipeline.py`。

## 1. 必做實作項目

### 項目 A：純PyTorch輕量LLM-LoRA（零額外`peft`相依）
1. 新增 `src/models/lora.py`：
   - 實作 `LoRALinear(base: nn.Linear, rank: int, alpha: float, dropout: float)`：`base.weight` / `base.bias` 100% 凍結；`lora_A`（Kaiming uniform）與 `lora_B`（全零初始化，確保step 0輸出與原凍結LLM 100%完全相同！）維持`fp32`可訓練，前向輸出 `base(x) + (alpha / rank) * (dropout(x) @ lora_A^T @ lora_B^T).to(base_dtype)`。
   - 實作 `inject_lora(llm, target_modules: list[str], rank: int, alpha: float, dropout: float) -> list[str]`：精準替換目標`nn.Linear`（例如`["q_proj", "v_proj"]`），若任一`target_modules`名稱沒命中任何模組必須`raise ValueError`（嚴禁靜默0命中）。
   - 實作 `save_lora(llm, path, meta)` 與 `load_lora(llm, path, expected_sha256)`（原子寫入＋SHA256驗證，只存LoRA參數約幾MB）。
2. 整合 `src/config.py`、`src/models/stitched_vlm.py`、`src/models/freeze_guard.py`、`src/engine/trainer.py`、`src/engine/pipeline.py`、`src/utils/manifest.py`：
   - 在`llm`底下新增**選用**欄位`lora`（既有13份config不加也不壞；若存在則所有子欄位必填：`rank`, `alpha`, `dropout`, `target_modules`, `lr`）。
   - `freeze_guard.py`：當開啟`llm.lora`時，`assert_trainable_exact`允許`("projector.",)`＋`*.lora_A`／`*.lora_B`；`frozen_digests`必須排除`lora_A`/`lora_B`但**保留所有base LLM權重與所有Vision Tower權重**做訓練前後SHA256零變動稽核！
   - `trainer.py`：支援雙學習率參數組（`projector`用`train.lr`，`lora`用`llm.lora.lr`）；若同時啟用`align`（Stage 1），Stage 1**嚴格只訓projector**（LoRA在Stage 1完全凍結、不進Stage 1 optimizer），Stage 2才一起微調projector＋LoRA！
   - `pipeline.py`：若開啟`llm.lora`，額外保存`lora.pt`並納入`run_manifest.json` artifacts與`verify_manifest`驗證。
3. 新增2份外部YAML Config：
   - `configs/stitch_dinov2_resampler_lora.yaml`（單變數對照Wave 3 `stitch_dinov2_resampler.yaml`：只加`llm.lora`，`r=8, alpha=16, dropout=0.05, target_modules=[q_proj, v_proj], lr=1e-4`）
   - `configs/stitch_dinov2_resampler_2stage_lora.yaml`（對照Wave 4 `stitch_dinov2_resampler_2stage.yaml`：Stage 1只訓Resampler → Stage 2 Resampler＋LLM-LoRA）

### 項目 B：跨Session總比較與錯誤案例深度分析器（`colab/compare_sessions.py`）
1. 新增 `colab/compare_sessions.py`：
   - CLI：`python colab/compare_sessions.py --sessions results/20261201-071440-full [...] --out-dir results/comparison`
   - 讀取各session內所有`completed`且通過`verify_manifest`的run（含`run_manifest.json`與`predictions.jsonl`），產出：
     - `combined_leaderboard.md`：按分類Macro-F1排序的跨session統一排行榜（含接法、token數、分類F1/Acc、異常判定Acc、MCQ Acc、BLEU-4、ROUGE-L、norm比、跨圖cosine、swap ΔNLL、verdict）。
     - `per_category_f1_heatmap.png`：15個MVTec類別 × 各run的分類Macro-F1熱力圖（標注各類test張數N）。
     - `macro_f1_vs_swap_dnll.png`：橫軸`diff-label ΔNLL`、縱軸`分類Macro-F1`散點圖（直接視覺化「看圖敏感度 vs 分類表現」相關性）。
     - `error_cases.md`：自動挑出（a）對照組贏過主實驗的典型案例（例如Resampler對但2層MLP錯的樣本，顯示GT label、GT caption與兩者輸出）；（b）最強模型仍答錯但DINOv2 Probe答對的「殘餘alignment盲點」Top-10案例。
2. 實際在現有的 `results/20261201-071440-full` 跑一次 `colab/compare_sessions.py --sessions results/20261201-071440-full --out-dir results/wave3_analysis`（輸出放`results/`不commit進git），確認真資料零報錯。

### 項目 C：Colab Notebook、文件與完整測試
1. 更新 `colab/run_colab_gpu.ipynb`：新增 `RUN_WAVE5 = False` 開關（與 `RUN_BASE = True` 開關，方便只跑特定Wave不用重跑前4組，同時保留既有4組順序讓`test_notebook_and_docs.py`全過！）。
2. 更新 `tests/test_config.py` 並新增 `tests/test_lora_and_compare.py`：
   - 測試`LoRALinear`初始化零誤差（step 0與原模型輸出diff == 0）、`inject_lora`找不到target時raise、訓練3步後僅`projector.*`與`lora_A/B`更新而base LLM＋Vision Tower SHA256 100%零變動；
   - 測試Stage 1 → Stage 2＋LoRA端對端pipeline（驗證Stage 1完全不改動LoRA參數，Stage 2才更新，且`lora.pt`通過`verify_manifest`）；
   - 測試`colab/compare_sessions.py`在合成session上產出`combined_leaderboard.md`、`error_cases.md`與兩張PNG圖。
3. 執行 `$env:KMP_DUPLICATE_LIB_OK="TRUE"; D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認**100%全部綠燈、0 warnings**，乾淨 `git add` & `git commit`（不commit `dist/`或`results/`）。
