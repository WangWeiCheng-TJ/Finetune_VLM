# Wave 7 Brief — Native VLM + LoRA 公平對照組 ＋ TSMC 歷史 Case-RAG 拒答原型 ＋ 執行總結文件

## 0. 任務目標
在 `D:\Github\Finetune_VLM`（目前 `04f8e6f`，540 passed）之上，補齊面試官最常追問的最後兩塊實作，讓整個 repo 達到可直接公開 release 與 TSMC 技術簡報的水準：
1. **原生 VLM + LoRA 公平對照組（`native_vlm.lora`）**：補齊 Round 2 指出的缺口——不能只拿訓練過的 DINOv2+Resampler 去打 zero-shot `Qwen2.5-VL-3B`（`0.155`），必須提供同資料切分、同 prompt、同 2-epoch 預算的 `Qwen2.5-VL-3B + LoRA` 公平對照！
2. **TSMC 產線「受控詞表結構化屬性 → 歷史 Case-RAG（查無證據嚴禁講根因）」原型（`src/engine/case_rag.py`）**：將 Round 3 雙方共識落地成可執行、可測試的模組，並在現有已拉回的真實 16 組實驗結果上實跑驗證。
3. **一頁式面試／Release 執行總結（`docs/executive_summary_tsmc.md`）**：統整 16 組實測數據、Wave 6/6.5/7 架構演進與產線落地分工。

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`D:/Github/work-style/coding-workflow/SKILL.md`、`lessons.md`、`src/models/lora.py`、`src/engine/evaluator.py`、`src/engine/pipeline.py` 與 `src/config.py`。**嚴禁改壞既有 20 份 config 與 540 項測試！**

## 1. 必做實作項目

### 項目 A：原生 VLM + LoRA 訓練管線（`native_vlm.lora`）
1. 在 `src/config.py` 的 `native_vlm` 底下新增**選用**欄位 `lora`（結構與 `llm.lora` 一致：`rank`, `alpha`, `dropout`, `target_modules`, `lr`），並在 `native_vlm` run 啟用 `lora` 時要求 `train` section 存在（既有 `baseline_native_vlm_zero.yaml` 不加 `lora` 與 `train`，hash 100% 不變）。
2. 在 `src/engine/evaluator.py`（或獨立 `src/engine/native_trainer.py`）與 `src/engine/pipeline.py` 實作 `train_native_vlm_lora(...)`：
   - 複用 `src/models/lora.py` 的 `inject_lora`、`save_lora`、`load_lora`（零額外 `peft` 相依），對原生 VLM 語言端 `q_proj/v_proj` 注入 LoRA。
   - **嚴格凍結稽核**：凍結原生 VLM 所有 base 權重（含 vision tower、merger、base LLM），訓練前後做逐 tensor SHA256 比對，僅 `*.lora_A` / `*.lora_B` 可訓練；訓練後將 `lora.pt` 與 `train_steps.jsonl`、`val_classify_logprobs.jsonl` 寫入 `run_manifest.json` 並通過 `verify_manifest`。
   - 使用與 `stitch` run 相同的 `train / val / test` 切分、`caption + classify + mcq` 樣本、2 epochs、有效 batch 16、`val_loss` model selection（`fp16` + GradScaler 或 `bf16`），評估同樣走現有 `NativeVLMScorer` + `evaluate_samples`。
3. 新增 `configs/baseline_native_vlm_lora.yaml`（`Qwen/Qwen2.5-VL-3B-Instruct` + `lora r=8, alpha=16, dropout=0.05, target_modules=[q_proj, v_proj], lr=1e-4`，2 epochs）。
4. 測試支援：在 `tests/test_native_lora_and_case_rag.py` 用輕量 stub `NativeVLM` + `Processor`（不下載 3B 權重）完整測試 `train_native_vlm_lora` 的前向/反向、雙端 SHA256 凍結稽核、`lora.pt` 儲存還原與 `verify_manifest`。

### 項目 B：受控詞表結構化屬性 → 歷史 Case-RAG 與證據不足拒答閘門（`src/engine/case_rag.py`）
1. 新增 `src/engine/case_rag.py`：
   - **受控屬性抽取 `extract_structured_attributes(prediction_row, keywords)`**：從任何 run 的 `predictions.jsonl` 抽取固定 schema：`{sample_id, category, predicted_label, is_anomalous, confidence, location_terms, morphology_terms, raw_caption}`（絕不自由瞎掰不在詞表內的屬性）。
   - **歷史 Case 庫 `HistoricalCaseBank`**：以已標註的歷史瑕疵紀錄建立索引（包含 `case_id`, `category`, `label`, `location_terms`, `morphology_terms`, `verified_caption` 與選用特徵向量），檢索分數結合「類別一致＋受控屬性 Jaccard 相似度（location + morphology）＋可選視覺特徵 cosine 相似度」。
   - **嚴格拒答閘門 `query_with_refusal(attr, top_k=3, min_score=0.35)`**：
     - 若 `is_anomalous` 為 False → 回傳 `status: "NORMAL_NO_DEFECT"`，不檢索根因。
     - 若最高相似度 `< min_score` 或同類別無相似案例 → 強制回傳 `status: "INSUFFICIENT_EVIDENCE_MANUAL_REVIEW"`、`retrieved_cases: []`（**嚴禁輸出未經佐證的根因猜測**）。
     - 若 `>= min_score` → 回傳 `status: "CASE_MATCHED"` 與附 `case_id`、相似度、命中屬性證據的 `retrieved_cases`。
   - **CLI**：`python -m src.engine.case_rag --run-dir <RUN_DIR> --out-dir <OUT_DIR> [--min-score 0.35]`，讀入該 run 的 `predictions.jsonl` 與對應資料切分，輸出 `case_rag_report.json` 與 `case_rag_report.md`（報告：正確分類樣本的檢索命中率、錯誤分類／正常誤報樣本的拒答率、以及 Top-5 具名 Case 匹配範例與拒答範例）。
2. 在現有已拉回的 `results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16` 上實跑一次 CLI，輸出至 `results/case_rag_demo/`（不 commit `results/`），確認真實資料零報錯並將摘要指標寫入文件。

### 項目 C：執行總結文件、Colab Notebook 與全套測試
1. 撰寫 `docs/executive_summary_tsmc.md`（納入 `tests/test_notebook_and_docs.py` 中英無空格與禁用詞檢查）：
   - 2 頁內講清楚：問題背景 → 16 組實測演進表（從 `0.166` MLP → `0.146` 單階段盲眼 LoRA → `0.567` 518px 凍結 AUROC `0.986` → `0.641` 2-stage LoRA）→ 兩大核心教訓（未對齊不可開 LoRA；產線漏檢需靠異質級聯與 val 鎖門檻）→ Wave 6/6.5/7 的 TSMC 產線落地藍圖（視覺閘門＋VLM 受控屬性＋Case-RAG 拒答）。
2. 更新 `colab/run_colab_gpu.ipynb` 加入 `RUN_WAVE7 = False` 開關（跑 `configs/baseline_native_vlm_lora.yaml`）。
3. 擴充 `tests/test_config.py`（共 21 份 config）與新增 `tests/test_native_lora_and_case_rag.py`。
4. 執行 `$env:KMP_DUPLICATE_LIB_OK="TRUE"; D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認 **100% 全綠、0 warnings**，最後乾淨 `git add` & `git commit`（不 commit `dist/` 與 `results/`）。
