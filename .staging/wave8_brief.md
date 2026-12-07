# Wave 8 Brief — Visual-Grounded Case-RAG 升級（修復文字自圓其說盲點）＋ 公開 Release 整備

## 0. 任務背景
Wave 7（`ad26c60`，592 passed）的 `results/case_rag_demo/` 實證揭露了一個關鍵問題：
- 純文字屬性 Case-RAG 對錯誤分類樣本的拒答率僅 **1.4%（1/70）**、對正常誤報拒答率 **0%（0/6）**，因為 VLM 判錯時 caption 也會自圓其說，檢索到錯誤類別的歷史 case。
- **解法**：在 `src/engine/case_rag.py` 引入**獨立於 VLM 文字的視覺一致性檢查（Visual-Text Conflict Gate）**，並同步把整個 repo 整理到可直接公開 release 的水準！

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`src/engine/case_rag.py`、`results/all_16_runs_comparison/combined_leaderboard.md`、`README.md`。**嚴禁改壞既有 21 份 config 與 592 項測試！**

## 1. 必做實作項目

### 項目 A：Visual-Grounded Case-RAG 升級（`src/engine/case_rag.py`）
1. 在 `query_with_refusal` 新增**視覺-文字衝突拒答機制**（向後相容既有參數）：
   - 當 case bank 附帶視覺特徵向量（或外部獨立分類器如 `probe_predictions.jsonl` 的預測標籤）時：
     - **視覺特徵門檻**：若查詢圖與同類歷史 case 的視覺 cosine 最高值 `< min_visual_sim`，強制拒答 `INSUFFICIENT_EVIDENCE_MANUAL_REVIEW`。
     - **獨立視覺共識衝突檢查（`visual_consensus_label` / `probe_label`）**：若 VLM 預測的 `predicted_label` 與獨立凍結視覺讀法（DINOv2 Probe 或 top-K 視覺鄰居多數票）**不一致**，強制回傳 `status: "REFUSED_VISUAL_TEXT_CONFLICT"`（附 VLM 預測 vs 視覺共識的衝突證據），絕不放行自圓其說的錯誤根因！
2. 在 `src/engine/case_rag.py` CLI 新增 `--mode {text_only, visual_grounded}`（或自動同時輸出兩者對照表），並立刻在現有的 `results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16`（它已有 `probe_predictions.jsonl`！）實跑 `text_only` vs `visual_grounded` 消融，輸出到 `results/case_rag_v2_demo/`（不 commit `results/`），實測「錯誤分類拒答率」與「正常誤報拒答率」從 `1.4% / 0%` 提升到多少！

### 項目 B：公開 Release 整備與 README 總表升級
1. 新增 `scripts/verify_release.py`（純檢查、不改檔案）：
   - 驗證所有 `configs/*.yaml` 與 `configs/overlays/*.yaml` 合法、所有 `docs/*.md` 與 `README.md` 通過中英無空格與禁用詞檢查、沒有寫死本機絕對路徑（例如 `C:\Users\`、`D:\Github\` 出現在 `src/` 或 `configs/`）、以及 `pack_for_colab.py` 清單無遺漏，回傳 JSON 摘要與 exit code 0/1。
2. 更新 `README.md`（嚴守中英無空格、無禁用詞）：
   - 補上精簡版 **16 組全量實測核心演進表**（引用 `results/all_16_runs_comparison/combined_leaderboard.md` 的實測數字：從 MLP `0.166` → 單階段盲眼 LoRA `0.146` → Resampler `0.328` → 518px 2-stage `0.567` (AUROC `0.986`) → 224px 2-stage LoRA `0.641` (MCQ `0.881`, ROUGE-L `0.654`)），以及 Wave 6 / 6.5 / 7 / 8 完整重現指令與文件導覽。
3. 在 `docs/executive_summary_tsmc.md` 補上 `text_only` vs `visual_grounded` Case-RAG 實測拒答對照小節。

### 項目 C：完整單元測試與乾淨 Commit
1. 擴充 `tests/test_native_lora_and_case_rag.py` 測試 `REFUSED_VISUAL_TEXT_CONFLICT`、視覺相似度門檻與 `text_only` vs `visual_grounded` 對照，並新增 `scripts/verify_release.py` 測試。
2. 執行 `$env:KMP_DUPLICATE_LIB_OK="TRUE"; D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認 **100% 全綠、0 warnings**，再執行 `D:\Program\envs\pytorch\python.exe scripts/verify_release.py` 確認 exit code 0，最後乾淨 `git add` & `git commit`（不 commit `dist/` 與 `results/`）。
