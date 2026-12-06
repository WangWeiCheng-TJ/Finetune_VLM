# Wave 4 Brief — Two-Stage Vision-First Alignment + Resampler Combinations (Driven by 10-Run Full DS-MVTec Results)

## 0. 實證背景（來自 `results/20261201-071440-full/results_summary.md`）
剛跑完的10組全量DS-MVTec（G4 GPU、`bf16`、10/10驗證OK）揭示了四個決定性事實：
1. **凍結DINOv2視覺特徵本身很強**：Linear Probe Macro-F1達 `0.765`（518px達`0.779`，雙視覺SigLIP+DINOv2達`0.776`），kNN caption達BLEU-4 `0.483~0.525`。
2. **Cross-Attention Resampler（64 token＋2D sin-cos）壓倒性勝出**：
   - 分類Macro-F1 **`0.328`**（其他所有MLP／Linear／PixelShuffle／雙視覺全卡在`0.155~0.185`）、異常判定 **`0.901`**、MCQ **`0.812`**、ROUGE-L **`0.573`**。
   - Image-Swap ΔNLL暴漲：`normal 0.575`、`diff-label 0.382`（其餘方法僅`0.016~0.053`）。
   - 全面勝過原生未訓練Qwen2.5-VL-3B（`0.155`／`0.748`／`0.699`／BLEU-4 `0.007`）。
3. **NormGate單獨修尺度不夠**：`stitch_dinov2_mlp_normgate`把norm比修到`1.101`，但跨圖cosine仍坍縮到`0.964`、BLEU-4跌到`0.028`、分類F1僅`0.185`。
4. **518px高解析與雙視覺（SigLIP＋DINOv2）顯著提升細節描述**：BLEU-4衝到`0.288~0.295`、型態詞recall衝到`0.48~0.52`，但因為沒用Resampler且單階段LM loss讓表徵坍縮（cosine `0.92~0.95`），分類F1仍卡在`0.168~0.176`。

## 1. Wave 4 核心任務目標
驗證「**兩階段對齊（Stage 1 Vision-Side Alignment → Stage 2 Freeze-LM Prediction Finetune）**」，並把Wave 3勝出的**Cross-Attention Resampler（64 token）**與**518px高解析**、**雙視覺（SigLIP＋DINOv2）**結合起來，徹底打通`0.328 -> 0.765`的alignment bottleneck！

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`D:/Github/work-style/coding-workflow/SKILL.md`、`lessons.md`，以及 `results/20261201-071440-full/results_summary.md` 與現有 `src/` 程式碼。

## 2. 必做實作項目

### 項目 A：兩階段對齊訓練管線（Stage 1 Alignment → Stage 2 Frozen-LM Prediction Finetune）
在 `src/config.py`、`src/engine/trainer.py`、`src/engine/pipeline.py`（以及必要時獨立模組 `src/engine/stage1_align.py`）實作選用的 `align`（或 `train.stage1_align`）設定區塊（既有10份config保持100%相容不壞）：
1. **Stage 1（Vision-Side Alignment，不跑LLM decoder前向，速度快且防坍縮）**：
   - 輸入：凍結視覺塔（DINOv2或SigLIP+DINOv2）→ 可訓練的 `model.projector`（Resampler或MLP）→ `[B, N_vis, D_llm]`，沿token維度做mean pool得到 `[B, D_llm]`。
   - **雙重對齊目標（由Config控制權重）**：
     - **對比對齊（Image-Text InfoNCE）**：把每個train樣本的caption透過**凍結LLM的input embedding表**做mean pool（加上一個可選的輕量/固定L2 normalize）作為目標文字向量，計算batch內對稱InfoNCE loss（temperature由config指定），把視覺投影直接拉進凍結LLM的詞向量空間並維持跨圖區分度。
     - **類別對齊（Supervised Classification / Prototype Cross-Entropy）**：在mean-pooled `[B, D_llm]`上接一個僅在Stage 1使用的臨時線性分類頭（`stage1_cls_head`，訓練完Stage 1即丟棄、不進`StitchedVLM`），直接用86類`category/defect`標籤做Cross-Entropy，強迫投影後的token保留DINOv2原本`0.765`的細粒度辨識力！
   - **紀錄與稽核**：記錄Stage 1每個epoch的`align_loss`、`cls_acc`與驗證集跨圖cosine，寫進`run_manifest.json`（並落地`stage1_steps.jsonl`）。
2. **Stage 2（Freeze LM，以Task Prediction LM Loss微調Projector＋可選防坍縮Anchor）**：
   - 沿用Stage 1訓好的`model.projector`權重，接進100%凍結的Qwen2.5-1.5B，跑現有的`caption + classify + mcq` prediction loss微調。
   - 支援選用 `aux_contrastive_weight`（或 `aux_var_weight` / `aux_cls_weight`）防坍縮正則項：在Stage 2每個micro-batch額外加上一小權重防坍縮loss（例如batch內跨圖cosine懲罰／variance floor或Stage 1分類頭anchor），避免LM梯度又把跨圖cosine壓回`0.95`。
3. **雙階段嚴格凍結稽核**：
   - 必須在Stage 1開始前取凍結權重SHA256指紋，並在Stage 2結束後比對，確保Vision tower(s)與LLM在兩個階段中**100%零位元變動**，且Stage 2 `assert_trainable_exact(model, "projector.")`仍嚴格成立。

### 項目 B：把Resampler與518px高解析、雙視覺（SigLIP＋DINOv2）整合
1. **518px + Resampler**：確認現有`CrossAttentionResampler`在`image_size: 518`（37×37 = 1,369 patches → 64 queries，2D sin-cos位置座標自動對齊37×37與8×8）完全無縫支援且有形狀測試。
2. **Dual-Encoder + Resampler（`fusion.kind: channel_concat_resampler`）**：
   - 在 `src/models/dual_vision.py` 支援將SigLIP（14×14雙線性插值到16×16）與DINOv2（16×16）各自LayerNorm後沿channel串接成 `[B, 256, 1536]`，再送進`CrossAttentionResampler`（64 learnable queries + 2D sin-cos）壓縮成 `[B, 64, D_llm]`！
3. **新增3份Wave 4外部YAML Config**（所有欄位必填、與既有config同樣嚴格校驗）：
   - `configs/stitch_dinov2_resampler_2stage.yaml`（單一變數消融：與Wave 3的`stitch_dinov2_resampler.yaml`只差開啟Stage 1 Alignment＋防坍縮正則）
   - `configs/stitch_dinov2_resampler_hires518_2stage.yaml`（518px 37×37 → 64-token Resampler＋兩階段對齊）
   - `configs/stitch_dual_siglip_dinov2_resampler_2stage.yaml`（雙視覺SigLIP＋DINOv2 → 64-token Resampler＋兩階段對齊）

### 項目 C：實證分析文件、Colab Notebook整合與完整測試
1. 撰寫 `docs/wave3_results_analysis.md`：整理`results/20261201-071440-full/results_summary.md`的10組全量實測數字、三大發現（Resampler壓倒性領先、NormGate反證單修尺度不夠、Permuted對照揭露MMAD MCQ文字偏誤）以及Wave 4設計動機（嚴守中英無空格、無禁用詞）。
2. 更新 `colab/run_colab_gpu.ipynb`：新增 `RUN_WAVE4 = False` 開關（打開時跑上述3份Wave 4 config，並納入Toy preflight）。
3. 更新 `tests/test_config.py`（若有固定config清單檢查，請同步更新）與新增 `tests/test_two_stage_alignment.py`：
   - 測試Stage 1對比＋分類對齊loss確實下降且不改動任何凍結權重；
   - 測試Stage 1 → Stage 2端對端pipeline在tiny random模型上跑通、`run_manifest.json`通過`verify_manifest`、雙階段凍結SHA256 100%零變動；
   - 測試`518px Resampler`與`channel_concat_resampler`的形狀、2D位置編碼與梯度流；
   - 測試`colab_runner.py --toy`可順利跑過Wave 4新config。
4. 執行 `$env:KMP_DUPLICATE_LIB_OK="TRUE"; D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認**100%全部綠燈、0 warnings**，最後乾淨 `git add` & `git commit`（不要commit `dist/`或`results/`，也不要改壞既有10份config）。
