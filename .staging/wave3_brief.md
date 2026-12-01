# Wave 3 Brief (10:52 Reset Window) — Complete Multi-Scheme Model Stitching Suite (Dual-Encoder Fusion + Spatial Resampler)

## 0. 任務目標
在現有已通過全套測試的 `D:\Github\Finetune_VLM` 基礎上，將我們討論過的**其餘跨模態拼貼方案（特別是方案 2：雙視覺編碼器拼貼 Dual-Encoder Fusion，與方案 4：Cross-Attention Resampler）**全部實作到位、納入外部 YAML Config 與 Colab Runner，並通過 100% 本地 CPU Pytest！

請先讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`D:/Github/work-style/coding-workflow/SKILL.md`、`lessons.md` 與現有 `D:/Github/Finetune_VLM/src/` 結構。

## 1. 必做實作項目
1. **方案 2：雙視覺拼貼架構（`DualEncoderFusion`: Semantic ViT + Geometric SSL ViT，對齊 Cambrian-1 / MMVP / NVIDIA Eagle2）**：
   - 新增 `src/models/dual_vision.py` 並整合進 `stitched_vlm.py` 與 `src/config.py`：
   - 支援同時載入兩顆 **100% 凍結** 的預訓練視覺骨幹：
     - **Branch A（全域語意端）**：如 `google/siglip-base-patch16-224` 或 `openai/clip-vit-base-patch16`（及單元測試對應之 `tiny_siglip_stub`）
     - **Branch B（細粒度幾何紋理端）**：`facebook/dinov2-with-registers-base`（及 `tiny_dinov2_stub`）
   - 支援兩種由 Config 切換的特徵融合機制（當兩顆 ViT 輸出的空間網格 $H_a \times W_a \neq H_b \times W_b$ 時，必須以 2D 雙線性插值對齊至共同空間網格，嚴禁靜默截斷！）：
     - `channel_concat_mlp`：空間網格對齊後沿特徵維度 Concat `[B, N_grid, D_a + D_b]`，再過 Trainable 2-Layer MLP 投影至 `D_llm`（序列長度不膨脹！）。
     - `sequence_concat_mlp`：各自過獨立 Linear/MLP 投影至 `D_llm` 後沿序列維度串接 `[B, N_a + N_b, D_llm]`（NVIDIA Eagle 經典 Mixture-of-Encoders 做法，甚至不強制相同網格大小）。
   - `freeze_guard.py` 必須同時鎖死並以 SHA256 稽核 **兩顆視覺骨幹 + LLM** 三者權重在訓練前後 **100% 零變動**！
   - 新增對應外部配置：`configs/stitch_dual_siglip_dinov2_concat.yaml` 與 `configs/stitch_dual_eagle_style_seq.yaml`。

2. **方案 4：輕量 Cross-Attention Perceiver Resampler 對齊頭（`projector_type: cross_attn_resampler`）**：
   - 在 `src/models/projector.py`（或獨立模組）實作固定數量 Learnable Queries（如 `num_queries: 64`，由 Config 指定）對視覺 patch tokens 做 Cross-Attention + FFN 壓縮輸出 `[B, num_queries, D_llm]`，供與 `mlp2`、`linear`、`pixel_shuffle_mlp` 四種接法做完整橫向消融對照！
   - 新增配置：`configs/stitch_dinov2_resampler.yaml`。

3. **更新文件、Colab Notebook 與單元測試**：
   - 更新 `docs/literature_review.md`、`README.md` 與 `colab/run_colab_gpu.ipynb`（嚴守中英無空格、無 AI 黑名單詞彙），讓 Colab 一鍵腳本可選擇跑齊「4 種單編碼器接法 + 2 種雙視覺拼貼方案」。
   - 新增 `tests/test_dual_vision_and_resampler.py`：嚴格測試（a）不同空間網格（例如 $14\times 14$ SigLIP 與 $16\times 16$ DINOv2）2D 插值對齊正確性；（b）兩顆 Vision Backbone + LLM 訓練 3 步後 SHA256 零變動，僅融合 Projector 更新；（c）Resampler 輸出固定 Token 數且 `<image>` 遮罩 `-100` 對齊零誤差。
   - 以 `KMP_DUPLICATE_LIB_OK=TRUE` 執行 `D:\Program\envs\pytorch\python.exe -m pytest tests/ -v` 確認全部 100% 綠燈，乾淨 `git add` & `git commit`！
