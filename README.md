# Finetune_VLM：凍結DINOv2 + 2層MLP Projector + 凍結LLM的工業瑕疵描述PoC

把預訓練DINOv2的patch特徵經一顆可訓練的2層MLP接進凍結的Qwen2.5-1.5B，在MMAD的DS-MVTec子集上回答缺陷類型、位置與外觀，並用三組診斷器定位卡在哪一段：Norm/Cosine坍縮、Image-Swap敏感度、DINOv2 linear probe上界。

- 文獻與動機：`docs/literature_review.md`
- 1頁規格(含最簡Baseline、反面證據、Kill Shot)：`docs/research_brief.md`
- 架構、Tensor shape契約與判讀規則：`.staging/design_brief.md`
- Wave 3全量10組結果、三個發現、Wave 4兩階段對齊與Wave 5 LLM-LoRA消融的設計動機：`docs/wave3_results_analysis.md`
- Wave 6未見瑕疵類型的漏檢與解釋測試(事先鎖定的held-out清單、四種判定器、5條裁決準則)：`docs/wave6_unseen_protocol.md`
- Gemini與Claude三輪對攻(Round 1主張、Round 2逐題重算、Round 3反擊)、產線架構共識與Wave 6.5設計(E = VLM OR probe、val溫度校正、logical未見、3-shot新瑕疵導入)及現有run的校正數字：`docs/tsmc_vlm_debate_report.md`
- 2頁執行總結(16組演進、兩個教訓、Wave 6/6.5/7與產線分工、Case-RAG實跑數字)：`docs/executive_summary_tsmc.md`

## 1. 本地跑測試

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
D:\Program\envs\pytorch\python.exe -m pytest tests/ -v
```

全部在CPU上用tiny random模型與合成MMAD fixture跑完，約11分鐘，不下載任何權重。任何warning都算失敗(`pytest.ini`)。

## 2. 打包上傳

```powershell
git status   # 必須乾淨，pack_for_colab.py會拒絕dirty tree
D:\Program\envs\pytorch\python.exe colab/pack_for_colab.py --out-dir dist --drive-dir "G:/My Drive/finetune_vlm/bundles"
```

zip內含`src/`、`configs/`、`colab/`、`requirements.txt`與`bundle_manifest.json`(git commit、每個檔案的SHA256)。沒裝Google Drive for Desktop就手動把zip傳到`MyDrive/finetune_vlm/bundles/`。

## 3. Colab執行

上傳`colab/run_colab_gpu.ipynb`，runtime選GPU，Run all：

1. 偵測GPU：T4用config預設的fp16 + SDPA；compute capability≥8.0(L4/A100)自動加`configs/overlays/bf16.yaml`。
2. 掛載Drive、解壓最新bundle、逐檔驗SHA256、安裝`requirements.txt`。
3. Toy preflight約1分鐘，失敗就停。
4. 下載MMAD的DS-MVTec(釘HF commit、比對SHA256)快取到`MyDrive/finetune_vlm/data`，再複製到本機SSD。
5. 依序跑linear probe上界、主實驗、1層Linear消融、permuted sanity，每組一個subprocess。
6. 顯示`session_summary.md`與各run的批次異常摘要。
7. 畫圖：訓練曲線與val NLL、Probe/Linear/MLP/Permuted對照、norm比與跨圖cosine分佈、swap ΔNLL，以及DINOv2 patch heatmap(patch norm、CLS attention、kNN-to-normal距離疊GT mask)；每張圖標實際樣本數N。接著跑`colab/compare_sessions.py`寫出`<session>/comparison/`。
8. 整個session(含圖)壓成`runs/<session>.zip`存回Drive。

`QUICK=True`(預設)只抓4類、每標籤最多6張、訓練1個epoch，約15分鐘跑通；確認沒問題再改`QUICK=False`跑全量。`RUN_STITCHING_SUITE=True`另跑518px pixel shuffle、Resampler與兩種雙視覺串接；`RUN_EXTRAS=True`另跑原生Qwen2.5-VL-3B基線與norm-gate；`RUN_WAVE4=True`另跑3組兩階段對齊(toy preflight也會先跑這3組)；`RUN_WAVE5=True`另跑2組LLM-LoRA；`RUN_WAVE6=True`另跑2組未見瑕疵漏檢測試(`WAVE6_SEEDS = [0, 1, 2]`時seed 1、2各開一個session，最後合併判讀準則5)；`RUN_WAVE6_5=True`另跑logical未見與3-shot導入；`RUN_WAVE7=True`另跑原生Qwen2.5-VL-3B + LoRA公平對照組(native_vlm沒有tiny backend，不進toy preflight)。`RUN_BASE=False`跳過前4組(probe、主實驗、Linear消融、permuted sanity)，只跑打開的Wave。

## 4. 拉回與報告

```powershell
D:\Program\envs\pytorch\python.exe colab/pull_from_colab.py --src "G:/My Drive/finetune_vlm/runs/<session>.zip" --dest results
```

逐run重驗`run_manifest.json`(狀態、樣本數expected=actual、artifact SHA256、雙端凍結稽核)，寫出`results/<session>/results_summary.md`；任何一項不符就exit 1並列出問題。本地重畫圖表：

```powershell
D:\Program\envs\pytorch\python.exe colab/plot_diagnostics.py session --session-dir results/<session>
```

## 5. 跨session比較與錯誤案例

```powershell
D:\Program\envs\pytorch\python.exe colab/compare_sessions.py --sessions results/20261201-071440-full results/<wave5_session> --out-dir results/comparison
```

只讀`completed`且通過`verify_manifest`的run，其餘列在排除清單並附原因。輸出：

| 檔案 | 內容 |
| :--- | :--- |
| `combined_leaderboard.md` | 跨session總排行(依分類Macro-F1)：接法、視覺token數、分類F1/Acc、異常判定Acc、MCQ Acc、BLEU-4、ROUGE-L、norm比、跨圖cosine、swap ΔNLL、verdict |
| `per_category_f1_heatmap.png` | 15個MVTec類別 × 各run的分類Macro-F1，欄標每類test張數N；有`probe_predictions.jsonl`的run另加probe列 |
| `macro_f1_vs_swap_dnll.png` | 橫軸diff-label swap ΔNLL、縱軸分類Macro-F1，每個stitch run一點 |
| `error_cases.md` | (a)對照組答對、主實驗(`--main-run`，預設`stitch_dinov2_mlp_qwen`)答錯的樣本，附GT label、GT caption與兩者輸出；(b)最強stitch模型答錯、DINOv2 probe答對的Top-10 |
| `comparison_report.json` | 以上所有數字、排除的run與notice |

`predictions.jsonl`的分類題只存選項字母，工具用run的split seed重建選項順序換回label，並核對每題GT字母與整體Macro-F1都和紀錄一致。Wave 5之前的session沒有逐張probe預測，(b)會明寫「未記錄」，改列最強模型最有把握的錯誤。

## 6. Case-RAG拒答閘門

```powershell
D:\Program\envs\pytorch\python.exe -m src.engine.case_rag --run-dir results/<session>/<run> --out-dir results/case_rag_demo --min-score 0.35
```

讀一個通過`verify_manifest`的run：classify題給預測標籤與信心(選項字母機率)，caption題給受控詞表內的位置詞與型態詞，對同類別的歷史瑕疵case檢索。判正常就不檢索；最高分低於`--min-score`或同類別沒有case，就回`INSUFFICIENT_EVIDENCE_MANUAL_REVIEW`且不附任何case。預設`--bank-source eval_loo`用eval split自己的GT caption當歷史紀錄並排除自己；有原始資料時改`--bank-source train_split --data-dir <DIR> --local-mirror <MIRROR>`，只用train split。輸出`case_rag_report.json`(來源SHA256、參數、各群組命中率與拒答率、逐張結果)與`case_rag_report.md`。

## Config與overlay

| 檔案 | 內容 |
| :--- | :--- |
| `configs/stitch_dinov2_mlp_qwen.yaml` | 主實驗：DINOv2-with-registers-base(224px，256個patch token) + 2層MLP + Qwen2.5-1.5B-Instruct |
| `configs/stitch_dinov2_linear_ablation.yaml` | 只把Projector換成1層Linear |
| `configs/sanity_permuted_captions.yaml` | 只打亂train的圖文配對，預期swap ΔNLL≈0、分類掉到多數類 |
| `configs/baseline_dinov2_linear_probe.yaml` | 同一顆凍結DINOv2的closed-form ridge probe與kNN caption檢索 |
| `configs/baseline_native_vlm_zero.yaml` | 不訓練的Qwen2.5-VL-3B-Instruct |
| `configs/baseline_native_vlm_lora.yaml` | Wave 7：同一顆Qwen2.5-VL-3B，語言端`q_proj`/`v_proj`加LoRA(r=8、alpha=16、LR 1e-4)，與stitch run同切分、同樣本、2 epochs、有效batch 16 |
| `configs/stitch_dinov2_pixelshuffle_hires.yaml` | 518px + 2×2 pixel shuffle(1369→361個token) |
| `configs/stitch_dinov2_mlp_normgate.yaml` | Projector輸出RMSNorm + 可學習gate，初值對齊LLM詞表RMS |
| `configs/stitch_dinov2_resampler.yaml` | 64-query Cross-Attention Resampler + 2D sin-cos位置(256→64個token) |
| `configs/stitch_dual_siglip_dinov2_concat.yaml` | SigLIP 14×14插值到16×16，與DINOv2沿channel串接後接2層MLP |
| `configs/stitch_dual_eagle_style_seq.yaml` | SigLIP與DINOv2各接一顆MLP，沿序列串接(196 + 256個token) |
| `configs/stitch_dinov2_resampler_2stage.yaml` | Wave 4：Resampler + 兩階段對齊(`align` section)，其餘與`stitch_dinov2_resampler.yaml`相同 |
| `configs/stitch_dinov2_resampler_hires518_2stage.yaml` | Wave 4：518px(37×37個patch) → 64-token Resampler + 兩階段對齊 |
| `configs/stitch_dual_siglip_dinov2_resampler_2stage.yaml` | Wave 4：SigLIP + DINOv2沿channel串接成`[B, 256, 1536]` → 64-token Resampler + 兩階段對齊 |
| `configs/stitch_dinov2_resampler_lora.yaml` | Wave 5：Resampler + LLM-LoRA(`q_proj`/`v_proj`，r=8、alpha=16、LR 1e-4)，其餘與`stitch_dinov2_resampler.yaml`相同 |
| `configs/stitch_dinov2_resampler_2stage_lora.yaml` | Wave 5：兩階段Resampler + LLM-LoRA，Stage 1只訓Resampler，Stage 2才一起訓LoRA |
| `configs/unseen_dinov2_resampler_hires518_2stage.yaml` | Wave 6：518px兩階段Resampler(凍結LLM) + `split.holdout_defects`(每類抽1種瑕疵只放test) + `unseen_eval` |
| `configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 6：同上加LLM-LoRA，看LoRA的高信心會不會變成未見瑕疵上的漏檢 |
| `configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 6.5：同上，held-out改成`mode: explicit`的6種logical anomaly(`cable_swap`、`missing_cable`、`missing_wire`、兩種`faulty_imprint`、`misplaced`) |
| `configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 6.5：與Wave 6 LoRA版只差`train_k_shot: 3`，14種held-out類型各3個group進train、0個進val，其餘進test |
| `configs/overlays/*.yaml` | 計畫中的變體(`quick_subset`、`bf16`、`toy_tiny`、Wave 6的`toy_unseen`、`toy_unseen_explicit`與`seed1`/`seed2`)；run名稱帶overlay後綴，改動列進`deviations` |

## 規則

- 影響結果的參數全在`configs/*.yaml`，`src/config.py`不補預設值，缺欄位、多欄位、型別錯都直接報錯。
- 只有`projector.*`可訓練；DINOv2與LLM的每個tensor在訓練前後做SHA256比對，任一位元改變就讓run失敗。
- LLM-LoRA run(`llm.lora`，選用欄位，出現時5個子欄位都必填)：`src/models/lora.py`只包`target_modules`列出的`nn.Linear`，名字對不到任何層就報錯。`lora_B`初始為0，step 0與凍結LLM輸出完全相同；可訓練的只有`projector.*`與`lora_A`/`lora_B`，兩個參數組各用`train.lr`與`llm.lora.lr`。凍結稽核排除LoRA矩陣、保留所有base LLM權重；LoRA另存`lora.pt`並列入manifest artifact。搭配`align`時Stage 1的LoRA凍結且不進optimizer，結束時SHA256必須沒變。
- 兩階段run(`align` section)：Stage 1只跑凍結視覺塔與Projector(LLM decoder被hook擋住，一旦呼叫就報錯)，用caption在凍結詞表上的平均embedding做InfoNCE、加一個只在Stage 1存在的86類分類頭；Stage 2從Stage 1的Projector接著跑原本的LM loss，另加`align.stage2`的防坍縮項。凍結稽核從Stage 1開始前比到Stage 2結束後，`verify_manifest`會檢查這個範圍與3個Stage 1 artifact。
- 未見瑕疵run(`split.holdout_defects`，選用欄位，不加或null就是原本的切分)：抽中的瑕疵類型所有影像只進test，`holdout_defect_split`先確認沒有merged group跨到已見與未見兩邊，切完再對train/val各assert一次零外洩；`run_manifest.json`的`data.holdout`與`counts.holdout_*`記錄抽中清單與各split預期/實際張數。classify題的選項與Stage 1分類頭都只有已見標籤。四種判定器(A：VLM 1-p(good)、B：ridge probe margin、C：kNN-to-normal最大patch距離、D：A OR C)只在val正常圖上依`unseen_eval.fpr_budget`鎖門檻，test只讀；結果寫進`unseen_report.json`與`unseen_predictions.jsonl`，兩者都列入artifact，`verify_manifest`缺任一個就報錯。3個seed的準則5用`python -m src.engine.unseen_eval aggregate --reports ... --out rule5.json`合併。
- Wave 6.5：held-out run另報E(A OR B)與D vs E的exact McNemar(未見、已見各一次)，不改5條事先鎖定的準則。`unseen_eval.calibration`只用val classify題的字母log-prob擬合單一溫度T(範圍`[t_min, t_max]`，val NLL對1/T是凸函數)，凍結後套到test當`A_cal`，報ECE(10 bins)、p≥0.9預測數與答對率、AUROC與val鎖門檻下的漏檢率前後對比。每個有classify題的stitch run都寫`val_classify_logprobs.jsonl`(held-out run缺這個artifact，`verify_manifest`就報錯)；已完成的run用`python -m src.engine.unseen_eval calibrate --run-dir <RUN> --out cal.json`重算，沒有val log-prob的舊run只報test的T=1數字。`split.holdout_defects.train_k_shot`(選用，null = 0-shot)讓每種held-out類型k個group進train，新類型同時進classify選項與Stage 1分類頭，`unseen_report.json`的`fewshot`記錄VLM與probe在新類型上的Macro-F1、recall與成對McNemar。
- 原生VLM + LoRA run(`native_vlm.lora`，選用欄位，結構與`llm.lora`相同，出現時必須有`train` section且`train.lr`等於`native_vlm.lora.lr`)：`src/engine/native_trainer.py`只對`model.language_model`注入LoRA，可訓練的只有`lora_A`/`lora_B`；vision tower、merger與base LLM的每個tensor在注入後、模型選擇後各做一次SHA256比對。prompt與評估時`NativeVLMScorer`用的完全相同，loss只算答案那一段。`verify_manifest`要求`lora.pt`、`train_steps.jsonl`、`val_classify_logprobs.jsonl`，以及LoRA矩陣確實被訓練更新。
- 卡住的run整個跳過並在`colab_session.json`記原因；不在run內跳樣本，也不用try/except吞錯。實際處理樣本數與預期不符就assert失敗。
