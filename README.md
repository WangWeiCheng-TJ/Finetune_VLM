# Finetune_VLM：凍結DINOv2 + 2層MLP Projector + 凍結LLM的工業瑕疵描述PoC

把預訓練DINOv2的patch特徵經一顆可訓練的2層MLP接進凍結的Qwen2.5-1.5B，在MMAD的DS-MVTec子集上回答缺陷類型、位置與外觀，並用三組診斷器定位卡在哪一段：Norm/Cosine坍縮、Image-Swap敏感度、DINOv2 linear probe上界。

## 21組實測的核心演進

同一份資料(DS-MVTec 1669張、15類、依source image分組；封閉類別run的test 302張)、同一組題目，21個通過`verify_manifest`的GPU run(16組封閉類別、4組Wave 6/6.5 held-out、1組Wave 7原生VLM + LoRA)裡挑出決定方向的步驟：

| 步驟 | run | 改了什麼 | 分類Macro-F1 | 其他讀數 |
| :--- | :--- | :--- | ---: | :--- |
| 起點 | `stitch_dinov2_mlp_qwen` | 2層MLP、256個視覺token、凍結LLM | 0.166 | swap ΔNLL 0.020、ROUGE-L 0.408 |
| 反例 | `stitch_dinov2_resampler_lora` | Resampler沒先對齊就開LLM-LoRA | 0.146 | swap ΔNLL 0.008，LLM不看圖 |
| 換接法 | `stitch_dinov2_resampler` | 64-query Cross-Attention Resampler | 0.328 | swap ΔNLL 0.382、跨圖cosine 0.948 |
| 先對齊 | `stitch_dinov2_resampler_hires518_2stage` | 518px + 兩階段對齊，LLM凍結 | 0.567 | p(good) AUROC 0.986、MCQ 0.831 |
| 冠軍 | `stitch_dinov2_resampler_2stage_lora` | 224px兩階段對齊後才開LLM-LoRA | 0.641 | Acc 0.719、MCQ 0.881、ROUGE-L 0.654 |
| 公平對照 | `baseline_native_vlm_lora` | 原生Qwen2.5-VL-3B，語言端LoRA r8、2 epochs | 0.404 | Acc 0.503、MCQ 0.855、ROUGE-L 0.559 |
| 參考上界 | `baseline_dinov2_linear_probe` | 同一顆凍結DINOv2接ridge probe | 0.765 | 86類、不給類別 |

順序比模組重要：同一顆Resampler，未對齊就開LoRA掉到0.146，先對齊再開到0.641。1.5B拼接冠軍的Macro-F1是0.641，同切分、同樣本、LM loss同樣訓練2 epochs的3B原生Qwen2.5-VL + LoRA是0.404(zero-shot是0.155)；MCQ只差0.026(0.881 vs 0.855)。冠軍在這2 epochs之前另有10 epochs只訓Resampler的Stage 1，原生VLM的視覺端與merger已經預訓練過、全程凍結。全部只有seed 0，冠軍對518px凍結版的paired bootstrap區間約[0.016, 0.128]，0.05左右的差距排不出名次；0.641是十幾種拼接設定在同一個test上挑出的最大值，原生LoRA只有一組設定，兩者之間的0.237也帶著這個選擇偏差。封閉類別上VLM仍輸一層linear。

![stitched vs native](results/all_21_runs_comparison/stitched_vs_native_lora.png)

圖由`scripts/plot_wave_summary.py`產生(`results/`不進repo，圖在本機重畫)。

### 21組總表

由`colab/compare_sessions.py`寫出的`results/all_21_runs_comparison/combined_leaderboard.md`摘錄，依分類Macro-F1排序：

| # | run | 接法 | N(test圖) | 分類Macro-F1 | 分類Acc | 異常判定Acc | MCQ Acc | ROUGE-L |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `baseline_dinov2_linear_probe__bf16` | frozen-feature ridge probe | 302 | 0.765 | 0.811 | - | - | - |
| 2 | `stitch_dinov2_resampler_2stage_lora__bf16` | cross_attn_resampler + 2-stage + LLM-LoRA r8 q_proj/v_proj | 302 | 0.641 | 0.719 | 0.950 | 0.881 | 0.654 |
| 3 | `unseen_logical_dinov2_resampler_hires518_2stage_lora` | cross_attn_resampler + 2-stage + LLM-LoRA r8 q_proj/v_proj | 372 | 0.631 | 0.575 | 0.903 | 0.821 | 0.616 |
| 4 | `stitch_dinov2_resampler_hires518_2stage__bf16` | cross_attn_resampler + 2-stage | 302 | 0.567 | 0.649 | 0.950 | 0.831 | 0.585 |
| 5 | `fewshot3_dinov2_resampler_hires518_2stage_lora` | cross_attn_resampler + 2-stage + LLM-LoRA r8 q_proj/v_proj | 471 | 0.566 | 0.569 | 0.953 | 0.849 | 0.605 |
| 6 | `stitch_dinov2_resampler_2stage__bf16` | cross_attn_resampler + 2-stage | 302 | 0.475 | 0.543 | 0.871 | 0.768 | 0.466 |
| 7 | `unseen_dinov2_resampler_hires518_2stage` | cross_attn_resampler + 2-stage | 513 | 0.443 | 0.359 | 0.943 | 0.767 | 0.439 |
| 8 | `baseline_native_vlm_lora` | native Qwen/Qwen2.5-VL-3B-Instruct + LoRA r8 q_proj/v_proj | 302 | 0.404 | 0.503 | 0.838 | 0.855 | 0.559 |
| 9 | `stitch_dinov2_resampler__bf16` | cross_attn_resampler | 302 | 0.328 | 0.444 | 0.901 | 0.812 | 0.573 |
| 10 | `stitch_dinov2_resampler_hires518_2stage_lora` | cross_attn_resampler + 2-stage + LLM-LoRA r8 q_proj/v_proj | 302 | 0.309 | 0.421 | 0.907 | 0.837 | 0.585 |
| 11 | `unseen_dinov2_resampler_hires518_2stage_lora` | cross_attn_resampler + 2-stage + LLM-LoRA r8 q_proj/v_proj | 513 | 0.257 | 0.228 | 0.828 | 0.771 | 0.484 |
| 12 | `stitch_dual_siglip_dinov2_resampler_2stage__bf16` | cross_attn_resampler + channel_concat_resampler (siglip + dinov2) + 2-stage | 302 | 0.242 | 0.305 | 0.758 | 0.772 | 0.462 |
| 13 | `stitch_dinov2_mlp_normgate__bf16` | mlp2 + rmsnorm_gate | 302 | 0.185 | 0.285 | 0.685 | 0.642 | 0.225 |
| 14 | `stitch_dual_eagle_style_seq__bf16` | mlp2 + sequence_concat_mlp (siglip + dinov2) | 302 | 0.176 | 0.278 | 0.666 | 0.796 | 0.554 |
| 15 | `stitch_dual_siglip_dinov2_concat__bf16` | mlp2 + channel_concat_mlp (siglip + dinov2) | 302 | 0.168 | 0.275 | 0.722 | 0.762 | 0.557 |
| 16 | `stitch_dinov2_pixelshuffle_hires__bf16` | pixel_shuffle_mlp | 302 | 0.168 | 0.278 | 0.666 | 0.768 | 0.544 |
| 17 | `stitch_dinov2_mlp_qwen__bf16` | mlp2 | 302 | 0.166 | 0.228 | 0.699 | 0.670 | 0.408 |
| 18 | `stitch_dinov2_linear_ablation__bf16` | linear | 302 | 0.155 | 0.242 | 0.702 | 0.612 | 0.261 |
| 19 | `baseline_native_vlm_zero__bf16` | native Qwen/Qwen2.5-VL-3B-Instruct | 302 | 0.155 | 0.245 | 0.748 | 0.699 | 0.154 |
| 20 | `stitch_dinov2_resampler_lora__bf16` | cross_attn_resampler + LLM-LoRA r8 q_proj/v_proj | 302 | 0.146 | 0.275 | 0.626 | 0.801 | 0.456 |
| 21 | `sanity_permuted_captions__bf16` | mlp2 + sanity: permuted_captions | 302 | 0.120 | 0.205 | 0.599 | 0.715 | 0.316 |

#3、#5、#7、#11是held-out run：test集是372~513張、classify選項只有已見標籤，Macro-F1不能和302張那組直接比。Wave 3的10組在L4、bf16上跑；Wave 4/5的5組在A100、bf16上跑；`stitch_dinov2_resampler_hires518_2stage_lora`與Wave 6/6.5/7的5組在T4、fp16上跑(後5組的bundle commit `ad26c60`)。

### Wave 6/6.5未見瑕疵漏檢與3-shot導入

門檻只在val正常圖上依10%誤報預算鎖定，test只讀。未見瑕疵漏檢率與test正常圖誤報率(83張正常圖)：

| run | 未見瑕疵 | A：VLM | B：probe | C：kNN | D：A OR C | E：A OR B | D誤報 | E誤報 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unseen_frozen`(凍結LLM) | 256 | 5.1% | 3.5% | 10.9% | 0.4% | 0.8% | 18.1% | 13.3% |
| `unseen_lora`(加LoRA) | 256 | 28.9% | 3.5% | 10.9% | 3.1% | 2.0% | 22.9% | 18.1% |
| `unseen_logical`(6種logical) | 85 | 27.1% | 7.1% | 21.2% | 15.3% | 3.5% | 21.7% | 19.3% |
| `fewshot3`(各3個group進train) | 214 | 0.9% | 0.5% | 11.7% | 0.0% | 0.0% | 25.3% | 22.9% |

LoRA讓VLM在瑕疵圖上過度自信：凍結LLM時A只漏5.1%，開LoRA後漏28.9%(準則1成立，McNemar p=6.7e-7)。logical anomaly上E比D少漏10張(p=0.002)，級聯的另一半改用probe。準則3四個run都不成立，D與E的誤報都超過預算。3-shot導入時probe在新類型上的recall 0.411不低於VLM的0.360，新瑕疵走分類器。逐項數字、溫度校正與5條準則的裁決見`docs/wave6_unseen_protocol.md`的「實測結果(GPU實跑)」。

![unseen escapes](results/all_21_runs_comparison/unseen_escape_summary.png)

### Visual-Grounded Case-RAG多run評測

`scripts/eval_case_rag_suite.py`把`src/engine/case_rag.py`原封不動套到20個有`predictions.jsonl`的run，有`probe_predictions.jsonl`的7個run另跑`visual_grounded`。拒答Precision/Recall/F1只算進到閘門(VLM判成瑕疵)的圖，正類是「VLM標籤 != GT標籤」：

| run | 判錯類型N | 判錯類型拒答(text→visual) | 正確類型命中(text→visual) | 拒答F1(text→visual) |
| :--- | ---: | ---: | ---: | ---: |
| `stitch_dinov2_resampler_2stage_lora__bf16` | 70 | 1.4%→77.1% | 95.0%→79.3% | 0.024→0.720 |
| `stitch_dinov2_resampler_lora__bf16` | 106 | 29.2%→95.3% | 53.1%→37.5% | 0.470→0.914 |
| `stitch_dinov2_resampler_hires518_2stage_lora` | 147 | 8.8%→95.2% | 95.1%→72.1% | 0.278→0.929 |
| `unseen_dinov2_resampler_hires518_2stage` | 300 | 24.3%→74.3% | 74.3%→65.7% | 0.373→0.801 |
| `unseen_dinov2_resampler_hires518_2stage_lora` | 308 | 9.4%→81.2% | 91.4%→81.0% | 0.254→0.888 |
| `unseen_logical_dinov2_resampler_hires518_2stage_lora` | 122 | 1.6%→73.8% | 97.8%→81.5% | 0.031→0.767 |
| `fewshot3_dinov2_resampler_hires518_2stage_lora` | 181 | 1.7%→69.6% | 96.9%→74.2% | 0.050→0.720 |
| `stitch_dinov2_resampler_hires518_2stage__bf16`(無probe) | 91 | 9.9% | 94.9% | 0.211 |
| `baseline_native_vlm_lora`(無probe) | 101 | 13.9% | 84.5% | 0.325 |

純文字閘門的拒答F1在7個有probe的run都不超過0.470，加上視覺衝突檢查後是0.720~0.929；代價是分類正確的瑕疵有8.6~23.0個百分點改送人工複檢。未見瑕疵進到閘門後，純文字閘門只拒答1.4%~23.8%，其餘大多檢索到已見類型的錯誤SOP；visual_grounded拒答52.4%~74.7%。完整表格在`results/all_21_runs_comparison/case_rag_suite.md`，指令見第6節。

## 文件導覽

- 文獻與動機：`docs/literature_review.md`
- 1頁規格(含最簡Baseline、反面證據、Kill Shot)：`docs/research_brief.md`
- 架構、Tensor shape契約與判讀規則：`.staging/design_brief.md`
- Wave 3全量10組結果、三個發現、Wave 4兩階段對齊與Wave 5 LLM-LoRA消融的設計動機：`docs/wave3_results_analysis.md`
- Wave 6未見瑕疵類型的漏檢與解釋測試(事先鎖定的held-out清單、四種判定器、5條裁決準則)與4個held-out run的GPU實測：`docs/wave6_unseen_protocol.md`
- Gemini與Claude三輪對攻(Round 1主張、Round 2逐題重算、Round 3反擊)、產線架構共識與Wave 6.5設計(E = VLM OR probe、val溫度校正、logical未見、3-shot新瑕疵導入)及現有run的校正數字：`docs/tsmc_vlm_debate_report.md`
- 執行總結(21組演進、兩個教訓、Wave 6/6.5/7與產線分工、Wave 6/6.5/7的GPU實測、Case-RAG實跑數字、Wave 8 text_only vs visual_grounded拒答對照、Wave 9多run Case-RAG評測)：`docs/executive_summary_tsmc.md`
- 重現指令：第7節；發佈前檢查：第8節；Wave 11檢測CLI與延遲剖析：第9節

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

`QUICK=True`(預設)只抓4類、每標籤最多6張、訓練1個epoch，約15分鐘跑通；確認沒問題再改`QUICK=False`跑全量。`RUN_STITCHING_SUITE=True`另跑518px pixel shuffle、Resampler與兩種雙視覺串接；`RUN_EXTRAS=True`另跑原生Qwen2.5-VL-3B基線與norm-gate；`RUN_WAVE4=True`另跑3組兩階段對齊(toy preflight也會先跑這3組)；`RUN_WAVE5=True`另跑3組LLM-LoRA(224px與518px兩階段各一組、單階段一組)；`RUN_WAVE6=True`另跑2組未見瑕疵漏檢測試(`WAVE6_SEEDS = [0, 1, 2]`時seed 1、2各開一個session，最後合併判讀準則5)；`RUN_WAVE6_5=True`另跑logical未見與3-shot導入；`RUN_WAVE7=True`另跑原生Qwen2.5-VL-3B + LoRA公平對照組(native_vlm沒有tiny backend，不進toy preflight)。`RUN_BASE=False`跳過前4組(probe、主實驗、Linear消融、permuted sanity)，只跑打開的Wave。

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

Wave 8在這道閘門前加上視覺一致性檢查。VLM判錯類型時caption會跟著錯，文字屬性照樣檢索到錯誤類型的case，純文字閘門擋不住這種自洽的錯誤。`--mode visual_grounded`拿一個不經過VLM文字的凍結視覺讀法跟VLM的預測標籤比對，不一致就回`REFUSED_VISUAL_TEXT_CONFLICT`，附VLM預測與視覺讀法兩邊的證據，不附任何case。視覺讀法預設是run自己的`probe_predictions.jsonl`(train split上擬合的DINOv2 ridge probe，GT必須與`predictions.jsonl`一致)；`--visual-source knn --features <NPZ>`改用同類別歷史case的top-k視覺鄰居多數票。給了`--features`還能加`--min-visual-sim`：查詢圖與預測標籤的歷史case最高cosine低於門檻，就回`INSUFFICIENT_EVIDENCE_MANUAL_REVIEW`。不加這些參數時答案與Wave 7完全相同。

```powershell
D:\Program\envs\pytorch\python.exe -m src.engine.case_rag --run-dir results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16 --out-dir results/case_rag_v2_demo --mode compare
```

`--mode compare`把兩種模式分別寫進`text_only/`與`visual_grounded/`，另寫`case_rag_comparison.json`/`.md`。冠軍run的302張test圖：

| 群組 | N | text_only拒答 | visual_grounded拒答 |
| :--- | ---: | ---: | ---: |
| 瑕疵類型判錯 | 70 | 1.4%(1張) | 77.1%(54張) |
| 正常圖誤報 | 6 | 0%(0張) | 83.3%(5張) |
| 分類正確的瑕疵 | 140 | 5.0%(7張) | 20.7%(29張) |

代價是分類正確的瑕疵多了22張因probe讀錯而送人工複檢。判錯類型剩下的16張，probe與VLM錯成同一個類別，兩個讀法一致時這道閘門一樣擋不住。

Wave 9把同一個閘門套到`results/`底下每個完成的run：

```powershell
D:\Program\envs\pytorch\python.exe scripts/eval_case_rag_suite.py --results-root results --out-dir results/all_21_runs_comparison
```

找出每個帶`predictions.jsonl`與`run_manifest.json`的`<session>/<run>/`；沒通過`verify_manifest`的run整個跳過並列出原因。每個run用`case_rag.run_case_rag`(`eval_loo`、`min_score=0.35`、`top_k=3`)跑`text_only`，manifest有`probe_predictions`的run另跑`visual_grounded`。每種模式報：分類正確的瑕疵命中率(`n_defect_correct_match_rate`)、判錯類型拒答率(`n_defect_wrong_refusal_rate`)、正常圖誤報拒答率、held-out run的未見瑕疵拒答率(`n_unseen_defect_refusal_rate`，held-out清單取自manifest的`data.holdout`並與`unseen_report.json`核對)與檢索到已見類型case的比例，以及拒答Precision/Recall/F1。漏檢的瑕疵不進閘門，另列張數，不算閘門的false negative。`eval_loo`的歷史case也含同一種held-out類型的其他test圖，只有已見類型的歷史候選更少、最高分只降不升，所以未見拒答率是下限。輸出`case_rag_suite.json`、`case_rag_suite.md`與`case_rag_suite/<session>__<run>/`底下各run的報告；`--require`列出的run沒被評到就在寫完輸出後報錯。

## 7. Wave 6/6.5/7/8/9/10重現指令

Wave 6～7的GPU run都從`colab/run_colab_gpu.ipynb`開關，跑完照第4節拉回；Wave 8～10只讀已完成的run，在本機CPU上跑。

```powershell
# Wave 6：RUN_WAVE6=True(WAVE6_SEEDS = [0, 1, 2])，拉回3個seed的session後合併判讀準則5
D:\Program\envs\pytorch\python.exe -m src.engine.unseen_eval aggregate --reports <seed0>/unseen_report.json <seed1>/unseen_report.json <seed2>/unseen_report.json --out rule5.json
# Wave 6.5：RUN_WAVE6_5=True；已完成的stitch run另可只用val重算溫度校正
D:\Program\envs\pytorch\python.exe -m src.engine.unseen_eval calibrate --run-dir results/<session>/<run> --out cal.json
# Wave 7：RUN_WAVE7=True跑原生VLM + LoRA；Case-RAG純文字閘門
D:\Program\envs\pytorch\python.exe -m src.engine.case_rag --run-dir results/<session>/<run> --out-dir results/case_rag_demo
# Wave 8：同一個run的text_only vs visual_grounded對照(需要probe_predictions.jsonl，Wave 5之後的stitch run都有)
D:\Program\envs\pytorch\python.exe -m src.engine.case_rag --run-dir results/<session>/<run> --out-dir results/case_rag_v2_demo --mode compare
# Wave 9：21組總表(第5節)、多run Case-RAG評測、兩張總結圖
D:\Program\envs\pytorch\python.exe colab/compare_sessions.py --sessions results/20261201-071440-full results/20261206-053428-full results/20261206-063945-full results/20261206-140023-hires518-2stage-lora results/20261207-155015-w6_unseen_frozen results/20261207-163347-w6_unseen_lora results/20261207-171835-w6_unseen_logical results/20261207-180548-w6_fewshot3 results/20261207-185142-w7_native_vlm_lora --out-dir results/all_21_runs_comparison
D:\Program\envs\pytorch\python.exe scripts/eval_case_rag_suite.py
D:\Program\envs\pytorch\python.exe scripts/plot_wave_summary.py
# Wave 10：錯誤鑑識與成對McNemar、多seed彙整準則5、離線HTML儀表板
D:\Program\envs\pytorch\python.exe scripts/error_forensics.py
D:\Program\envs\pytorch\python.exe scripts/aggregate_multiseed.py --runs <seed0_run> <seed1_run> <seed2_run> --out-json results/multiseed/rule5.json
D:\Program\envs\pytorch\python.exe scripts/build_dashboard.py
```

`scripts/plot_wave_summary.py`讀`comparison_report.json`與4個held-out run的`unseen_report.json`，寫出兩張200 dpi的英文標籤圖：`stitched_vs_native_lora.png`(1.5B拼接的5步演進、3B原生Qwen2.5-VL的zero-shot與LoRA、DINOv2 probe上界，Macro-F1與異常判定Acc各一格)與`unseen_escape_summary.png`(4個held-out run × A~E五個判定器的未見漏檢率，附Clopper-Pearson 95%區間與每組未見張數N)。

`scripts/error_forensics.py`只讀通過`verify_manifest`的run，逐張圖分兩軸歸類。VLM軸：`correct`、`critical_escape`(瑕疵判成正常)、`false_alarm`(正常判成瑕疵)、`subtype_confusion`(瑕疵類型判錯)。有`probe_predictions.jsonl`的run另分probe軸：`alignment_drop`(probe對、VLM錯)、`vlm_recovery`(probe錯、VLM對)、`vision_blind`(兩邊都錯)。4組head-to-head在同一批302張圖上做exact McNemar，分類與異常判定各一次：冠軍對原生3B + LoRA分類p=8.4e-10(只有冠軍答對90張、只有原生答對25張)、異常判定p=3.1e-7；518px凍結版對原生3B + LoRA分類p=1.6e-5；冠軍對518px凍結版分類p=0.019，異常判定兩邊都是0.950(各自獨對9張，p=1)；兩階段對單階段LoRA分類p=1.6e-33。冠軍的302張裡`alignment_drop`50張、`vlm_recovery`25張、`vision_blind`35張，漏檢9張、誤報6張。輸出`error_forensics.json`與`error_forensics.md`，另含兩邊最常見的10組混淆與15類的分類Acc差。

`scripts/aggregate_multiseed.py`吃同一個held-out config不同seed的run資料夾(`unseen_report.json`加`metrics.json`；沒有`metrics.json`時讀`run_manifest.json`的`metrics`，來源記在輸出裡)，報Macro-F1、異常判定Acc、A~E的未見/已見漏檢率與val溫度校正前後test ECE的平均、樣本標準差、最小與最大值。少於2個seed時準則5回`pending_multi_seed`；2個以上回`decided`，裁決沿用`unseen_eval.aggregate`，另報各判定器「未見減已見漏檢率」的正負號是否每個seed一致，以及E、B、A裡平均未見漏檢最低的那個是否每個seed都最低、領先幅度是否大於seed間差距。目前只有seed 0，準則5仍未裁決。

`scripts/build_dashboard.py`讀`comparison_report.json`、`case_rag_suite.json`、`error_forensics.json`、4個`unseen_report.json`、各run manifest的GPU與dtype，以及`results/all_21_runs_comparison/`的4張PNG，寫出單一檔案`tsmc_vlm_dashboard.html`(約1.5 MB)。CSS、JS、資料與base64圖片全部內嵌，沒有外部`src`/`href`，離線就能開。頁面有KPI卡與硬體/精度標示(L4 bf16 10組、A100 bf16 5組、T4 fp16 6組)、可排序與篩選的21組總表、4個held-out run的A~E漏檢率與95%區間、溫度校正與準則1~5、成對McNemar與失敗分類、Case-RAG兩種模式對照，以及點擊放大的圖庫。

## 8. 發佈前檢查

```powershell
D:\Program\envs\pytorch\python.exe scripts/verify_release.py
```

只讀不寫，印出JSON摘要，全部通過exit 0、否則exit 1。檢查4項：`configs/*.yaml`都通過`load_config`、每個overlay至少能疊上一個config；`README.md`與`docs/*.md`中英之間沒有空格、沒有禁用詞；`src/`與`configs/`沒有寫死本機絕對路徑；`colab/pack_for_colab.py`打包的內容涵蓋所有`src.*`/`colab.*` import與被引用的config，且每個`configs/*.yaml`都能從notebook或`colab_runner.py`跑到。

## 9. Wave 11檢測CLI與延遲剖析

```powershell
# 離線重播：不需GPU與權重，逐張跑完整個決策流程
D:\Program\envs\pytorch\python.exe scripts/inspect_cli.py --replay-run results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16 --case-type conflict --limit 5 --json-out results/inspect_demo/conflict.json
# 即時推論：stitch run的config重建模型，載入projector.pt與lora.pt(先驗SHA256)
D:\Program\envs\pytorch\python.exe scripts/inspect_cli.py --checkpoint results/<session>/<run> --image <IMAGE_PATH>
# 參數量、KV cache與prefill FLOPs(CPU)；--cuda-bench在Colab GPU上另量p50/p95/p99與峰值顯存
D:\Program\envs\pytorch\python.exe scripts/benchmark_latency.py --analytic
```

`scripts/inspect_cli.py`對每張圖輸出一筆`InspectionDecision`：VLM預測標籤、`1-p(good)`、信心(run有val溫度T時用T校正，否則標`uncalibrated_T1`)、probe標籤與margin、E = VLM OR probe的判定，以及Case-RAG狀態。判定規則：兩邊都判瑕疵是`DEFECT_DETECTED`，只有一邊判是`ESCALATE_REVIEW`，都沒判是`PASS_NORMAL`。有`unseen_report.json`的run改用val鎖定的A/B門檻，逐張重算的A_vlm與E旗標必須和`unseen_predictions.jsonl`一致；別的run的report會被拒絕。Case-RAG狀態有4種：`MATCHED`附歷史case ID與已驗證描述當SOP，`REFUSED_VISUAL_TEXT_CONFLICT`，`REFUSED_LOW_SIMILARITY`，VLM判正常時是`SKIPPED_NORMAL`。`--image`用路徑子字串篩選，`--case-type escape`列出GT是瑕疵、cascade卻放行的圖。即時模式沒有probe，只用VLM判定，Case-RAG走`text_only`；權重不在Hugging Face快取時直接報錯並列出缺的checkpoint，加`--allow-download`才會下載。

冠軍run的302張：`DEFECT_DETECTED` 202、`ESCALATE_REVIEW` 24、`PASS_NORMAL` 76；Case-RAG命中128、視覺衝突拒答81、低相似拒答7、判正常不檢索86，與Wave 8的`visual_grounded`報告逐項相同。VLM漏掉的9張瑕疵裡，probe接住7張送複檢，剩2張放行(`cable/poke_insulation/002`、`transistor/damaged_case/002`)。

`scripts/benchmark_latency.py --analytic`寫出`results/all_21_runs_comparison/latency_profile.json`與`.md`。每張圖的文字預算是128個token，KV cache以bf16計；FLOPs是解析式；rel欄位除以冠軍：

| variant | LLM視覺token | 可訓練參數 | KV cache | LLM attention FLOPs | prefill總FLOPs(含視覺塔) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dinov2_mlp2_224` | 256 | 3.5M | 10.50 MiB(2.00x) | 4.00x | 1.94x |
| `dinov2_resampler_224_lora`(冠軍) | 64 | 7.0M | 5.25 MiB | 1.00x | 1.00x |
| `dinov2_resampler_518_2stage` | 64 | 6.0M | 5.25 MiB(1.00x) | 1.00x | 1.46x |
| `native_qwen25_vl_3b_lora@224` | 64 | 1.8M | 6.75 MiB(1.29x) | 1.71x | 2.53x |
| `native_qwen25_vl_3b_lora@518`(504px) | 324 | 1.8M | 15.89 MiB(3.03x) | 9.50x | 7.68x |
| `native_qwen25_vl_3b_lora@run_config`(448px) | 256 | 1.8M | 13.50 MiB(2.57x) | 6.86x | 6.32x |

518px的Resampler把LLM端成本壓回和224px相同，多出的成本全在DINOv2(1374個token)。Wave 7實際用的是`min_pixels = max_pixels = 448 x 448`那一列。總參數由各checkpoint的config算出，與HF模組逐一數出的值相同：DINOv2 86.6M、Qwen2.5-1.5B 1,543.7M、Qwen2.5-VL-3B 3,754.6M。projector與LoRA參數另和3個stitch run的manifest核對。整個run的實測時間取自manifest的`finished_at - started_at`，含訓練與評估，各run的GPU也不同(L4、A100、T4)，只能當成本紀錄，不能當單張延遲比較。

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
| `configs/stitch_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 5：與`stitch_dinov2_resampler_hires518_2stage.yaml`只差`llm.lora` |
| `configs/unseen_dinov2_resampler_hires518_2stage.yaml` | Wave 6：518px兩階段Resampler(凍結LLM) + `split.holdout_defects`(每類抽1種瑕疵只放test) + `unseen_eval` |
| `configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 6：同上加LLM-LoRA，看LoRA的高信心會不會變成未見瑕疵上的漏檢 |
| `configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 6.5：同上，held-out改成`mode: explicit`的6種logical anomaly(`cable_swap`、`missing_cable`、`missing_wire`、兩種`faulty_imprint`、`misplaced`) |
| `configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml` | Wave 6.5：與Wave 6 LoRA版只差`train_k_shot: 3`，14種held-out類型各3個group進train、0個進val，其餘進test |
| `configs/overlays/*.yaml` | 計畫中的變體(`quick_subset`、`bf16`、`toy_tiny`、Wave 6的`toy_unseen`、`toy_unseen_explicit`與`seed1`/`seed2`)；run名稱帶overlay後綴，改動列進`deviations` |

## 規則

- 影響結果的參數全在`configs/*.yaml`，`src/config.py`不補預設值，缺欄位、多欄位、型別錯都直接報錯。唯一例外是fp16 run的GradScaler起始scale(見Wave 12)，實際用的值寫進每個run的metrics。
- 只有`projector.*`可訓練；DINOv2與LLM的每個tensor在訓練前後做SHA256比對，任一位元改變就讓run失敗。
- LLM-LoRA run(`llm.lora`，選用欄位，出現時5個子欄位都必填)：`src/models/lora.py`只包`target_modules`列出的`nn.Linear`，名字對不到任何層就報錯。`lora_B`初始為0，step 0與凍結LLM輸出完全相同；可訓練的只有`projector.*`與`lora_A`/`lora_B`，兩個參數組各用`train.lr`與`llm.lora.lr`。凍結稽核排除LoRA矩陣、保留所有base LLM權重；LoRA另存`lora.pt`並列入manifest artifact。搭配`align`時Stage 1的LoRA凍結且不進optimizer，結束時SHA256必須沒變。
- 兩階段run(`align` section)：Stage 1只跑凍結視覺塔與Projector(LLM decoder被hook擋住，一旦呼叫就報錯)，用caption在凍結詞表上的平均embedding做InfoNCE、加一個只在Stage 1存在的86類分類頭；Stage 2從Stage 1的Projector接著跑原本的LM loss，另加`align.stage2`的防坍縮項。凍結稽核從Stage 1開始前比到Stage 2結束後，`verify_manifest`會檢查這個範圍與3個Stage 1 artifact。
- 未見瑕疵run(`split.holdout_defects`，選用欄位，不加或null就是原本的切分)：抽中的瑕疵類型所有影像只進test，`holdout_defect_split`先確認沒有merged group跨到已見與未見兩邊，切完再對train/val各assert一次零外洩；`run_manifest.json`的`data.holdout`與`counts.holdout_*`記錄抽中清單與各split預期/實際張數。classify題的選項與Stage 1分類頭都只有已見標籤。四種判定器(A：VLM 1-p(good)、B：ridge probe margin、C：kNN-to-normal最大patch距離、D：A OR C)只在val正常圖上依`unseen_eval.fpr_budget`鎖門檻，test只讀；結果寫進`unseen_report.json`與`unseen_predictions.jsonl`，兩者都列入artifact，`verify_manifest`缺任一個就報錯。3個seed的準則5用`python -m src.engine.unseen_eval aggregate --reports ... --out rule5.json`合併。
- Wave 6.5：held-out run另報E(A OR B)與D vs E的exact McNemar(未見、已見各一次)，不改5條事先鎖定的準則。`unseen_eval.calibration`只用val classify題的字母log-prob擬合單一溫度T(範圍`[t_min, t_max]`，val NLL對1/T是凸函數)，凍結後套到test當`A_cal`，報ECE(10 bins)、p≥0.9預測數與答對率、AUROC與val鎖門檻下的漏檢率前後對比。每個有classify題的stitch run都寫`val_classify_logprobs.jsonl`(held-out run缺這個artifact，`verify_manifest`就報錯)；已完成的run用`python -m src.engine.unseen_eval calibrate --run-dir <RUN> --out cal.json`重算，沒有val log-prob的舊run只報test的T=1數字。`split.holdout_defects.train_k_shot`(選用，null = 0-shot)讓每種held-out類型k個group進train，新類型同時進classify選項與Stage 1分類頭，`unseen_report.json`的`fewshot`記錄VLM與probe在新類型上的Macro-F1、recall與成對McNemar。
- 原生VLM + LoRA run(`native_vlm.lora`，選用欄位，結構與`llm.lora`相同，出現時必須有`train` section且`train.lr`等於`native_vlm.lora.lr`)：`src/engine/native_trainer.py`只對`model.language_model`注入LoRA，可訓練的只有`lora_A`/`lora_B`；vision tower、merger與base LLM的每個tensor在注入後、模型選擇後各做一次SHA256比對。prompt與評估時`NativeVLMScorer`用的完全相同，loss只算答案那一段。`verify_manifest`要求`lora.pt`、`train_steps.jsonl`、`val_classify_logprobs.jsonl`，以及LoRA矩陣確實被訓練更新。
- Wave 12(數值穩定，依`.staging/wave10_review/codebase_fp16_and_engineering_audit.md`的P1、P4~P8)：fp16 run的`GradScaler`起始scale從torch預設的2^16改成`FP16_SCALER_DEFAULT`的4096(growth interval維持2000)，可用選用欄位`train.fp16_scaler`覆寫，bf16/fp32下不起作用；實際設定寫進metrics的`train.grad_scaler`，每個step另記`loss_scale`，LoRA run再分記`grad_norm_projector`與`grad_norm_lora`。classify/MCQ的字母讀出改用fp32跑output head(`fp32_head_logits`)，bf16 head的0.125量化格不會再把兩個選項壓成同分；metrics另報`n_logit_ties`，平手仍判給最前面的字母。`mcnemar_exact`改在log space加總，b + c ≥ 1024不再`OverflowError`。`run.deterministic`(選用，不加就是false)打開`torch.use_deterministic_algorithms`。Colab的`--resume`只沿用commit相同的已完成run。兩個新欄位都不在既有YAML裡，所有config的`config_sha256`不變；但同一份fp16 config在Wave 12之後重跑，起始scale與字母讀出精度都和舊run不同，跨commit比較要看manifest的`git.commit`。
- 卡住的run整個跳過並在`colab_session.json`記原因；不在run內跳樣本，也不用try/except吞錯。實際處理樣本數與預期不符就assert失敗。
