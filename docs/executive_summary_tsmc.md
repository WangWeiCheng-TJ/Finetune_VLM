# 執行總結：凍結DINOv2接LLM的瑕疵檢測與解釋PoC

## 1. 問題

同一顆凍結DINOv2，接一層linear就能在DS-MVTec的86個標籤上拿到Macro-F1 0.765；接進凍結的Qwen2.5-1.5B之後只剩0.166。特徵明明在，掉在接法上。

資料是MMAD的DS-MVTec子集：1669張圖、15個類別，依source image分組切成train 1065、val 302、test 302張。每張圖有三種題目：caption、classify(只列該類別的2~9個選項)與MMAD的MCQ。每個run都寫`run_manifest.json`(config、git commit、artifact SHA256、樣本數expected=actual、凍結稽核)，下面的數字全部來自通過`verify_manifest`的run。

## 2. 16組實測的演進

| 階段 | run | 接法(視覺token) | Macro-F1 | 讀數 |
| :--- | :--- | :--- | ---: | :--- |
| Wave 3上界 | `baseline_dinov2_linear_probe` | 凍結特徵ridge probe，86類不給類別 | 0.765 | Acc 0.811 |
| Wave 3 | `stitch_dinov2_mlp_qwen` | 2層MLP(256) | 0.166 | norm比102、swap ΔNLL 0.020 |
| Wave 3 | `stitch_dinov2_linear_ablation` | 1層Linear(256) | 0.155 | |
| Wave 3 | `sanity_permuted_captions` | 打亂圖文配對 | 0.120 | ΔNLL −0.002，診斷器有效 |
| Wave 3 | `baseline_native_vlm_zero` | 原生Qwen2.5-VL-3B，不訓練 | 0.155 | BLEU-4 0.007 |
| Wave 3 | `stitch_dinov2_mlp_normgate` | MLP + RMSNorm gate(256) | 0.185 | norm比1.1，但跨圖cosine 0.964坍縮 |
| Wave 3 | `stitch_dinov2_pixelshuffle_hires` | 518px pixel shuffle(361) | 0.168 | 跨圖cosine 0.921 |
| Wave 3 | `stitch_dual_siglip_dinov2_concat` | SigLIP + DINOv2 channel串接(256) | 0.168 | |
| Wave 3 | `stitch_dual_eagle_style_seq` | SigLIP + DINOv2序列串接(452) | 0.176 | |
| Wave 3 | `stitch_dinov2_resampler` | Cross-Attention Resampler(64) | 0.328 | ΔNLL 0.382，cosine 0.948 |
| Wave 4 | `stitch_dinov2_resampler_2stage` | 先做視覺端InfoNCE + 分類對齊 | 0.475 | AUROC 0.962 |
| Wave 4 | `stitch_dual_siglip_dinov2_resampler_2stage` | 雙視覺 + 兩階段 | 0.242 | 誤報62/83 |
| Wave 4 | `stitch_dinov2_resampler_hires518_2stage` | 518px + 兩階段，凍結LLM | 0.567 | p(good) AUROC 0.986 |
| Wave 5 | `stitch_dinov2_resampler_lora` | 單階段直接開LLM-LoRA | 0.146 | ΔNLL 0.008，模型不看圖 |
| Wave 5 | `stitch_dinov2_resampler_2stage_lora` | 兩階段 + LLM-LoRA | 0.641 | Acc 0.719、MCQ 0.881、cosine 0.193 |
| Wave 5 | `stitch_dinov2_resampler_hires518_2stage_lora` | 518px + 兩階段 + LoRA | 0.309 | 換到518px後LoRA反而掉 |

Wave 3的10組在同一個session跑完(L4、bf16)，Wave 4的3組與Wave 5的3組分在後續3個session。全部只有seed 0，每個標籤在test裡中位數只有3張；冠軍對518px凍結版的paired bootstrap區間約[0.016, 0.128]，0.05左右的差距在這個test集上排不出名次。0.641的VLM有給類別，0.765的probe沒給，封閉類別上VLM仍輸一層linear。

## 3. 兩個教訓

**未對齊不可開LoRA。** 同一顆64-token Resampler，單階段直接開LLM-LoRA掉到0.146，swap ΔNLL只剩0.008：LLM學會從題目文字猜答案，MCQ的Description子題反而上升。先在視覺端把Resampler對齊到caption embedding與類別，再開LoRA，才到0.641、跨圖cosine從0.948降到0.193。順序比模組重要。518px版的LoRA掉到0.309，說明這個增益在一個seed下並不穩定。

**漏檢靠異質級聯與val鎖門檻，不靠Macro-F1冠軍。** 冠軍VLM漏9/219張瑕疵，probe漏12/219，只重疊2張，兩者OR剩2/219。以1−p(good)當異常分數排序，518px凍結LLM的AUROC 0.986，漏檢壓到≤1張時誤報24.1%；LoRA冠軍0.966，同條件誤報45.8%，p≥0.9的高信心預測從115題變成169題。OR規則是看完test才挑的，只能當假設；Wave 6把門檻改成只在val正常圖上依誤報預算鎖定，test只讀。

## 4. Wave 6/6.5/7與產線分工

| 產線層 | 誰負責 | 本repo對應 | 狀態 |
| :--- | :--- | :--- | :--- |
| Inline偵測 | 對位差分 + 小型CNN/Swin | 不在範圍內 | - |
| 已知類別ADC | 監督式分類器 | DINOv2 probe 0.765 | 已量測 |
| 複檢站攔截 | 凍結視覺閘門OR VLM，門檻在val鎖 | Wave 6 `unseen_eval`判定器A~E、5條事先鎖定的裁決準則 | 程式與測試完成，GPU run待跑 |
| 信心顯示 | val溫度校正 | Wave 6.5 `calibrate_temperature` | 已在現有run重算(`docs/tsmc_vlm_debate_report.md`第3.2節) |
| 新瑕疵導入 | 3-shot比VLM與probe | Wave 6.5 `fewshot3_*` | GPU run待跑 |
| VLM輸出 | 受控詞表的位置與型態屬性 | Wave 7 `case_rag.extract_structured_attributes` | 完成 |
| 根因 | 歷史case檢索，查無證據就拒答 | Wave 7 `case_rag.HistoricalCaseBank.query_with_refusal` | 完成，見第5節 |
| 根因的視覺佐證 | 凍結視覺讀法與VLM不一致就拒答 | Wave 8 `query_with_refusal(visual_consensus_label=..., min_visual_sim=...)` | 完成，見第6節 |
| 公平對照 | 原生VLM + LoRA | Wave 7 `configs/baseline_native_vlm_lora.yaml` | 程式與stub測試完成，GPU run待跑 |

**Case-RAG的規則。** VLM只填固定schema：`predicted_label`、`is_anomalous`、`confidence`，以及caption裡出現在`eval.keywords`詞表內的位置詞與型態詞，詞表外的字不會變成屬性。檢索只看同類別的歷史瑕疵case，分數是「標籤一致、位置詞Jaccard、型態詞Jaccard、(選用)視覺cosine」的平均。判正常就不檢索；最高分低於0.35或同類別沒有case，就回`INSUFFICIENT_EVIDENCE_MANUAL_REVIEW`，`retrieved_cases`一律為空。模組自己不產生任何根因文字，唯一的解釋是檢索到的歷史case的`verified_caption`，附case ID。

**原生VLM + LoRA。** Round 2指出的缺口：zero-shot的Qwen2.5-VL-3B(0.155)沒看過任何一張訓練圖，拿它對照訓練過的拼接模型不公平。`baseline_native_vlm_lora.yaml`與zero-shot版只差`native_vlm.lora`與`train`：同一個切分、同一組樣本與prompt、2 epochs、有效batch 16、val NLL選epoch，只在語言端`q_proj`/`v_proj`加r=8的LoRA。vision tower、merger與base LLM全部凍結，訓練前後逐tensor做SHA256比對，`verify_manifest`另外要求`lora.pt`、`train_steps.jsonl`與LoRA確實有被更新。

## 5. Case-RAG在冠軍run上的實跑

`python -m src.engine.case_rag --run-dir results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16 --out-dir results/case_rag_demo`，302張test圖零報錯。這台機器上沒有原始資料集，歷史case用`eval_loo`：test自己的219張瑕疵圖GT caption當歷史紀錄，查詢時排除自己。

| 群組 | N | 命中 | 拒答 | top-1 case標籤=GT |
| :--- | ---: | ---: | ---: | ---: |
| 分類正確的瑕疵 | 140 | 95.0% | 5.0% | 93.2% |
| 瑕疵類型判錯 | 70 | 98.6% | 1.4% | 2.9% |
| 正常圖誤報 | 6 | 100% | 0% | - |
| 漏檢(判成good) | 9 | 閘門看不到 | | |

分類正確時，95%能拿到同類型的歷史case當佐證。判錯類型的70張只有1張被拒答：VLM的caption和它的錯誤標籤是一起錯的，69張命中的案例裡有61張的top-1 case正是那個錯誤類型。這個閘門擋得住「查無證據」，擋不住「自洽的錯誤」。判斷對錯仍要靠第4節的異質級聯，Case-RAG只負責讓根因有出處。

DS-MVTec的caption是模板句，同一類瑕疵的用詞幾乎一樣，`eval_loo`的命中率會偏高；晶圓廠的歷史case還要加wafer map pattern、製程層與機台commonality當key。「分類器與VLM不一致就拒答」在Wave 8做了(第6節)；把`label`權重設為0、只用描述檢索，以及權重與`min_score`在val上鎖定後才看test，仍待做。這一版的0.35與等權重沒有在test上調過。

## 6. Wave 8：text_only vs visual_grounded拒答對照

第5節的盲點是文字自圓其說：VLM判錯時caption一起錯，檢索到的正是錯誤類型的case。Wave 8在檢索前加一道不讀VLM文字的檢查：同一張圖的DINOv2 ridge probe標籤(train split上擬合，`probe_predictions.jsonl`)與VLM的`predicted_label`不同，就回`REFUSED_VISUAL_TEXT_CONFLICT`，附兩邊的讀法與VLM抽出的屬性，不附任何case。另一種讀法是同類別歷史case的top-k視覺鄰居多數票，加上「查詢圖與預測標籤的歷史case最高cosine低於`min_visual_sim`就拒答」；這兩項需要逐張的DINOv2特徵，現有run沒存，這次只跑probe版。

`python -m src.engine.case_rag --run-dir results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16 --out-dir results/case_rag_v2_demo --mode compare`，同樣302張test圖、同一個`eval_loo` case bank與`min_score=0.35`：

| 群組 | N | text_only命中 | text_only拒答 | visual_grounded命中 | visual_grounded拒答 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 分類正確的瑕疵 | 140 | 95.0% | 5.0% | 79.3% | 20.7% |
| 瑕疵類型判錯 | 70 | 98.6% | 1.4% | 22.9% | 77.1% |
| 正常圖誤報 | 6 | 100% | 0% | 16.7% | 83.3% |
| 漏檢(判成good) | 9 | 閘門看不到 | | 閘門看不到 | |

判錯類型的拒答從1張升到54張，誤報從0張升到5張，全部是視覺衝突。代價在分類正確那一列：probe讀錯的22張也被送去人工複檢，命中率從95.0%掉到79.3%。判錯類型還有16張放行，那16張probe與VLM錯成同一個類別，放行後的top-1 case沒有一張是GT類型；兩個讀法一起錯時這道閘門沒有用。

這道檢查沒有可調的門檻，probe只用train split擬合，test只讀，所以上面的數字沒有在test上挑過。漏檢的9張裡probe有7張讀成瑕疵，但VLM判正常的圖不進閘門，這7張要靠第4節的E = VLM OR probe去攔。

## 7. 待跑與限制

- Wave 6、6.5、7的GPU run都還沒跑；`colab/run_colab_gpu.ipynb`的`RUN_WAVE6`、`RUN_WAVE6_5`、`RUN_WAVE7`各自打開即可。原生VLM沒有tiny backend，不進toy preflight，改由`tests/test_native_lora_and_case_rag.py`用stub模型在CPU上測完訓練、凍結稽核、`lora.pt`還原與`verify_manifest`。
- 16組run全部只有seed 0；Wave 6的3個seed只改`run.seed`，held-out清單與test影像不變。
- 原生VLM + LoRA的結果出來前，「拼接比原生好」這個說法不成立；目前只能說訓練過的拼接模型贏不訓練的原生VLM。
