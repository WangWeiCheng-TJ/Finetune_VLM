# Wave 3全量結果分析與Wave 4、Wave 5設計動機

資料來源：`results/20261201-071440-full/results_summary.md`與同一個session的10份`run_manifest.json`。Colab上的GPU是NVIDIA L4(manifest的`environment.gpu`)，全部run都加了`configs/overlays/bf16.yaml`，bundle commit `8f4e2e2`(dirty=False)。10組run都是completed，拉回本地重驗manifest(樣本數expected=actual、artifact SHA256、凍結稽核)全部OK，沒有跳過的run。

DS-MVTec全量1669張，依source image分組切成train 1065 / val 302 / test 302張，86個category/defect標籤三個split都有。每張test圖有caption與classify各1題，MCQ共946題。所有接法共用同一顆凍結DINOv2-with-registers-base(224px，256個patch)與凍結Qwen2.5-1.5B-Instruct，訓練預算都是2 epoch、同一組LR與batch；只有接法不同。

## 1. 數字總表

| run | 接法 | 視覺token | 分類Macro-F1 | 異常判定Acc | MCQ Acc | BLEU-4 | ROUGE-L | 型態詞recall | Probe Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_dinov2_linear_probe | ridge probe | 256 | - | - | - | - | - | - | 0.765 |
| baseline_native_vlm_zero | 原生Qwen2.5-VL-3B，不訓練 | - | 0.155 | 0.748 | 0.699 | 0.007 | 0.154 | 0.075 | - |
| stitch_dinov2_mlp_qwen | 2層MLP | 256 | 0.166 | 0.699 | 0.670 | 0.131 | 0.408 | 0.028 | 0.765 |
| stitch_dinov2_linear_ablation | 1層Linear | 256 | 0.155 | 0.702 | 0.612 | 0.066 | 0.261 | 0.009 | 0.765 |
| stitch_dinov2_mlp_normgate | 2層MLP + RMSNorm gate | 256 | 0.185 | 0.685 | 0.642 | 0.028 | 0.225 | 0.000 | 0.765 |
| stitch_dinov2_pixelshuffle_hires | 518px + 2×2 pixel shuffle | 361 | 0.168 | 0.666 | 0.768 | 0.288 | 0.544 | 0.493 | 0.779 |
| stitch_dinov2_resampler | Cross-Attention Resampler | 64 | **0.328** | **0.901** | **0.812** | 0.269 | **0.573** | 0.437 | 0.765 |
| stitch_dual_siglip_dinov2_concat | SigLIP + DINOv2沿channel串接 | 256 | 0.168 | 0.722 | 0.762 | **0.295** | 0.557 | 0.479 | 0.776 |
| stitch_dual_eagle_style_seq | SigLIP + DINOv2沿序列串接 | 452 | 0.176 | 0.666 | 0.796 | 0.246 | 0.554 | **0.516** | 0.776 |
| sanity_permuted_captions | 2層MLP，train圖文打亂 | 256 | 0.120 | 0.599 | 0.715 | 0.069 | 0.316 | 0.225 | 0.020 |

所有run的多數類分類Acc是0.040；Probe一欄是同一顆凍結塔的ridge probe(雙視覺run用兩塔串接特徵)，代表「視覺特徵本身能分多好」的上界。

| run | 視覺/文字norm比 | DINOv2跨圖cos | Projector後跨圖cos | ΔNLL normal | ΔNLL diff-label | ΔNLL zero |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| stitch_dinov2_mlp_qwen | 101.6 | 0.274 | 0.775 | 0.016 | 0.020 | 1.742 |
| stitch_dinov2_linear_ablation | 49.6 | 0.274 | 0.589 | 0.018 | 0.027 | 1.657 |
| stitch_dinov2_mlp_normgate | 1.101 | 0.274 | 0.964 | 0.014 | 0.016 | 1.629 |
| stitch_dinov2_pixelshuffle_hires | 293.3 | 0.361 | 0.921 | 0.033 | 0.045 | 2.071 |
| stitch_dinov2_resampler | 160.6 | 0.274 | 0.948 | **0.575** | **0.382** | 2.794 |
| stitch_dual_siglip_dinov2_concat | 293.9 | 0.274 | 0.941 | 0.054 | 0.053 | 2.034 |
| stitch_dual_eagle_style_seq | 133.7 | 0.274 | 0.949 | 0.029 | 0.029 | 1.887 |
| sanity_permuted_captions | 138.8 | 0.274 | 0.995 | 0.001 | -0.002 | 1.877 |

ΔNLL是把真圖換成另一張圖後teacher-forced答案NLL的增加量(diagnostics子集96張圖)：normal換成同類別的正常圖，diff-label換成同類別、不同標籤的圖，zero把視覺token全部歸零。

## 2. 發現一：Cross-Attention Resampler壓倒性領先

64個learnable query + 2D sin-cos位置的Resampler在分類Macro-F1拿到0.328，其餘6種接法(不含permuted sanity)全部落在0.155~0.185，與不訓練的原生Qwen2.5-VL-3B(0.155)幾乎同一水準。異常判定Acc 0.901(其餘0.666~0.748)；MCQ的Anomaly Detection題同樣是0.901，是唯一明顯高於「固定回答同一句」盲猜下限0.725的run(其餘0.712~0.795)。MCQ 0.812與ROUGE-L 0.573也都是最高。

診斷器給出原因：Resampler是唯一讓LLM真的在看圖的接法。把真圖換成同類別的正常圖，答案NLL增加0.575；換成不同標籤的圖增加0.382。其他接法只有0.014~0.054，等於圖換掉了LLM也幾乎照答。Resampler送進LLM的視覺token只有64個，比256個patch少，所以「token數多=資訊多」在凍結LLM上不成立；比較可能的解釋是64個query在cross-attention裡先做了一次跨patch彙整，LLM拿到的是已經按區域整理過的摘要。

Resampler沒有解決的部分也很清楚：norm比160、Projector後跨圖cosine 0.948(DINOv2本身只有0.274)，分類F1 0.328離probe上界0.765還差一大截。不同圖在投影後仍然擠在同一個方向附近，只是Resampler擠得沒那麼徹底，殘留的差異足以讓LLM分辨正常與異常，不夠分出86類。

## 3. 發現二：NormGate反證「只修尺度」不夠

`stitch_dinov2_mlp_normgate`與主實驗只差Projector輸出加一層RMSNorm + 可學習gate，初值對齊LLM詞表的RMS。它把norm比從101.6修到1.101，是唯一沒被標norm mismatch的stitch run，但跨圖cosine反而從0.775升到0.964，BLEU-4從0.131掉到0.028、型態詞recall掉到0.000，分類F1只多了0.019(0.166→0.185)，swap ΔNLL仍只有0.014~0.016。

尺度對上之後，單階段的LM loss依然把不同圖推向同一個方向，LLM也依然不看圖。norm mismatch是症狀之一，坍縮與「LLM不依賴視覺token」才是卡住分類的主因；單修尺度的方向在Wave 4不再擴充。

## 4. 發現三：Permuted對照揭露MMAD MCQ的文字偏誤

`sanity_permuted_captions`把train的圖文配對打亂，LLM從訓練中學不到任何圖與答案的對應。它的swap ΔNLL是0.001 / -0.002(真的不看圖)、分類F1 0.120低於所有正常訓練的run，符合預期；但MCQ Acc有0.715，比正常訓練的2層MLP(0.670)與1層Linear(0.612)都高。分題型看，Defect Localization 0.726只輸給sequence concat(0.764)，Defect Description 0.825也高於2層MLP(0.747)與1層Linear(0.599)。

MMAD的MCQ選項本身帶有可被文字先驗利用的線索：Anomaly Detection只要固定回答同一句就有0.725，permuted run靠學到的答案分布就能拿到七成。所以MCQ總分不能單獨拿來判斷對齊是否成功；Wave 4的判準以分類Macro-F1、swap ΔNLL與MCQ各題型相對盲猜下限的差距為主，MCQ總分只作輔助。

## 5. 其他觀察：518px與雙視覺提升細節描述，但分類仍卡住

518px pixel shuffle(361 token)與SigLIP + DINOv2的兩種串接，把BLEU-4從主實驗的0.131拉到0.246~0.295，型態詞recall從0.028拉到0.479~0.516，ROUGE-L也到0.544~0.557，caption品質與Resampler(BLEU-4 0.269)同一級。高解析與第二顆語意塔確實帶進了更多描述用的細節。

這三組都沒有用Resampler，單階段LM loss下Projector後跨圖cosine坍縮到0.921~0.949，swap ΔNLL只有0.029~0.054，分類F1停在0.168~0.176。描述變好、判別沒變好，與「LLM靠caption的語言模式而非圖的差異作答」一致。

## 6. Wave 4設計：兩階段對齊 + Resampler組合

Wave 3留下的瓶頸是：凍結的DINOv2特徵分得出86類(probe 0.765)，最好的接法只把0.328送進LLM。三個發現共同指向投影後的表徵坍縮與LLM不依賴視覺token；修尺度不夠，增加token數或解析度也不夠。Wave 4在Projector和LLM之間加一段不經過LLM decoder的對齊：

- **Stage 1(vision-side alignment，不跑LLM decoder)**：凍結視覺塔 → 可訓練Projector → `[B, 64, 1536]` → 沿token取平均得`[B, 1536]`。兩個目標：(1)對稱InfoNCE，目標向量是caption各token在凍結LLM詞表上的embedding平均，cosine/溫度0.07，相同caption(例如所有正常圖)互為正樣本；(2)一個只在Stage 1存在的`Linear(1536, 86)`分類頭，對category/defect做cross-entropy。InfoNCE把投影拉進LLM的詞向量空間並要求不同caption的圖彼此可分，分類頭直接把DINOv2的86類區分度留在投影後的向量上。一個step只跑凍結視覺塔與Projector，batch可以開到64張圖。
- **Stage 2(凍結LLM的prediction finetune)**：從Stage 1的Projector權重接著跑原本的caption + classify + mcq LM loss，每個micro-batch另加0.1倍InfoNCE與0.1倍「凍結分類頭」cross-entropy，防止LM梯度把跨圖cosine壓回0.95。
- **凍結稽核**：Stage 1開始前對DINOv2(雙視覺run另加SigLIP)與LLM的每個tensor取SHA256，Stage 2結束後再比一次，任一位元改變就讓run失敗；兩個stage各自的稽核也寫進`run_manifest.json`。

| config | 與哪一組比 | 唯一的差異 |
| :--- | :--- | :--- |
| `stitch_dinov2_resampler_2stage.yaml` | `stitch_dinov2_resampler` | 多了`align` section(Stage 1 + Stage 2防坍縮項) |
| `stitch_dinov2_resampler_hires518_2stage.yaml` | `stitch_dinov2_resampler_2stage` | `vision.image_size` 224→518(37×37=1369個patch，Resampler一樣輸出64個token) |
| `stitch_dual_siglip_dinov2_resampler_2stage.yaml` | `stitch_dinov2_resampler_2stage` | 加SigLIP，14×14插值到16×16後與DINOv2各自LayerNorm、沿channel串接成`[B, 256, 1536]`，交給同一種Resampler |

**事先寫下的預期與判準**(跑之前鎖定)：

1. `stitch_dinov2_resampler_2stage`的Stage 1 val分類acc應明顯高於隨機(1/86)並接近probe上界(0.765，Macro-F1)，val跨圖cosine應低於0.9；做不到代表64-token平均後的向量裝不下86類資訊，問題在Resampler容量而非對齊方式。
2. 與Wave 3的Resampler相比，若Stage 2之後的Projector後跨圖cosine低於0.948且分類Macro-F1高於0.328，支持「兩階段對齊緩解坍縮並把判別力送進LLM」；若cosine降了但F1沒動，瓶頸在凍結LLM讀取視覺token的方式，下一步要考慮在LLM內加LoRA。
3. 518px與雙視覺兩組的BLEU-4與型態詞recall應至少維持Wave 3同類run的水準(0.288 / 0.493與0.295 / 0.479)，同時分類F1應高於Wave 3的0.168；caption降、F1升代表64個token裝不下518px的細節。
4. 每組都看swap ΔNLL normal與diff-label是否維持在Resampler的量級(0.575 / 0.382)以上；MCQ總分只作輔助(見發現三)。

## 7. Wave 5設計：LLM-LoRA消融與跨session錯誤案例

Wave 4的預期2留了一個分支：兩階段對齊若把跨圖cosine壓下來、分類F1卻沒動，瓶頸就在凍結LLM讀取視覺token的方式。Wave 5直接測這個分支，在Qwen2.5-1.5B每層的`q_proj`與`v_proj`各加一組r=8的LoRA(alpha=16、dropout 0.05，28層共56個Linear、約1.09M個fp32參數)，不引入`peft`，由`src/models/lora.py`的`LoRALinear`實作。

- **初始化與凍結**：`lora_B`初始為0，step 0的輸出與凍結LLM逐位元相同(測試用`torch.equal`比)。base權重仍是`requires_grad=False`，凍結稽核照樣對每個base LLM tensor與DINOv2 tensor取SHA256，只排除`lora_A`/`lora_B`，它們的變動另記在`freeze_audit.lora`。
- **兩個學習率**：Projector用`train.lr`(5e-4)，LoRA用`llm.lora.lr`(1e-4)，共用同一組warmup + cosine。
- **兩階段run**：Stage 1只訓Resampler，LoRA凍結也不進optimizer，Stage 1結束時LoRA的SHA256必須與開始時相同；Stage 2才一起訓Resampler與LoRA。

| config | 與哪一組比 | 唯一的差異 |
| :--- | :--- | :--- |
| `stitch_dinov2_resampler_lora.yaml` | `stitch_dinov2_resampler` | 多了`llm.lora` |
| `stitch_dinov2_resampler_2stage_lora.yaml` | `stitch_dinov2_resampler_2stage` | 多了`llm.lora`(只在Stage 2訓練) |

**事先寫下的預期與判準**(跑之前鎖定)：

1. `stitch_dinov2_resampler_lora`的分類Macro-F1應高於0.328。若F1升了，swap diff-label ΔNLL卻沒有高於0.382，LoRA學到的多半是答案的文字分佈而不是更會讀圖，要對照Permuted run(發現三)再判讀。
2. 兩階段 + LoRA若高於單獨兩階段，表示Stage 1保住的判別力要LLM端一起調才讀得出來；兩者持平則瓶頸仍在投影端。
3. 兩組都離probe上界(0.765)很遠時，下一個變數是LoRA的範圍(`k_proj`、`o_proj`或MLP層)，不是再換接法。

錯誤案例改用`colab/compare_sessions.py`看：讀多個session裡通過`verify_manifest`的run，輸出總排行、15類別分類F1 heatmap、F1對swap ΔNLL散點與`error_cases.md`。`predictions.jsonl`只存分類題的選項字母，工具用run自己的split seed重建選項順序換回label，每題的GT字母與每個run的整體Macro-F1都要和紀錄完全一致才繼續。在Wave 3全量session上跑出來的結果：

- 302張test圖的分類題，Resampler答對而主實驗(2層MLP)答錯的有89張，反過來只有24張；其他6個對照組(含原生Qwen2.5-VL)對主實驗的淨差在+4到+17之間。
- 15個類別裡Resampler的分類F1全部高於主實驗。最低的三類是pill(0.15)、zipper(0.16)與capsule(0.20)；toothbrush的1.00只有8張test圖，不能當成已經解決。
- Resampler答錯168張：漏報(有缺陷判成good)21張、誤報(good判成缺陷)9張，其餘138張是同一類別內認錯缺陷類型。它最有把握的10個錯誤裡卻有8個是漏報，caption也寫"No defect is visible on the object."，所以高信心錯誤和大多數錯誤是兩種問題。主實驗的233個錯誤裡誤報有56個，Resampler把誤報降到9個。
- 「最強模型錯、probe對」要逐張的probe預測，Wave 3的run只在manifest存了probe的整體指標，這一節在Wave 3 session上改列最強模型最有把握的錯誤並標「未記錄」。pipeline現在每個run都寫`probe_predictions.jsonl`，Wave 5的session會直接篩出這類樣本。

## 8. 限制

- 每個接法只跑了一個seed(0)，0.155~0.185之間的差距在單seed下不能解讀為接法優劣；0.328與0.901的差距夠大，但仍需第二個seed確認。
- cosine、norm與swap診斷用的是test中固定抽出的96張圖，不是全部302張。
- DS-MVTec的caption長度與用詞相當制式，BLEU-4與ROUGE-L偏向獎勵「學會句型」；型態詞與位置詞recall是比較直接的細節指標。
