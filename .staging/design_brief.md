# Wave1設計書：Frozen DINOv2 + 2層MLP Projector + Frozen LLM 拼貼架構

> Phase 1產物(`coding-workflow` 1.1–1.4)。規格來源：`.staging/wave1/brief.md`。本檔在寫任何`src/`之前定稿，與程式碼同一次commit鎖定。

## 1.1 目標、預期結果與Non-Goals

**核心假設**：凍結的DINOv2 patch token帶有工業瑕疵的局部幾何訊號；只訓練一顆2層MLP Projector，就能把這些訊號送進凍結的LLM，讓LLM依圖回答缺陷類型、位置與外觀描述。

**驗收指標**(全部在`test` split、同一組group切分上計算)：
- 缺陷類型closed-set分類：Macro-F1、Accuracy(stitched LLM以選項字母log-prob排序；Linear Probe用同一label空間)
- MMAD多選題：各`type`的Accuracy
- Caption：BLEU-4、ROUGE-L(F1)、位置/型態關鍵詞命中率
- 卡關診斷：視覺/文字embedding norm比、跨圖cosine(projector前後)、Image-Swap ΔNLL與預測翻轉率

**預先鎖定的判讀規則**(門檻寫在各config的`diagnostics.thresholds`，開跑前commit)：

| 觀察 | 判讀 |
| :--- | :--- |
| Probe Macro-F1 ≥ `probe_good_macro_f1`，且Probe − LLM ≥ `projector_gap_macro_f1` | 卡在Projector模態對齊 |
| Probe Macro-F1 < `probe_good_macro_f1` | 卡在DINOv2解析度或領域落差，接LLM之前就沒訊號 |
| Swap ΔNLL(`different_label`) < `swap_delta_nll_min` 且翻轉率 < `flip_rate_min` | LLM沒在看圖(靠語言先驗) |
| 視覺/文字norm比落在 [`norm_ratio_low`, `norm_ratio_high`] 之外 | Norm mismatch |
| Projector後跨圖cosine ≥ `collapse_cosine`，且高於projector前 | Projector表徵坍縮 |
| `sanity_permuted_captions`：Swap ΔNLL ≈ 0、分類掉到多數類水準 | 指標與管線沒有洩漏 |

`mlp2`在分類Macro-F1與Swap ΔNLL上都要高於`linear`，才算重現LLaVA-1.5「2層MLP優於線性投影」的結論；兩者打平就是負結果，照實記錄。

**Opt-in白名單**：`brief.md`第3節列出的檔案，加上兩個必要黏合檔：`src/engine/pipeline.py`(單一run的CLI入口，`colab_runner.py`以subprocess逐一呼叫)與`src/data/toy_mmad.py`(產生MMAD同結構的合成假資料，供冒煙測試與本地閉環測試)。

**Non-Goals(wave1明確不做)**：
- 不微調DINOv2或LLM的任何權重(LoRA也不做)
- 不實作`nvidia/C-RADIOv3-*`切換：其HF卡片未寫明輸入值域與內部normalize，`vision.family`目前只接受`dinov2`
- 不實作Qwen2.5-VL拆`language_model`：該類別的text model不含`lm_head`且用M-RoPE，wave1只把Qwen2.5-VL當原生VLM基線
- 不做pixel-shuffle、Resampler、雙encoder拼接(文獻整理只做比較)
- 不跑多個seed、不做超參數搜尋；Projector只用val loss挑checkpoint
- 不在Colab上跑GoodsAD(13.3GB zip)與MVTec-LOCO

## 1.2 資料與環境盤點

- **資料**：`jiang-cc/MMAD`的`mmad.json`(SHA256 `c219c6b0…08143`，與官方LEADERBOARD公布值相同；dict以query影像路徑為key)＋`DS-MVTec.zip`(1.66GB；內含影像、`captions.xlsx`、每張圖的`.txt`)。主實驗鎖定`DS-MVTec`子集(15類、1669張query影像、1226張瑕疵圖有人工caption)。
- **Caption**：`DS-MVTec/captions.xlsx`欄位`Path`(`cable/bent_wire/000.png`)、`object description`、`defect description`；只涵蓋瑕疵圖。正常圖的caption用config的`data.normal_caption`。
- **本地**：`D:\Program\envs\pytorch\python.exe`(torch 2.5.1 CPU/CUDA、transformers 4.57.6)。本地只跑tiny random模型。
- **Colab**：T4(16GB，不支援bf16)為預設，所以主config用`fp16`＋GradScaler；L4/A100可把`llm.dtype`與`train.precision`改成bf16(改動要記進`deviations`)。
- **Config抽離**：所有影響結果的參數都在`configs/*.yaml`；`src/config.py`對每個欄位做必填與型別檢查，程式碼裡沒有預設值。環境路徑(Drive根目錄、cache目錄、device)走CLI參數，不進實驗config。

## 1.3 架構與資料流

```text
Stage A 資料(周邊)      download_mmad ─> records.jsonl(+影像SHA256) ─> split_guard(group切分/k-shot/打亂) ─> defect_dataset(prompt編碼)
Stage B 模型(核心)      DINOv2(凍結) ─> token選擇/pooling ─> Projector(唯一可訓練) ─> <image>位置masked_scatter ─> LLM(凍結)
Stage C 訓練(核心)      trainer：只優化projector、NaN即停、fp16 overflow計數、前後SHA256指紋
Stage D 評估與診斷(核心) evaluator(字母log-prob、caption生成) / diagnostics(norm、cosine、swap) / dinov2_probe(closed-form ridge)
Stage E 報帳與搬運(周邊) manifest / batch_summarizer / pack_for_colab ─> colab_runner ─> pull_from_colab ─> results_summary.md
```

## 1.4 I/O契約與Tensor Shape(主config：dinov2-with-registers-base、224×224、Qwen2.5-1.5B)

| 位置 | Shape / 型別 | 說明 |
| :--- | :--- | :--- |
| `pixel_values` | `[B, 3, 224, 224]` float | 直接resize成正方形，不做center crop(避免切掉邊緣瑕疵)；mean/std在config |
| DINOv2輸出 | `[B, 1+4+256, 768]` | 順序為`[CLS, reg×4, patch×256]`(已讀HF原始碼確認) |
| 選出的視覺token | `[B, N_vis, 768]` | `N_vis = (224/14 / patch_pool)^2 + keep_cls + 4·keep_registers`，主config為256 |
| Projector輸出 | `[B, N_vis, 1536]` fp32 | 進LLM前cast成LLM dtype |
| `input_ids` | `[B, L]` long | 每列恰好`N_vis`個`IMAGE_TOKEN_ID = -200`；查embedding前先換成0，再被視覺token覆蓋 |
| `inputs_embeds` | `[B, L, 1536]` | `text_emb.masked_scatter(mask, projected)`，按row-major順序填入 |
| `labels` | `[B, L]` long | system、問題與影像位置全部`-100`；只有答案token與`answer_suffix`有值 |
| `attention_mask` | `[B, L]` long | 影像位置為1；padding為0 |
| loss | scalar fp32 | `CE(logits[:, :-1], labels[:, 1:])`，對答案token取平均(與HF內部shift一致，已實測) |

**`<image>`拼接細節**：`chat.template`經`format(system, question)`後必須恰好含一個`<image>`；以它切成前後兩段，各自`tokenizer.encode(add_special_tokens=False)`，中間插入`N_vis`個`-200`。答案段是`encode(answer + answer_suffix)`。總長度超過`chat.max_length`直接raise，不截斷。三種任務：

- `caption`：問題=`prompt.caption_question`，答案=caption文字
- `classify`：選項為該類別的所有標籤(含`good`)，依`split.seed`對每張圖做確定性打亂；答案=字母
- `mcq`：MMAD原始題目與選項順序；答案=字母

**字母計分**：prompt後的第一個答案位置取next-token log-softmax，只比較有效選項字母；每個字母必須是單一token(否則raise)。

**凍結契約**：`requires_grad=True`的參數名稱必須全部以`projector.`開頭；optimizer只能含projector參數；訓練前後對vision與LLM全部參數與buffer計算SHA256，必須相同；每個optimizer step檢查凍結參數的`.grad`為`None`。

**Dummy Fixture**：`src/data/toy_mmad.py`產生與MMAD同結構的`mmad.json`、`DS-MVTec.zip`(合成影像＋`.txt`)、`captions.xlsx`，2個類別×3種標籤。tiny random backend：`Dinov2WithRegistersModel`與`Qwen2ForCausalLM`的小型config＋字元級`ToyTokenizer`，全程離線。

## 5項實驗設計盲點檢核

1. **切分單位**：以來源影像為group(`mvtec/<類別>/<缺陷>/<檔名>`，讓DS-MVTec與MVTec-AD的同一張圖落在同一group)，再用影像SHA256做union-find合併內容相同的檔案；同一張圖的caption、classify與多題MCQ全部跟著group走。切分後斷言group與SHA256都不跨集。
2. **切分前偷看全部資料**：Linear Probe的標準化統計量只用train；classify的選項清單用的是資料夾標籤名稱(metadata，不是統計量)。
3. **Baseline調參資源**：Probe的λ在val上從固定清單選；Projector只用val loss挑checkpoint，兩者都不碰test。原生VLM基線不訓練，所以只比較zero-shot。
4. **Test被反覆拿來調參**：test只在最後評估一次；`eval.split`預設`test`，調試時改成`val`要記入`deviations`。
5. **指標與決策對齊**：要決定的是「卡在視覺、Projector還是LLM沒看圖」，所以Probe與LLM分類用同一label空間與同一批test圖；caption的BLEU/ROUGE只當輔助，關鍵詞命中率直接對應缺陷部位與型態。

## Wave 2變更(2026-12-01，與程式碼同一次commit)

**資料**
- `data.hf_revision`釘MMAD commit `13e5c0e403fb9c9a09babfab20027bc03736fb97`，新增`data.archive_sha256`(DS-MVTec.zip `1b0ff7b5…899f3`)；兩個SHA256都在下載時比對。
- `max_images_per_category`改成`max_images_per_label`(每個類別/缺陷標籤取樣，下限3)，quick subset不會讓任何標籤少於group切分需要的3個group。
- 瑕疵圖的GT mask(`mmad.json`的`mask_path`)一併解壓，只給heatmap工具用；annotation點名但zip沒有的mask直接raise。
- 實測DS-MVTec：1669張query、86個標籤(最少`pill/good` 4張)、443張正常、1226條caption與mask。

**Overlay**(`configs/overlays/*.yaml`)：只能改base已有的欄位；base沒有的section略過並記錄；run名稱加`__<overlay>`後綴，每個overlay進`run_manifest.json`的`overlays`與`deviations`。`toy_tiny`(CPU測試與Colab preflight)、`quick_subset`(15分鐘跑通)、`bf16`(capability≥8.0)。

**模型**
- `projector.kind: pixel_shuffle_mlp` + `merge_factor`：g×g patch grid補零到f的倍數後做space-to-depth，N' = ceil(g/f)²；518px時1369→361。需`keep_cls=false`、`keep_registers=false`、`patch_pool=1`。
- `projector.output_norm`新增`rmsnorm_gate`、`layernorm_gate`：每個token正規化後乘exp(log_gate)，log_gate初值=log(凍結詞表平均RMS)；`calibrate()`沒呼叫前forward直接raise。
- 生成一律pure greedy(`greedy_config` + `use_model_defaults=False`)。Qwen2.5-1.5B-Instruct的`generation_config.json`帶`repetition_penalty: 1.1`，舊寫法會被HF靜默套用。

**訓練與稽核**
- 凍結稽核改成逐tensor SHA256，失敗時列出變動的tensor名稱；每個optimizer step都重查可訓練集合必須恰好是`projector.*`。
- bf16檢查改用`is_bf16_supported(including_emulation=False)`：T4只有模擬bf16，舊檢查會放行。
- 新artifact：`train_steps.jsonl`(每步loss、lr、grad norm、是否被GradScaler跳過)、`diagnostics_arrays.npz`(每圖norm、跨圖cosine矩陣、每樣本四種swap ΔNLL)。

**評估與基線**
- 多選題同時報兩種盲猜下限：固定字母(MMAD打亂Yes/No順序，DS-MVTec AD題=0.505)與固定答案文字(固定答「Yes.」=0.735)。
- Linear probe的λ平手時改取較大λ(較強正則)；舊程式取的是最小λ，與註解相反。
- 新增kNN caption檢索基線：用probe特徵找最像的訓練圖，直接複製它的caption，報BLEU-4/ROUGE-L/關鍵詞命中。

**Non-Goals不變**；新增的pixel-shuffle與norm-gate config只在`RUN_EXTRAS=True`時跑，不改主實驗的判讀規則。

## Wave 3變更：雙視覺編碼器與Cross-Attention Resampler(2026-12-01，寫在程式碼之前，與程式碼同一次commit)

規格來源：`.staging/wave3_brief.md`。Wave 1把方案2(雙編碼器)與方案4(Resampler)列為Non-Goal，這一波把它們做成可由config切換的對照組；主實驗與既有判讀規則不變。

### W3-1.1 目標與預先鎖定的判讀

三個新config，每個只改接法，其餘欄位(資料、切分、LLM、訓練預算、評估、診斷門檻)與`stitch_dinov2_mlp_qwen.yaml`相同：

| config | 接法 | 送進LLM的視覺token | 可訓練參數 |
| :--- | :--- | ---: | ---: |
| `stitch_dual_siglip_dinov2_concat.yaml` | SigLIP 14×14 grid雙線性插值到DINOv2的16×16，各自LayerNorm後沿channel串接成1536維，一顆2層MLP | 256 | 約4.7M |
| `stitch_dual_eagle_style_seq.yaml` | 兩個branch各自LayerNorm + 各一顆2層MLP，沿序列串接`[SigLIP 196 ; DINOv2 256]`，不插值 | 452 | 約7.1M |
| `stitch_dinov2_resampler.yaml` | 64個learnable query(8×8)對256個DINOv2 patch做1層cross-attention + FFN，query與key加2D sin-cos位置編碼 | 64 | 約6.0M |

兩個dual config的`projector.pre_norm`是`true`(主實驗是`false`)：SigLIP取倒數第2層的residual stream，沒有經過最後的LayerNorm，尺度與DINOv2的輸出不同，不先各自正規化，串接後會由尺度大的一邊主導MLP輸入。這是dual與主實驗之間唯一的非接法差異。

單一seed、test約330張圖，跨run的差距小於0.03(Macro-F1或Accuracy)一律記為打平。每個run仍各自套用上面的卡關判讀表；跨run的判讀先寫死如下：

| 比較 | 預期 | 判讀 |
| :--- | :--- | :--- |
| dual concat vs 主實驗(2層MLP) | dual run的probe用兩顆encoder的pooled特徵串接。它若不高於主實驗的DINOv2 probe，SigLIP沒有帶來可線性分開的額外缺陷資訊，LLM分類預期打平 | dual probe高、LLM分類打平：卡在融合頭或資料量；dual probe與LLM都高：語意端有用 |
| dual seq vs dual concat | 預期打平(Eagle的同類比較兩者相近)；seq多196個token與一顆MLP | seq要明顯較好，才值得付將近2倍的視覺序列長度 |
| resampler vs 主實驗 | 預期Defect Localization多選題與caption位置詞recall下降(Honeybee與Cambrian-1都指出resampler缺空間歸納偏置) | 位置題若打平：2D位置編碼補回了位置，或這批位置題不需要16×16的grid |

### W3-1.3 資料流

```text
pixel_values          [B,3,224,224] DINOv2 mean/std ─> DINOv2(凍結) ─> patch [B,256,768] (16x16) ──┐
pixel_values_semantic [B,3,224,224] SigLIP mean/std ─> SigLIP(凍結) ─> hidden_states[-2] [B,196,768] (14x14) ─┤
                                                                                                          v
channel_concat_mlp : SigLIP 14x14 -> 16x16 bilinear -> 各自LayerNorm -> concat [B,256,1536] -> MLP -> [B,256,1536]
sequence_concat_mlp: 各自LayerNorm -> MLP_a [B,196,1536] / MLP_b [B,256,1536] -> concat(dim=1) -> [B,452,1536]
cross_attn_resampler(只接DINOv2): queries [64,768] x patch [B,256,768] -> 1層cross-attn + FFN -> Linear -> [B,64,1536]
```

只有dual config的batch才帶`pixel_values_semantic`：同一張圖讀一次、resize一次(cache)，兩個branch各用自己config的mean/std正規化。

### W3-1.4 I/O契約

| 位置 | Shape / 規則 |
| :--- | :--- |
| `resize_token_grid(tokens, src, dst)` | `[B, h·w, D]` → `[B, H·W, D]`；row-major grid，`F.interpolate(bilinear, align_corners=False)`，兩個grid的cell中心對齊同一張圖的範圍；`src == dst`時原樣回傳；token數與宣告的grid不符直接raise，不截斷也不補零 |
| `SemanticTower.forward_all` | 與`VisionTower.forward_all`同介面：`(summary [B,D], registers [B,0,D], patches [B,N,D], (gh,gw))`；patches取`hidden_states[feature_layer]`(CLIP去掉CLS)；summary是模型自己的影像向量(SigLIP的MAP head、CLIP的post-LN CLS)，只給linear probe的`cls` pooling用 |
| `DualEncoderFusion.forward((sem, geo))` | `sem [B,N_a,D_a]`、`geo [B,N_b,D_b]` → `[B, N', D_llm]`；channel：`N' = H·W`(對齊目標grid)；sequence：`N' = N_a + N_b`，順序固定為語意端在前 |
| `CrossAttentionResampler.forward(tokens)` | `[B, g², D_vis]` → `[B, num_queries, D_llm]`，與輸入grid大小無關；`pos_embed=sincos_2d`時key位置是patch中心`(r+0.5, c+0.5)`，query的s×s anchor映射到同一座標系`((i+0.5)·g/s, (j+0.5)·g/s)` |
| `<image>`拼接 | `n_visual`改由接法決定(256 / 452 / 64)；每列恰好`n_visual`個`-200`，labels在prompt與影像位置全為`-100`，規則與Wave 1相同 |

**凍結契約**：`StitchedVLM.frozen_parts()`回傳`{"vision": DINOv2, "vision_semantic": SigLIP(只有dual), "llm": LLM}`。可訓練集合仍必須恰好是`projector.*`(dual時是`DualEncoderFusion`的全部參數)；每個optimizer step對三個凍結部分檢查`.grad`為None；訓練前後對三者逐tensor算SHA256，`freeze_audit`記`<part>_sha256_before/after`與`n_<part>_tensors`，任一位元改變就讓run失敗並列出tensor名稱。

**Config**：`projector.kind`新增`cross_attn_resampler`與`projector.resampler`子區塊(`num_queries`、`num_layers`、`num_heads`、`width`、`pos_embed`；其他接法填null)；stitch run可選的成對section `vision_semantic`(Branch A：`family`為`siglip`或`clip`、`feature_layer`)與`fusion`(`kind`、`align_grid_to`、`interpolation`)，兩者必須同時出現。`tiny`新增`semantic_*`四欄，給離線的tiny SigLIP/CLIP stub用。`bf16`與`toy_tiny` overlay新增`vision_semantic`區塊，沒有這個section的config會把它列進`skipped_sections`。

**Dummy Fixture**：沿用`toy_mmad`；toy SigLIP stub為48px、patch 16(3×3 grid)、hidden 24，toy DINOv2是56px、patch 14(4×4 grid)、hidden 32，channel concat因此真的走3×3→4×4插值，seq concat是9+16=25個token。

### W3-2.1–2.2 拆單與派工

| Task | 檔案 | 內容 | 能力級 | 實作 / 測試 |
| :-: | :--- | :--- | :-: | :--- |
| W3-T1 | `src/config.py`、`configs/*.yaml`、overlays | schema、跨欄位檢查、3個新config | L2 | 同一模型(見審查報告的偏離規格) |
| W3-T2 | `src/models/projector.py` | `sincos_2d`、`CrossAttentionResampler`、`cross_attn_resampler` | L4 | 同上 |
| W3-T3 | `src/models/dual_vision.py` | `resize_token_grid`、`SemanticTower`、`DualEncoderFusion`、tiny stub與HF載入 | L4 | 同上 |
| W3-T4 | `stitched_vlm.py`、`freeze_guard.py`、`trainer.py`、`manifest.py` | 三部分凍結稽核、雙輸入encode | L3 | 同上 |
| W3-T5 | `defect_dataset.py`、`diagnostics.py`、`dinov2_probe.py`、`pipeline.py`、`report.py`、`plot_diagnostics.py` | 第二個影像view、每個凍結branch各自的cosine、dual probe特徵串接 | L2 | 同上 |
| W3-T6 | notebook、README、docs | Colab可選跑齊4種單編碼器接法 + 2種雙視覺方案 | L1 | 同上 |

**測試要求**(`tests/test_dual_vision_and_resampler.py`，先寫、實作期間不改)：(a)14×14對16×16插值與逐點naive雙線性實作完全一致，線性場在內部被精確重建，方向不翻轉，grid相同時是恆等；(b)兩種dual接法跑3步真實backward + optimizer step，DINOv2、SigLIP、LLM的逐tensor SHA256零變動、融合頭每個參數都有更新，故意解凍或就地改動SigLIP都會被抓到；(c)Resampler對16、36、256個輸入token都輸出`num_queries`個token，`<image>`位置與`-100`遮罩一對一對齊，loss等於HF內部shift後的CE；另外cross-attention與`nn.MultiheadAttention`同權重時輸出相同，無位置編碼時對patch順序不變、有位置編碼時會變。

### W3 Non-Goals

- 不做Cambrian-1的SVA、BLIP-2的Q-Former預訓練、MMVP的Interleaved-MoF逐位置交錯、三顆以上encoder
- Resampler只接單一DINOv2；雙編碼器的融合頭只接`mlp2`或`linear`
- 不解凍任何encoder，也不做Eagle的pre-alignment階段
- 不另做dual的linear-probe-only config：dual stitch run自己報兩顆encoder特徵串接的probe
- 不跑多seed、不做超參數搜尋
