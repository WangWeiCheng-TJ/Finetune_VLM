# Extra Analyses Log

在既有run結果上額外加跑的分析(不屬於原本的run pipeline)。每一筆照pull request的格式寫，讓reviewer能看懂為什麼跑、動了哪些檔案、怎麼重跑驗證。

狀態:⬜ 待執行(只有計畫)· 🟧 待驗證 · ✅ 已驗證

2026-12-10 research note改成四段式結構。各筆記錄裡的舊名稱對應如下:RQ2.1 Theory 1 → Section 2 T1;Theory 2 / Path 2b Step 1 → Section 2 T2;Path 2b Step 2 → Section 3.1–3.2;Theory 3a → Section 3.3;RQ3.1 → Section 4。舊連結的錨點都有保留，仍可跳轉。

2026-12-11 research note換成Wave 13的主結果(同一顆VL-3B語言端、LoRA 5 epoch、L4 / bf16):1.5B語言端的stitch run移到Appendix D(A5的Table 4、5現在是Table D1、D2);只有1.5B證據的結論標🔁待重驗。

---

## <a id="a1"></a>A1. Defect Presence precision / recall(native zero vs. LoRA)

**狀態**:🟧 待驗證;script尚未寫測試;已commit(`536d3a4`)。

### 摘要

用zero與LoRA兩個run既有的`predictions.jsonl`重算Defect Presence的per-class precision / recall、macro-F1、balanced accuracy。不重跑模型、不需要GPU。

### 動機

- Defect Presence的test split不平衡:219張瑕疵、83張正常(瑕疵約72.5%)。
- 只看accuracy會被不平衡撐高，看不出模型是不是幾乎全判成瑕疵。
- [RQ2.1 Theory 1](research_logic_note.md#rq-2-1)要判斷LoRA有沒有「救回來」,需要分類別的指標。

### 變更內容

| 檔案 | 類型 | 說明 |
|---|---|---|
| [scripts/defect_presence_prf.py](../scripts/defect_presence_prf.py) | 新增 | 重算script。只讀`predictions.jsonl`、`run_manifest.json`、`mmad.json`;不import torch |
| `results/defect_presence_prf/native_zero_vs_lora.json` | 新增(輸出) | 結果，含script git commit、輸入檔sha256、classify seed、完整confusion matrix |
| [docs/research_logic_note.md](research_logic_note.md) | 修改 | RQ2.1 Theory 1補上Result表與MCQ / Binary的意義 |

### 計算內容(positive class = defective)

- **MCQ**:MMAD `Anomaly Detection`題型(Yes/No)。預測的字母經`mmad.json`對回選項文字。
- **Binary**:由classify答案換算，預測`good`→normal,其他label→defective(與`classify.anomaly_accuracy`同定義)。
- 指標:每個類別的P / R / F1、macro-F1、balanced accuracy、majority-class accuracy、TP / FN / FP / TN。

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-01 15:11 | 修DS-MVTec captions路徑 | `8f4e2e2f506bd38bee3eea9c488603a8ec7030cb` |
| 2026-12-01 17:41–18:00 | 跑`baseline_native_vlm_zero__bf16`(L4,bf16 overlay) | `8f4e2e2f`(bundle,clean) |
| 2026-12-07 22:03 | wave7:native Qwen2.5-VL-3B + LoRA baseline | `ad26c60d0bd65a2a03ba7bf5fd9a7dcd1973cc68` |
| 2026-12-08 02:51–05:08 | 跑`baseline_native_vlm_lora`(T4,fp16) | `ad26c60d`(bundle,clean) |
| 2026-12-08 21:09 | 本分析時repo的HEAD | `80c2fc51f749bb0b36c7d7981d465d54f8bc7e6d` |
| 2026-12-10 | 新增`scripts/defect_presence_prf.py`並跑出A1結果 | 跑的時候working tree基於`80c2fc5`;之後commit於`536d3a4` |

run的時間取自各自`run_manifest.json`的`started_at` / `finished_at`(原為UTC,上表已換成UTC+8)。

### 輸入

- `results/20261201-071440-full/baseline_native_vlm_zero__bf16/`(`predictions.jsonl`、`run_manifest.json`)
- `results/20261207-185142-w7_native_vlm_lora/baseline_native_vlm_lora/`(`predictions.jsonl`、`run_manifest.json`)
- `mmad.json`,sha256 `c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143`(這次用的是Git Bash的`/tmp/fvlm_research/data/mmad.json`)

### 重跑

```powershell
D:\Program\python.exe scripts/defect_presence_prf.py --mmad-json <mmad.json路徑> --out results/defect_presence_prf/native_zero_vs_lora.json results/20261201-071440-full/baseline_native_vlm_zero__bf16 results/20261207-185142-w7_native_vlm_lora/baseline_native_vlm_lora
```

### Script內建檢查

- `mmad.json`的sha256必須等於run config的`annotation_sha256`。
- 重建的classify選項必須把每個正確答案字母對回該圖的真實defect。script複製了`src/data/defect_dataset.py::classify_options`以避開torch,這道檢查能抓到兩邊不一致。
- Binary的樣本數必須等於manifest記錄的`eval_classify`數量。

### Reviewer檢查清單

- [ ] 重跑後四個accuracy等於manifest的值:zero MCQ 0.758 / Binary 0.748;LoRA MCQ 0.841 / Binary 0.838。
- [ ] 其餘數字與下表一致。
- [ ] 確認Binary的定義(`good` vs. 其他)符合預期。
- [ ] 確認複製的`classify_options`與原始碼一致。

### 當時結果

| | zero MCQ | **lora MCQ** | zero Binary | **lora Binary** |
|---|---|---|---|---|
| accuracy | 0.758 | **0.841** | 0.748 | **0.838** |
| defective P / R | 0.838 / 0.826 | **0.858 / 0.936** | 0.749 / 0.982 | **0.925 / 0.845** |
| normal P / R | 0.558 / 0.578 | **0.778 / 0.590** | 0.733 / 0.133 | **0.667 / 0.819** |
| macro-F1 | 0.700 | **0.783** | 0.537 | **0.809** |
| balanced accuracy | 0.702 | **0.763** | 0.557 | **0.832** |
| TP / FN / FP / TN | 181/38/35/48 | **205/14/34/49** | 215/4/72/11 | **185/34/15/68** |

### 限制

- 單一seed。
- 兩個run的環境不同:zero是L4、bf16 overlay、commit `8f4e2e2f`;LoRA是T4、fp16、commit `ad26c60d`。
- Binary是由classify換算，不是research note規劃的caption-based binary。

### 偏離規格

無(只讀既有結果，沒有改config或重跑模型)。

---

## <a id="a2"></a>A2. 每個object的偵測與瑕疵類型辨識(native zero vs. LoRA)

**狀態**:🟧 待驗證;script尚未寫測試;已commit(`536d3a4`)。

### 摘要

把Defect Presence與defect type拆到15個object category(bottle、cable……),分兩層看：
1. **偵測**:看得出有沒有瑕疵嗎?
2. **辨識**:看得出是哪一種瑕疵嗎?

同樣只讀既有`predictions.jsonl`,不重跑模型。

### 動機

- 好壞有兩個層面：能不能偵測出瑕疵，以及能不能認出瑕疵類型。整體數字會把兩者混在一起。
- A1只看整體，看不出是不是某幾類object特別差。
- 對應[RQ2.1 Failure breakdown](research_logic_note.md#table-1)(Table 1、2的class average欄)與[Research Note Appendix A](research_logic_note.md#appendix-a)(逐object表)。

### 變更內容

| 檔案 | 類型 | 說明 |
|---|---|---|
| [scripts/per_object_breakdown.py](../scripts/per_object_breakdown.py) | 新增 | 重算script。沿用`defect_presence_prf.py`的選項重建與檢查 |
| `results/per_object_breakdown/native_zero_vs_lora.json` | 新增(輸出) | 每個object的完整數字、class average與pooled type acc,含script git commit、輸入檔sha256 |

### 計算內容

- **偵測**(每個object):
  - `det MCQ bal`:MMAD `Anomaly Detection`的balanced accuracy。
  - `det Binary bal`:classify換算的binary(`good` vs. 其他)的balanced accuracy。
  - JSON另有defective recall、normal recall。
- **辨識**(每個object):
  - `type acc`:只看瑕疵圖，classify選中正確defect label的比例。選項是該object的所有label(含`good`),所以把瑕疵圖判成`good`也算錯。
  - `MCQ cls`:MMAD `Defect Classification`題型的accuracy(四選一)。

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-01 17:41–18:00 | 跑`baseline_native_vlm_zero__bf16`(L4,bf16 overlay) | `8f4e2e2f506bd38bee3eea9c488603a8ec7030cb` |
| 2026-12-08 02:51–05:08 | 跑`baseline_native_vlm_lora`(T4,fp16) | `ad26c60d0bd65a2a03ba7bf5fd9a7dcd1973cc68` |
| 2026-12-08 21:09 | 本分析時repo的HEAD | `80c2fc51f749bb0b36c7d7981d465d54f8bc7e6d` |
| 2026-12-10 12:27 | 新增`scripts/per_object_breakdown.py`並跑出A2結果 | 跑的時候working tree基於`80c2fc5`;之後commit於`536d3a4` |

### 輸入

與A1相同(兩個run資料夾+`mmad.json`,sha256 `c219c6b0…08143`)。

### 重跑

```powershell
D:\Program\python.exe scripts/per_object_breakdown.py --mmad-json <mmad.json路徑> --out results/per_object_breakdown/native_zero_vs_lora.json results/20261201-071440-full/baseline_native_vlm_zero__bf16 results/20261207-185142-w7_native_vlm_lora/baseline_native_vlm_lora
```

### Script內建檢查

- `mmad.json`的sha256必須等於run config的`annotation_sha256`。
- 重建的classify選項必須把每個正確答案字母對回真實defect。
- MCQ的題型與正確答案必須與`mmad.json`一致;Anomaly Detection的正確答案必須與label(`good`或否)一致。
- 各object的classify樣本數加總必須等於manifest的`eval_classify`數量。

### Reviewer檢查清單

- [ ] 重跑後數字與下表一致。
- [ ] 各object的`n def/norm`加總為219 / 83(與A1一致)。
- [ ] 確認`type acc`只算瑕疵圖、且判成`good`算錯，符合預期定義。

### 當時結果

`#types`=該object的瑕疵類型數(不含`good`);`n def/norm`=test的瑕疵 / 正常圖數。

| object | #types | n def/norm | det MCQ bal<br>zero → **lora** | det Binary bal<br>zero → **lora** | type acc<br>zero → **lora** | MCQ cls<br>zero → **lora** |
|---|---|---|---|---|---|---|
| bottle | 3 | 12/4 | 0.83 → **0.92** | 0.50 → **0.83** | 0.33 → **0.08** | 0.22 → **0.67** |
| cable | 8 | 16/11 | 0.71 → **0.72** | 0.50 → **0.78** | 0.06 → **0.12** | 0.47 → **0.73** |
| capsule | 5 | 20/4 | 0.55 → **0.47** | 0.50 → **0.70** | 0.20 → **0.50** | 0.75 → **0.90** |
| carpet | 5 | 15/5 | 0.93 → **1.00** | 0.60 → **1.00** | 0.33 → **0.53** | 0.60 → **0.87** |
| grid | 5 | 10/3 | 0.95 → **1.00** | 0.50 → **1.00** | 0.20 → **0.20** | 0.60 → **0.90** |
| hazelnut | 4 | 12/8 | 0.88 → **0.81** | 0.50 → **0.88** | 0.50 → **0.92** | 0.75 → **1.00** |
| leather | 5 | 15/6 | 1.00 → **1.00** | 1.00 → **1.00** | 0.20 → **0.47** | 0.47 → **1.00** |
| metal_nut | 3 | 13/4 | 0.50 → **0.75** | 0.50 → **0.75** | 0.54 → **0.69** | 0.23 → **0.77** |
| pill | 6 | 24/1 | 0.96 → **0.50** | 0.50 → **0.48** | 0.12 → **0.17** | 0.33 → **0.58** |
| screw | 5 | 21/8 | 0.65 → **0.56** | 0.59 → **0.81** | 0.14 → **0.24** | 0.71 → **0.90** |
| tile | 5 | 15/6 | 0.50 → **0.85** | 0.50 → **0.97** | 0.53 → **0.47** | 0.60 → **0.87** |
| toothbrush | 1 | 6/2 | 0.42 → **0.50** | 0.50 → **0.50** | 1.00 → **1.00** | 0.83 → **0.83** |
| transistor | 4 | 8/12 | 0.52 → **0.62** | 0.50 → **0.73** | 0.25 → **0.12** | 0.62 → **0.75** |
| wood | 5 | 11/3 | 0.83 → **1.00** | 0.67 → **1.00** | 0.45 → **0.55** | 0.73 → **0.55** |
| zipper | 7 | 21/6 | 0.73 → **0.68** | 0.50 → **0.68** | 0.19 → **0.24** | 0.67 → **0.86** |
| **class avg** | | | 0.73 → **0.76** | 0.56 → **0.81** | 0.29 → **0.38**(14個object) | 0.57 → **0.81** |

class avg=15個object不加權平均;type acc排除只有1種瑕疵類型的toothbrush。

### 限制

- 每個object的test只有十幾到二十幾張，差一兩張圖就會讓數字跳很多;pill只有1張正常圖，toothbrush只有2張，balanced accuracy很不穩。
- toothbrush只有1種瑕疵類型，`type acc`只要沒判成`good`就是1.00,沒有辨識意義。
- `type acc`(object的全部label)與`MCQ cls`(四選一)的選項數不同，不能直接比高低。
- 其餘同A1:單一seed、兩個run的GPU / 精度 / commit不同。

### 偏離規格

無(只讀既有結果，沒有改config或重跑模型)。

---

## <a id="a3"></a>A3. `baseline_native_vlm_lora`的training curve

**狀態**:🟧 待驗證;script尚未寫測試;已commit(`536d3a4`)。

### 摘要

從既有的`train_steps.jsonl`與`run_manifest.json`畫出train loss(每步+20步移動平均)與每個epoch結束時的val NLL。不重跑模型。

### 動機

RQ2.1 Theory 1的結論依賴LoRA有沒有訓練到位;需要看訓了幾個epoch、loss有沒有收斂。

### 變更內容

| 檔案 | 類型 | 說明 |
|---|---|---|
| [scripts/plot_train_curve.py](../scripts/plot_train_curve.py) | 新增 | 畫圖script(matplotlib) |
| [docs/figures/baseline_native_vlm_lora_train_curve.png](figures/baseline_native_vlm_lora_train_curve.png) | 新增(輸出) | 圖檔 |
| [docs/research_logic_note.md](research_logic_note.md#appendix-b) | 修改 | 新增Appendix B(Figure B1),Theory 1的Experiment連過去 |

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-08 02:51–05:08 | 跑`baseline_native_vlm_lora`(T4,fp16) | `ad26c60d0bd65a2a03ba7bf5fd9a7dcd1973cc68` |
| 2026-12-10 | 新增`scripts/plot_train_curve.py`並產生圖 | 跑的時候working tree基於`80c2fc5`;之後commit於`536d3a4` |

### 重跑

```powershell
D:\Program\python.exe scripts/plot_train_curve.py results/20261207-185142-w7_native_vlm_lora/baseline_native_vlm_lora --out docs/figures/baseline_native_vlm_lora_train_curve.png
```

### Script內建檢查

- `train_steps.jsonl`的列數必須等於manifest的`optimizer_steps`(690)。

### Reviewer檢查清單

- [ ] 圖上val NLL為0.812(epoch 1)、0.739(epoch 2,best),與manifest的`train.history`一致。
- [ ] fp16 overflow跳過的步數為1,與manifest的`overflow_skips`一致。

### 當時結果

2個epoch、690個optimizer step;train loss epoch平均0.818→0.518;val NLL 0.812→0.739,第2個epoch仍在下降，未測試更多epoch。

### 偏離規格

無(只讀既有結果)。

---

## <a id="a4"></a>A4. Qwen2.5-VL視覺特徵的linear probe(對照DINOv2 probe)

**狀態**:⬜ 待執行。只有計畫，還沒寫code、還沒跑。

### 摘要

在Qwen2.5-VL-3B自己凍結的視覺特徵上，跑跟`baseline_dinov2_linear_probe`一樣的ridge probe。兩個probe都要存每張圖的預測，報成偵測、辨識兩層。

### 動機

- [RQ2.1 Theory 2 / Path 2b Step 1](research_logic_note.md#rq-2-1-t2-qwen-probe)要回答「換成DINOv2有沒有用」,前提是知道Qwen2.5-VL自己的視覺特徵裡還有沒有瑕疵訊號。
- 現有的比較是系統層級:DINOv2 probe 86類macro-F1 0.765,native LoRA 0.404。兩者同時差了vision encoder和讀出方式(ridge vs. merger + LM),分不出是哪一個造成的。
- probe對probe時，唯一的差別是vision encoder。

### 預期解讀

- Qwen probe ≈ DINOv2 probe:native的視覺特徵本身就有訊號，差距在讀出(merger / LM),回到Theory 1。
- Qwen probe遠低於DINOv2 probe:native的vision encoder丟了瑕疵細節，支持Path 2b(換encoder)。

### 要做的事

1. **Qwen2.5-VL視覺特徵抽取**:目前probe的tower只支援DINOv2與SigLIP / CLIP(`src/models/dual_vision.py`的`SemanticTower`),要新增Qwen2.5-VL vision tower。
2. **兩個probe都存每張圖的預測**:現有的`baseline_dinov2_linear_probe`只存了整體數字，沒有per-sample預測。
   - **2026-12-10確認**:後來的stitch run在同一個pipeline裡會跑同設定的DINOv2 probe,並存`probe_predictions.jsonl`(每列`sample_id`、`label`、`predicted`,`category/defect`格式)。
   - 224px可直接用：`results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16/probe_predictions.jsonl`。data / split / vision / probe config與`baseline_dinov2_linear_probe`完全相同(含bf16、224、pooling、λ),test 302張的sample_id與native run逐張一致。
   - 但數字不完全一樣:該run的probe是macro-F1 0.748 / accuracy 0.801(A100,commit `765b102d`),原probe run是0.765 / 0.811(L4,commit `8f4e2e2f`),302張裡約差3張。兩個commit之間probe程式沒有實質改動(defect_dataset只是把classify選項抽成函式),推測是GPU不同造成bf16特徵的數值差;未驗證。
   - 518px另有一份:`results/20261206-140023-hires518-2stage-lora/stitch_dinov2_resampler_hires518_2stage_lora/probe_predictions.jsonl`(T4、fp16,macro-F1 0.778)。
   - 結論:DINOv2這邊可以不重跑，直接用224px那份;報告時註明用的是哪個run的probe(0.748,不是0.765)。Qwen2.5-VL probe仍要新跑。
3. **報成兩層**:偵測(`good` vs. 瑕疵的binary)與辨識(瑕疵類型),指標跟research note的Table 1 / Table 2一致，可沿用`scripts/defect_presence_prf.py`、`scripts/per_object_breakdown.py`的定義。

### 需要先決定的設計

| 項目 | 選項 | 備註 |
|---|---|---|
| 特徵取哪一層 | (a) ViT輸出(merger之前);(b) merger輸出(LM實際看到的token) | (b)最貼近native LoRA的設定;(a)與DINOv2較對等。可兩個都跑 |
| 解析度 | native的448×448;或DINOv2的224 | 建議用native的448,測的就是native實際用的特徵 |
| pooling | DINOv2用`[cls, mean, max]`;Qwen2.5-VL的ViT沒有CLS | 為了公平，兩邊可都改成`[mean, max]`,DINOv2 probe也照這個重跑 |
| split / λ / standardize | 照`baseline_dinov2_linear_probe.yaml` | 同seed 0 group split、同λ清單 |

### 需要的資源

- 要GPU抽特徵:Qwen2.5-VL-3B的vision端、1669張圖。建議用Colab。
- probe本身是closed-form ridge,CPU就夠。

### 驗收條件

- [ ] 兩個probe的test樣本數都是302,而且跟native run是同一批圖(逐張比對sample_id)。
- [ ] DINOv2 probe重跑後，86類macro-F1與原run(0.765)一致;如果改了pooling,記為deviated並存config diff。
- [ ] 兩個probe都輸出per-sample預測，並報出偵測、辨識兩層。
- [ ] 每個run的manifest記錄checkpoint hash、git commit、預期與實際樣本數。

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-01 15:14–15:16 | 原`baseline_dinov2_linear_probe__bf16` run(session `20261201-071440-full`) | `8f4e2e2f506bd38bee3eea9c488603a8ec7030cb` |
| 2026-12-10 | 列入計畫 | 尚未實作 |


---

## <a id="a5"></a>A5. Stitch run的偵測與辨識(兩層指標)

**狀態**:🟧 待驗證;沿用A1、A2的script(只改了per_object_breakdown加pooled type acc),已commit(`536d3a4`)。

### 摘要

把A1(precision / recall、balanced accuracy)與A2(逐object、type acc)的script套到7個DINOv2 stitch run,和native lora放在同一張表。不重跑模型。

### 動機

- [RQ2.1 Path 2b Step 2](research_logic_note.md#rq-2-1-t2b-step2)要比較stitch和native,需要跟Theory 1一樣的兩層指標(偵測、辨識)。
- 總排行表只有accuracy與86類macro-F1,看不到balanced accuracy與只看瑕疵圖的type acc。

### 變更內容

| 檔案 | 類型 | 說明 |
|---|---|---|
| [scripts/per_object_breakdown.py](../scripts/per_object_breakdown.py) | 修改 | `class_average`多輸出`type_acc_pooled`與`n_defective_type_acc_pooled` |
| `results/defect_presence_prf/stitch_vs_native_lora.json` | 新增(輸出) | native lora + mlp_qwen、resampler_hires518_2stage、resampler_2stage_lora、resampler_hires518_2stage_lora |
| `results/per_object_breakdown/stitch_vs_native_lora.json` | 新增(輸出) | 同上5個run |
| `results/defect_presence_prf/stitch_resampler_pairs.json` | 新增(輸出) | resampler、resampler_lora、resampler_2stage |
| `results/per_object_breakdown/stitch_resampler_pairs.json` | 新增(輸出) | 同上3個run |
| [docs/research_logic_note.md](research_logic_note.md#rq-2-1-t2b) | 修改 | Path 2b重寫:Table 3–5、Analysis、Follow-up,Findings F4–F6 |

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-01 15:16、16:40起 | wave3:mlp_qwen、resampler(L4,bf16) | `8f4e2e2f506bd38bee3eea9c488603a8ec7030cb` |
| 2026-12-06 13:34、13:47起 | wave4:resampler_2stage、resampler_hires518_2stage(A100,bf16) | `42e2a42c` |
| 2026-12-06 14:39、14:53起 | wave5:resampler_lora、resampler_2stage_lora(A100,bf16) | `765b102d` |
| 2026-12-06 22:00起 | resampler_hires518_2stage_lora(T4,fp16) | `0ba42198` |
| 2026-12-10 | 套用A1 / A2 script,跑出A5結果 | 跑的時候working tree基於`80c2fc5`;之後commit於`536d3a4` |

run的時間取自各自manifest的`started_at`(UTC換成UTC+8)。

### 重跑

```powershell
D:\Program\python.exe scripts/defect_presence_prf.py --mmad-json <mmad.json路徑> --out results/defect_presence_prf/stitch_vs_native_lora.json results/20261207-185142-w7_native_vlm_lora/baseline_native_vlm_lora results/20261201-071440-full/stitch_dinov2_mlp_qwen__bf16 results/20261206-053428-full/stitch_dinov2_resampler_hires518_2stage__bf16 results/20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16 results/20261206-140023-hires518-2stage-lora/stitch_dinov2_resampler_hires518_2stage_lora
```

```powershell
D:\Program\python.exe scripts/defect_presence_prf.py --mmad-json <mmad.json路徑> --out results/defect_presence_prf/stitch_resampler_pairs.json results/20261201-071440-full/stitch_dinov2_resampler__bf16 results/20261206-063945-full/stitch_dinov2_resampler_lora__bf16 results/20261206-053428-full/stitch_dinov2_resampler_2stage__bf16
```

`per_object_breakdown.py`用同樣的run清單，輸出改成`results/per_object_breakdown/`下的同名檔。

### Script內建檢查

同A1、A2(mmad.json hash、選項重建、樣本數)。

### Reviewer檢查清單

- [ ] 每個run的Binary accuracy等於該run manifest的`classify.anomaly_accuracy`(總排行表的「異常判定Acc」):mlp_qwen 0.699、resampler 0.901、resampler_2stage 0.871、hires518_2stage 0.950、resampler_lora 0.626、2stage_lora 0.950、hires518_2stage_lora 0.907。
- [ ] research note Table 4、Table 5的數字與輸出JSON一致;cross-image cosine、swap ΔNLL、val NLL取自各run manifest的`diagnostics`與`train`。
- [ ] native lora的數字與A1、A2一致。

### 限制

- 單一seed。
- run之間GPU / 精度 / commit不同(見時間軸)。
- Stage 1含86類CE,兩階段的效果混了label監督;消融尚未跑。

### 偏離規格

無(只讀既有結果)。

---

## <a id="a6"></a>A6. native LoRA 5 epoch的兩層指標(偵測、辨識、逐object)

**狀態**:🟧 待驗證;沿用A1、A2的script,沒有改code;輸出未commit(`results/`被ignore)。

### 摘要

把A1(`defect_presence_prf.py`)與A2(`per_object_breakdown.py`)套到Wave 13的`baseline_native_vlm_lora__bf16__epochs5`,取代research note裡原本2 epoch的native LoRA數字(Table 1、2、A1)。不重跑模型。

### 動機

- research note的LoRA一律改用5 epoch版本;Wave 13的`wave13_report.md`只有pooled的偵測balanced accuracy與type acc,沒有MCQ / Binary的P/R、confusion counts與逐object表。

### 變更內容

| 檔案 | 類型 | 說明 |
|---|---|---|
| `results/defect_presence_prf/native_zero_vs_lora_e5.json` | 新增(輸出) | native zero與LoRA 5ep的MCQ / Binary P/R、balanced accuracy、confusion |
| `results/per_object_breakdown/native_zero_vs_lora_e5.json` | 新增(輸出) | 同上兩個run的逐object表與class average |
| [docs/research_logic_note.md](research_logic_note.md#t1) | 修改 | Table 1、2、A1改成LoRA 5ep |

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-10 19:35–22:33 | 跑`baseline_native_vlm_lora__bf16__epochs5`(L4,bf16,5 epoch) | `3078560d8929b5795f6fa46e4af98af5c94eccf5` |
| 2026-12-11 | 套用A1 / A2 script,跑出A6結果 | 跑的時候HEAD為`9839e0b` |

### 重跑

```powershell
D:\Program\python.exe scripts/defect_presence_prf.py --mmad-json <mmad.json路徑> --out results/defect_presence_prf/native_zero_vs_lora_e5.json results/20261201-071440-full/baseline_native_vlm_zero__bf16 results/w13l4-native-lora-e5/baseline_native_vlm_lora__bf16__epochs5
```

`per_object_breakdown.py`用同樣的run清單，輸出改成`results/per_object_breakdown/native_zero_vs_lora_e5.json`。

### Reviewer檢查清單

- [ ] LoRA 5ep的Binary accuracy 0.871、balanced accuracy 0.870、type acc 0.455,與`results/wave13_summary/wave13_report.md`一致(Det BalAcc 0.870、type_acc 0.455)。
- [ ] Table 1、2、A1的數字與輸出JSON一致。

### 偏離規格

無(只讀既有結果)。


---

## <a id="a7"></a>A7. 兩種視覺前端的記憶體與計算成本(解析式)

**狀態**:🟧 待驗證;新script未寫測試;尚未commit。

### 摘要

在同一顆Qwen2.5-VL-3B語言端下，比較native視覺前端(ViT + merger)與DINOv2 + resampler的參數量、權重大小(bf16 / INT8 / INT4)、KV cache與每張圖的prefill GFLOPs。純解析式，不載權重、不用GPU。

### 動機

- 3.1發現DINOv2前端(約94M)比native前端(約0.67B)小很多卻辨識更好;要把「小」拆成記憶體與計算兩種成本，並用數字確認。
- 之後要上Google AI Edge / Qualcomm AI Hub量實機latency與記憶體(research note O16),這份是對照用的理論值。

### 變更內容

| 檔案 | 類型 | 說明 |
|---|---|---|
| [scripts/frontend_cost.py](../scripts/frontend_cost.py) | 新增 | 沿用`scripts/benchmark_latency.py`的closed form(其測試已對過HF module參數量);stitch的projector參數與視覺token數取自Wave 13 manifest |
| `results/frontend_cost/frontend_cost.json`、`.md` | 新增(輸出) | 4個variant的完整數字，含git commit |
| [docs/research_logic_note.md](research_logic_note.md#s3-5) | 修改 | 新增3.5、Table 8、F9、O16、O17;Section 4的表格改號為9–11 |

### 時間軸與commit

| 時間(UTC+8) | 事件 | commit |
|---|---|---|
| 2026-12-10 | Wave 13 stitch / native run(提供projector參數、視覺token數、native pixel設定) | `3078560d8929b5795f6fa46e4af98af5c94eccf5` |
| 2026-12-11 | 新增`scripts/frontend_cost.py`並跑出A7結果 | 尚未commit(HEAD為`9839e0b`) |

### 重跑

```powershell
D:\Program\python.exe scripts/frontend_cost.py --out-dir results/frontend_cost
```

### Reviewer檢查清單

- [ ] native前端668.7M + LM 3085.9M = 3754.6M,等於`benchmark_latency.py`註解裡的HF總參數量3,754,622,976。
- [ ] DINOv2 86.6M + resampler 7,141,120 = 93.7M。
- [ ] 解析度與token數:native 448×448 → 1024 patch → 256 token;stitch 64 token。

### 當時結果

| 前端 | 前端參數 | 整體權重bf16 (MiB) | KV cache (MiB) | 前端GFLOPs | 總prefill GFLOPs |
|---|---|---|---|---|---|
| native, 448 | 668.7M | 7161 | 13.5 | 1342.9 | 3517.2 |
| DINOv2 + resampler, 224 | 93.7M | 6065 | 6.75 | 47.1 | 1123.4 |
| DINOv2 + resampler, 518 | 93.7M | 6065 | 6.75 | 304.2 | 1380.5 |

### 限制

- 解析式，不是實機量測;不含decode、不含projector的GFLOPs(低於LM prefill的1%)、不含activation記憶體。
- 假設LoRA在推論時已合併。

### 偏離規格

無(只讀config與manifest)。
