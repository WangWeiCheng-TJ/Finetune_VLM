# Wave 6協定：未見瑕疵類型的漏檢與解釋測試(Unseen-Defect Escape Test)

本檔在跑任何Wave 6實驗之前寫好並commit，鎖定未見瑕疵清單、判定器、指標與5條裁決準則。來源是Gemini與Claude兩輪對攻後的共識(`tsmc_debate_r2_claude.md`第5節)。跑完之後只能照這裡的規則讀數字，不能回頭改規則或換seed重抽。

## 1. 要回答的兩個問題

1. 製程或機台變更冒出訓練集沒看過的瑕疵形態時，四種判定器在val正常圖10%誤報預算下鎖好門檻，誰在未見瑕疵上漏得最少？
2. 被攔下的未見瑕疵，VLM寫出的caption是在描述新形態，還是在套訓練集的舊句型？

目前repo的數字全部是封閉類別(86個標籤在train裡都有)，對這兩題一句話都說不出來。

## 2. 資料切分

設定在`split.holdout_defects`(`src/data/split_guard.py`的`holdout_defect_split`)：

- `mode: one_per_category`：瑕疵類型(不含`good`)≥`min_defects_in_category: 3`的category，各用`random.Random("0:holdout:<category>").choice(排序後的瑕疵名稱)`抽1種。toothbrush只有`defective`一種，不參與。
- 抽中類型的所有影像只進test；其餘影像照原本的`source_image`分組切法(ratios 0.6/0.2/0.2、`split.seed: 0`)切進train/val/test。函式內先比對merged group有沒有跨到已見與未見兩邊，再對train/val做兩次獨立的零外洩assert。
- `run_manifest.json`的`data.holdout`記錄抽中清單與各split預期/實際張數；`counts`另外記`holdout_train_unseen`(預期0)、`holdout_val_unseen`(預期0)、`holdout_test_unseen`、`holdout_test_seen`與`holdout_seen_records`，任何一項不符就assert失敗。
- `classify`題的選項只列該category的已見標籤(含`good`)，未見類型的名稱不會從選項文字洩漏；未見影像在這題的正確行為是「不選`good`」，所以它的`answer`是null，不進swap診斷的NLL。
- Stage 1的暫時分類頭只有已見的72類(86類扣掉14種未見)。

### 2.1 DS-MVTec在seed=0抽出的14種未見瑕疵

`tests/test_unseen_defect_escape.py`用DS-MVTec的86個標籤重算一次，必須與下表一致。

| category | 未見瑕疵 | 類型 |
| :--- | :--- | :--- |
| bottle | `broken_small` | structural |
| cable | `bent_wire` | structural |
| capsule | `scratch` | structural |
| carpet | `color` | structural |
| grid | `thread` | structural |
| hazelnut | `crack` | structural |
| leather | `fold` | structural |
| metal_nut | `bent` | structural |
| pill | `combined` | structural |
| screw | `thread_top` | structural |
| tile | `oil` | structural |
| transistor | `bent_lead` | structural |
| wood | `scratch` | structural |
| zipper | `broken_teeth` | structural |

`logical_labels`事先列6個：`cable/cable_swap`、`cable/missing_cable`、`cable/missing_wire`、`capsule/faulty_imprint`、`pill/faulty_imprint`、`transistor/misplaced`。判準是MVTec LOCO的定義：缺件、錯位、錯置、印字缺漏，每個局部patch單看都正常，異常在全域結構或語意。

seed=0抽中的14種全部是structural，所以`unseen_logical`子集是空的，logical與structural的拆分只在已見瑕疵上有數字。這是事先抽籤的結果，不為了湊logical樣本換seed重抽；Round 2預期的「kNN漏掉`cable_swap`這類logical anomaly」在這個切分下只能從已見類型間接看。

張數以run的`holdout_test_unseen`報帳為準；依MVTec AD公開的各瑕疵張數估計約290張未見瑕疵影像，漏檢0張時Clopper-Pearson 95%上界約1.3%。

### 2.2 已知的限制

- MMAD原生的MCQ沒有改。已見影像的Defect Classification題，干擾選項的文字可能出現未見類型的名稱(例如hazelnut題目裡的`Crack.`)，模型在訓練時會把它當錯誤選項看到。classify題的選項沒有這個問題。
- 3個seed只改`run.seed`(初始化與資料順序)；`split.seed`與抽中清單不變，三次run的test影像完全相同，才能成對比較。

## 3. 四種判定器

異常分數越高越像瑕疵。門檻全部在val正常圖上鎖：取第k+1大的分數當門檻t，k=floor(`fpr_budget`×val正常圖張數)，`fpr_budget: 0.10`；分數嚴格大於t才攔下，所以val誤報不會超過10%。test只讀不調。

| 代號 | 分數 | 來源 |
| :--- | :--- | :--- |
| A_vlm | 1-p(good) | classify題字母log-prob在該題選項內重新正規化 |
| B_probe | 該category已見瑕疵標籤最高分減`good`分 | 凍結DINOv2的cls+mean+max特徵，ridge probe用val Macro-F1選好的lambda重訓 |
| C_knn | 影像所有patch到最近正常patch距離的最大值 | memory bank是同category的train正常圖全部patch，與`colab/plot_diagnostics.py`的kNN-to-normal熱圖同一個距離 |
| D_cascade | A OR C | 任一個超過自己的門檻就攔下，規則事先鎖定，不看test挑組合 |

門檻是所有category共用一個，沒有逐類別調。

## 4. 指標

- 漏檢率與Clopper-Pearson 95%區間，子集：`all`、`seen`、`unseen`、`seen_structural`、`seen_logical`、`unseen_structural`、`unseen_logical`。
- test正常圖誤報率(同樣附區間)與val誤報率。
- AUROC：test正常圖對各子集瑕疵圖，A/B/C各算一次；D沒有連續分數，不算AUROC。
- A與C在未見瑕疵上的exact McNemar：只數「A攔C漏」與「C攔A漏」兩種不一致的影像。

## 5. 解釋忠實度

只看被`explain_on: cascade`(也就是D)攔下的未見瑕疵影像：

1. 型態詞recall：VLM生成的caption對參考caption的`eval.keywords.morphology`命中率，對照組是`knn_captions`(用同一組probe特徵從train檢索最近鄰影像的caption)。train裡沒有未見類型的caption，檢索基線只能套舊句型。
2. 九宮格方位：GT mask(`rbg_mask`)質心落在3×3格的哪一格。caption裡的`top/upper`、`bottom/lower`、`left`、`right`決定列與欄，`center/centre/middle`補上沒被指定的那一軸；只講一軸(例如`left side`)時整欄都算命中。沒有方位詞算沒命中。盲猜下限取「9格加3個只講列、3個只講欄」這15種固定說法裡，在同一批影像上命中率最高的那一種，另附均勻猜1/9。
3. 錯誤歸類：VLM在classify題把每個未見瑕疵歸到哪個已見標籤(含`good`)，以及probe在86類中的預測，看是不是系統性塞進某一類。

## 6. 事先寫死的5條裁決準則

`src/engine/unseen_eval.py`的`verdicts`與`aggregate`照下面的定義自動判讀，寫進`unseen_report.json`的`verdicts`。

1. C在未見瑕疵的漏檢張數少於A，且exact McNemar p<0.05：檢測交給與類型無關的視覺閘門，閘門用凍結特徵、與VLM訓練解耦。
2. A在未見瑕疵的漏檢張數不多於C：VLM可以保有檢測決策，額外的閘門是多餘成本。
3. A與C中較好的那個(未見漏檢較少，同數再比test誤報)記為best；D的未見漏檢≤0.5×best的未見漏檢，且D的test誤報減best的test誤報≤5個百分點：級聯是架構答案。best已經0漏檢時判為資料不足。
4. 在被攔下的未見瑕疵上，VLM型態詞recall不高於`knn_captions`：VLM在新瑕疵上是在檢索句型，「LM for Explain」在本repo未被證明，下一輪降級為「VLM只輸出受控詞表屬性」。
5. 3個seed之間，A或C的已見瑕疵漏檢率範圍(最大減最小)大於A與C未見漏檢率平均值的差距：結論改寫為「無法區分」，不硬排名次。單一run只記錄數字(`pending_multi_seed`)，由`aggregate`合併判讀。

## 7. 執行

```powershell
# 本地toy(CPU，tiny random模型)：toy_unseen.yaml把min_defects_in_category放寬成2
D:\Program\envs\pytorch\python.exe -m src.engine.pipeline --config configs/unseen_dinov2_resampler_hires518_2stage.yaml `
    --overlay configs/overlays/toy_tiny.yaml --overlay configs/overlays/toy_unseen.yaml ...
# 3個seed的裁決準則5
D:\Program\envs\pytorch\python.exe -m src.engine.unseen_eval aggregate --reports <seed0>/unseen_report.json `
    <seed1>/unseen_report.json <seed2>/unseen_report.json --out rule5.json
```

- `configs/unseen_dinov2_resampler_hires518_2stage.yaml`：518px凍結LLM(Wave 4的p(good) AUROC 0.986版)。
- `configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml`：同一份設定加`llm.lora`，看LoRA的高信心會不會變成未見瑕疵上的漏檢。
- Colab notebook開`RUN_WAVE6=True`；`WAVE6_SEEDS = [0, 1, 2]`時seed 1、2各加`configs/overlays/seed1.yaml`、`seed2.yaml`另開session跑。
- 每個run多寫`unseen_report.json`與`unseen_predictions.jsonl`(val與test每張影像的三個分數、四個判定、caption、最近鄰caption、GT格)，兩者都列在`run_manifest.json`的artifact並附SHA256；`verify_manifest`缺任一個就報錯。

## 8. 這一波不做的事

不追Macro-F1，不開Vision-LoRA，不做template差分，不把熱圖注入Resampler。每一項都會讓結果無法歸因，或在MVTec上量不到晶圓廠的物理；等這一波的數字出來再決定。

## 9. Wave 6.5增補(Round 3之後、跑任何held-out run之前加入)

第1~8節不動，5條準則仍是唯一的事先裁決。Round 3提出三個缺口(`docs/tsmc_vlm_debate_report.md`第三節)，這一節補三件事，判讀方式同樣在跑之前寫死。

### 9.1 第五個判定器E = A OR B

- `E_vlm_or_probe`：A或B任一個超過自己在val鎖好的門檻就攔下，與D同樣沒有連續分數、不算AUROC。A、B的門檻與第3節相同，沒有為E另外調。
- 動機：Round 2在封閉類別test上看到VLM漏9張、probe漏12張、只重疊2張，兩者OR剩2/219；D卻選了A OR C。
- `unseen_report.json`的`mcnemar_D_vs_E`對未見與已見瑕疵各做一次exact McNemar(只數「D攔E漏」與「E攔D漏」)。
- 判讀：E在未見瑕疵少漏、且p<`mcnemar_alpha`時，級聯的另一半改用probe(全域池化特徵)；兩者不顯著時，報「D、E無法區分」，不挑數字較好的那個寫進架構。

### 9.2 只用val擬合的溫度校正(A_cal)

- `unseen_eval.calibration`：`t_min: 0.05`、`t_max: 20.0`、`ece_bins: 10`、`confident_p: 0.9`。
- T是讓val classify題答案字母的平均NLL最小的單一純量；log-prob除以T等於logit除以T(log normaliser在選項內的softmax裡抵銷)，NLL對1/T是凸函數，在`[1/t_max, 1/t_min]`做有界一維搜尋。test的log-prob不進這個函式，`tests/test_unseen_defect_escape.py`把test改成任意值後檢查T不變。
- T凍結後套到val與test：報NLL、ECE、p≥0.9預測數與答對率、AUROC(test正常圖對all/seen/unseen瑕疵)，以及在val正常圖重鎖門檻後的漏檢率與誤報率。T=1那一組必須與A完全一致(同一個門檻、同樣的未見漏檢)。
- 每個有classify題的stitch run都寫`val_classify_logprobs.jsonl`；Wave 6.5之前的run沒有這個檔，`calibrate`子命令只報test在T=1的數字，不在test上擬合T。
- 判讀：(1)test ECE下降、p≥0.9答對率接近0.9，代表高信心是溫度問題；(2)AUROC變動小於0.005且未見漏檢沒有下降，代表校正修的是回報的信心，不是攔截能力，LoRA與凍結LLM在漏檢上的比較仍看AUROC與3個seed。

### 9.3 顯式logical未見測試

- `configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml`：`mode: explicit`，held-out清單就是第2.1節事先列的6個`logical_labels`。MVTec AD的`metal_nut/flip`不在DS-MVTec的標籤裡，所以不列。4個相關category都還保有已見瑕疵類型(cable 5種、capsule 4種、pill 5種、transistor 3種)。
- 這個run的`unseen`子集全部是logical，回答seed=0切分答不了的那一題：patch級的C與全域池化的B，誰在logical anomaly上漏得多，以及E是否補上D的缺口。
- 判讀：B與C在未見logical瑕疵上的漏檢張數直接列出、只記數字；架構上的判讀照9.1看D vs E，在這個全logical的切分上E顯著少漏，才把「patch級kNN對logical anomaly有結構性盲點」寫進架構。

### 9.4 3-shot新瑕疵導入

- `configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml`與Wave 6 LoRA版只差`split.holdout_defects.train_k_shot: 3`：同樣14種held-out類型，每種用`random.Random("0:fewshot:<label>")`抽3個merged group進train，val零張，其餘進test。已見影像的切法與0-shot完全相同(測試逐張比對)。
- 新類型會出現在classify選項與Stage 1分類頭裡，答案不再是null。`counts.holdout_train_unseen`預期值是那3個group的影像數，`holdout_val_unseen`預期0；`verify_manifest`兩項都比對。
- `unseen_report.json`的`fewshot`：VLM與probe在新類型上的Macro-F1(以全部test影像算precision)、recall、逐類recall，以及兩者在新類型影像上逐張對錯的exact McNemar。VLM已知物件類別、只在該類選項裡選；probe在全部標籤裡選，題目較難。
- 判讀：probe的新類型recall不低於VLM，新瑕疵導入走分類器(ADC)那條路，VLM維持描述的角色；VLM較高且McNemar p<0.05，才把「新瑕疵導入」算成VLM的位置。

### 9.5 執行

```powershell
# 本地toy：logical config疊toy_unseen_explicit.yaml(顯式清單換成widget/hole)，3-shot config疊toy_unseen.yaml
D:\Program\envs\pytorch\python.exe -m src.engine.pipeline --config configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml `
    --overlay configs/overlays/toy_tiny.yaml --overlay configs/overlays/toy_unseen_explicit.yaml ...
# 已完成的run重算溫度校正(唯讀；沒有val_classify_logprobs.jsonl時只報test的T=1數字)
D:\Program\envs\pytorch\python.exe -m src.engine.unseen_eval calibrate --run-dir <RUN_DIR> --out calibration.json
```

Colab notebook開`RUN_WAVE6_5=True`；`WAVE6_SEEDS`同樣套用到這2組。
