# 晶圓廠瑕疵檢測與解釋VLM：Gemini與Claude三輪對攻報告

場景是台積電的晶圓、SEM與AOI影像：一半是Vision for Defect(有沒有瑕疵、是哪一類)，一半是LM for Explain Defect(給製程工程師看的解釋)。三輪對攻都以本repo的15組全量DS-MVTec run為證據：Round 1由Gemini提主張，Round 2由Claude從`predictions.jsonl`與`probe_predictions.jsonl`逐題重算後反駁，Round 3由Gemini反擊三刀。這份文件依序保留三輪的論點，接著寫雙方收斂的產線架構，以及Wave 6、Wave 6.5的實驗設計與Wave 6.5在現有run上已經算得出的數字。

Round 1與Round 2的原文在repo外的工作目錄(`tsmc_debate_r1_gemini.md`、`tsmc_debate_r2_claude.md`)，這裡整理其論點與數字。Round 3沒有留下原文，三刀的內容以`.staging/wave6_5_brief.md`的記錄為準；第三節每一刀後面附的數字都是這次用`src/engine/unseen_eval.py`重算的。

---

## 一、Round 1：Gemini的四個主張

### 1.1 共同前提(15組run已經證明的事)

- 2×2消融鎖定了訓練順序：單階段+凍結LLM的Resampler是Macro-F1 0.328、swap ΔNLL 0.382、跨圖cosine 0.948(坍縮)；單階段直接開LLM-LoRA(r=8)掉到0.146，ΔNLL只剩0.008，模型不看圖、走文字捷徑，MCQ Description反而升到0.880；兩階段(先做視覺端InfoNCE與分類對齊)+凍結LLM是0.475，518px版0.567；兩階段+LLM-LoRA在224px拿到全場最高的0.641(Acc 0.719、MCQ 0.881、ROUGE-L 0.654、跨圖cosine 0.193)。
- 雙視覺(SigLIP+DINOv2串接後接Resampler)只有0.242，遠低於純DINOv2的0.475。Gemini的解釋是SigLIP的跨圖cosine高達0.664，稀釋了DINOv2(0.274)的細粒度紋理。
- 冠軍run剩下的85張錯誤裡，50張是DINOv2 probe答對、VLM答錯(`error_cases.md` Section b)。高信心錯誤裡有三種產線最怕的情況：高信心漏檢(`cable_swap/004` p=1.00、`capsule/faulty_imprint/004` p=0.99、`screw/thread_side/000` p=0.94，全部判`good`並寫出`No defect is visible`)、正常圖上的高信心幻覺(`hazelnut/good/036` p=0.94，寫出左上有白色塊狀瑕疵)、方位與近似形態混淆(`leather/cut/006`把lower left寫成upper left)。

### 1.2 四個主張

1. **Vision for Defect**：凍結通用SSL特徵+Golden Reference差分(`[Query, Query − Golden]`雙流進Resampler，對應D2D/D2DB的物理)+DINOv2最後4層的Vision-LoRA，優於從頭訓練專用ViT或硬塞多個編碼器。
2. **Kill False Escape**：不能用對稱cross-entropy訓產線VLM。檢測與解釋要解耦：PatchCore或kNN異常圖當第一道、召回率99.5%以上的閘門，Top-K異常patch座標注入Resampler query，再加非對稱的漏檢懲罰。
3. **LM for Explain**：放棄BLEU/ROUGE導向的微調，改成Evidence-First的結構化JSON(先輸出格點座標，再寫解釋)，用DINOv2熱圖算IoU交叉驗證，並以Contrastive Visual-Faithfulness Loss直接優化swap ΔNLL。
4. **Wave 6排序**：先跑518px+2-stage+LLM-LoRA衝0.70；再做Reference-Diff Resampler(用MMAD的`similar_templates`)；再做熱圖引導的Grounded Localization-then-Explain。

---

## 二、Round 2：Claude逐題重算後的修正與反駁

### 2.1 四個被修正的共同前提

| 議題 | Round 1的讀法 | 逐題重算的結果 | 對產線的意義 |
| :--- | :--- | :--- | :--- |
| 0.641 vs 0.765公不公平 | 冠軍已逼近probe，`alignment bottleneck`警報消失 | classify題只給該category的2~9個選項(等於告訴VLM物件類別)，probe是86類直接argmax、不給類別(Acc 0.811)；VLM做較簡單的題目仍輸Acc 0.092。警報門檻是0.15，0.748−0.641=0.107剛好低於門檻 | 瓶頸縮小了，沒有消失 |
| 誰漏檢比較多 | Section b顯示VLM漏得比probe多 | Section b只篩「VLM錯、probe對」，屬循環論證。全部攤開：VLM漏9/219(4.1%，1.9~7.7%)、probe漏12/219(5.5%)，只重疊2張；兩者OR剩2/219(0.9%)、誤報9/83 | 兩種讀法的漏檢互補；OR規則是看完test才挑的，只能當要事先鎖定再驗的假設 |
| 控漏檢時誰是冠軍 | Macro-F1冠軍全面最強 | 以p(good)當異常分數：518px凍結LLM的AUROC 0.986，漏檢壓到≤1張時誤報24.1%；LoRA冠軍AUROC 0.966，同條件誤報45.8%；p≥0.9的預測從115題增加到169題 | 產線調門檻看排序與校準，不看Macro-F1 |
| D2D差分做不做得到 | 可用`similar_templates`直接做 | 那些template在未下載的MVTec-AD子集，而且是檢索出的相似圖，沒有sub-pixel對位；MVTec的screw、metal_nut擺放角度各不相同，相減只量到對位誤差 | 晶圓D2D靠機台座標與對位，還有光罩repeater這個相減後消失的死角，在MVTec上量不到 |

另外兩點：每個標籤在302張test裡中位數只有3張，0.05左右的Macro-F1差距在這個test集上不能排名(冠軍對518px凍結版的paired bootstrap區間約[0.016, 0.128]，全部run只有seed 0)；Round 1寫的518px「MCQ 0.967」其實是Anomaly Detection子題，MCQ總分是0.831。

### 2.2 四個戰場的攻防與當時的裁決

| 戰場 | Gemini(Round 1) | Claude(Round 2) | 雙方接受的結論 |
| :--- | :--- | :--- | :--- |
| Vision for Defect | DINOv2+D2D差分+Vision-LoRA最後4層 | 2048px SEM縮到518px，每個token約涵蓋原圖55×55 px，奈米級particle只佔一小部分token；Vision-LoRA每重訓一次，同一顆DINOv2的kNN memory bank與門檻都要重建；雙視覺的probe是0.773~0.776，比純DINOv2高，0.242是串接後的投影端訓壞了(誤報62/83)；inline偵測該用對位差分+小型CNN/Swin | inline高吞吐偵測交給專用CNN/Swin；VLM的位置在複檢站(Review)的SEM裁切圖；要開Vision-LoRA就與凍結的檢測路徑完全分開 |
| Kill False Escape | PatchCore/kNN閘門(99.5%召回)+熱圖注入Resampler+非對稱loss | patch級kNN的已知弱點正是`cable_swap`這類logical anomaly，Round 1舉的三張漏檢probe全攔到；219張瑕疵圖連0漏檢時95%上界都還有1.7%，99.5%驗不出來；製程飄移時錯的熱圖注入query，幻覺會帶著看似有據的座標；非對稱loss在排序變差的分數上只會把曲線推向高誤報 | 先在val上依誤報預算鎖門檻，用異質讀法OR級聯；Gemini補充：kNN熱圖不灌進Resampler，改當獨立的飄移警報(整張距離異常升高就轉人工) |
| LM for Explain | 結構化JSON+DINOv2熱圖IoU+faithfulness loss | 用同一顆DINOv2的熱圖驗VLM的定位是循環論證，MMAD有1,226張GT mask可以直接驗；swap ΔNLL是repo唯一的獨立盲測指標，拿來當loss就沒有盲測了；DS-MVTec的caption全是外觀，沒有任何根因標註，影像微調學不出製程根因 | VLM輸出受控詞表的外觀屬性(形態、位置、尺寸)，定位對GT mask驗；根因走「屬性+wafer map pattern+機台commonality → 檢索歷史yield case → LLM附case ID整理」，查無相似case就不輸出根因 |
| 產線還需要VLM嗎 | VLM可同時負責檢測與解釋 | 封閉類別上VLM(0.641，類別已給)打不過一層linear probe(0.765，86類)，現階段像文字包裝紙；它唯一可能的位置是分類器沒看過的新瑕疵類型 | 已知類別交給ADC分類器；製程或機台變更冒出新形態時，VLM才有機會用外觀屬性描述並攔下 |

### 2.3 Round 2砍掉兩個提案、只留一個實驗

- 518px+2-stage+LoRA的config在commit `0ba4219`就寫好了，L4上約16分鐘，順手跑完並加3個seed即可，不佔Wave 6名額。
- Reference-Diff Resampler：資料不在、沒有對位、碰不到repeater，跑出來不論正負都回答不了晶圓廠的問題。
- Grounded Localization-then-Explain一次改三件事、無法歸因，只留「對GT mask算定位」這個評估。
- 唯一的Wave 6實驗是未見瑕疵類型的漏檢與解釋測試(第五節)。

---

## 三、Round 3：Gemini的三刀反擊與這次的核對

### 3.1 第一刀：VLM OR Probe的矛盾

**Gemini**：Round 2自己算出互補性最強的是VLM OR probe(9、12只重疊2，OR剩2/219)，事先鎖定的級聯D卻是VLM OR kNN。

**核對**：這一刀成立。D選kNN的理由是它與類型無關，理論上對新瑕疵最穩；但Round 2手上唯一的互補證據是A與B。兩點但書：9/12/2用的是probe在86類上的argmax是否為`<category>/good`，Wave 6的B是margin分數加val鎖門檻，兩者不完全相同；那組數字也是在test上事後算的。

**處置**：`unseen_eval.py`加上第五個判定器`E_vlm_or_probe`(A OR B，各自沿用val鎖好的門檻)，並對未見、已見瑕疵各做一次D vs E的exact McNemar。5條準則已在跑之前鎖定，E只報數字與事先寫好的判讀(`docs/wave6_unseen_protocol.md`第9.1節)，不追加成第6條準則。

### 3.2 第二刀：用一張outlier判LoRA死刑，以及Temperature Scaling

**Gemini**：Round 2「漏檢≤1張時誤報45.8% vs 24.1%」只看一個operating point，可能被一兩張極端影像決定；LoRA的過自信(p≥0.9暴增、低漏檢區誤報高)也許只要在val擬合一個溫度T就能修好。

**核對一：單一operating point確實脆弱。** 在test上掃門檻(事後計算，只做相對比較)：

| 允許的漏檢張數(/219) | LoRA冠軍(224px)誤報率 | 518px凍結LLM誤報率 |
| ---: | ---: | ---: |
| 0 | 54.2%(45/83) | 42.2%(35/83) |
| 1 | 45.8%(38/83) | 24.1%(20/83) |
| 2 | 42.2%(35/83) | 24.1%(20/83) |
| 3 | 33.7%(28/83) | 16.9%(14/83) |
| 4 | 14.5%(12/83) | 13.3%(11/83) |
| 5 | 7.2%(6/83) | 10.8%(9/83) |

Round 2引用的45.8%與24.1%重算一致，但允許5張漏檢時順序就反過來。LoRA的三個最低分瑕疵是`transistor/damaged_case/002`、`cable/cable_swap/004`、`cable/poke_insulation/002`，p(good)都在0.998以上；低漏檢區的誤報就是被這幾張決定的。

**核對二：AUROC的差距不是一張圖造成的，也不是溫度問題。** 拿掉各自分數最低的那張瑕疵圖，AUROC是0.968對0.988。T在[0.25, 4]之間變動時，LoRA的AUROC只在0.964~0.967之間移動，518px凍結版在0.983~0.990(這是test上的敏感度檢查，沒有用它挑T)。選項多於兩個時T會稍微改變排序，但改不了0.02的差距。

**核對三：0.966對0.986同時換了兩個變數。** Round 2比的是224px+LoRA對518px凍結LLM。同解析度的乾淨對照是224px兩階段凍結版`stitch_dinov2_resampler_2stage`：它的AUROC是0.962，LoRA版是0.966。在224px上，LoRA沒有讓異常排序變差；0.986是518px帶來的。LoRA在518px上會怎樣，要等Wave 6的518px凍結版與518px LoRA版(只差`llm.lora`)才答得出來。

**核對四：溫度校正在既有run上能做到哪裡。** `python -m src.engine.unseen_eval calibrate --run-dir <RUN>`對三個既有run的結果(唯讀，manifest驗證通過才讀)：

| run(commit) | val log-prob | test Acc | test NLL | test ECE | p≥0.9題數 / 答對率 / 平均信心 | AUROC(1−p(good)) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `stitch_dinov2_resampler_2stage_lora__bf16`(`765b102`) | 沒有存 | 0.719 | 1.000 | 0.101 | 169 / 0.893 / 0.985 | 0.966 |
| `stitch_dinov2_resampler_2stage__bf16`(`42e2a42`) | 沒有存 | 0.543 | 1.236 | 0.093 | 74 / 0.946 / 0.984 | 0.962 |
| `stitch_dinov2_resampler_hires518_2stage__bf16`(`42e2a42`) | 沒有存 | 0.649 | 1.109 | 0.092 | 115 / 0.904 / 0.984 | 0.986 |

這三個run都在Wave 6.5之前跑完，沒有存val classify題的log-prob，所以**沒有擬合T**，表上全部是T=1的test數字；在test上擬合T等於用test調參，這次刻意不做。能讀出的事：

- 三個run的高信心組都過自信，平均信心約0.98、答對率0.89~0.95；ECE在0.09~0.10之間，彼此差距不到0.01。
- LoRA的p≥0.9題數(169)比同解析度凍結版(74)多出一倍以上，答對率從0.946降到0.893，整體Acc則從0.543升到0.719。LoRA多出來的高信心大多是答對的，但高信心組的錯誤也從4題變成18題。
- 溫度能改的是信心刻度(ECE、p≥0.9題數)；它幾乎動不了排序，所以也幾乎動不了val鎖門檻後的漏檢率。這兩件事要分開回答。

**處置**：從Wave 6.5起，每個有classify題的stitch run都寫`val_classify_logprobs.jsonl`；held-out run在run內只用val擬合T(`unseen_eval.calibration`，範圍[0.05, 20])，凍結後套到test當`A_cal`，`unseen_report.json`記錄T與校正前後的val/test ECE、p≥0.9題數、AUROC與漏檢率。

### 3.3 第三刀：few-shot新瑕疵導入

**Gemini**：晶圓廠的新瑕疵出現後，工程師很快就會標出幾張。0-shot是最悲觀的情境；該比的是新瑕疵只有3張標註圖時，VLM與DINOv2 probe誰學得比較快。

**核對**：這是0-shot測試沒有涵蓋的另一個產線決策(新類型導入走哪一條路)，與「沒標註時誰漏得少」互補，不能互相取代。

**處置**：`split.holdout_defects.train_k_shot`(選用欄位，null就是Wave 6的0-shot)。`configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml`與Wave 6 LoRA版只差`train_k_shot: 3`：14種held-out類型各抽3個`source_image` group進train，val零張，其餘進test，已見影像的切法與0-shot逐張相同。新類型進classify選項與Stage 1分類頭，`unseen_report.json`的`fewshot`記錄VLM與probe在新類型上的Macro-F1、recall與逐張對錯的McNemar。

另外，seed=0抽出的14種全是structural，logical anomaly在Wave 6裡沒有未見樣本。`configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml`把6種logical anomaly(`cable/cable_swap`、`cable/missing_cable`、`cable/missing_wire`、`capsule/faulty_imprint`、`pill/faulty_imprint`、`transistor/misplaced`)顯式移出train/val，直接檢驗Round 2「kNN會漏logical anomaly」與第一刀的E。MVTec AD的`metal_nut/flip`不在DS-MVTec的標籤裡，沒有列入。

---

## 四、雙方收斂的產線架構

1. **Inline偵測**：對位後的差分影像加小型CNN/U-Net或Swin，用廠內大量已標註資料監督訓練，這一段不需要語言模型。
2. **已知類別的ADC**：監督式分類器。本repo的凍結特徵加一層linear(0.765，86類不給類別)已經贏過VLM(0.641，類別已給)。
3. **複檢站(SEM裁切圖)的攔截**：凍結視覺閘門與VLM做OR級聯，每個判定器的門檻都在val上依複檢產能(誤報預算)鎖定，test只讀。級聯的另一半用kNN(類型無關)還是probe(全域池化特徵)，由Wave 6/6.5的D vs E決定。kNN距離另作飄移警報，整張距離升高就轉人工，不進VLM。
4. **VLM的輸出**：受控詞表的外觀屬性(形態、位置、尺寸)，定位對GT mask驗；顯示給工程師的信心先在val上做溫度校正。
5. **根因**：屬性+wafer map pattern+製程層+機台commonality當key，檢索歷史yield case，LLM只整理檢索到的case並附case ID；查無相似case就不輸出根因。
6. **新瑕疵導入**：走分類器補標還是VLM，等3-shot run的結果決定(第5.2節的判讀)。

VLM在這個架構裡唯一還沒被證明、也還沒被否定的位置，是分類器沒看過的瑕疵類型：描述得出新形態，或在標註很少時比分類器先學會。Wave 6與Wave 6.5就是為這一題設計的。

---

## 五、Wave 6與Wave 6.5的實驗設計

### 5.1 Wave 6：未見瑕疵類型的漏檢與解釋測試(已鎖定)

完整協定在`docs/wave6_unseen_protocol.md`第1~8節，跑之前已commit：

- **切分**：瑕疵類型≥3種的category各以seed 0抽1種，所有影像只進test(DS-MVTec抽出14種，全部structural)；classify選項與Stage 1分類頭只有已見標籤；manifest記錄各split預期與實際張數，不符就assert失敗。
- **判定器**：A(VLM 1−p(good))、B(ridge probe margin)、C(kNN-to-normal最大patch距離)、D(A OR C)，門檻全部在val正常圖10%誤報預算下鎖定。
- **指標**：漏檢率與Clopper-Pearson 95%區間(seen/unseen×structural/logical)、test誤報率、AUROC、A vs C的exact McNemar；解釋端看被D攔下的未見瑕疵，VLM型態詞recall對照`knn_captions`，caption方位詞對照GT mask的九宮格(附固定說法的盲猜下限)。
- **5條準則**：C顯著少漏於A → 檢測交給凍結視覺閘門；A不多漏於C → VLM保有檢測決策；D的漏檢≤較好者的一半且誤報增量≤5個百分點 → 級聯是架構答案；VLM型態詞recall不高於`knn_captions` → 降級為受控詞表屬性抽取；3個seed的已見漏檢範圍大於A、C的差距 → 寫「無法區分」。
- **config**：`unseen_dinov2_resampler_hires518_2stage.yaml`(518px凍結LLM)與`_lora`版，兩者只差`llm.lora`，正好是第3.2節缺的那組518px同解析度對照。

### 5.2 Wave 6.5：Round 3三刀的補強(協定第9節)

| 補強 | 實作與config | 事先寫好的判讀 |
| :--- | :--- | :--- |
| E = A OR B | 所有held-out run自動計算；`mcnemar_D_vs_E`分未見、已見 | E在未見瑕疵少漏且p<0.05，級聯的另一半改用probe；不顯著就寫「D、E無法區分」 |
| val溫度校正`A_cal` | `unseen_eval.calibration`；`calibrate_temperature`只收val；`calibrate`子命令可重算已完成的run | test ECE下降且p≥0.9答對率接近0.9 → 高信心是溫度問題；AUROC變動<0.005且未見漏檢沒有下降 → 校正修的是信心刻度，不是攔截能力 |
| 顯式logical未見 | `unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml`，6種logical anomaly | B、C的logical漏檢直接列出；在這個切分上E顯著少漏於D，才寫「patch級kNN對logical anomaly有結構性盲點」 |
| 3-shot新瑕疵導入 | `fewshot3_dinov2_resampler_hires518_2stage_lora.yaml`，`train_k_shot: 3` | probe的新類型recall不低於VLM → 新瑕疵導入走分類器；VLM較高且McNemar p<0.05，才算VLM的位置 |

本地CPU上這4組held-out config都用tiny random模型跑過一次完整流程(`tests/test_unseen_defect_escape.py`)：manifest的artifact SHA256、held-out張數報帳、DINOv2與base LLM的SHA256凍結稽核、Stage 1沒有動到LoRA，全部通過`verify_manifest`。真實權重的數字要在Colab開`RUN_WAVE6=True`、`RUN_WAVE6_5=True`跑完才有。

### 5.3 這兩波刻意不做的事

不追Macro-F1，不開Vision-LoRA，不做template差分，不把熱圖注入Resampler，不在test上擬合溫度，不因為抽籤結果不理想換seed重抽。

---

## 六、對外說明的一段話

我在DS-MVTec上跑了15組凍結DINOv2接凍結或LoRA化Qwen2.5的消融：先用2×2實驗確認，未對齊的Projector直接開LLM-LoRA會讓模型不看圖(swap ΔNLL 0.008)，先做視覺端兩階段對齊再開LoRA，分類Macro-F1才從Wave 1主實驗(2層MLP)的0.166升到0.641。逐題重算後發現，封閉類別上VLM仍輸一層linear probe，而VLM與probe的漏檢幾乎不重疊；排序品質主要來自解析度(518px的AUROC 0.986)，LoRA在同解析度下沒有讓排序變差，但讓高信心錯誤變多。所以產線架構是凍結視覺閘門與VLM的OR級聯、門檻在val上鎖、信心在val上校正，VLM只輸出受控詞表的外觀屬性，根因交給歷史yield case檢索。VLM能不能在沒看過或只看過3張的新瑕疵上贏回位置，是Wave 6與Wave 6.5要回答的問題，判讀規則在跑之前就寫好了。

---

## 附錄：數字來源

- Round 1、Round 2的數字來自`results/20261201-071440-full/`、`results/20261206-053428-full/`、`results/20261206-063945-full/`各run的`predictions.jsonl`、`probe_predictions.jsonl`與`run_manifest.json`，以及`results/all_15_runs_comparison/`的`combined_leaderboard.md`、`error_cases.md`。
- 第3.2節的校正表由`python -m src.engine.unseen_eval calibrate --run-dir <RUN> --out results/wave6_5_calibration/<RUN>.json`產生：先跑`verify_manifest`，再用`classify_options`從manifest的split seed與標籤清單重建每題選項，每題的字母集合與GT字母都必須與`predictions.jsonl`一致。設定取自`configs/unseen_dinov2_resampler_hires518_2stage.yaml`的`unseen_eval`(`fpr_budget` 0.10、`ece_bins` 10、`confident_p` 0.9)。
- 第3.2節的operating point掃描、拿掉最低分瑕疵後的AUROC、T敏感度都在test上事後計算，只用於相對比較；計算腳本在repo外，用的是`unseen_eval.run_items`、`p_good_letter`與`auroc`。
- AUROC以test的83張正常圖對219張瑕疵圖計算；ECE為10個等寬信心區間；高信心為選項機率最大值≥0.9。全部run只有seed 0。
