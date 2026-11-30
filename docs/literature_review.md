# 文獻整理：凍結DINOv2經2層MLP接上凍結LLM，做工業瑕疵描述

查證日期2026-12-01。數字都附來源；網頁沒寫或抓不到的項目標「未查證」，不從記憶補。

## 1. SPIE 2025(NVIDIA×TSMC)與NV-DINOv2：兩條線的分工與斷層

**論文**：〈GenAI applications of vision-language models for semiconductor defect classification〉，Proc. SPIE 13426(Metrology, Inspection, and Process Control XXXIX)，134260G，2025年4月26日出版，2月24日在SPIE Advanced Lithography + Patterning發表(13426-213)。作者群同時有NVIDIA與TSMC的人，報告人Ting-Hung(Tim) Lin屬NVIDIA。SPIE頁面的正文抓不到，只能確認主題是微調VLM去理解半導體影像、用較少的訓練樣本做缺陷分類；完整作者名單與摘要原文未查證。

**NVIDIA技術部落格**(2025-12-16，作者含Tim Lin)把同一類工作拆成兩條線：

| | VLM線 | VFM線 |
| :--- | :--- | :--- |
| 模型 | Cosmos Reason(推理型VLM)，整個微調 | NV-DINOv2(自監督ViT)，經NGC與TAO Toolkit發佈 |
| 影像 | wafer map | die-level的光學、e-beam與後段OM影像 |
| 訓練 | 在wafer map缺陷資料上微調 | 第2階段用大量無標註同領域影像做SSL domain adaptation，第3階段用少量標註做linear probing |
| 報告數字 | 微調後缺陷分類從zero-shot水準升到96%以上(沒給baseline與資料量) | PCB例：約100萬張無標註圖做domain adaptation、約600張標註訓練、約400張測試，準確率93.84%→98.51% |
| 輸出 | 自然語言解釋、互動問答、與golden reference比對做初步root-cause、lot層級時序分析 | 封閉類別ID |

斷層在兩條線中間。VFM線證明自監督特徵在少標註下抓得到缺陷，但只吐類別ID；VLM線有文字，視覺端卻是VLM原生的編碼器，部落格沒有在同一批die影像上比較兩者，也沒說VLM的視覺特徵保不保得住VFM線靠的細粒度紋理。本專案的PoC插在這個缺口：拿VFM線那一側的特徵(DINOv2)，只訓練一顆幾百萬參數的Projector接到凍結LLM，看訊號在嫁接時掉在哪一段。

NV-DINOv2只能從NGC取得(部落格連到`nvaie/models/nv_dinov2_classification_model`)，授權與架構規格在部落格裡沒寫，NGC模型頁回404，未查證。PoC改用公開的`facebook/dinov2-with-registers-base`(Apache-2.0；ViT-B/14、4個register、hidden 768、12層、預訓練解析度518)：同一個DINOv2家族，免帳號也免商業授權，代價是少了部落格第2階段的領域SSL，這一項列為Non-Goal。

## 2. 視覺編碼器的結構性矛盾：CLIP/SigLIP、DINOv2、混合編碼器

CLIP/SigLIP用網路圖文對做影像層級的對比學習，loss只要求整張圖的embedding對得上caption。網路caption幾乎不會描述螺絲牙上的一個缺口，這類局部細節就沒有梯度壓力被保留下來。〈Eyes Wide Shut?〉(Tong et al., CVPR 2024 oral)把盲區具體化：CLIP-blind pairs是CLIP判為相似、人眼一看就不同的影像對，以此建的MMVP涵蓋9種基本視覺模式，GPT-4V在內的MLLM都會答錯並附上幻覺解釋。作者的Mixture-of-Features把DINOv2特徵混進CLIP：線性相加(Additive-MoF)提升visual grounding，instruction following卻變差；把兩種token在空間上交錯排列(Interleaved-MoF)才兩者兼顧。

DINOv2(Oquab et al., 2023)除了影像層級的DINO loss，還有iBOT的patch層級目標：學生網路要在被遮住的patch位置預測教師網路的patch特徵，局部紋理與幾何因此留在patch token裡。Cambrian-1(Tong et al., NeurIPS 2024 oral)的結論比較保守：平均而言語言監督的編碼器勝過自監督編碼器，訓練充分的DINOv2只在vision-centric任務上有競爭力；他們最後把CLIP ViT-L/14@336、SigLIP SO400M/14@384、OpenCLIP ConvNeXt-XXL@1024與DINOv2 ViT-L/14@518四顆編碼器經Spatial Vision Aggregator(SVA)接到LLM。NVIDIA的Eagle(Shi et al., ICLR 2025)發現把互補編碼器的視覺token直接串接，效果與複雜的混合架構相當，另加Pre-Alignment拉近視覺特徵與語言token；Eagle 2技術報告(Li et al., 2025)沿用SigLIP+ConvNeXt-XXLarge，沿channel維度串接後經MLP進LLM，搭配dynamic tiling。

Register的角色：Darcet et al.(ICLR 2024 oral)發現ViT會在低資訊量的背景patch上長出高範數的artifact token，被模型挪去做內部運算；加入額外的register token後artifact消失。這對本專案有兩個直接後果。MVTec的物件類(bottle、screw、metal_nut等)大片是均勻背景，正是artifact最常出現的位置；這些token若被Projector投影成「視覺詞」，會在norm與cosine診斷裡變成離群值。主實驗因此用with-registers版本，並預設丟掉CLS與register token，只送patch grid。

## 3. Model stitching的四種接法與成本

| 接法 | 代表 | 送進LLM的視覺token | 空間局部性 | 主要成本與風險 |
| :--- | :--- | :--- | :--- | :--- |
| 2層MLP(`Linear-GELU-Linear`) | LLaVA-1.5(CVPR 2024)用2層MLP取代LLaVA原本的單層線性投影 | 與patch數相同(224px時256個) | 一對一保留 | 高解析度時序列長度隨面積成長 |
| 1層Linear | LLaVA原版；Edge-yolo-lm(本人先前專案) | 同上 | 一對一保留 | 沒有非線性容量。Edge-yolo-lm把YOLO11n的20×20特徵經單層線性投影接上凍結Qwen3-VL-2B，細粒度分類語意只留約27% |
| 雙編碼器並聯 | Eyes Wide Shut的MoF、Cambrian-1的SVA、Eagle的串接 | 交錯排列時加倍；沿channel串接時不變 | 保留 | 兩顆編碼器的VRAM與延遲，兩者grid要對齊 |
| 2×2 pixel shuffle + MLP | InternVL 1.5用pixel shuffle把token減到1/4(448×448 tile→256 token)；Qwen2-VL在ViT後用MLP把相鄰2×2 token壓成1個 | 約1/4 | 2×2區塊攤平到channel，不跨區混合 | MLP輸入維度×4；奇數grid要補零 |
| Resampler / Q-Former | BLIP-2的Q-Former(32個learnable query) | 固定數量，與解析度無關 | Honeybee(CVPR 2024)：resampler一類的abstractor在空間理解任務上比線性projector難學，原因是抽象化過程沒有locality設計 | 少量資料下query學不會「看哪裡」，微小缺陷的位置最先被平均掉 |

PoC第一階段鎖定2層MLP，三個成本同時最低：參數最少的非線性頭(主config約3.5M)、保留完整patch grid(不先賭哪個區域重要)，以及有LLaVA-1.5的公開設定可以直接對照。1層Linear同設定當消融，直接回答「Edge-yolo-lm的掉點是不是單層線性造成的」。高解析度版本(518px，37×37=1369個patch)改用2×2 pixel shuffle，補零到38×38後摺成19×19=361個token，送進LLM的序列約是未摺疊時的1/4。Resampler/Q-Former不做：Honeybee的結果加上本資料集每個標籤中位數只有18張圖，最先犧牲的會是位置資訊。

資料量的落差要先記下來。LLaVA-1.5論文寫projector只用約600K組圖文對訓練(官方腳本第一階段是558K組BLIP-LAION-CC-SBU)，本PoC的DS-MVTec訓練集約1000張圖，少兩個數量級；坍縮與語言先驗捷徑會比LLaVA的設定更早出現。

## 4. 預期卡關點與診斷設計

**(a) Embedding norm數量級失配。** Qwen2.5是pre-norm架構：每個sublayer讀RMSNorm(x)，residual stream累積的卻是x本身。Projector輸出的L2 norm若是word embedding的10倍，視覺位置的residual幾乎被輸入主導，凍結層加上去的更新相對太小，LLM等於沒處理這些token；反過來0.1倍時，第一層的更新就蓋掉視覺內容。診斷：`norm_report`算Projector後視覺token的平均L2 norm，對同一prompt的文字token與整個詞表各取比值，落在[0.1, 10]之外標norm mismatch(門檻在config，開跑前commit)。對策是`output_norm: rmsnorm_gate`：每個token先RMS正規化，再乘可學習的gate，gate初值等於凍結詞表的平均RMS，初始化時比值就是1(`tests/test_projector_variants.py`驗證)。

**(b) Projector表徵坍縮與語言先驗捷徑。** 凍結LLM只看問題文字就猜得到常見答案時，Projector輸出變成常數也不會增加loss。Edge-yolo-lm遇過換錯圖cosine仍有0.71。三個互相印證的訊號：跨圖cosine(Projector前後各算一次，另算去均值版本，免得DINOv2 token本來就共享的大分量被當成坍縮)、Image-Swap(換成同類別正常圖、同類別不同缺陷圖、任意圖或把視覺token歸零，看答案NLL的變化ΔNLL與選項翻轉率)、以及盲猜下限。盲猜下限在MMAD上特別要緊：DS-MVTec的Anomaly Detection題把Yes/No的順序打亂(A=Yes 862題、A=No 807題)，固定選同一字母只有50.5%；但1669張query有1226張是瑕疵圖，固定回答「Yes.」就有73.5%。評估同時報兩種下限。MMAD論文本身也指出通用MLLM在物件題表現好、缺陷題差，最好的GPT-4o平均74.9%。

**(c) Patch grid的解析度上限。** 224px輸入、patch 14px，整張圖只有16×16個patch。以1024×1024的原圖為例，每個patch對應原圖64×64像素，一條10px寬的刮痕在輸入上約2.2px，只占一個patch寬的約1/6；518px輸入時約占1/3。這個上限在接LLM之前就決定了。診斷是同一批凍結特徵上的closed-form ridge linear probe：probe高、拼接後的LLM低，問題在Projector對齊；probe也低，問題在DINOv2的解析度或領域落差，換Projector沒用。高解析度pixel-shuffle config與patch heatmap(疊GT mask)用來看DINOv2的patch特徵有沒有亮在瑕疵上。

判讀規則與門檻在`.staging/design_brief.md`與各config的`diagnostics.thresholds`。

## 5. 公開工業瑕疵+描述資料集核對

| 資料集 | 取得方式 | 規模 | 文字標註 | 授權 | 切分單位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `jiang-cc/MMAD`(Jiang et al., ICLR 2025) | `huggingface_hub`直接下載，免審核；本專案釘commit `13e5c0e4` | `mmad.json` 30.5MB，8366張query、39670題(官方修正版，論文寫39672)；子集zip：DS-MVTec 1.66GB、VisA 1.92GB、MVTec-AD 5.27GB、MVTec-LOCO 6.13GB、GoodsAD 13.3GB | 每張圖數題多選題；`type`有9種字串，論文歸成7個子任務 | 資料集卡沒有license標籤，只寫research use only，沿用各來源授權 | 來源影像；DS-MVTec與MVTec-AD是同一批MVTec圖，要合成同一group |
| DS-MVTec(Defect Spectrum，Yang et al., ECCV 2024) | MMAD的`DS-MVTec.zip` | MMAD內1669張query：15類、86個類別/缺陷標籤(最少`pill/good` 4張，中位數18張)、443張正常圖。Defect Spectrum全集3518張(另有1920張合成)、125種缺陷類別 | `captions.xlsx`(欄位`Path`、`object description`、`defect description`，1226列=全部瑕疵圖)；每張圖另有`.txt`長描述；1226張GT mask | 繼承MVTec AD | 同上 |
| MVTec AD | 官網 | 5000張以上、15類 | 無(由DS-MVTec補) | CC BY-NC-SA 4.0，禁止商用 | 來源影像 |
| MMAD其餘子集 | 同MMAD | query數：VisA 2141、MVTec-LOCO 1566、GoodsAD 2968、MVTec-AD 22 | 只有多選題 | 未查證 | 來源影像 |

DS-MVTec的數字是2026-12-01下載`mmad.json`、再以HTTP range讀`DS-MVTec.zip`的目錄實測：`mmad.json`的SHA256與MMAD官方LEADERBOARD公布的`c219c6b0…08143`相同；所有query影像、1226個mask路徑與瑕疵圖的`.txt`都在zip裡找得到。

### 5.1 醫療病理備援

Quilt-1M(Ikezogwo et al., 2023)從1087小時的組織病理教學影片整理出802,144組圖文對，合併其他來源後達1M組；PathAsst(Sun et al., 2023)的PathCap有207K組病理圖片與caption。兩者的發表場次與授權未查證。工業線若證實卡在資料量，病理線的圖文對多兩到三個數量級，可沿用同一套`data`/`split` schema接上，切分單位改成病人或切片來源。本輪只保留這個介面。

## 6. 模型ID核對(2026-12-01)

| Repo ID | 用途 | 核對結果 |
| :--- | :--- | :--- |
| `facebook/dinov2-with-registers-base` | 凍結視覺端 | Apache-2.0；hidden 768、patch 14、image_size 518、4個register、12層 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 凍結LLM | Apache-2.0；hidden 1536、28層、vocab 151936、`tie_word_embeddings: true`。`generation_config.json`帶`do_sample: true`、`repetition_penalty: 1.1`、`temperature: 0.7`，評估一律改用明確的greedy設定 |
| `Qwen/Qwen2.5-VL-3B-Instruct` | 原生VLM基線(不訓練) | Qwen RESEARCH LICENSE，僅限非商用研究 |
| `nvidia/Eagle2-2B` | 未採用 | 視覺端SigLIP(`google/siglip-so400m-patch14-384`)、LLM為Qwen2.5-1.5B-Instruct；權重CC-BY-NC-4.0；remote code把SigLIP寫死成`flash_attention_2`，T4載不起來。它的LLM與主config相同，在A100/L4上可以當「只換視覺端」的對照 |

## 參考來源

- SPIE 13426-213：https://doi.org/10.1117/12.3064772 ；https://spie.org/advanced-lithography/presentation/GenAI-applications-of-vision-language-models-for-semiconductor-defect-classification/13426-213
- NVIDIA Technical Blog(2025-12-16)：https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/
- Eyes Wide Shut：arXiv 2401.06209；Cambrian-1：arXiv 2406.16860；Eagle：arXiv 2408.15998；Eagle 2：arXiv 2501.14818
- Vision Transformers Need Registers：arXiv 2309.16588；DINOv2：arXiv 2304.07193
- LLaVA-1.5：arXiv 2310.03744；Honeybee：arXiv 2312.06742；InternVL 1.5：arXiv 2404.16821；Qwen2-VL：arXiv 2409.12191；BLIP-2：arXiv 2301.12597
- MMAD：arXiv 2410.09453 ；https://huggingface.co/datasets/jiang-cc/MMAD ；https://github.com/jam-cc/MMAD
- Defect Spectrum：arXiv 2310.17316；MVTec AD：https://www.mvtec.com/company/research/datasets/mvtec-ad
- PatchCore：arXiv 2106.08265；Quilt-1M：arXiv 2306.11207；PathAsst：arXiv 2305.15072
