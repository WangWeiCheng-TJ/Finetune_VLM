<!-- DRAFT of the public README.md. Links are written for repo-root placement; review, then copy over README.md. -->
# Finetune_VLM：同一顆語言模型，換一雙眼睛

把預訓練DINOv2的patch特徵經64-query Cross-Attention Resampler接進凍結的Qwen2.5-VL-3B語言端，在MMAD的DS-MVTec子集上做86類瑕疵分類、瑕疵描述與選擇題，並和Qwen2.5-VL自己的視覺端、兩條linear probe上界放在同一張表上比。所有數字來自`run_manifest.json`，每個run記錄config、commit、checkpoint hash與預期/實際樣本數，數量對不上就assert失敗。

## 結論先講

在同一顆Qwen2.5-VL-3B語言模型、同一份切分(train 1065 / val 302 / test 302，依source image分組)、同樣5 epochs的LoRA r8之下，視覺端換成DINOv2 + Resampler，86類Macro-F1是0.705，輸入拉到518px是0.776；原生Qwen2.5-VL是0.486。分類答案的exact paired McNemar(對原生LoRA)：224px p = 6.88e-8，518px p = 4.72e-14。

這是單一seed、單一test集(N=302)、L4 / bf16上的結果，沒有信賴區間。它支持的說法是「在這個設定下，換視覺端有明確幫助」，不是「拼接比原生VLM好」。原生版在MMAD的Defect Localization題仍然領先(0.920對0.854–0.858)。下面列出不能外推的地方。

## Wave 13：同一顆LM的公平對照

全部在NVIDIA L4(24 GB)、bfloat16、seed 0、DS-MVTec test 302張上量測，語言端都是`Qwen/Qwen2.5-VL-3B-Instruct`(36層、hidden 2048)。7個run加2條probe全部跑完，沒有跳過。

| 方法 | 視覺端 | 語言端 | 86類Macro-F1 | 分類Acc | 偵測BalAcc | type_acc | MCQ Acc | ROUGE-L | McNemar p(分類，對原生LoRA) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native zero-shot | Qwen2.5-VL ViT + merger(448px、256 token) | 凍結 | 0.155 | 0.245 | 0.557 | 0.268 | 0.699 | 0.154 | - |
| Native LoRA 5ep | 同上 | LoRA r8 | 0.486 | 0.576 | 0.870 | 0.455 | 0.894 | 0.620 | 基準 |
| Qwen2.5-VL probe | Qwen2.5-VL ViT(448px，mean + max) | 無，ridge | 0.586 | 0.669 | 0.882 | 0.568 | - | - | - |
| Stitch VL-3B frozen | DINOv2-B/14(224px) + 64-query Resampler，兩階段 | 凍結 | 0.611 | 0.705 | 0.929 | 0.624 | 0.879 | 0.651 | 4.32e-5 |
| Stitch VL-3B LoRA 5ep | 同上 | LoRA r8 | 0.705 | 0.758 | 0.933 | 0.695 | 0.924 | 0.752 | 6.88e-8 |
| **Run 5：518px Stitch LoRA 5ep** | DINOv2-B/14(518px) + 64-query Resampler，兩階段 | LoRA r8 | **0.776** | **0.834** | **0.978** | **0.770** | **0.936** | **0.769** | 4.72e-14 |
| Run 6：Stage 1只用InfoNCE | 同Stitch LoRA 5ep | LoRA r8 | 0.694 | 0.768 | 0.964 | 0.690 | 0.928 | 0.760 | 4.34e-9 |
| Run 7：Stage 1只用CE | 同Stitch LoRA 5ep | LoRA r8 | 0.614 | 0.685 | 0.893 | 0.615 | 0.888 | 0.683 | 2.24e-3 |
| DINOv2 probe | DINOv2-B/14(224px，cls + mean + max) | 無，ridge | 0.762 | 0.808 | 0.940 | 0.751 | - | - | - |

偵測BalAcc是分類答案「`good`對任一瑕疵」的balanced accuracy(瑕疵圖佔72.5%，所以不看一般accuracy)；type_acc是瑕疵圖上標籤完全答對的比例，toothbrush只有一種瑕疵，排除後剩213張。McNemar是兩側exact檢定，只和原生LoRA配對，拼接run之間沒有互相檢定。

![same-LM comparison](docs/figures/wave13_same_lm_comparison.png)

讀法：

- 同一顆LM、同樣LoRA，視覺端換成DINOv2 + Resampler，Macro-F1多0.219(0.705對0.486)，MCQ多0.030，ROUGE-L多0.132。
- LM和LoRA都沒動的`Stitch VL-3B frozen`是0.611，已經高過開了LoRA的原生run(0.486)。
- Run 5把輸入拉到518px，兩個層級都再往上：Macro-F1 0.776、type_acc 0.770、偵測BalAcc 0.978，swap ΔNLL 1.389，沒有LM不看圖的跡象。1.5B時代在T4 / fp16上的518px LoRA掉分，在這顆LM與bf16下沒有重現；不過Run 5同時換了LM與epoch數，fp16是不是當時的原因還沒單獨驗證。
- Stage 1消融：拿掉86類CE錨點(Run 6)，Macro-F1只少0.011(0.694)，偵測BalAcc與ROUGE-L反而略高；拿掉InfoNCE(Run 7)掉到0.614，cross-image cosine升到0.422，val NLL在第2個epoch跳到1.269。拼接版的增益主要來自InfoNCE對齊，CE錨點用到評估標籤集這個疑慮，影響最多0.011。
- 拼接的LoRA版離它自己的probe上界還差0.057(0.705對0.762)；原生LoRA離自己的probe上界差0.099(0.486對0.586)。Run 5的LM讀出反而比同一組518px特徵的probe高0.020(0.776對0.756)，分類只在同一物件的標籤裡選，比probe的86選1容易，這個差距拆解只能粗看。
- probe的ROUGE-L欄留空：probe不生成文字，圖中的斜線長條是它特徵上的kNN檢索caption，只能當參考。

### 原生版還贏的地方：Defect Localization

按MMAD題型拆開，拼接的LoRA版在Anomaly Detection、Defect Classification、Defect Description都領先，只有Defect Localization(212題)落後：原生LoRA 0.920，拼接224px 0.854、518px 0.858(凍結拼接0.750，常數字母下限0.307)。輸入從224px拉到518px只動了0.004，解析度解釋不了這個差距。

我們的猜測是送進LM的東西不同：原生版給256個merged token，帶2D M-RoPE位置；Resampler只給64個query token，抽出來的decoder用的是一般1D位置，空間資訊只能靠cross-attention裡2D sin-cos key留在token內容裡。還沒有run能拆開「token數」與「位置編碼」這兩項，也沒有算這個題型的McNemar，0.066(約14題)先當觀察記下。

### 不能外推的地方

- 只有seed 0與一份切分，test 302張。差0.219很大，但沒有跑多seed，也沒有報信賴區間；小一點的差距(例如0.611對0.705)不要當成排名。
- 「同一顆LM」指權重相同，流程不同：原生走448px與256個視覺token，拼接走224px(Run 5是518px)與64個token；拼接多了一段只訓練Resampler的Stage 1，原生沒有。Run 6顯示其中的86類CE錨點只占0.011，但Stage 1多出來的10個epoch還在，差距裡有多少來自視覺特徵、多少來自這段額外訓練，仍然分不開。
- 原生LoRA的val NLL到第5個epoch還在降(見下圖)，5 epochs可能低估原生版本的上限。
- zero-shot那一列來自較早的session(commit `8f4e2e2f`)，沒有重跑；其餘各列是commit `3078560`。兩邊的切分與樣本數相同，但Wave 12才改成fp32字母讀出，zero-shot的讀出程式碼可能是舊版，數字可能有小幅差異(未驗證)。
- 全部是DS-MVTec這一個資料集，且MVTec類別在預訓練資料裡可能出現過，我們沒有量測汙染。

## A4：視覺特徵本身的證據

分數差到底是視覺端造成的，還是讀出方式(merger加LM)造成的？對兩顆凍結視覺塔跑同樣的closed-form ridge probe，把語言端整個拿掉：

| probe | 特徵 | 86類Macro-F1 | 分類Acc |
| :--- | :--- | ---: | ---: |
| Qwen2.5-VL | `model.visual`輸出，448px，mean + max，4096維 | 0.586 | 0.669 |
| DINOv2-B/14 | 224px，cls + mean + max，2304維 | 0.762 | 0.808 |

Qwen2.5-VL自己的視覺特徵就比DINOv2少了0.176，不用經過任何語言端。T4 / fp16上重跑的Qwen probe是0.599，方向一致。原生LoRA的0.486比自己的probe還低0.099，表示它的讀出沒有用滿手上的特徵。

限制：兩條probe的解析度(448對224)和池化(mean + max對cls + mean + max)不同，這是各自預設的設定，沒有對齊成同一組超參數；差距的大小可能被這兩項影響，方向要靠後續的對齊版本確認。

## 收斂

![convergence](docs/figures/wave13_convergence_curves.png)

兩條5 epoch的val NLL：拼接版0.811降到0.476(第4個epoch最佳，第5個回升到0.481)，train loss 0.133；原生版0.794降到0.512(第5個epoch最佳，仍在下降)，train loss 0.283。拼接版在第4到第5個epoch開始過擬合，原生版還沒收斂。

## 未見瑕疵與Case-RAG的防線

分類分數高不代表產線上可以放行。下面兩組防線量的是「沒見過的瑕疵類型」與「VLM判錯類型卻講得很自洽」這兩種失敗。

數字來自Wave 6到Wave 9的1.5B語言端run(解析度、GPU與精度各run不同，記在各自的manifest)，不是Wave 13的3B同LM run；Wave 13的run還沒套這兩道檢查。

**未見瑕疵漏檢**(每類抽1種瑕疵只放test，門檻只在val正常圖上依10%誤報預算鎖定，256張未見瑕疵)：

| 判定器 | 凍結LLM漏檢 | 加LoRA漏檢 |
| :--- | ---: | ---: |
| A：VLM `1-p(good)` | 5.1% | 28.9% |
| B：DINOv2 probe | 3.5% | 3.5% |
| E：A OR B | 0.8% | 2.0% |

開了LoRA後，VLM在瑕疵圖上過度自信，漏檢從5.1%升到28.9%(McNemar p = 6.7e-7)；加上probe的OR判定把漏檢壓回2.0%。代價是正常圖誤報13.3%與18.1%，超過10%預算，這項準則沒有通過。

**Visual-Grounded Case-RAG拒答閘門**：VLM判錯類型時，caption會跟著錯，純文字檢索會撈到錯誤類型的SOP。`visual_grounded`模式拿一個不經過VLM文字的凍結視覺讀法(DINOv2 probe)和VLM的標籤比對，不一致就拒答並轉人工。以1.5B冠軍run的302張test圖為例：

| 群組 | N | text_only拒答 | visual_grounded拒答 |
| :--- | ---: | ---: | ---: |
| 瑕疵類型判錯 | 70 | 1.4% | 77.1% |
| 分類正確的瑕疵 | 140 | 5.0% | 20.7% |

判錯類型的拒答F1從0.024升到0.720。代價是分類正確的瑕疵有29張被送人工複檢，剩下16張判錯的類型是VLM與probe錯成同一類，這道閘門擋不住。

## 重現

```powershell
python -m pytest tests/ -v                          # CPU、tiny模型與合成fixture，不下載權重
python scripts/verify_release.py                    # 發佈前檢查：config、文件規則、本機路徑、Colab bundle
python scripts/plot_wave13_summary.py               # 從results/的run_manifest.json重畫上面兩張圖
```

GPU run從`colab/run_colab_gpu.ipynb`開，打包、拉回與跨session比較的步驟見`README.md`的第2到第5節；Wave 13的設定在`configs/`與`configs/overlays/`(`bf16`、`epochs5`)。`results/`不進repo，圖要在本機有結果時重畫。

## 還沒做

- 多seed與信賴區間。Wave 13只有seed 0。
- 拼接run之間的paired檢定(例如Run 6對完整兩階段)，目前只和原生LoRA配對。
- 拆開Defect Localization落後的原因：增加Resampler query數，或給輸出token加2D位置。
- 把未見瑕疵與Case-RAG兩道檢查套到3B同LM的run。

## 引用

引用本專案請用`CITATION.cff`(GitHub頁面右側的「Cite this repository」)，或下列BibTeX。DOI由Zenodo在第一次GitHub release後產生，下面是佔位符：

```bibtex
@software{wang2026finetunevlm,
  author    = {Wang, Wei-Cheng},
  title     = {Finetune\_VLM: stitching a frozen DINOv2 into Qwen2.5-VL-3B for industrial defect description},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://doi.org/10.5281/zenodo.XXXXXXX}
}
```

發佈前：在Zenodo的GitHub整合頁面打開這個repo，建立release，取得DOI後同步改`CITATION.cff`與這一段。

## 授權

程式碼採MIT授權，見`LICENSE`。資料與模型權重各自有授權：MMAD與MVTec AD資料、Qwen2.5-VL-3B-Instruct、DINOv2不屬於這個repo，使用前請讀各自官方頁面的條款，尤其是商業用途的限制。
