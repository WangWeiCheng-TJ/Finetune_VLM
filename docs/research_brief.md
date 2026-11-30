# 凍結DINOv2 → 2層MLP → 凍結Qwen2.5：工業瑕疵描述PoC

- **狀態**：`ready-for-poc`。程式、CPU測試(toy backend)與Colab腳本完成；真實權重還沒跑，本頁沒有任何實驗數字。
- **核心研究問題(RQ)**：凍結DINOv2 patch特徵裡的瑕疵訊號，經過一顆只訓練約3.5M參數的2層MLP，能不能讓凍結的Qwen2.5-1.5B回答缺陷類型、位置與外觀？不能的話，訊號掉在視覺端、Projector，還是LLM根本沒看圖？
- **一手文獻Gap**：
  - NVIDIA×TSMC(Proc. SPIE 13426，2025)與NVIDIA部落格(2025-12)：NV-DINOv2線少標註就有高準確率，但只輸出類別ID；Cosmos Reason線有文字，用的是VLM原生視覺端，兩者沒在同一批影像上比較。
  - Eyes Wide Shut(CVPR 2024)：DINOv2特徵直接相加進CLIP會傷instruction following，要空間交錯才兩全。
  - Cambrian-1(NeurIPS 2024)：平均而言語言監督編碼器較強，DINOv2只在vision-centric任務有競爭力，且那是LLM一起微調、大量資料的設定。
  - MMAD(ICLR 2025)：最好的GPT-4o平均74.9%，物件題好、缺陷題差。
- **最小可驗證假設**：在DS-MVTec依來源影像切出的test上，2層MLP拼接模型同時滿足(1)缺陷分類Macro-F1高於多數類與permuted-caption sanity run；(2)Image-Swap(different_label)ΔNLL ≥ 0.05且選項翻轉率 ≥ 0.1。兩項都成立才算成立；swap無感或分類掉到sanity run水準就是推翻。2層MLP在Macro-F1與ΔNLL都要贏1層Linear，打平照實記為負結果。門檻在config，開跑前commit。
- **必須打敗的最簡Baseline**(反吹捧Q1)：
  1. 缺陷類型：同一顆凍結DINOv2特徵上的closed-form ridge probe，幾分鐘跑完。拼接模型分類贏不了它，LLM就只多了一個文字介面。
  2. Caption：最近鄰檢索，直接複製最像的訓練圖caption。BLEU/ROUGE贏不了它就不宣稱caption品質。
  3. 多選題：盲猜下限(固定字母；固定答案文字，AD題固定答「Yes.」=73.5%)與不訓練的Qwen2.5-VL-3B。
  4. 只問有沒有瑕疵：PatchCore(CVPR 2022)在MVTec AD影像層級AUROC最高99.6%。拼接模型不會贏，也不打算贏；它的價值只在同時給出位置與外觀描述。
- **反面證據與前人死因**(Q2)：LLaVA-1.5只訓練projector的階段用了約558K組圖文對，本PoC約1000張訓練圖、每標籤中位數18張，少兩個數量級。Additive-MoF顯示SSL特徵直接餵LLM會掉指令遵循。先前Edge-yolo-lm的單層線性投影只留約27%分類語意，換錯圖cosine仍有0.71。
- **Kill Shot**(Q3)：最可能死在資料量。凍結LLM從問題文字就猜得到高頻答案，Projector學成常數也不增加loss，結果是swap無感、分類停在多數類。最便宜的提前驗證：(a)先跑linear probe，只需DINOv2 forward，probe Macro-F1 < 0.5代表視覺端沒訊號，不必花GPU訓練；(b)`quick_subset` overlay約15分鐘跑完4組run，看swap ΔNLL與permuted run有沒有拉開；(c)quick run的norm比若落在[0.1, 10]之外，全量改跑`stitch_dinov2_mlp_normgate.yaml`。
- **資料與算力可得性**：`jiang-cc/MMAD`的DS-MVTec子集(1.66GB zip，免審核，釘commit `13e5c0e4`)：1669張query、15類、86個標籤、1226條人工caption與GT mask；以來源影像為group分60/20/20，同一張圖的caption、分類與多選題一起走。Colab T4(16GB)用fp16，L4/A100自動改bf16 overlay；只存Projector權重(主config約14MB)。
- **Non-Goals**：不微調DINOv2或LLM(LoRA也不做)；不做NV-DINOv2的領域SSL；不做Resampler/Q-Former與雙編碼器；不跑多seed與超參數搜尋；不碰GoodsAD與MVTec-LOCO；不接Eagle2(T4載不起來)；病理線只留config介面。
