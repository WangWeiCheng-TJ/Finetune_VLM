# Wave 2審查報告(coding-workflow 2.7)

日期2026-12-01。範圍：commit `4805e4a`(Phase A–D)、`74c67b2`(E3)與本報告同一次commit的E4變更。測試：`pytest tests/` 217 passed，`pytest.ini`把任何warning當失敗。

## 1. 周邊雜務模組(I/O契約與測試狀態)

| 模組 | I/O契約 | 測試 |
| :--- | :--- | :--- |
| `src/config.py` | YAML→`Cfg`；缺欄位、多欄位、型別錯、跨欄位矛盾都raise `ConfigError`；overlay只能改既有欄位，回傳逐欄紀錄 | `test_config.py` 全部7個config + 3個overlay的組合、40+條錯誤路徑 |
| `src/data/download_mmad.py` | `(cfg, cache_root, fetch)`→`(records, data_manifest)`；mmad.json與zip都比對config的SHA256；cache重用時逐圖、逐mask重驗 | `test_data_and_metrics.py`：每標籤上限、竄改偵測、缺caption列raise |
| `src/data/toy_mmad.py` | 與MMAD同結構的合成fixture；`mmad.json`以bytes寫出，Windows與Linux雜湊相同 | `test_config.py`釘雜湊 |
| `src/engine/batch_summarizer.py`、`src/utils/report.py` | 只讀predictions/manifest，輸出Markdown表 | `test_data_and_metrics.py`、`test_colab_roundtrip.py` |
| `src/utils/manifest.py` | 樣本數不符立即raise；`verify_manifest`重驗狀態、計數、artifact SHA256與凍結稽核 | `test_failfast.py`、`test_e2e_pipeline.py` |
| `colab/*.py`、`colab/run_colab_gpu.ipynb` | pack→verify_bundle→每config一個subprocess→session zip→pull重驗→Markdown報告；notebook為nbformat v4 | `test_colab_roundtrip.py`(真的跑4個subprocess)、`test_notebook_and_docs.py`、`test_plot_diagnostics.py` |

## 2. 核心邏輯模組(讀程式碼得到的實際步驟)

**`Projector.forward` / `pixel_shuffle`**
- 可選LayerNorm(D_vis) → (pixel_shuffle_mlp時)把g×g grid補零到f的倍數，reshape成[B, m, f, m, f, D]再permute成[B, m², f²·D]，每個輸出token是一個f×f區塊、(dy, dx)列優先。
- MLP：Linear→GELU→Linear；linear版只有一層。
- output_norm：`match_text_rms`每個token除以自身RMS再乘固定target；`rmsnorm_gate`同樣正規化後乘exp(log_gate)；`layernorm_gate`用無affine的LayerNorm再乘gate。log_gate初值=log(凍結詞表平均RMS)，所以初始化時每個token的RMS等於詞表平均RMS。
- 邊界：未calibrate時forward直接raise；奇數grid的補零token會讓邊緣輸出token看到1/4或3/4的零輸入，這是設計選擇(依brief補零)，已在config註解。

**`StitchedVLM.splice` / `answer_nll` / `next_token_logprobs`**
- splice：每列IMAGE_TOKEN_ID(-200)數量必須等於n_visual；先把-200換成0查embedding，再用masked_scatter依列優先順序填入visual[b, k]。梯度只經visual流回projector。
- answer_nll：targets=labels[:, 1:]，hidden[:, :-1]只在targets≠-100的位置過lm_head，逐token CE再用index_add按列加總；回傳每列NLL總和與答案token數。`loss`=總和/總數，等於HF `labels=`的loss(測試比對到1e-6)。
- next_token_logprobs：取prompt最後一個位置(prompt_len−1)的hidden，過lm_head後log_softmax；右側padding下與單列計算一致(測試驗證)。
- 邊界：左側padding只允許在generate；scoring路徑若誤用左側padding，position id不會依mask重算(目前所有scoring都走右側padding)。

**`train_projector`**
- 訓練前：可訓練集合必須恰好是`projector.*`；optimizer恰好持有projector參數；對視覺端與LLM每個tensor算SHA256。
- 每個micro-batch：loss非有限即raise；loss/grad_accum經GradScaler(僅fp16)反傳。
- 每個optimizer step：重查可訓練集合與凍結端`.grad`為None → unscale → clip → step；scale下降視為跳步並計數，超過上限raise；step後projector權重非有限即raise；記錄每步loss、lr、grad norm。
- 每個epoch：assert看過的train/val樣本數等於dataset長度；`select_by=val_loss`保留val NLL最低的projector狀態。
- 訓練後：逐tensor比對雜湊，任何變動raise並列出tensor名稱。

**`group_split` / `permute_images`**
- union-find合併同`group_id`或同影像SHA256的紀錄；同group出現兩種label即raise。
- 每個label各自以`{seed}:{label}`洗牌group，val/test各取floor(n·ratio)且至少1，train至少1，否則raise；切完再assert group、sample_id、影像雜湊都不跨集。
- permute：Sattolo演算法產生單一n-cycle(無不動點)，只搬`image_relpath`與`image_sha256`，文字與label留在原紀錄；同seed可重現。

**`cosine_report` / `image_swap_reports` / `fit_ridge` / `run_probe`**
- cosine：每張圖的token取平均後算兩兩cosine(原始與去均值)，另算逐位置token cosine；同label/不同label分開平均。
- swap：真圖NLL與字母分數只算一次；每個mode換圖(或把視覺token歸零)後重算，報ΔNLL平均、中位數、正值比例與選項翻轉率；找不到合法替換圖就raise。
- ridge：中心化X與one-hot Y，D≤M用primal、D>M用dual閉式解，截距不受懲罰(測試驗證primal=dual、平移不變)。
- probe：標準化統計量只用train；λ在val上選Macro-F1最高者，平手取較大λ；test只評一次；val/test出現train沒有的label即raise。

**未授權結構與硬編碼檢查**：影響結果的參數都在config。程式內常數只有慣例值與數值下限：`IMAGE_TOKEN_ID=-200`、`IGNORE_INDEX=-100`、`NORM_EPS=1e-6`、影像cache大小(只影響速度)、報表的top-k與log截斷長度。GradScaler沿用PyTorch預設的初始scale與growth參數，未列入config，記為殘留風險。

## 3. 本波自審修掉的bug

1. Ridge λ平手時實際取最小λ，與註解「較強正則」相反。
2. 生成會被HF靜默套用checkpoint的`generation_config.json`：Qwen2.5-1.5B-Instruct帶`repetition_penalty: 1.1`；4.50以後版本的checkpoint還會連`do_sample`一起回填。改成明確`GenerationConfig` + `use_model_defaults=False`，測試證明舊寫法會吃到懲罰項。
3. `torch.cuda.is_bf16_supported()`在T4上因模擬而回傳True，bf16防呆形同虛設；改用`including_emulation=False`。
4. `image_mean/std`的重複值被當成錯誤(SigLIP式[0.5,0.5,0.5]會被拒)。
5. `colab_runner`沒有關閉subprocess的stdout pipe(ResourceWarning)。
6. toy `mmad.json`在Windows寫成CRLF，釘在overlay的雜湊到Colab(Linux)會對不上，preflight必失敗；改寫bytes。
7. heatmap的GT輪廓上下顛倒(`contour`配image extent時第0列畫在底部)；統計值本身正確。改在像素座標畫，加回歸測試，並確認舊寫法會被測試抓到。
8. heatmap的正常圖memory bank原本取自`make_splits`，sanity config下會混進被打亂的瑕疵圖；改用不含打亂的group split。
9. MCQ盲猜下限原本只算「固定字母」；MMAD打亂Yes/No順序，字母下限只有0.505，但固定答「Yes.」在DS-MVTec有0.735，補上「固定答案文字」下限。

## 4. 跨家族審查(Gemini)

(見下節，跑完後補入)

## 5. 偏離規格

- **派工**：本波由單一模型(claude-opus-5-5)同時寫實作與測試，沒有coding-workflow 0.3的同級異家A/B配對；派工表審核關卡依使用者指示略過。跨家族檢查只在2.7以`gemini-4-neon`做一次程式碼審查(第4節)。
- **註解時機**：docstring在實作時一併寫入，2.7再補一輪；補註解前後以全模組AST比對(25檔)與`verify_merge.py --ignore-docstrings`確認邏輯零改動。
- **測試改動**：Wave 1只有`tests/conftest.py`；本波改寫conftest(改用`configs/overlays/toy_tiny.yaml`推導tiny config)並新增11個測試檔。沒有任何測試在實作後為了通過而放寬。
- **跳過的run**：無(本波沒有在GPU上跑真實權重；Colab結果尚未產生)。
- **未在本地驗證的路徑**：`baseline_native_vlm_zero`(Qwen2.5-VL processor與生成)、HF權重下載、fp16 GradScaler溢位計數、4-bit載入。這些只能在Colab第一次執行時確認；native基線只在`RUN_EXTRAS=True`時跑，失敗會被記為skipped，不影響主實驗。

## 6. 規則收割候選(依2.9，待開發者確認後才寫入`lessons.md`)

1. **第三方checkpoint附帶的推論預設值是隱藏參數**：`[AI做法]`只在呼叫端傳`do_sample=False` → `[修訂]`傳完整`GenerationConfig`並關掉`use_model_defaults`，解碼設定寫進文件。差異核心：config以外的預設值同樣會改變結果。
2. **釘在config的雜湊，對應檔案要以bytes寫出**：Windows的`write_text`會把`\n`轉成`\r\n`，跨平台後雜湊對不上。
3. **多選題的盲猜下限要同時看字母與答案語意**：選項順序打亂只消掉字母先驗，答案語意的類別不平衡仍在。
4. **圖要渲染出來看，幾何正確性要寫成測試**：統計值對、圖畫錯，數字檢查抓不到。
