# 公平GPU重測：Colab無頭執行計畫(Paper v2附錄A的4項GPU待補)

*2026-12-08，對應commit `9c5303c`(Wave 12：fp16 GradScaler預設`init_scale=4096`、classify/MCQ改fp32 readout並記`n_logit_ties`、log-space McNemar、`--resume`綁commit)。本檔只是執行計畫，還沒有任何GPU run是用這個commit跑的。*

現在21個run分散在L4、A100、T4三種GPU與bf16/fp16兩種精度，附錄A裡只剩GPU能關掉的4項：同硬體比較、多seed的Rule 5、Stage 1運算量不對等、實測延遲與fp32重評分。下面的排法是用最少的Colab compute unit(CU)把Tier 1跑完，Tier 2等投稿後或有餘額再補。

---

## 0. 總表

CU費率是假設值(A100約12 CU/h、T4約1.8 CU/h，100 CU約US$9.99)，開跑前以Colab帳單頁的實際扣點為準。時間由已完成run的manifest(`finished_at - started_at`)換算，「估」表示同設定沒有在該GPU上跑過。

| Tier | 項目 | GPU/精度 | run數 | 預估時間 | 預估CU | 關掉的附錄A條目 |
| :-: | :--- | :--- | :-: | ---: | ---: | :--- |
| 1 | ①同硬體公平比較 | A100/bf16 | 4 | 約2.0h(含setup) | 約24 | W3.1、W2.4、RQ2 crossed列 |
| 1 | ③Stage 1 epoch消融(0/5/10) | A100/bf16 | 2(10與①共用) | 約0.5h | 約6 | W3.2(部分)、W2.2(部分) |
| 1 | ④a GPU延遲/VRAM實測 | A100 + T4 | 2次bench | 約0.2h | 約1 | W1.3 |
| 1 | ④b fp32 readout重評分 | A100/bf16 | 5個既有run | 約0.25h | 約3 | Audit F3/P6 |
| 1 | ②多seed Rule 5(seed 0/1/2) | T4/fp16 | 9 | 約7.5h(3個session) | 約14 | W3.3、Audit F1/P1驗證 |
| | **Tier 1合計** | | **17 run + 2 bench + 5重評分** | **約10.5h** | **約48(約US$4.8)** | |
| 2 | 見第5節 | | | | 約110 | W2.3、W3.4、W2.5等 |

①③④在同一個A100 session跑完(約2.8h、約33–36 CU)；②拆成3個T4 session，一個seed一個，斷線時只損失一個seed。

---

## 1. 開跑前在本機做完的事(CPU，不花CU)

1. **Working tree要乾淨**。`colab/pack_for_colab.py`用`git status --porcelain`判斷dirty，未追蹤檔也算。目前未追蹤的有`.staging/wave10_docs/`、`.staging/wave11_paper_v2/`、`docs/research_logic_note.md`等，要嘛commit，要嘛先移出repo，不要用`--allow-dirty`(會寫進每個run的`deviations`)。
2. **另開一個wave(稱P0)提交下面4件事，每件都要能在CPU用toy fixture測過**：
   - `configs/overlays/stage1_e5.yaml`：只有`align.stage1.epochs: 5`。`_merge`只允許改base已有的欄位，`align.stage1.epochs`在`stitch_dinov2_resampler_2stage_lora.yaml`裡有，可以直接疊。
   - `colab/headless/setup_vm.py`、`colab/headless/run_one.py`(內容見第2節)與`colab/headless/bench.py`(見3.1)。放在`colab/`底下才會被打包、被`verify_bundle`做SHA256檢查。
   - `scripts/rescore_fp32.py`(目前不存在)：讀一個既有run的config、`projector.pt`、`lora.pt`(比對manifest的SHA256，同`inspect_cli.py --checkpoint`)，重建模型後只跑test split的classify與MCQ，readout走`fp32_head_logits`，輸出`rescore_fp32.json`：原本與fp32下的Macro-F1、accuracy、MCQ accuracy、`n_logit_ties`，以及預測改變的sample_id清單。沒有這支script，④b只能看新run的`n_logit_ties`，無法回答「同一組權重換readout差多少」。
   - `pack_for_colab.py`的`INCLUDE`目前是`src`、`configs`、`colab`、`requirements.txt`，沒有`scripts/`。二選一：把`scripts`加進`INCLUDE`(要補測試)，或在VM上另外`colab upload`並手動記SHA256。本計畫假設前者。
3. **本機toy preflight**：`colab_runner.py --toy`跑過①③②用到的全部config；`baseline_native_vlm_lora.yaml`沒有tiny backend，只靠`tests/`的stub測試。
4. **Pre-committed判讀寫進`docs/`並commit**(第3節每項的「預期與判準」)，commit時間要早於第一個GPU run，跟Wave 6的protocol同樣做法。
5. **打包**：P0 commit之後在PowerShell跑`D:\Program\envs\pytorch\python.exe colab/pack_for_colab.py --out-dir dist`，得到`dist/finetune_vlm_<commit前10碼>.zip`。

---

## 2. WSL2無頭流程(全部session共用)

`colab` CLI裝在WSL2的`~/.local/bin/colab`。以下選項都對過`colab <cmd> --help`：`start --gpu {T4,L4,G4,H100,A100}`、`upload {local} {remote}`、`exec -f FILE --timeout 0 --env KEY=VALUE`、`download {remote} {local}`、`stop -s NAME`。`exec -f`我假設讀的是本機檔案內容；若實測是遠端路徑，先`colab upload`同名檔到`/content/`再改成`-f /content/<檔名>`。

VM上的目錄：`/content/bundle.zip`、`/content/finetune_vlm`(程式)、`/content/fvlm`(代替Drive的`--drive-root`，放`runs/`)、`/content/data`、`/content/hf_cache`、`/content/mmad_mirror`。不掛Drive，每個run的session zip用`colab download`拉回本機`dist/colab_out/`(`dist/`已在`.gitignore`)。

### 2.1 `colab/headless/setup_vm.py`

```python
import json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

CODE = Path("/content/finetune_vlm")


def stream(cmd):
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


if CODE.exists():
    shutil.rmtree(CODE)
with zipfile.ZipFile("/content/bundle.zip") as zf:
    zf.extractall(CODE)
bm = json.loads((CODE / "bundle_manifest.json").read_text(encoding="utf-8"))
assert bm["git_commit"].startswith(os.environ["EXPECT_COMMIT"]) and not bm["git_dirty"], bm["git_commit"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
sys.path.insert(0, str(CODE))
from colab.colab_runner import verify_bundle
verify_bundle(CODE)

import torch
p = torch.cuda.get_device_properties(0)
print(p.name, f"capability {p.major}.{p.minor}", f"{p.total_memory / 2**30:.1f} GB", flush=True)
assert p.name.startswith(os.environ["EXPECT_GPU"]), f"got {p.name}: stop the session, do not run on another GPU"

assert stream([sys.executable, "-m", "src.data.download_mmad", "--config", "configs/stitch_dinov2_mlp_qwen.yaml",
               "--cache-dir", "/content/data", "--mirror-dir", "/content/mmad_mirror",
               "--hf-cache-dir", "/content/hf_cache"]) == 0
toy = os.environ["TOY_CONFIGS"].split()
assert stream([sys.executable, "colab/colab_runner.py", "--code-dir", str(CODE), "--drive-root", "/content/fvlm",
               "--device", "cuda", "--session", "toy-preflight", "--toy", "--configs", *toy]) == 0
print("SETUP_OK", bm["git_commit"], flush=True)
```

### 2.2 `colab/headless/run_one.py`

一次`exec`只跑一個session(通常一個run)，跑完立刻壓zip，讓WSL端逐個`download`。run失敗時`colab_runner.py`會把整個run記成`skipped`並exit 1，這裡照樣壓zip、不raise，下一個run繼續。

```python
import os, subprocess, sys
from pathlib import Path

CODE, ROOT = Path("/content/finetune_vlm"), Path("/content/fvlm")
session = os.environ["SESSION"]
cmd = [sys.executable, "colab/colab_runner.py", "--code-dir", str(CODE), "--drive-root", str(ROOT),
       "--device", "cuda", "--session", session, "--data-dir", "/content/data", "--hf-cache-dir", "/content/hf_cache",
       "--configs", *os.environ["CONFIGS"].split()]
for o in os.environ.get("OVERLAYS", "").split():
    cmd += ["--overlay", o]
print(" ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
sys.path.insert(0, str(CODE))
from colab.colab_runner import zip_session
print("ARCHIVE", zip_session(ROOT / "runs" / session), "EXIT", rc, flush=True)
```

### 2.3 WSL端的共用函式

```bash
# ~/fvlm_colab.sh，用 source 載入
REPO=/mnt/d/Github/Finetune_VLM
OUT=$REPO/dist/colab_out; mkdir -p "$OUT"
COMMIT=$(git -C "$REPO" rev-parse --short=10 HEAD)
BUNDLE=$REPO/dist/finetune_vlm_${COMMIT}.zip
test -f "$BUNDLE" || { echo "no bundle for $COMMIT: run pack_for_colab.py first"; return 1; }

vm_up() {  # vm_up <session> <GPU> <EXPECT_GPU prefix> <toy configs...>
  local s=$1 gpu=$2 expect=$3; shift 3
  colab start -s "$s" --gpu "$gpu"
  colab upload -s "$s" "$BUNDLE" /content/bundle.zip
  colab exec -s "$s" -f "$REPO/colab/headless/setup_vm.py" --timeout 0 \
    --env EXPECT_COMMIT="$COMMIT" --env EXPECT_GPU="$expect" --env TOY_CONFIGS="$*" | tee "$OUT/$s.setup.log"
  grep -q '^SETUP_OK' "$OUT/$s.setup.log"
}

run1() {  # run1 <vm session> <run session> <configs> [overlays]
  local vm=$1 name=$2 cfgs=$3 ovl=${4:-}
  colab exec -s "$vm" -f "$REPO/colab/headless/run_one.py" --timeout 0 \
    --env SESSION="$name" --env CONFIGS="$cfgs" --env OVERLAYS="$ovl" | tee "$OUT/$name.log"
  colab download -s "$vm" "/content/fvlm/runs/$name.zip" "$OUT/$name.zip"
}
```

`setup_vm.py`的GPU名稱檢查失敗時直接`colab stop`，不要換成別的GPU跑(見第4節)。

---

## 3. Tier 1：投稿前必跑

### 3.1 Session A：A100/bf16，①③④一次跑完

```bash
source ~/fvlm_colab.sh
S=w13-a100
C2L=configs/stitch_dinov2_resampler_2stage_lora.yaml
BF=configs/overlays/bf16.yaml
vm_up $S A100 "NVIDIA A100" $C2L configs/stitch_dinov2_resampler_lora.yaml \
  configs/stitch_dinov2_resampler_hires518_2stage_lora.yaml configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml

# ① 同硬體公平比較(冠軍也重跑：新commit的readout是fp32，舊冠軍是bf16 head，不重跑就多一個不對等)
run1 $S w13a-champion     $C2L                                                       $BF
run1 $S w13a-hires518lora configs/stitch_dinov2_resampler_hires518_2stage_lora.yaml   $BF
run1 $S w13a-unseenlora   configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml   $BF
run1 $S w13a-nativelora   configs/baseline_native_vlm_lora.yaml                       $BF
# ③ Stage 1 epoch：10 = 上面的w13a-champion；5用overlay；0只能用1-stage config(見下方說明)
run1 $S w13a-s1e5         $C2L "$BF configs/overlays/stage1_e5.yaml"
run1 $S w13a-s1e0         configs/stitch_dinov2_resampler_lora.yaml                   $BF
# ④a 延遲/VRAM；④b fp32重評分(rescore_fp32.py要先在P0完成)
colab exec -s $S -f "$REPO/colab/headless/bench.py" --timeout 0 --env OUT=/content/fvlm/latency_a100
colab download -s $S /content/fvlm/latency_a100.zip "$OUT/latency_a100.zip"
colab stop -s $S
```

`bench.py`只有兩步：在`/content/finetune_vlm`跑`python scripts/benchmark_latency.py --analytic --cuda-bench --results-root /content/fvlm/runs --out-dir $OUT --iters 200 --warmup 20`，再把`$OUT`壓成zip。④b的重評分在`bench.py`之前另跑一次`exec`：先`colab upload`5個既有run資料夾(`projector.pt`、`lora.pt`、`run_manifest.json`、config，每個run只有幾MB)，再對每個run跑`scripts/rescore_fp32.py`。

| run | config + overlay | 依據 | 預估時間 | 預估CU |
| :--- | :--- | :--- | ---: | ---: |
| setup(pip、資料、3組權重下載、toy) | | DINOv2約0.35GB、Qwen2.5-1.5B約3.1GB、Qwen2.5-VL-3B約7.5GB | 約15min | 3.0 |
| `w13a-champion` | `stitch_dinov2_resampler_2stage_lora` + bf16 | A100實測939s | 16min | 3.2 |
| `w13a-hires518lora` | `stitch_dinov2_resampler_hires518_2stage_lora` + bf16 | 估：A100 518px frozen實測1067s，加LoRA約+150s | 約20min | 4.0 |
| `w13a-unseenlora` | `unseen_dinov2_resampler_hires518_2stage_lora` + bf16 | 估：T4上比上一列快7%，同比例 | 約19min | 3.8 |
| `w13a-nativelora` | `baseline_native_vlm_lora` + bf16 | 估：T4實測8220s，A100快2.3–3倍 | 45–60min | 9–12 |
| `w13a-s1e5` | 冠軍 + bf16 + `stage1_e5` | 估：冠軍939s減一半Stage 1(約75s) | 約15min | 3.0 |
| `w13a-s1e0` | `stitch_dinov2_resampler_lora` + bf16 | A100實測786s | 13min | 2.6 |
| ④b重評分(5個run) | `rescore_fp32.py` | 估：每run載入約2min + 1,248題forward | 約15min | 3.0 |
| ④a bench | `benchmark_latency.py --cuda-bench` | 4個profile × 220次prefill | 約5min | 1.0 |
| **合計** | | | **約2.8h** | **約33–36** |

**③的0-epoch臂不是乾淨的單變數**。`src/config.py`規定`align.stage1.epochs >= 1`，所以0 epoch只能拿掉整個`align`段，用`stitch_dinov2_resampler_lora.yaml`。這同時拿掉了Stage 2的`aux_contrastive_weight: 0.1`與`aux_cls_weight: 0.1`(後者依賴Stage 1的分類頭)。0對5對10的比較裡，只有5對10是「只差Stage 1步數(85對170步)」；0這一臂同時差了Stage 2的兩個輔助項。要乾淨的下界，加跑Tier 2的1-epoch臂(17步，Stage 2 loss完全相同)。

**預期與判準(開跑前commit)**

- ①RQ2：冠軍對native LoRA在同為A100/bf16時，classify的exact McNemar在21檢定Holm後p<0.05，「crossed」可改成「same」，RQ2結論維持；不成立就改寫RQ2，只報描述性差距。
- ①518px：`w13a-hires518lora`的Macro-F1若從T4/fp16的0.309回到0.5以上，518px LoRA的落差主要來自硬體/精度；若仍低於0.40，主要來自解析度或seed，交給②與Tier 2的多seed。
- ③：5 epoch對10 epoch的classify McNemar不顯著，且兩者都比0 epoch好141對7這個量級，則RQ1可寫成「有沒有Stage 1」，跟Stage 1跑了多少步關係不大；若5 epoch明顯低於10，Stage 1運算量本身是因素，RQ1要加註step數。
- ④b：新run的`n_logit_ties`應為0或接近0；既有bf16 run重評分後，冠軍Macro-F1變動預期小於0.01(Table 4只有8題classify平手)，linear與1-stage LoRA變動較大(38與53題)。

### 3.2 Session B/C/D：T4/fp16，②多seed Rule 5

T4沒有bf16，三個held-out config用config預設的fp16。`9c5303c`把fp16的GradScaler初值從`2^16`改成`4096`。這個欄位不在任何base config裡，overlay只能改既有欄位，所以沒有辦法在新commit上重現舊的`2^16`。因此seed 0也要在新commit上重跑，三個seed同一commit、同一個scaler、同一個fp32 readout，Rule 5才是在比seed而不是比commit。已發表的seed 0結果保留為歷史數字，不混進新的aggregate。

```bash
source ~/fvlm_colab.sh
UF=configs/unseen_dinov2_resampler_hires518_2stage.yaml
UL=configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml
F3=configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml
for SEED in 0 1 2; do
  S=w13-t4-seed$SEED
  OV=$([ $SEED -eq 0 ] && echo "" || echo "configs/overlays/seed$SEED.yaml")
  vm_up $S T4 "Tesla T4" $UF $UL $F3
  run1 $S w13t-s$SEED-unseenfrozen  $UF "$OV"
  run1 $S w13t-s$SEED-unseenlogical $UL "$OV"
  run1 $S w13t-s$SEED-fewshot3      $F3 "$OV"
  if [ $SEED -eq 0 ]; then
    colab exec -s $S -f "$REPO/colab/headless/bench.py" --timeout 0 --env OUT=/content/fvlm/latency_t4
    colab download -s $S /content/fvlm/latency_t4.zip "$OUT/latency_t4.zip"
  fi
  colab stop -s $S
done
```

帳號允許同時開多個T4 session時，三個seed可以平行開，wall-clock從約7.5h降到約2.5h，CU不變。

| session | run | 依據(T4實測，seed 0) | 預估時間 | 預估CU |
| :--- | :--- | :--- | ---: | ---: |
| 每個seed | setup | 同3.1，少下載Qwen2.5-VL-3B | 約12min | 0.4 |
| 每個seed | unseen_frozen | 2567s | 43min | 1.3 |
| 每個seed | unseen_logical | 2787s | 46min | 1.4 |
| 每個seed | fewshot3 | 2703s | 45min | 1.4 |
| seed 0 | ④a T4 bench | | 約5min | 0.2 |
| **3個seed合計** | 9 run | | **約7.5h** | **約14** |

回本機後，每個config跑一次aggregate(PowerShell)：

```powershell
$py = "D:\Program\envs\pytorch\python.exe"
foreach ($z in Get-ChildItem dist\colab_out\w13t-*.zip) { & $py colab/pull_from_colab.py --src $z.FullName --dest results }
& $py scripts/aggregate_multiseed.py --runs results/w13t-s0-unseenfrozen/unseen_dinov2_resampler_hires518_2stage `
    results/w13t-s1-unseenfrozen/unseen_dinov2_resampler_hires518_2stage__seed1 `
    results/w13t-s2-unseenfrozen/unseen_dinov2_resampler_hires518_2stage__seed2 `
    --out-json results/multiseed_w13/unseen_frozen_rule5.json
# unseen_logical與fewshot3同樣各跑一次，run資料夾名稱 = config的run.name + "__seed1"/"__seed2"
```

`unseen_eval.aggregate`會檢查三份report的held-out清單、`unseen_eval`設定與`split_seed`相同、`run_seed`互不重複，任何一項不符就raise。

**預期與判準**

- Rule 5：`aggregate_multiseed.py`輸出`status: decided`。A與C的seen漏檢率跨seed range小於A−C的unseen差距時，Table 9的A/C排名成立；否則寫「not distinguishable」。
- `dominance`：E在三個seed都是unseen漏檢率最低(可平手)且`stable`，§7第3項的「E攔截」才不只是單seed結果。
- Audit P1驗證(順帶)：三個seed的`train_steps.jsonl`在`init_scale=4096`下，前54步的overflow skip應少於舊run的3–5次；若仍有skip，記下`loss_scale`欄位的最終值，回寫`FP16_SCALER_DEFAULT`的註解。

---

## 4. 卡住時的處理(照實驗規則)

- **A100或T4拿不到**：`setup_vm.py`的`EXPECT_GPU`會擋下，`colab stop`後先跑另一種GPU的session，最後再回頭重試。不要把A100的run改到L4或H100跑；全部照原設定跑完、確定A100一直拿不到之後，才可以改GPU重跑，run名稱加`deviated`，`dist/colab_out/`另存config diff，不覆蓋、不混入原設定的結果。
- **單一run失敗**(OOM、下載失敗)：`colab_runner.py`記成`skipped`並附log尾段，`run_one.py`照樣壓zip，下一個run繼續。不在run內跳樣本，不用try/except吞錯。
- **Session中途斷線**：重新`vm_up`。P8之後`--resume`只接受同commit的完成run，換bundle就不會誤用舊結果。
- **對帳**：`pull_from_colab.py`逐個重驗manifest(狀態、樣本數、artifact SHA256、凍結稽核)，數量對不上就exit非0。每個run的manifest要看到`git_commit`開頭是同一個P0 commit、`overlays`列出bf16/seed/stage1_e5，且`deviations`只有bf16 overlay這一項。

---

## 5. Tier 2：有餘額或投稿後

| 項目 | 內容 | GPU | 預估CU | 關掉的條目 |
| :--- | :--- | :--- | ---: | :--- |
| ③b 1-epoch臂 | `stage1_e1.yaml`(`align.stage1.epochs: 1`)，Stage 2 loss與5/10 epoch相同，作為乾淨下界 | A100 | 約3 | W3.2 |
| ③c拆開對齊與標籤 | InfoNCE-only(`stage1.cls_weight: 0` + `stage2.aux_cls_weight: 0`)、CE-only(`stage1.contrastive_weight: 0` + `stage2.aux_contrastive_weight: 0`)，兩個overlay都只改既有欄位 | A100 | 約6 | W2.2 |
| ③d消融多seed | 0/5/10三臂各加seed 1、2 | A100 | 約18 | W3.2 |
| ①b RQ2多seed | 冠軍與native LoRA各加seed 1、2 | A100 | 約27 | W3.3(RQ2部分) |
| ②b unseen_lora多seed | 第4個held-out config的seed 0/1/2 | T4 | 約4 | W3.3 |
| ②c held-out改A100 | 4個held-out config × 3 seed全部改A100/bf16，與①同硬體 | A100 | 約46 | W3.1(held-out部分) |
| ④c全部bf16 run重評分 | 14個bf16 run全跑`rescore_fp32.py` | A100 | 約8 | Audit F3/P6 |
| ④d caption decode實測 | 目前`--cuda-bench`只量projector + 隨機權重LLM prefill，不含ViT與decode；0.21s/caption仍是估算。需要新code量真實權重的p50/p95 decode | T4 | 約2 | W1.3(decode部分) |
| W2.3 | 用val選13個stitched設計，重報選中的那一個 | CPU為主 | 0 | W2.3 |

Tier 2全做約110 CU(約US$11)。②c與①b最貴；投稿只需要其中一項時，優先①b，因為RQ2是目前唯一跨硬體又沒有seed變異的headline比較。

---

## 6. 這份計畫不涵蓋的

- SEM/AOI灰階影像、D2D差分、wafer map、lot層級的escape：DS-MVTec沒有這些結構，GPU重跑也補不到。
- `train_split` bank加`merged_group`排除(W3.4)、診斷量的bootstrap區間(W2.5)、ECE分箱數：都是CPU工作，不在本計畫的CU預算裡。
- CU費率與VM可用性：表中數字以2026-12-08的假設費率算，A100在尖峰時段常拿不到，實際排程以當天`colab start`是否成功為準。
