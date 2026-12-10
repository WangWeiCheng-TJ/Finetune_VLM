# Research Logic Note

## Motivation

Can a VLM pretrained on general datasets work when applied to industrial defect inspection? The note follows four questions:

1. [Where does the native VLM fail?](#s1) Zero-shot audit of the native model.
2. [Why does it fail?](#s2) Is the bottleneck the visual features or the LM readout?
3. [How to fix it for seen defect types?](#s3) Replace and align the visual front-end, then adapt the LM.
4. [Where does the fine-tuned system still fail?](#s4) Stress test on unseen defect types, and the system-level safeguards it calls for.

**Scope.** The original plan also covered CNN-based models and Wafer / Medical-Imaging datasets. The work so far uses one dataset (DS-MVTec subset of MMAD, 15 object categories, 86 `category/defect` labels) and ViT-based models only (Qwen2.5-VL-3B, DINOv2, Qwen2.5-1.5B). Wafer data is currently unavailable; CNN models and Medical Imaging are not run. All runs use one seed; every finding is a draft.

---

## <a id="s1"></a>1. Where Does the Native VLM Fail? (Zero-Shot Baseline)

**Model**: [baseline_native_vlm_zero](../configs/baseline_native_vlm_zero.yaml): Qwen2.5-VL-3B-Instruct, no training, test split (302 images: 219 defective, 83 normal).

**Evaluation dimensions**

1. <a id="where-defect-presence"></a>**Defect Presence (detection, binary): would it still work under domain drift?** Measured two ways:
   - **MCQ**: MMAD `Anomaly Detection` questions ("Is there any defect in the object?", Yes / No): `mcq.accuracy_by_type["Anomaly Detection"]`.
   - **Binary**: derived from the classify answer, predicted `good` vs. any defect label (`classify.anomaly_accuracy`). The original idea derives it from the caption instead ([O1](#o1)).
   - Positive class = defective; because the test split is 72.5% defective, balanced accuracy is the main number.
2. <a id="where-defect-type"></a>**Defect Type (identification, classifier): can it tell which defect it is, including rare types?**
   - **type acc**: on defective images only, the share where classify picks the exact defect label among all labels of the object (`good` included).
   - **MCQ Defect Classification**: MMAD 4-way question that already states a defect is present.
   - **86-way macro-F1** of classify (`classify.macro_f1`), every label weighted equally.
3. <a id="where-reasoning"></a>**Reasoning: does the LM add value beyond a label?** Caption BLEU-4, ROUGE-L, location / morphology keyword recall; MCQ Defect Localization / Description. Not analysed in this note yet ([O2](#o2)). The open-set side of this question (unseen defect types) is tested on the fine-tuned system in [Section 4](#s4).

**<a id="s1-results"></a>Result (native zero-shot)**

- **Detection is near chance and accuracy hides it.** Binary accuracy 0.748, but the model labels almost every image defective: normal recall 0.133, balanced accuracy 0.557 ([Table 1](#table-1), zero rows) → [F1](#f1).
- **The question format matters.** Asked Yes / No directly (MCQ), the same model reaches balanced accuracy 0.702 vs. 0.557 when presence is read from its defect-type choice → [F3](#f3).
- **Identification is poor.** type acc 0.268, 86-way macro-F1 0.155 (majority-class accuracy 0.040); MCQ Defect Classification 0.567 ([Table 2](#table-2), zero rows).
- Per-object numbers: [Table A1](#table-a1). External reference numbers (MMAD paper, model card): [O3](#o3).

These two failure levels, detection and identification, are what [Section 2](#s2) diagnoses.

---

## <a id="s2"></a>2. Why Does the Native VLM Fail? (Vision Feature vs. LM Readout)

**<a id="rq-2-1"></a>Question**: is the defect signal already lost on the vision side (the encoder and merger compress away fine defect cues), or is it still in the visual tokens and the LM cannot read it out? Each hypothesis is tested with one controlled comparison. Fields per test: Experiment → Controlled variable → Expected outcome → Metrics → Result → Analysis → Follow-up.

### <a id="t1"></a>T1. LM-side hypothesis

The visual tokens still carry the defect signal, but the LM cannot map it to the right answer (it does not use this domain's vocabulary or answer format). Can a LoRA on the LM rescue it?

- **Experiment**: [baseline_native_vlm_lora](../configs/baseline_native_vlm_lora.yaml) (2 epochs, 690 optimizer steps, epoch chosen by val NLL; training curve: [Figure B1](#figure-b1)).
- **Controlled variable**: vision fixed, LM adapted. Identical to `baseline_native_vlm_zero` except a rank-8 LoRA on the LM (`q_proj` / `v_proj`); vision tower and merger frozen.
- **Expected outcome**: LoRA recovers performance → the problem is mainly the LM's vocabulary and answer format. LoRA does not recover → the visual features are the likely bottleneck.
- **Metrics**: detection (MCQ and Binary, [Table 1](#table-1)); identification (type acc and MCQ Defect Classification, [Table 2](#table-2)).
  - MCQ measures presence when the question is explicit; Binary measures presence as a by-product of picking a defect type, so it also exposes a bias towards naming some defect whenever a list is shown.
- **Result** (details and re-run: [Extra Analyses A1](extra_analyses.md#a1), [A2](extra_analyses.md#a2)):

  <a id="table-1"></a>**Table 1.** Detection (Defect Presence), native zero vs. LoRA. Positive class = defective. All columns pooled over test images except *bal. acc (class avg)*, the unweighted mean over the 15 object categories.

  | readout | model | accuracy | defective P / R | normal P / R | macro-F1 | bal. acc (pooled) | bal. acc (class avg) | TP / FN / FP / TN |
  |---|---|---|---|---|---|---|---|---|
  | MCQ | zero | 0.758 | 0.838 / 0.826 | 0.558 / 0.578 | 0.700 | 0.702 | 0.73 | 181/38/35/48 |
  | MCQ | **lora** | **0.841** | **0.858 / 0.936** | **0.778 / 0.590** | **0.783** | **0.763** | **0.76** | **205/14/34/49** |
  | Binary | zero | 0.748 | 0.749 / 0.982 | 0.733 / 0.133 | 0.537 | 0.557 | 0.56 | 215/4/72/11 |
  | Binary | **lora** | **0.838** | **0.925 / 0.845** | **0.667 / 0.819** | **0.809** | **0.832** | **0.81** | **185/34/15/68** |

  <a id="table-2"></a>**Table 2.** Identification (defect type), native zero vs. LoRA. *Pooled* = over test images; *class avg* = unweighted mean over object categories.

  | readout | model | pooled | class avg |
  |---|---|---|---|
  | type acc (classify, defective images only) | zero | 0.268 (n=213) | 0.29 |
  | type acc (classify, defective images only) | **lora** | **0.366** | **0.38** |
  | MCQ Defect Classification (4-way) | zero | 0.567 (n=215) | 0.57 |
  | MCQ Defect Classification (4-way) | **lora** | **0.814** | **0.81** |

  - type acc leaves out toothbrush (single defect type): 14 objects, 213 defective images. A defective image predicted `good` counts as wrong.
- **<a id="rq-2-1-t1-analysis"></a><a id="t1-analysis"></a>Analysis** *(feeds [F2](#f2))*:
  - **Conclusion**:
    - LM-only LoRA recovers **detection** much more than **identification**: class-averaged Binary detection 0.56 → 0.81, but type acc only 0.29 → 0.38 ([Table A1](#table-a1) per object).
    - For detection, T1 is largely supported: the presence signal is in the frozen visual tokens and the LM can be taught to read it out.
    - **Why MCQ Defect Classification rises to 0.814 while type acc stays at 0.37**: the two are different tasks. The MCQ question already states that a defect is present, offers 4 options, and its distractors are often implausible for the object (e.g. "foggy appearance" for a bottle), so learning the answer format and vocabulary is enough to eliminate them. type acc requires the exact label among all sibling defect types of the object plus `good`, which needs fine visual distinctions. LoRA fixes the first, not the second.
    - The remaining identification gap may come from the visual side ([T2](#t2)), too little training ([O4](#o4)), or too little LoRA capacity; this experiment cannot separate them.
  - **Limitations**: single seed, no paired significance test; zero ran on L4 / bf16 at `8f4e2e2f`, LoRA on T4 / fp16 at `ad26c60d`, so "only LoRA differs" is not strict; Binary is classify-derived; per-object test sets are small.
- **Follow-up**: training length ([O4](#o4)).

### <a id="t2"></a><a id="rq-2-1-t2"></a>T2. Vision-side hypothesis

The vision encoder and merger compress away fine defect cues, so the visual tokens no longer carry them. First question: do fine-grained defect features exist in a frozen vision model at all?

- **Experiment**: [baseline_dinov2_linear_probe](../configs/baseline_dinov2_linear_probe.yaml): a ridge classifier on frozen DINOv2 features, no LM.
  - **Why DINOv2**: trained successfully for defect classification in the TSMC × NVIDIA SPIE 2025 work, and self-supervised, so expected to keep local, fine-grained features. Model: `facebook/dinov2-with-registers-base` (ViT-B/14, 4 registers), frozen.
  - <a id="rq-2-1-t2-qwen-probe"></a><a id="t2-qwen-probe"></a>**Required control, not run**: the same probe on Qwen2.5-VL's own vision features ([O8](#o8), plan: [Extra Analyses A4](extra_analyses.md#a4)).
- **Controlled variable**: DINOv2 probe vs. Qwen2.5-VL probe would differ only in the vision encoder (same ridge probe, split, λ grid, pooling).
- **Expected outcome**: Qwen probe ≈ DINOv2 probe → the native features carry the signal and the gap is in the readout (back to T1). Qwen probe ≪ DINOv2 probe → the native encoder loses defect detail.
- **Metrics**: 86-way `category/defect` macro-F1 and accuracy (the existing run reports only these).
- **Result**: DINOv2 probe test macro-F1 0.765, accuracy 0.811 (n=302; majority-class accuracy 0.040). Source: `results/20261201-071440-full/baseline_dinov2_linear_probe__bf16/run_manifest.json`.

  <a id="table-3"></a>**Table 3.** System-level 86-way classify macro-F1 (same 86 labels, same 302 test images; seed-0 group split).

  | system | 86-way macro-F1 | trained on the train split |
  |---|---|---|
  | native zero | 0.155 | no |
  | native lora | 0.404 | yes (LM-side LoRA) |
  | DINOv2 + ridge probe | 0.765 | yes (ridge) |

  - Native is given the object for free (its options are the labels of one object); the probe must also recognise the object.
- **Analysis**: a frozen DINOv2 separates the 86 labels well with only a linear classifier, so fine-grained defect features exist in a frozen self-supervised encoder. This compares whole systems (DINOv2 + ridge vs. Qwen2.5-VL + LoRA), so it does not yet show that Qwen2.5-VL's own features are worse; that needs the Qwen probe ([O8](#o8)).
- **Follow-up**: [O8](#o8).

### <a id="t-untested"></a>Untested hypotheses

- <a id="t2a"></a><a id="rq-2-1-t2a"></a>**T2a. Fine-tune the native vision encoder.** Can it learn to keep defect cues on this domain? Not run; every current config freezes the vision encoder ([O5](#o5)).
- <a id="t3b"></a>**T3b. Fine-tune the whole VLM end to end.** Native Qwen2.5-VL vs. DINOv2 + projector + LM, all weights unfrozen, LM prediction loss ([O10](#o10)). The light version of "adapt both sides" is tested in [Section 3.3](#s3-3).

### <a id="s2-transition"></a>Transition

The visual features of a frozen DINOv2 separate the 86 labels, but adapting only the LM of the native VLM does not recover identification. Next step ([Section 3](#s3)): replace the native visual front-end with one that keeps detail, and align it to the LM.

---

## <a id="s3"></a>3. How to Fix It for Seen Defect Types? (Visual Front-End Alignment and Joint Adaptation)

**Setup**: frozen DINOv2 → trainable projector → frozen Qwen2.5-1.5B-Instruct, optionally with an LM-side LoRA. The unit being swapped is the whole visual front-end (encoder + projector) replacing the native ViT + merger. The projector's output is placed at the LM's `<image>` input embeddings.

**Controlled variable**: inside the stitch family each step changes one thing (projector type, then training recipe, then the LM LoRA); GPU / precision also differ between some runs ([Table 4](#table-4)). Against native, both the front-end and the LM change (Qwen2.5-VL-3B's LM → text-only Qwen2.5-1.5B); the LM change is a confound ([O9](#o9)).

**Metrics**: the two levels of Section 1 (detection = Binary balanced accuracy; identification = type acc and MCQ Defect Classification), plus two diagnostics:

<a id="diag-swap"></a>**Diagnostic: how much does the LM actually use the image?** Task scores alone cannot tell whether a VLM answers from the image or from language priors. The **image-swap test** swaps each image for one with a different label and measures how much the answer changes. Its main number is **swap ΔNLL**<sup>[N1](#n1)</sup> (near 0 = the LM ignores the image). Companion: **cross-image cosine**<sup>[N3](#n3)</sup> (near 1 = the projector maps different images to nearly the same tokens). Both are recorded for stitch runs only; the native runs do not report them yet. A sanity run with shuffled image-answer pairs gives swap ΔNLL ≈ 0, as it should ([Appendix C2](#appendix-c2)).

**Result overview** (details and re-run: [Extra Analyses A5](extra_analyses.md#a5)):

<a id="table-4"></a>**Table 4.** Stitch build-up, DINOv2 front-end, test split. Detection = Binary balanced accuracy (pooled); identification = type acc (pooled, defective images, toothbrush excluded) and MCQ Defect Classification.

| step | run | LM | Det. bal. acc | type acc | MCQ cls | cross-image cos<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> | GPU / precision |
|---|---|---|---|---|---|---|---|---|
| ref | native zero | Qwen2.5-VL-3B, frozen | 0.557 | 0.268 | 0.567 | – | – | L4 / bf16 |
| ref | native lora | Qwen2.5-VL-3B, LoRA | 0.832 | 0.366 | 0.814 | – | – | T4 / fp16 |
| 3.1 | mlp_qwen | 1.5B, frozen | 0.583 | 0.169 | 0.637 | 0.775 | 0.020 | L4 / bf16 |
| 3.2 | resampler | 1.5B, frozen | 0.898 | 0.254 | 0.772 | 0.948 | 0.382 | L4 / bf16 |
| 3.2 | resampler_2stage | 1.5B, frozen | 0.847 | 0.437 | 0.777 | 0.554 | 0.754 | A100 / bf16 |
| 3.2 | resampler_hires518_2stage | 1.5B, frozen | **0.947** | 0.526 | 0.833 | 0.688 | 1.166 | A100 / bf16 |
| 3.3 | resampler_lora | 1.5B, LoRA | 0.622 | 0.122 | 0.823 | 0.844 | 0.008 | A100 / bf16 |
| 3.3 | resampler_2stage_lora | 1.5B, LoRA | 0.943 | **0.629** | **0.888** | 0.193 | 1.012 | A100 / bf16 |
| 3.3 | resampler_hires518_2stage_lora | 1.5B, LoRA | 0.872 | 0.258 | 0.781 | 0.091 | 0.619 | T4 / fp16 |

<a id="swap-tracks"></a><a id="t2b-swap-tracks"></a>**Across the table, performance follows how much the LM uses the image.** The runs fall into two groups: those whose LM barely uses the image (swap ΔNLL ≤ 0.02: the MLP and the one-stage LoRA run) are the worst on both levels, whatever the projector; the runs with swap ΔNLL 0.4–1.2 are all far better. Within the better group the ordering is looser; with 7 single-seed runs in two clusters, this is a descriptive pattern, not a fitted relation.
- **Possible use as a cheap health check** (to be validated, [O11](#o11)): the swap test needs no training and only a few forward passes, so it could be one indicator of whether a visual front-end is usable on a new domain.
  - **Application scenario**: keep one fixed LM and several candidate visual front-ends (vision encoder + projector), each fine-tuned for a different need (a product line, an inspection station, a defect family). For a new requirement, run the swap test of each candidate on a small batch of in-domain images and pick the front-end whose tokens the LM actually uses, before a full evaluation or a new fine-tune.
  - The current implementation still uses labels (to pick a different-label partner) and reference answers; a label-free variant would swap with a random image and score the model's own answer.

### <a id="s3-1"></a>3.1 Why plain stitching fails: MLP projector, LM loss only

- **Experiment**: [stitch_dinov2_mlp_qwen](../configs/stitch_dinov2_mlp_qwen.yaml): 2-layer MLP, each of 256 patches projected to one token, trained only through the frozen LM's answer NLL.
- **Expected outcome**: if DINOv2's detail reaches the LM, identification should move towards the probe (0.765 macro-F1).
- **Result**: detection 0.583, type acc 0.169, at native-zero level; swap ΔNLL 0.020 and cross-image cosine 0.775 vs. 0.27 for raw DINOv2 ([Table 4](#table-4)).
- **Analysis** *(feeds [F4](#f4))*: an MLP as projector is not enough. The same features that reach probe macro-F1 0.765 do not reach the LM: the tokens collapse and the LM ignores them. The bottleneck is the projector's alignment, not DINOv2. Fixing the token norm alone does not help ([Appendix C1](#appendix-c1)); other one-stage projectors (single linear layer, pixel-shuffle at 518px) fail the same way ([Appendix C4](#appendix-c4)).

### <a id="s3-2"></a><a id="rq-2-1-t2b-step2"></a><a id="rq-2-1-t2b"></a>3.2 Visual front-end alignment recipe: resampler → two-stage → 518px

- **Experiment**:
  - **Resampler, LM loss only**: [stitch_dinov2_resampler](../configs/stitch_dinov2_resampler.yaml): 64 learnable queries cross-attend to all DINOv2 patches (1 layer + FFN, 2D sin-cos positions); always 64 tokens out.
  - **Resampler + two-stage alignment**: [stitch_dinov2_resampler_2stage](../configs/stitch_dinov2_resampler_2stage.yaml) and [518px](../configs/stitch_dinov2_resampler_hires518_2stage.yaml).
    - **Why two stages**: every one-stage run (LM loss only) collapsed: cross-image cosine 0.92–0.96 vs. 0.27 for raw DINOv2 (Wave 3; `.staging/wave4_brief.md`).
    - **Stage 1** (no LM decoder, 10 epochs): train the resampler with symmetric InfoNCE between the mean-pooled visual vector and the caption's mean embedding in the frozen LM vocabulary (keeps images apart, pulls them into the LM's embedding space), **plus an 86-way cross-entropy** through a temporary linear head on `category/defect` (meant to keep DINOv2's probe-level discrimination). Both at weight 1.0; the head is dropped after Stage 1.
    - **Stage 2** (2 epochs): the usual LM loss, plus 0.1 × InfoNCE and 0.1 × the frozen Stage 1 head as anchors.
    - InfoNCE and CE were added together from the start; no run has Stage 1 with only one of them. In this note "two-stage" therefore means **alignment with class-anchor supervision**.
  - **518px**: DINOv2's pre-training resolution, 37×37 = 1369 patches instead of 16×16 = 256, so small defects cover more patches; the resampler still outputs 64 tokens.
- **Expected outcome**: if alignment is the bottleneck, a better projector and recipe should raise identification towards the probe and bring swap ΔNLL up.
- **Result** ([Table 4](#table-4)):
  - MLP → resampler: detection 0.583 → 0.898, type acc 0.169 → 0.254.
  - one-stage → two-stage: type acc 0.254 → 0.437 (0.526 at 518px); cross-image cosine 0.948 → 0.554; swap ΔNLL 0.382 → 0.754.
- **Analysis** *(feeds [F5](#f5))*:
  - **Resampler and two-stage fix different levels**: the resampler mainly lifts detection; two-stage alignment with class-anchor supervision mainly lifts identification and removes most of the collapse.
  - **Against the frozen native front-end**: frozen-LM 518px two-stage vs. native lora, detection 0.947 vs. 0.832, type acc 0.526 vs. 0.366, even though the stitch LM is frozen. This shows the DINOv2 front-end beats the *frozen native front-end* as used here; it does not show that Qwen2.5-VL's features are worse until the Qwen probe exists ([O8](#o8)).
  - A dual SigLIP + DINOv2 front-end was also tried and did not help, but the comparison is not clean enough for a conclusion ([Appendix C3](#appendix-c3)).
- **Limitations**:
  - Single seed for every run.
  - **Stage 1: it is unknown whether InfoNCE alone is enough.** Stage 1 includes an 86-way CE on the evaluation label set (train split only, no test leakage), and two-stage runs train 10 extra Stage 1 epochs. The two-stage gain mixes alignment, direct label supervision and extra training until the Stage 1 ablations ([O6](#o6)) are run.
  - Stitch vs. native also changes the LM (1.5B text-only vs. VL-3B) ([O9](#o9)); GPU / precision differ across runs.
  - Design choices were made on test numbers; validation-based selection is not yet done (`.staging/wave10_review/paper_peer_review_and_rebuttal.md`, R2.3).
- **Follow-up**: [O6](#o6), [O8](#o8), [O9](#o9).

### <a id="s3-3"></a><a id="t2b-lora"></a><a id="rq-2-1-t3"></a>3.3 Adapting both sides: + LM LoRA, gains and the blinding trap

- **Experiment**: add a rank-8 LM LoRA (`q_proj` / `v_proj`) to the 3.2 recipes: [resampler_lora](../configs/stitch_dinov2_resampler_lora.yaml), [2stage_lora](../configs/stitch_dinov2_resampler_2stage_lora.yaml), [hires518_2stage_lora](../configs/stitch_dinov2_resampler_hires518_2stage_lora.yaml). DINOv2 and the LM base weights stay frozen; in two-stage runs Stage 1 trains only the resampler (LoRA frozen) and Stage 2 trains resampler + LoRA (lrs 5e-4 / 1e-4). This is the light version of "adapt both sides"; the full version is [T3b](#t3b).
- **Controlled variable**: same projector recipe, frozen LM → LoRA.
- **Expected outcome**: if both sides limit performance, adapting both should beat adapting either alone (native lora adapts only the LM; 3.2 adapts only the visual side), mainly on identification.
- **Result**:

  <a id="table-5"></a>**Table 5.** Same projector recipe, frozen LM → LM LoRA. For comparison, adapting only the LM of the native VLM gives detection 0.832, type acc 0.366 ([Table 4](#table-4), native lora).

  | recipe | Det. bal. acc | type acc | MCQ cls | swap ΔNLL<sup>[N1](#n1)</sup> | val NLL<sup>[N2](#n2)</sup> | GPU / precision |
  |---|---|---|---|---|---|---|
  | resampler, 1-stage, 224 | 0.898 → 0.622 | 0.254 → 0.122 | 0.772 → 0.823 | 0.382 → 0.008 | 0.987 → 0.828 | L4 → A100, bf16 |
  | resampler, 2-stage, 224 | 0.847 → **0.943** | 0.437 → **0.629** | 0.777 → **0.888** | 0.754 → 1.012 | 1.299 → 0.731 | A100, bf16 |
  | resampler, 2-stage, 518 | 0.947 → 0.872 | 0.526 → 0.258 | 0.833 → 0.781 | 1.166 → 0.619 | 1.006 → 0.921 | A100 bf16 → T4 fp16 |

- **Analysis** *(feeds [F6](#f6))*:
  - **Gain after alignment**: on the aligned two-stage recipe at 224px, LoRA gives the best identification of all runs (type acc 0.629, vs. 0.437 frozen-LM and 0.366 native lora), and swap ΔNLL *rises* (0.754 → 1.012): the LM relies on the image more.
  - **Blinding before alignment**: on the one-stage recipe at 224px, val NLL improves (0.987 → 0.828) while swap ΔNLL falls to 0.008 and type acc halves. The LoRA gives the LM a cheaper way to lower the loss, fitting answer format and language priors, so it stops using the image. A lower val NLL is not evidence of a better model here.
  - **Working hypothesis**: LoRA helps only when the visual tokens are already aligned before it starts. This is consistent with T1, where LoRA on the natively aligned Qwen2.5-VL helped.
  - **518px is not counted as evidence either way**: it also had Stage 1 yet dropped (type acc 0.526 → 0.258, swap ΔNLL 1.166 → 0.619), but it is the only T4 / fp16 stitch run (4 fp16 overflow skips) while its frozen pair ran on A100 / bf16. It waits for a precision-matched rerun ([O7](#o7)).
- **Limitations**: three frozen → LoRA pairs, one seed each; the 224px one-stage pair also changes GPU (L4 → A100, both bf16); only the 224px two-stage pair is GPU-matched. The "LoRA needs pre-aligned tokens" reading is a hypothesis.
- **Follow-up**: [O7](#o7), [O12](#o12), [O10](#o10) (full fine-tuning).

---

## <a id="s4"></a><a id="rq-3-1"></a>4. Where Does the Fine-Tuned System Still Fail? (Unseen Defects and System Mitigation)

Built on the Section 3 recipe (518px, resampler, two-stage, optional LoRA), now tested on defect types it never saw.

- **Setup**: 14 defect types (seed-0 draw, all structural) are held out of train and val; test has 83 normal, 174 seen-defect and 256 unseen-defect images. A logical variant holds out the 6 logical-anomaly types instead (85 unseen images). Protocol: `docs/wave6_unseen_protocol.md`.
- **Runs**: [unseen_dinov2_resampler_hires518_2stage](../configs/unseen_dinov2_resampler_hires518_2stage.yaml) (frozen LM), [unseen_dinov2_resampler_hires518_2stage_lora](../configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml) (+ LoRA), [unseen_logical_dinov2_resampler_hires518_2stage_lora](../configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml) (logical types held out).
- **Detectors compared**<sup>[N4](#n4)</sup>: **A** VLM (1 − p(`good`)); **B** DINOv2 ridge probe margin (no LM); **C** kNN distance to normal patches (no training); **D** A OR C; **E** A OR B. Same images and thresholds (fixed on validation normals at 10% FPR) for all.

### <a id="s4-1"></a><a id="u1"></a>4.1 U1. Can the LM fill the open-set gap?

On defect types it never saw, does the LM add anything over vision-only methods, in catching them or in describing them?

- **Expected outcome**: if it does, A should catch unseen defects at least as well as B / C, and the VLM's captions should describe them better than copying the nearest training caption.
- **Result** (seed 0; sources: each run's `unseen_report.json`):

  <a id="table-6"></a>**Table 6.** Catching unseen defects. Miss = unseen defects not flagged; FPR = test false-positive rate on normal images.

  | run | A VLM miss | B probe miss | C kNN miss | E (A OR B) miss / FPR | A AUROC (unseen) | B AUROC (unseen) |
  |---|---|---|---|---|---|---|
  | frozen LM | 13/256 (5.1%) | **9/256 (3.5%)** | 28/256 (10.9%) | 2/256 / 0.13 | 0.962 | **0.988** |
  | + LoRA | 74/256 (28.9%) | **9/256 (3.5%)** | 28/256 (10.9%) | 5/256 / 0.18 | 0.875 | **0.988** |
  | logical + LoRA | 23/85 (27.1%) | **6/85 (7.1%)** | 18/85 (21.2%) | 3/85 / 0.19 | 0.839 | **0.966** |
  | ref: few-shot (3 per type) + LoRA | 2/214 (0.9%) | 1/214 (0.5%) | 25/214 (11.7%) | 0/214 / 0.23 | 0.991 | 0.994 |

  <a id="table-7"></a>**Table 7.** Describing unseen defects: VLM caption vs. the nearest training caption (kNN)<sup>[N5](#n5)</sup>. Location floors: uniform grid guess 0.11; always answering "center" scores higher (last column).

  | run | morphology recall (VLM / kNN) | morphology precision (VLM / kNN) | location hit rate (VLM / kNN) | "center" constant |
  |---|---|---|---|---|
  | frozen LM | 0.21 / **0.41** | 0.43 / **0.64** | 0.07 / 0.10 | 0.71 |
  | + LoRA | 0.43 / 0.41 | 0.51 / **0.64** | 0.12 / 0.10 | 0.72 |
  | logical + LoRA | 0.53 / 0.44 | 0.56 / 0.63 | 0.08 / 0.03 | 0.94 |
  | ref: few-shot + LoRA | 0.68 / 0.72 | 0.67 / **0.81** | 0.14 / 0.14 | 0.71 |

- **Analysis** *(feeds [F7](#f7))*: the current numbers do not support "the LM fills the open-set gap". For catching unseen defects the best detector is the probe, which uses no LM (AUROC 0.988 vs. 0.962 / 0.875 for the VLM). For describing them, the VLM's defect words are at best on par with copying the nearest training caption, with lower precision; location is near chance for both, and a constant "center" beats every method.

### <a id="s4-2"></a><a id="u2"></a>4.2 U2. Without retraining, how does the system break?

- **Result** ([Table 6](#table-6)): with a frozen LM the VLM misses 13 of 256 unseen defects, fewer than kNN (28; exact McNemar p = 0.024) but more than the probe (9). Adding the LM LoRA raises unseen misses to 74 (5.1% → 28.9%), and the VLM's AUROC drops from 0.962 to 0.875.
- **Analysis**: the same LoRA that helps seen types ([3.3](#s3-3)) makes the VLM miss many more unseen defects, consistent with the LM leaning on learned answer patterns instead of the image.

### <a id="s4-3"></a>4.3 System-level mitigation

- **Vision-only anomaly gate**: leave the "is there a defect" decision for new types to a vision-only detector, or combine it with the VLM: E = A OR B misses 2–5 of 256 unseen defects ([Table 6](#table-6)), at a higher test FPR (0.13–0.18 vs. the 0.10 budget).
- **Few-shot onboarding**: [fewshot3_dinov2_resampler_hires518_2stage_lora](../configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml) gives each of the 14 new types 3 labelled images; the VLM then misses 2 of 214 (0.9%) and its morphology recall rises to 0.68, close to kNN (0.72). This is retraining, not open set, but it shows how cheaply a new type can be brought in.
- **Case-RAG refusal gate** ([case_rag.py](../src/engine/case_rag.py), suite: [eval_case_rag_suite.py](../scripts/eval_case_rag_suite.py)): the VLM never states a root cause. Its caption words from a fixed vocabulary are matched against labelled historical cases; with no supporting case it refuses and routes the image to manual review. The visual-grounded mode also refuses when the DINOv2 probe disagrees with the VLM's label.

  <a id="table-8"></a>**Table 8.** Case-RAG on images the VLM calls defective. *Wrong-type refusal* = share refused when the VLM names the wrong defect type (desired high); *correct-type match* = share answered with a matching case when the VLM is right (desired high). Source: `results/all_21_runs_comparison/case_rag_suite.md`.

  | run | mode | correct-type match | wrong-type refusal | false-positive refusal |
  |---|---|---|---|---|
  | resampler_2stage_lora | text only | 95.0% | 1.4% | 0.0% |
  | resampler_2stage_lora | visual-grounded | 79.3% | **77.1%** | 83.3% |
  | resampler_hires518_2stage_lora | text only | 95.1% | 8.8% | 82.4% |
  | resampler_hires518_2stage_lora | visual-grounded | 72.1% | **95.2%** | 100.0% |
  | unseen + LoRA | text only | 91.4% | 9.4% | 83.3% |
  | unseen + LoRA | visual-grounded | 81.0% | **81.2%** | 100.0% |

  - The text-only gate almost never catches a wrong defect type: when the VLM picks the wrong type, its caption follows the wrong label and retrieves matching cases of that wrong type (a self-consistent error). The visual check catches most of these, at the cost of refusing some correct answers (correct-type match 95% → 72–81%).
  - Single seed; the case bank is the eval split's own captions queried leave-one-out, a proxy for a real defect history.
- **Implication**: the LM is not the right component for catching new defect types. A practical split is a vision-only gate for detection, the LM for structured description within a controlled vocabulary, and a visual-grounded refusal gate before anything reaches an operator.
- **Limitations**: single seed (the protocol plans three); one held-out draw of 14 types plus one logical set; the location metric is dominated by the "center" floor; which seen label the VLM assigns to unseen defects is recorded (`vlm_misclassification`) but not summarised.
- **Follow-up**: [O13](#o13).

---

## <a id="findings"></a>Findings (Draft Contributions)

Each finding points back to the analysis and evidence that support it. Status: draft, not yet verified (see [Extra Analyses](extra_analyses.md)).

- <a id="f1"></a>**F1. Accuracy hides a near-blind defect detector.** Without fine-tuning, reading defect presence from the classify answer gives 0.748 accuracy but labels almost every image defective (normal recall 0.133, balanced accuracy 0.557).
  - Evidence: [Table 1](#table-1) · Section: [1](#s1-results)
  - Limitations: single seed; Binary is classify-derived.
- <a id="f2"></a>**F2. LM-only adaptation fixes detection far more than fine-grained identification.** With the vision side frozen, a rank-8 LoRA on the LM raises class-averaged detection from 0.56 to 0.81, but defect-type accuracy only from 0.29 to 0.38. The 4-way MCQ Defect Classification rises to 0.81 because it presupposes a defect and offers easy-to-eliminate options; picking the exact type among sibling types and `good` does not improve much.
  - Evidence: [Table 1](#table-1), [Table 2](#table-2), [Table A1](#table-a1) · Analysis: [T1](#t1-analysis)
  - Limitations: single seed; zero and LoRA differ in GPU / precision / commit; the cause of the identification gap (vision, training length, LoRA capacity) is not separated ([O4](#o4)).
- <a id="f3"></a>**F3. Without fine-tuning, the question format changes detection quality.** The same model reaches balanced accuracy 0.702 when asked Yes / No (MCQ) but 0.557 when presence is read from its defect-type choice.
  - Evidence: [Table 1](#table-1) · Section: [1](#s1-results)
  - Limitations: single seed; one model (Qwen2.5-VL-3B); one dataset (DS-MVTec).
- <a id="f4"></a>**F4. An MLP as projector is not enough; the projector's alignment decides.** DINOv2 features reach probe macro-F1 0.765, but DINOv2 + MLP trained with LM loss alone stays at native-zero level (detection 0.583, type acc 0.169) and the LM ignores the image ([swap ΔNLL](#diag-swap) 0.020).
  - Evidence: [Table 3](#table-3), [Table 4](#table-4) · Analysis: [3.1](#s3-1)
  - Limitations: single seed; one projector design per step.
- <a id="f5"></a>**F5. A DINOv2 front-end with a resampler and two-stage alignment with class-anchor supervision beats the frozen native front-end, most on identification.** Frozen-LM 518px: detection 0.947 vs. 0.832, type acc 0.526 vs. 0.366 (native lora).
  - Evidence: [Table 4](#table-4) · Analysis: [3.2](#s3-2)
  - Limitations: single seed; Stage 1 mixes InfoNCE with an 86-way CE label anchor, not yet separated ([O6](#o6)); LM differs (1.5B vs. VL-3B); GPU / precision differ; does not show Qwen2.5-VL's own features are worse until the Qwen probe exists ([O8](#o8)).
- <a id="f6"></a>**F6. An LM LoRA helps a stitched VLM after alignment and blinds it before.** At 224px, adding LoRA to the aligned two-stage recipe raises type acc 0.437 → 0.629 and swap ΔNLL 0.754 → 1.012; adding it to the one-stage recipe lowers val NLL but drops swap ΔNLL 0.382 → 0.008 and type acc 0.254 → 0.122.
  - Evidence: [Table 5](#table-5) · Analysis: [3.3](#s3-3)
  - Limitations: single seed; the one-stage pair changes GPU (L4 → A100, both bf16); the 518px pair is excluded pending a precision-matched rerun ([O7](#o7)).
- <a id="f7"></a>**F7. The LM does not fill the open-set gap.** On 14 held-out defect types, a vision-only probe catches more unseen defects than the VLM (AUROC 0.988 vs. 0.962, or 0.875 with LoRA), and the VLM describes them no better than copying the nearest training caption. With LoRA, unseen misses rise from 5% to 29%.
  - Evidence: [Table 6](#table-6), [Table 7](#table-7) · Analysis: [4.1](#s4-1), [4.2](#s4-2)
  - Limitations: single seed; one held-out draw; location metric dominated by a constant floor.

---

## <a id="open-items"></a>Open Items

Not needed for the current write-up; kept here with their motivation for a later paper version. Details of planned runs: [Extra Analyses](extra_analyses.md).

- <a id="o1"></a>**O1. Caption-based binary.** Binary is now derived from the classify answer; the original idea was to derive presence from the caption (train a classifier on top, or map the generated caption / MCQ output to binary). Needs a clear mapping rule for free-form text. From: [Section 1](#where-defect-presence).
- <a id="o2"></a>**O2. Reasoning dimension.** Caption quality (BLEU-4, ROUGE-L, keyword recall) and MCQ Localization / Description are computed for every run but not analysed in this note. From: [Section 1](#where-reasoning).
- <a id="o3"></a>**O3. External reference numbers.** MMAD paper results for the same MCQ types, and a one-line contrast with Qwen2.5-VL's model-card benchmarks (domain-drift context only).
- <a id="o4"></a>**O4. LoRA training length.** Val NLL of `baseline_native_vlm_lora` is still falling at epoch 2 ([Figure B1](#figure-b1)); the identification gap LoRA leaves may be under-training rather than a vision-side failure. Run more epochs, same config otherwise. From: [T1](#t1-analysis).
- <a id="o5"></a>**O5. Fine-tune the native vision encoder (T2a).** LM fixed, vision encoder adapted, the mirror image of T1. Open questions: loss (LM loss end to end, a vision-side contrastive / classification loss, or in-domain self-supervised training) and data (DS-MVTec train split only, or extra defect data). From: [T2a](#t2a).
- <a id="o6"></a>**O6. Stage 1: InfoNCE vs. CE.** Two-stage alignment was added because LM-loss-only training collapses the visual tokens, but InfoNCE and the 86-way CE were added together, so the effect of InfoNCE alone is unknown. Arms: InfoNCE-only (`stage1.cls_weight: 0`, `stage2.aux_cls_weight: 0`), CE-only (`stage1.contrastive_weight: 0`, `stage2.aux_contrastive_weight: 0`), and a step-matched one-stage control. Planned as ③c in `.staging/wave12_marp_and_roadmap/fair_gpu_retest_colab_plan.md`. From: [3.2](#s3-2).
- <a id="o7"></a>**O7. 518px + LoRA drop.** Adding LoRA at 518px lowers both levels and halves swap ΔNLL, but that run is the only T4 / fp16 one. Rerun on A100 / bf16, add seeds; if blinding persists, try a lower LoRA lr or stronger Stage 2 anchors. From: [3.3](#s3-3).
- <a id="o8"></a>**O8. Probes for both encoders.** Probe vs. probe isolates the vision encoder. DINOv2 side can reuse the in-run probe of `stitch_dinov2_resampler_2stage_lora__bf16` (macro-F1 0.748); the Qwen2.5-VL probe is new ([Extra Analyses A4](extra_analyses.md#a4)). Report with the two levels of [Table 1](#table-1) / [Table 2](#table-2). Later: probe more vision models (SigLIP, CLIP). From: [T2](#t2-qwen-probe).
- <a id="o9"></a>**O9. Remove the LM confound.** Stitch with Qwen2.5-VL-3B's own language model instead of text-only Qwen2.5-1.5B, so stitch vs. native differs only in the visual front-end; optionally Qwen2.5-VL ViT → same projector → VL-3B LM to isolate the encoder. Same GPU / precision for all compared runs. From: [3.2](#s3-2).
- <a id="o10"></a>**O10. T3b: full end-to-end fine-tuning.** Unfreeze everything and train with the LM prediction loss, two arms on the same data and budget: native Qwen2.5-VL-3B vs. DINOv2 + projector + LM (DINOv2 unfrozen too). Asks whether the DINOv2 front-end still wins once the native encoder can also adapt. Needs more GPU memory than the frozen / LoRA runs. From: [T3b](#t3b).
- <a id="o11"></a>**O11. Swap test as a cheap health check.** Across the stitch runs, the runs whose LM ignores the image are the worst. If this holds up, the swap test is a cheap signal for whether a VLM actually uses its visual input on a new domain, e.g. for picking one of several fine-tuned visual front-ends to plug into a fixed LM. To validate: a label-free variant (random partner image, score the model's own answer), more runs and seeds, and the native runs (which do not report it yet). From: [Section 3](#swap-tracks).
- <a id="o12"></a>**O12. When does an LM LoRA help?** The hypothesis is that LoRA needs visual tokens aligned before it starts. Test with GPU-matched pairs and several seeds, and directly: one-stage resampler pre-trained first, then LoRA; or freeze the projector after Stage 1 and train only LoRA. From: [3.3](#s3-3).
- <a id="o13"></a>**O13. Unseen defects: seeds and failure labels.** Run the planned seeds 1 and 2 (`configs/overlays/seed1.yaml`, `seed2.yaml`), summarise which seen label the VLM gives each unseen type (`vlm_misclassification`), and replace the location hit rate with a metric that beats the "center" floor. From: [Section 4](#s4).

---

## <a id="notes"></a>Notes

- <a id="n1"></a>**N1. swap ΔNLL.** For each diagnostic sample, NLL(reference answer | swapped image) − NLL(reference answer | true image), averaged over samples. NLL is the mean per-token negative log-likelihood of the reference answer under teacher forcing. The swapped image is another test image of the same object with a different label (mode `different_label`); question and reference answer stay the same. Computed on a fixed subset of 96 test images (seed 0) after training. Code: `src/engine/diagnostics.py` (`image_swap_reports`). The same report gives **flip rate**: the fraction of letter answers (classify / MCQ) that change after the swap.
- <a id="n2"></a>**N2. val NLL.** Token-weighted mean NLL of the reference answers on the validation split, with the true image, after each epoch; the epoch with the lowest val NLL is kept. It measures how well the model fits the answers, not whether it uses the image, so it can fall while swap ΔNLL also falls (the LM fits language priors). Code: `src/engine/trainer.py` (`mean_answer_nll`). Values are comparable only between runs with the same LM.
- <a id="n3"></a>**N3. cross-image cosine.** Mean cosine similarity between the pooled visual tokens of different images, measured after the projector on the 96 diagnostic images. Raw DINOv2 features give 0.27; values near 1 mean the projector maps different images to nearly the same tokens (collapse). Code: `src/engine/diagnostics.py`.
- <a id="n4"></a>**N4. Unseen-defect detectors.** Each detector gives an anomaly score per test image: A = 1 − p(`good`) from the VLM's classify answer; B = margin of the DINOv2 ridge probe; C = largest patch distance to the nearest normal training patches (kNN); D = A OR C; E = A OR B. Each threshold is fixed on validation normal images at a 10% false-positive budget, then applied to test. Miss = share of unseen-defect test images not flagged; AUROC is threshold-free. Code: `src/engine/unseen_eval.py`.
- <a id="n5"></a>**N5. Description of unseen defects.** Morphology recall / precision: overlap of defect-shape words (fixed vocabulary in the config) between the generated caption and the reference caption. Location hit rate: whether the location words of the caption land on the grid cell of the ground-truth defect mask. The kNN baseline copies the caption of the nearest training image. Computed only on the unseen defects caught by detector D. Floors: uniform guess over the 3×3 grid (0.11) and always answering the most common cell ("center").

---

## Appendix

### <a id="appendix-a"></a>Appendix A. Per-Object Detection and Identification (native zero → LoRA)

Back to: [Table 1](#table-1) / [Table 2](#table-2) (class-average columns, T1) · Computation and re-run: [Extra Analyses A2](extra_analyses.md#a2)

<a id="table-a1"></a>**Table A1.** Per-object detection and identification, native zero → LoRA. `#types` = defect types of the object (`good` excluded); `n def/norm` = defective / normal test images.

| object | #types | n def/norm | Detection: MCQ bal. acc<br>zero → **lora** | Detection: Binary bal. acc<br>zero → **lora** | Identification: type acc<br>zero → **lora** | Identification: MCQ cls<br>zero → **lora** |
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
| **class avg** | | | 0.73 → **0.76** | 0.56 → **0.81** | 0.29 → **0.38** (14 obj) | 0.57 → **0.81** |

- Per-object test sets are small (tens of images); pill has 1 normal image and toothbrush 2, so their balanced accuracy is unstable.
- toothbrush has a single defect type; its type acc carries no identification signal and is left out of the type-acc class average.

### <a id="appendix-b"></a>Appendix B. Training Curve of `baseline_native_vlm_lora`

Back to: [T1](#t1) · Figure script: [scripts/plot_train_curve.py](../scripts/plot_train_curve.py)

<a id="figure-b1"></a>**Figure B1.** Train loss per optimizer step (raw and 20-step moving average) and val NLL at the end of each epoch, `baseline_native_vlm_lora`.

![Figure B1](figures/baseline_native_vlm_lora_train_curve.png)

| epoch | optimizer steps (cumulative) | train loss (epoch mean) | val NLL |
|---|---|---|---|
| 1 | 345 | 0.818 | 0.812 |
| 2 | 690 | 0.518 | **0.739** (best, selected) |

- Budget: 2 epochs, effective batch 16 (4 × grad accum 4), lr 1e-4 cosine with 3% warmup, fp16 on T4; 1 step skipped by fp16 overflow.
- Val NLL is still falling at epoch 2: see [O4](#o4).

### <a id="appendix-c"></a>Appendix C. Side Experiments

#### <a id="appendix-c1"></a>C1. Fixing the token norm alone ([stitch_dinov2_mlp_normgate](../configs/stitch_dinov2_mlp_normgate.yaml))

Back to: [3.1](#s3-1)

- **Setup**: `stitch_dinov2_mlp_qwen` (DINOv2 + 2-layer MLP, LM loss only) plus an RMSNorm and a learnable scale gate on the projector output, initialised to the frozen LM's mean word-embedding RMS. Targets the "visual tokens are ~100× larger than text embeddings" mismatch.
- **Result** (from `results/all_21_runs_comparison/combined_leaderboard.md`):

  | run | visual / text norm ratio | cross-image cosine<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> | 86-way macro-F1 |
  |---|---|---|---|---|
  | mlp_qwen | 101.6 | 0.775 | 0.020 | 0.166 |
  | mlp_normgate | **1.1** | 0.964 | 0.017 | 0.185 |

- **Reading**: the norm is fixed, but the tokens collapse even more and the LM still ignores the image. Scale mismatch is not the main cause of the MLP projector's failure; this is part of why two-stage alignment was tried next.

#### <a id="appendix-c2"></a>C2. Sanity check: shuffled image-answer pairs ([sanity_permuted_captions](../configs/sanity_permuted_captions.yaml))

Back to: [Section 3 diagnostic](#diag-swap)

- **Setup**: same as `stitch_dinov2_mlp_qwen`, but the train split's image-answer pairs are shuffled (a derangement: each image gets another record's answers). Expected: swap ΔNLL ≈ 0 and classification near the majority level; if not, a metric or the split leaks.
- **Result** (same source): swap ΔNLL −0.002, flip rate 0.059, cross-image cosine 0.995, 86-way macro-F1 0.120; its in-run probe, trained on the shuffled labels, drops to macro-F1 0.020.
- **Reading**: behaves as expected, so the swap test and the split pass this check: a model that cannot learn from the image scores swap ΔNLL ≈ 0.

#### <a id="appendix-c3"></a>C3. Dual encoder: SigLIP + DINOv2

Back to: [3.2](#s3-2)

- **Idea**: combine a contrastive image-text encoder (SigLIP-B/16, good at global semantics) with DINOv2 (good at fine detail), as in Eagle / Prismatic / Cambrian and the *Mixture-of-Features* idea of *Eyes Wide Shut?*. Both encoders frozen; SigLIP's 14×14 grid is interpolated to DINOv2's 16×16 for channel concat.
- **Runs and result** (from `results/all_21_runs_comparison/combined_leaderboard.md`; each next to its DINOv2-only counterpart):

  | fusion | projector | dual macro-F1 | DINOv2-only macro-F1 | dual swap ΔNLL<sup>[N1](#n1)</sup> | DINOv2-only swap ΔNLL | GPU (dual) |
  |---|---|---|---|---|---|---|
  | [channel concat](../configs/stitch_dual_siglip_dinov2_concat.yaml) | MLP | 0.168 | 0.166 (mlp_qwen) | 0.053 | 0.020 | L4 |
  | [sequence concat, Eagle style](../configs/stitch_dual_eagle_style_seq.yaml) (452 tokens) | MLP per branch | 0.176 | 0.166 (mlp_qwen) | 0.029 | 0.020 | L4 |
  | [channel concat](../configs/stitch_dual_siglip_dinov2_resampler_2stage.yaml) | resampler + two-stage | 0.242 | 0.475 (resampler_2stage) | 0.371 | 0.754 | A100 |

  - Frozen-feature probe: dual 0.776 / 0.773 vs. DINOv2 alone 0.765 / 0.748: adding SigLIP barely changes what a linear classifier can read.
- **Reading**: with an MLP projector both fail the same way (the LM ignores the image), so those two rows say nothing about the encoders. With resampler + two-stage, the dual front-end is clearly worse than DINOv2 alone (0.242 vs. 0.475) and the LM uses the image about half as much.
- **Why this is not a conclusion**: single seed; the cause of the drop was not investigated (candidates: SigLIP grid interpolation, the 1536-d concat squeezed by the resampler's key / value projection, Stage 1 hyper-parameters tuned for DINOv2 only); no two-level metrics were computed for these runs. Kept as a side note: adding a semantic encoder did not help in this setup.

#### <a id="appendix-c4"></a>C4. Other one-stage projectors: single linear layer and 518px pixel-shuffle

Back to: [3.1](#s3-1)

- **Runs**: [stitch_dinov2_linear_ablation](../configs/stitch_dinov2_linear_ablation.yaml) (one `Linear(768, 1536)` instead of the 2-layer MLP; tests the single-linear-projection bottleneck of an earlier project) and [stitch_dinov2_pixelshuffle_hires](../configs/stitch_dinov2_pixelshuffle_hires.yaml) (518px, 2×2 pixel-shuffle to 361 tokens, then a 2-layer MLP). Both trained with LM loss only, L4 / bf16.
- **Result** (from `results/all_21_runs_comparison/combined_leaderboard.md`):

  | run | tokens | visual / text norm ratio | cross-image cosine<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> | 86-way macro-F1 | caption BLEU-4 |
  |---|---|---|---|---|---|---|
  | mlp_qwen (2-layer MLP) | 256 | 101.6 | 0.775 | 0.020 | 0.166 | 0.131 |
  | linear_ablation | 256 | 49.6 | 0.589 | 0.028 | 0.155 | 0.066 |
  | pixelshuffle_hires (518px) | 361 | 293.3 | 0.921 | 0.045 | 0.168 | 0.288 |

- **Reading**: all three one-stage projectors leave the LM nearly blind (swap ΔNLL ≤ 0.05) and stay at native-zero classification. The 518px pixel-shuffle run writes better captions (BLEU-4 0.288) without better classification, so higher resolution alone does not fix the alignment problem.
