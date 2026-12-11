# Research Logic Note

## Motivation

Can a VLM pretrained on general datasets work when applied to industrial defect inspection? The note follows four questions:

1. [Where does the native VLM fail?](#s1) Zero-shot audit of the native model.
2. [Why does it fail?](#s2) Is the bottleneck the visual features or the LM readout?
3. [How to fix it for seen defect types?](#s3) Replace and align the visual front-end, then adapt the LM.
4. [Where does the fine-tuned system still fail?](#s4) Stress test on unseen defect types, and the system-level safeguards it calls for.
5. [Next direction](#s5): modular front-ends and multi-level distillation for a task-specific system.

**Scope.** The original plan also covered CNN-based models and Wafer / Medical-Imaging datasets. The work so far uses one dataset (DS-MVTec subset of MMAD, 15 object categories, 86 `category/defect` labels) and ViT-based models only (Qwen2.5-VL-3B, DINOv2). Wafer data is currently unavailable; CNN models and Medical Imaging are not run. All runs use one seed; every finding is a draft.

**Two generations of runs.**
- **Main results (Wave 13)**: every comparison in Sections 2–3 uses the same LM as the native model (the Qwen2.5-VL-3B language model), LoRA runs train for 5 epochs, and all runs share one GPU type, precision and code commit (L4, bf16, `3078560`).
- **Development runs**: the stitch recipe was first developed with a text-only Qwen2.5-1.5B LM, 2 epochs, mixed GPUs. These runs are in [Appendix D](#appendix-d). Section 4 is still built on them.
- 🔁 **Re-verify on VL-3B** marks a conclusion whose only evidence is a development run; it is to be re-run with the main setup ([O14](#o14)).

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
3. <a id="where-reasoning"></a>**Reasoning: does the LM add value beyond a label?** Caption BLEU-4, ROUGE-L, location / morphology keyword recall; MCQ Defect Localization / Description. Fine-tuned results: [3.4](#s3-4). The open-set side of this question (unseen defect types) is tested in [Section 4](#s4).

**<a id="s1-results"></a>Result (native zero-shot)**

- **Detection is near chance and accuracy hides it.** Binary accuracy 0.748, but the model labels almost every image defective: normal recall 0.133, balanced accuracy 0.557 ([Table 1](#table-1), zero rows) → [F1](#f1).
- **The question format matters.** Asked Yes / No directly (MCQ), the same model reaches balanced accuracy 0.702 vs. 0.557 when presence is read from its defect-type choice → [F3](#f3).
- **Identification is poor.** type acc 0.268, 86-way macro-F1 0.155 (majority-class accuracy 0.040); MCQ Defect Classification 0.567 ([Table 2](#table-2), zero rows).
- **Reasoning is near zero.** Caption BLEU-4 0.007, ROUGE-L 0.154; location / morphology keyword recall 0.016 / 0.075.
- Per-object numbers: [Table A1](#table-a1). External reference numbers (MMAD paper, model card): [O3](#o3).

These two failure levels, detection and identification, are what [Section 2](#s2) diagnoses.

---

## <a id="s2"></a>2. Why Does the Native VLM Fail? (Vision Feature vs. LM Readout)

**<a id="rq-2-1"></a>Question**: is the defect signal already lost on the vision side (the encoder and merger compress away fine defect cues), or is it still in the visual tokens and the LM cannot read it out? Each hypothesis is tested with one controlled comparison. Fields per test: Experiment → Controlled variable → Expected outcome → Metrics → Result → Analysis → Follow-up.

### <a id="t1"></a>T1. LM-side hypothesis

The visual tokens still carry the defect signal, but the LM cannot map it to the right answer (it does not use this domain's vocabulary or answer format). Can a LoRA on the LM rescue it?

- **Experiment**: [baseline_native_vlm_lora](../configs/baseline_native_vlm_lora.yaml) with the `epochs5` overlay: 5 epochs, epoch chosen by val NLL (val NLL 0.794 → 0.512, flat over epochs 4–5; [Figure B1](#figure-b1)). An earlier 2-epoch run is kept in [Appendix B](#appendix-b).
- **Controlled variable**: vision fixed, LM adapted. Identical to `baseline_native_vlm_zero` except a rank-8 LoRA on the LM (`q_proj` / `v_proj`); vision tower and merger frozen.
- **Expected outcome**: LoRA recovers performance → the problem is mainly the LM's vocabulary and answer format. LoRA does not recover → the visual features are the likely bottleneck.
- **Metrics**: detection (MCQ and Binary, [Table 1](#table-1)); identification (type acc and MCQ Defect Classification, [Table 2](#table-2)).
  - MCQ measures presence when the question is explicit; Binary measures presence as a by-product of picking a defect type, so it also exposes a bias towards naming some defect whenever a list is shown.
- **Result** (details and re-run: [Extra Analyses A1](extra_analyses.md#a1), [A2](extra_analyses.md#a2), [A6](extra_analyses.md#a6)):

  <a id="table-1"></a>**Table 1.** Detection (Defect Presence), native zero vs. LoRA 5 epochs. Positive class = defective. All columns pooled over test images except *bal. acc (class avg)*, the unweighted mean over the 15 object categories.

  | readout | model | accuracy | defective P / R | normal P / R | macro-F1 | bal. acc (pooled) | bal. acc (class avg) | TP / FN / FP / TN |
  |---|---|---|---|---|---|---|---|---|
  | MCQ | zero | 0.758 | 0.838 / 0.826 | 0.558 / 0.578 | 0.700 | 0.702 | 0.73 | 181/38/35/48 |
  | MCQ | **lora 5ep** | **0.887** | **0.900 / 0.950** | **0.845 / 0.723** | **0.852** | **0.836** | **0.79** | **208/11/23/60** |
  | Binary | zero | 0.748 | 0.749 / 0.982 | 0.733 / 0.133 | 0.537 | 0.557 | 0.56 | 215/4/72/11 |
  | Binary | **lora 5ep** | **0.871** | **0.946 / 0.872** | **0.720 / 0.867** | **0.847** | **0.870** | **0.84** | **191/28/11/72** |

  <a id="table-2"></a>**Table 2.** Identification (defect type), native zero vs. LoRA 5 epochs. *Pooled* = over test images; *class avg* = unweighted mean over object categories.

  | readout | model | pooled | class avg |
  |---|---|---|---|
  | type acc (classify, defective images only) | zero | 0.268 (n=213) | 0.29 |
  | type acc (classify, defective images only) | **lora 5ep** | **0.455** | **0.47** |
  | MCQ Defect Classification (4-way) | zero | 0.567 (n=215) | 0.57 |
  | MCQ Defect Classification (4-way) | **lora 5ep** | **0.865** | **0.87** |

  - type acc leaves out toothbrush (single defect type): 14 objects, 213 defective images. A defective image predicted `good` counts as wrong.
- **<a id="rq-2-1-t1-analysis"></a><a id="t1-analysis"></a>Analysis** *(feeds [F2](#f2))*:
  - **Conclusion**:
    - LM-only LoRA recovers **detection** much more than **identification**: Binary balanced accuracy 0.557 → 0.870, but type acc only 0.268 → 0.455 ([Table A1](#table-a1) per object).
    - For detection, T1 is largely supported: the presence signal is in the frozen visual tokens and the LM can be taught to read it out.
    - **Why MCQ Defect Classification reaches 0.865 while type acc stays at 0.455**: the two are different tasks. The MCQ question already states that a defect is present, offers 4 options, and its distractors are often implausible for the object (e.g. "foggy appearance" for a bottle), so learning the answer format and vocabulary is enough to eliminate them. type acc requires the exact label among all sibling defect types of the object plus `good`, which needs fine visual distinctions.
    - Training longer helps (2 epochs gave type acc 0.366; [Appendix B](#appendix-b)), but the 5-epoch native model is still well below a stitched model with the same LM ([3.1](#s3-1)).
  - **Limitations**: single seed; Binary is classify-derived; per-object test sets are small. The zero-shot run used L4 / bf16 at `8f4e2e2f`, the 5-epoch run L4 / bf16 at `3078560`.
- **Follow-up**: none open (training length settled, [O4](#o4)).

### <a id="t2"></a><a id="rq-2-1-t2"></a>T2. Vision-side hypothesis

The vision encoder and merger compress away fine defect cues, so the visual tokens no longer carry them. Do fine-grained defect features exist in the native visual tokens, and in a frozen self-supervised encoder?

- **Experiment**: the same ridge-probe recipe on two frozen front-ends, no LM:
  - <a id="rq-2-1-t2-qwen-probe"></a><a id="t2-qwen-probe"></a>[baseline_qwen25_vl_linear_probe](../configs/baseline_qwen25_vl_linear_probe.yaml): Qwen2.5-VL-3B's own visual tokens after the merger (what its LM sees), 448px.
  - DINOv2 probe: computed inside the main stitch run on frozen DINOv2 features, 224px (the standalone [baseline_dinov2_linear_probe](../configs/baseline_dinov2_linear_probe.yaml) gives 0.765 macro-F1 on an older run).
  - **Why DINOv2**: used for defect classification in NVIDIA's semiconductor work (Proc. SPIE 13426, 2025; NV-DINOv2), and self-supervised, so expected to keep local, fine-grained features. Model: `facebook/dinov2-with-registers-base` (ViT-B/14, 4 registers), frozen.
- **Controlled variable**: same ridge probe, split and λ grid; the front-end differs. Not fully matched: pooling (Qwen: mean + max, it has no CLS token; DINOv2: CLS + mean + max) and resolution (448 vs. 224).
- **Expected outcome**: Qwen probe ≈ DINOv2 probe → the native tokens carry the signal and the gap is in the readout (back to T1). Qwen probe ≪ DINOv2 probe → the native front-end loses defect detail.
- **Metrics**: the two levels of Section 1 from the probe's predictions, and 86-way macro-F1.
- **Result** (source: `results/wave13_summary/wave13_report.md`):

  <a id="table-3"></a>**Table 3.** Frozen-feature probes vs. the native VLM (same 302 test images).

  | system | Det. bal. acc | type acc | 86-way macro-F1 | trained on the train split |
  |---|---|---|---|---|
  | native zero | 0.557 | 0.268 | 0.155 | no |
  | native LoRA 5ep | 0.870 | 0.455 | 0.486 | yes (LM-side LoRA) |
  | Qwen2.5-VL tokens + ridge probe | 0.882 | 0.568 | 0.586 | yes (ridge) |
  | DINOv2 + ridge probe | **0.940** | **0.751** | **0.762** | yes (ridge) |

  - Native is given the object for free (its options are the labels of one object); the probes must also recognise the object.
  - A repeat of the Qwen probe on T4 gives macro-F1 0.599.
- **Analysis** *(feeds [F5](#f5))*: both hypotheses hold in part.
  - **Readout loss**: a linear probe on the native tokens beats the native VLM with LoRA (type acc 0.568 vs. 0.455), so the LM does not read out everything its own visual tokens carry.
  - **Feature loss**: the same probe on DINOv2 is much higher (type acc 0.751, macro-F1 0.762 vs. 0.586), so the native front-end keeps less defect detail than a frozen self-supervised encoder.
  - Caveat: pooling and resolution differ between the two probes.
- **Follow-up**: probe more vision models (SigLIP, CLIP) with the same metrics ([O8](#o8)).

### <a id="t-untested"></a>Untested hypotheses

- <a id="t2a"></a><a id="rq-2-1-t2a"></a>**T2a. Fine-tune the native vision encoder.** Can it learn to keep defect cues on this domain? Not run; every current config freezes the vision encoder ([O5](#o5)).
- <a id="t3b"></a>**T3b. Fine-tune the whole VLM end to end.** Native Qwen2.5-VL vs. DINOv2 + projector + LM, all weights unfrozen, LM prediction loss ([O10](#o10)). The light version of "adapt both sides" is tested in [Section 3.3](#s3-3).

### <a id="s2-transition"></a>Transition

The native LM under-reads its own tokens, and those tokens also carry less defect detail than DINOv2's. Next step ([Section 3](#s3)): replace the native visual front-end with DINOv2 + a trained projector, align it to the same LM, and adapt the LM.

---

## <a id="s3"></a>3. How to Fix It for Seen Defect Types? (Visual Front-End Alignment and Joint Adaptation)

**Setup**: frozen DINOv2 → trainable projector → the frozen Qwen2.5-VL-3B language model, optionally with an LM-side LoRA. **Naming**: everything between the vision encoder and the LM is called the *projector*. The main projector is a cross-attention resampler: 64 learnable queries attend to all DINOv2 patches (1 layer + FFN, 2D sin-cos positions), so it always outputs 64 tokens whatever the input resolution (about 7.1M parameters). Where designs are compared it is called the *cross-attention projector*, against the *MLP projector* (one token per patch). The unit being swapped is the whole visual front-end (encoder + projector) replacing the native ViT + merger; the projector's output is placed at the LM's `<image>` input embeddings. Same LM, same data, L4 / bf16, commit `3078560`.

**Training recipe (two-stage alignment)**:
- **Why two stages**: training the projector with the LM loss alone collapses the visual tokens (different images become nearly the same tokens), found during development ([Appendix D](#appendix-d)).
- **Stage 1** (no LM decoder, 10 epochs): train the projector with symmetric InfoNCE between the mean-pooled visual vector and the caption's mean embedding in the frozen LM vocabulary, plus an 86-way cross-entropy through a temporary linear head on `category/defect` (dropped after Stage 1). Both at weight 1.0.
- **Stage 2**: the usual LM loss, plus 0.1 × InfoNCE and 0.1 × the frozen Stage 1 head as anchors.

**How the recipe was found** (development runs with a Qwen2.5-1.5B LM, details in [Appendix D](#appendix-d)): 🔁 a 2-layer MLP projector trained with LM loss alone stays at native-zero level and the LM ignores the image; replacing the MLP projector with the cross-attention projector mainly lifts detection; two-stage alignment mainly lifts identification and removes the token collapse. None of these steps has been repeated with the VL-3B LM ([O14](#o14)).

<a id="diag-swap"></a>**Diagnostic: how much does the LM actually use the image?** Task scores alone cannot tell whether a VLM answers from the image or from language priors. The **image-swap test** swaps each image for one with a different label and measures how much the answer changes. Its main number is **swap ΔNLL**<sup>[N1](#n1)</sup> (near 0 = the LM ignores the image). Companion: **cross-image cosine**<sup>[N3](#n3)</sup> (near 1 = the projector maps different images to nearly the same tokens). Both are recorded for stitch runs only; a native version is implemented but not run ([O11](#o11)). A sanity run with shuffled image-answer pairs gives swap ΔNLL ≈ 0, as it should ([Appendix C2](#appendix-c2)).

### <a id="s3-1"></a>3.1 Same LM, different front-end: DINOv2 vs. native

- **Experiment**: [stitch_dinov2_resampler_2stage_vl3b](../configs/stitch_dinov2_resampler_2stage_vl3b.yaml) (LM frozen, 2 epochs), [stitch_dinov2_resampler_2stage_lora_vl3b](../configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml) (+ LoRA, 5 epochs), [stitch_dinov2_resampler_hires518_2stage_lora_vl3b](../configs/stitch_dinov2_resampler_hires518_2stage_lora_vl3b.yaml) (518px + LoRA, 5 epochs). 518px is DINOv2's pre-training resolution (1369 patches instead of 256), so small defects cover more patches; the projector still outputs 64 tokens.
- **Controlled variable**: against native LoRA 5ep, only the visual front-end differs (same LM, LoRA, epochs, GPU, precision and commit). Native sees 448px input, stitch 224px or 518px.
- **Expected outcome**: if the native front-end is a bottleneck, the DINOv2 front-end should beat native mainly on identification.
- **Metrics**: the two levels of Section 1, the two diagnostics, and a paired exact McNemar test against native LoRA 5ep.
- **Result** (source: `results/wave13_summary/wave13_report.md`; diagnostics from each run's manifest):

  <a id="table-4"></a>**Table 4.** Same Qwen2.5-VL-3B LM behind each front-end. Detection = Binary balanced accuracy (pooled); identification = type acc (pooled, toothbrush excluded) and MCQ Defect Classification.

  | front-end | LM | epochs | Det. bal. acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> |
  |---|---|---|---|---|---|---|---|---|
  | native (zero-shot) | frozen | 0 | 0.557 | 0.268 | 0.567 | 0.155 | – | – |
  | native | LoRA | 5 | 0.870 | 0.455 | 0.865 | 0.486 | – | – |
  | DINOv2 + projector, 224 | frozen | 2 | 0.929 | 0.624 | 0.902 | 0.611 | 0.621 | 1.091 |
  | DINOv2 + projector, 224 | LoRA | 5 | 0.933 | 0.695 | 0.949 | 0.705 | 0.134 | 1.362 |
  | DINOv2 + projector, **518** | LoRA | 5 | **0.978** | **0.770** | **0.963** | **0.776** | 0.134 | 1.389 |

  <a id="table-5"></a>**Table 5.** Paired exact McNemar against native LoRA 5ep (302 images; type_id on 213 defective images). Accuracy A / B and p-value.

  | stitch run (A) | classify (86-way) | anomaly (binary) | type_id | MCQ (946 questions) |
  |---|---|---|---|---|
  | 224, frozen LM | 0.705 / 0.576, p = 4.3e-5 | 0.940 / 0.871, p = 0.001 | 0.624 / 0.455, p = 4.4e-5 | 0.879 / 0.894, p = 0.29 (n.s.) |
  | 224, LoRA 5ep | 0.758 / 0.576, p = 6.9e-8 | 0.940 / 0.871, p = 0.002 | 0.695 / 0.455, p = 7.3e-8 | 0.924 / 0.894, p = 0.013 |
  | 518, LoRA 5ep | 0.834 / 0.576, p = 4.7e-14 | 0.974 / 0.871, p = 7.8e-7 | 0.770 / 0.455, p = 7.9e-12 | 0.936 / 0.894, p = 3.1e-4 |

  <a id="figure-1"></a>**Figure 1.** 86-way macro-F1 and caption ROUGE-L with the same LM behind each front-end (probe bars: ROUGE-L is the nearest-neighbour caption).

  ![Figure 1](figures/wave13_same_lm_comparison.png)

- **Analysis** *(feeds [F5](#f5))*:
  - With the LM held fixed, the DINOv2 front-end beats the native front-end on both levels, most on identification: type acc 0.695 vs. 0.455 (p = 7e-8), 0.770 at 518px. Even with a frozen LM it beats native + LoRA (0.624 vs. 0.455).
  - The 518px LoRA run reaches 86-way macro-F1 0.776, above the DINOv2 linear probe (0.762): the LM readout no longer loses what the features carry.
- **Limitations**: single seed; resolution differs from native (448px) in both directions; the frozen-LM stitch trained 2 epochs, the others 5.

### <a id="s3-2"></a>3.2 Stage 1 ablation: is InfoNCE alone enough?

- **Experiment**: the 224px LoRA 5ep run with Stage 1 (and its Stage 2 anchor) reduced to one loss: `stage1_infonce_only` (`cls_weight: 0`, `aux_cls_weight: 0`) and `stage1_ce_only` (`contrastive_weight: 0`, `aux_contrastive_weight: 0`).
- **Controlled variable**: only the Stage 1 losses differ.
- **Expected outcome**: if the two-stage gain came from the 86-way label supervision, CE-only should match the full recipe and InfoNCE-only should fall.
- **Result**:

  <a id="table-6"></a>**Table 6.** Stage 1 losses, 224px + LoRA 5ep, same LM.

  | Stage 1 | Det. bal. acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> | best val NLL<sup>[N2](#n2)</sup> |
  |---|---|---|---|---|---|---|---|
  | InfoNCE + CE | 0.933 | 0.695 | 0.949 | 0.705 | 0.134 | 1.362 | 0.476 |
  | **InfoNCE only** | **0.964** | 0.690 | 0.949 | 0.694 | 0.161 | 1.401 | **0.424** |
  | CE only | 0.893 | 0.615 | 0.940 | 0.614 | 0.422 | 0.718 | 0.620 |

- **Analysis** *(feeds [F8](#f8))*: InfoNCE alone is enough. It matches the full recipe on identification and is better on detection; CE alone is the worst on both levels, leaves more token collapse (cosine 0.42) and halves the LM's use of the image (swap ΔNLL 0.72). The two-stage gain is therefore not a by-product of the 86-way label anchor.
- **Limitations**: single seed; no step-matched one-stage control yet ([O6](#o6)).

### <a id="s3-3"></a><a id="t2b-lora"></a><a id="rq-2-1-t3"></a>3.3 Adapting both sides: + LM LoRA

- **Experiment**: frozen LM vs. LM LoRA on the aligned 224px recipe ([Table 4](#table-4), rows 3–4). DINOv2 and the LM base weights stay frozen; Stage 1 trains only the projector, Stage 2 trains projector + LoRA (lrs 5e-4 / 1e-4). This is the light version of "adapt both sides"; the full version is [T3b](#t3b).
- **Controlled variable**: LoRA added; the frozen-LM run trained 2 epochs, the LoRA run 5, so epochs also differ.
- **Expected outcome**: adapting both sides should beat adapting either alone (native LoRA adapts only the LM; the frozen-LM stitch adapts only the visual side), mainly on identification.
- **Result**: type acc 0.624 → 0.695, detection 0.929 → 0.933, 86-way macro-F1 0.611 → 0.705; swap ΔNLL rises 1.091 → 1.362 and cross-image cosine falls 0.621 → 0.134.
- **Analysis** *(feeds [F6](#f6))*:
  - After alignment, the LoRA helps and the LM relies on the image more, not less. Adapting both sides gives the best identification (0.695; 0.770 at 518px), above adapting only the LM (native LoRA 0.455) or only the visual side (frozen-LM stitch 0.624).
  - 🔁 **Blinding before alignment**: in development, adding LoRA to a one-stage (unaligned) projector lowered val NLL while swap ΔNLL fell to 0.008 and type acc halved: the LM learned to answer without the image ([Appendix D3](#appendix-d3)). Working hypothesis: LoRA helps only when the visual tokens are aligned before it starts. Not yet repeated with the VL-3B LM.
- **Limitations**: single seed; LoRA and epoch count change together ([O12](#o12)).

### <a id="s3-4"></a>3.4 Reasoning: captions and question types

- **Result** (source: `results/wave13_summary/reasoning_report.md`):

  <a id="table-7"></a>**Table 7.** Caption quality and MCQ accuracy per question type, same LM. Floors (most frequent answer text): Anomaly Detection 0.725, Classification 0.074, Localization 0.042, Description 0.009.

  | run | BLEU-4 | ROUGE-L | location R / P | morphology R / P | MCQ Anomaly | MCQ Classification | MCQ Localization | MCQ Description |
  |---|---|---|---|---|---|---|---|---|
  | native zero | 0.007 | 0.154 | 0.016 / 0.043 | 0.075 / 0.081 | 0.758 | 0.567 | 0.712 | 0.733 |
  | native LoRA 5ep | 0.380 | 0.620 | 0.510 / 0.625 | 0.638 / 0.586 | 0.887 | 0.865 | **0.920** | 0.908 |
  | stitch 224, frozen LM | 0.352 | 0.651 | 0.547 / 0.569 | 0.596 / 0.611 | 0.950 | 0.902 | 0.750 | 0.885 |
  | stitch 224, LoRA 5ep | **0.548** | 0.752 | 0.623 / 0.667 | 0.793 / 0.820 | 0.950 | 0.949 | 0.854 | 0.931 |
  | stitch 518, LoRA 5ep | 0.538 | **0.769** | **0.651 / 0.675** | 0.737 / **0.826** | **0.974** | **0.963** | 0.858 | 0.931 |
  | stitch 224, InfoNCE only | 0.538 | 0.760 | 0.634 / 0.679 | **0.808** / 0.827 | 0.967 | 0.949 | 0.840 | **0.940** |

- **Analysis**: the DINOv2 front-end also writes better captions (ROUGE-L 0.75–0.77 vs. 0.62) and better describes defect shape (morphology recall up to 0.81 vs. 0.64). The one exception is **localization MCQ, where native is best** (0.920 vs. 0.85–0.86 with LoRA, 0.750 with a frozen LM): the 64-token projector may give up some spatial detail that the native 448px token grid keeps. Not investigated further; token count is an open item ([O20](#o20)).

### <a id="s3-5"></a>3.5 Cost of the two front-ends: memory and compute

- **Method**: closed-form counts, no device measurement ([scripts/frontend_cost.py](../scripts/frontend_cost.py), reusing the formulas of `scripts/benchmark_latency.py`, which match the HF module counts). Same Qwen2.5-VL-3B LM behind both front-ends (3,086M parameters); one image, 128 text tokens; LoRA merged at inference. Details: [Extra Analyses A7](extra_analyses.md#a7).
- **Result**:

  <a id="table-8"></a>**Table 8.** Memory and compute per image. Relative values against native at its run setting (448×448). "native @ 224" is a reference point only; it was not evaluated.

  | front-end | front-end params | front-end weights bf16 / INT8 / INT4 (MiB) | whole-model weights bf16 / INT8 / INT4 (MiB) | visual tokens to LM | KV cache bf16 (MiB) | front-end GFLOPs | LM prefill GFLOPs | total GFLOPs |
  |---|---|---|---|---|---|---|---|---|
  | native, 448 (run setting) | 668.7M | 1275 / 638 / 319 | 7161 / 3581 / 1790 | 256 | 13.5 | 1342.9 | 2174.3 | 3517.2 (1.00×) |
  | native, 224 (not evaluated) | 668.7M | 1275 / 638 / 319 | 7161 / 3581 / 1790 | 64 | 6.75 | 331.7 | 1076.3 | 1408.0 (0.40×) |
  | DINOv2 + projector, 224 | **93.7M (0.14×)** | 179 / 89 / 45 | 6065 / 3032 / 1516 | 64 | 6.75 | **47.1 (0.04×)** | 1076.3 | **1123.4 (0.32×)** |
  | DINOv2 + projector, 518 | 93.7M (0.14×) | 179 / 89 / 45 | 6065 / 3032 / 1516 | 64 | 6.75 | 304.2 (0.23×) | 1076.3 | 1380.5 (0.39×) |

- **Analysis** *(feeds [F9](#f9))*:
  - **Memory**: the DINOv2 front-end is 7× smaller (93.7M vs. 668.7M), but the LM dominates the whole model, so total weights drop only 15% (7.0 → 5.9 GiB at bf16). Sending 64 instead of 256 visual tokens halves the KV cache.
  - **Compute**: per image the DINOv2 front-end at 224px needs 28× fewer GFLOPs than the native front-end at 448px, and the shorter visual prefix halves the LM prefill; total prefill compute is 0.32×. At 518px the front-end costs more (304 GFLOPs) but the total is still 0.39×.
  - So the better-identifying front-end ([3.1](#s3-1)) is also the cheaper one, in both families. Decode cost per generated token is the same LM in every row and is not counted; on-device latency and the effect of quantization are not measured ([O16](#o16)).

### <a id="swap-tracks"></a><a id="t2b-swap-tracks"></a>Pattern across the stitch runs: performance follows how much the LM uses the image

In every stitch run so far, the runs whose LM barely uses the image are the worst: swap ΔNLL ≤ 0.02 only in development runs (MLP projector, one-stage + LoRA; [Table D1](#table-d1)) 🔁, and among the main runs the CE-only ablation has both the lowest swap ΔNLL (0.72) and the lowest scores ([Table 6](#table-6)). With few single-seed runs this is a descriptive pattern, not a fitted relation.
- **Possible use as a cheap health check** (to be validated, [O11](#o11)): the swap test needs no training and only a few forward passes, so it could be one indicator of whether a visual front-end is usable on a new domain.
  - **Application scenario**: keep one fixed LM and several candidate visual front-ends (vision encoder + projector), each fine-tuned for a different need (a product line, an inspection station, a defect family). For a new requirement, run the swap test of each candidate on a small batch of in-domain images and pick the front-end whose tokens the LM actually uses, before a full evaluation or a new fine-tune.
  - The current implementation still uses labels (to pick a different-label partner) and reference answers; a label-free variant would swap with a random image and score the model's own answer.

---

## <a id="s4"></a><a id="rq-3-1"></a>4. Where Does the Fine-Tuned System Still Fail? (Unseen Defects and System Mitigation)

🔁 **Re-verify on VL-3B**: every run in this section uses the development recipe (518px, cross-attention projector, two-stage, Qwen2.5-1.5B LM, 2 epochs, optional LoRA), not the main setup of Section 3 ([O14](#o14)). Conclusions below are marked accordingly.

- **Setup**: 14 defect types (seed-0 draw, all structural) are held out of train and val; test has 83 normal, 174 seen-defect and 256 unseen-defect images. A logical variant holds out the 6 logical-anomaly types instead (85 unseen images). Protocol: `docs/wave6_unseen_protocol.md`.
- **Runs**: [unseen_dinov2_resampler_hires518_2stage](../configs/unseen_dinov2_resampler_hires518_2stage.yaml) (frozen LM), [unseen_dinov2_resampler_hires518_2stage_lora](../configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml) (+ LoRA), [unseen_logical_dinov2_resampler_hires518_2stage_lora](../configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml) (logical types held out).
- **Detectors compared**<sup>[N4](#n4)</sup>: **A** VLM (1 − p(`good`)); **B** DINOv2 ridge probe margin (no LM); **C** kNN distance to normal patches (no training); **D** A OR C; **E** A OR B. Same images and thresholds (fixed on validation normals at 10% FPR) for all.

### <a id="s4-1"></a><a id="u1"></a>4.1 U1. Can the LM fill the open-set gap? 🔁

On defect types it never saw, does the LM add anything over vision-only methods, in catching them or in describing them?

- **Expected outcome**: if it does, A should catch unseen defects at least as well as B / C, and the VLM's captions should describe them better than copying the nearest training caption.
- **Result** (seed 0; sources: each run's `unseen_report.json` and `results/wave13_summary/unseen_failure_summary.md`):

  <a id="table-9"></a>**Table 9.** Catching unseen defects. Miss = unseen defects not flagged; FPR = test false-positive rate on normal images.

  | run | A VLM miss | B probe miss | C kNN miss | E (A OR B) miss / FPR | A AUROC (unseen) | B AUROC (unseen) |
  |---|---|---|---|---|---|---|
  | frozen LM | 13/256 (5.1%) | **9/256 (3.5%)** | 28/256 (10.9%) | 2/256 / 0.13 | 0.962 | **0.988** |
  | + LoRA | 74/256 (28.9%) | **9/256 (3.5%)** | 28/256 (10.9%) | 5/256 / 0.18 | 0.875 | **0.988** |
  | logical + LoRA | 23/85 (27.1%) | **6/85 (7.1%)** | 18/85 (21.2%) | 3/85 / 0.19 | 0.839 | **0.966** |
  | ref: few-shot (3 per type) + LoRA | 2/214 (0.9%) | 1/214 (0.5%) | 25/214 (11.7%) | 0/214 / 0.23 | 0.991 | 0.994 |

  <a id="table-10"></a>**Table 10.** Describing unseen defects: VLM caption vs. the nearest training caption (kNN)<sup>[N5](#n5)</sup>. Location is scored as five-direction macro-F1 (top / bottom / left / right / center); "best constant" is the best fixed answer chosen on the same images, an upper bound for any answer that ignores the image.

  | run | morphology recall (VLM / kNN) | morphology precision (VLM / kNN) | location 5-dir F1 (VLM / kNN) | best constant |
  |---|---|---|---|---|
  | frozen LM | 0.21 / **0.41** | 0.43 / **0.64** | 0.17 / 0.25 | **0.35** |
  | + LoRA | 0.43 / 0.41 | 0.51 / **0.64** | 0.20 / 0.24 | **0.35** |
  | logical + LoRA | 0.53 / 0.44 | 0.56 / 0.63 | 0.09 / 0.09 | **0.33** |
  | ref: few-shot + LoRA | 0.68 / 0.72 | 0.67 / **0.81** | 0.28 / 0.27 | **0.35** |

- **Analysis** *(feeds [F7](#f7))*: 🔁 the current numbers do not support "the LM fills the open-set gap". For catching unseen defects the best detector is the probe, which uses no LM (AUROC 0.988 vs. 0.962 / 0.875 for the VLM). For describing them, the VLM's defect words are at best on par with copying the nearest training caption, with lower precision, and its location answers score below a fixed answer that ignores the image.

### <a id="s4-2"></a><a id="u2"></a>4.2 U2. Without retraining, how does the system break? 🔁

- **Result**:
  - **Misses** ([Table 9](#table-9)): with a frozen LM the VLM misses 13 of 256 unseen defects, fewer than kNN (28; exact McNemar p = 0.024) but more than the probe (9). Adding the LM LoRA raises misses to 74 (5.1% → 28.9%) and drops AUROC from 0.962 to 0.875.
  - **What the VLM calls an unseen defect** (source: `results/wave13_summary/unseen_failure_summary.md`): never the right type (it is not among the options), mostly the closest seen sibling of the same object, e.g. `bottle/broken_small` → `broken_large` (100% frozen, 77% LoRA), `capsule/scratch` → `faulty_imprint` (74% / 87%), `tile/oil` → `glue_strip` (78%, frozen). Share called `good` (an escape): 6.2% frozen, 15.2% with LoRA, 31.8% for logical anomalies, where `cable/cable_swap` (92%) and `transistor/misplaced` (90%) are almost always called `good`.
- **Analysis**: without retraining, the VLM forces a new defect into the nearest known type, and with LoRA it more often calls it normal. Logical anomalies (wrong part, swapped part) are the most dangerous: they look like a valid object.

### <a id="s4-3"></a>4.3 System-level mitigation 🔁

- **Vision-only anomaly gate**: leave the "is there a defect" decision for new types to a vision-only detector, or combine it with the VLM: E = A OR B misses 2–5 of 256 unseen defects ([Table 9](#table-9)), at a higher test FPR (0.13–0.18 vs. the 0.10 budget).
- **Few-shot onboarding**: [fewshot3_dinov2_resampler_hires518_2stage_lora](../configs/fewshot3_dinov2_resampler_hires518_2stage_lora.yaml) gives each of the 14 new types 3 labelled images; the VLM then misses 2 of 214 (0.9%), names the exact type 36% of the time, and its morphology recall rises to 0.68, close to kNN (0.72). This is retraining, not open set, but it shows how cheaply a new type can be brought in.
- **Case-RAG refusal gate** ([case_rag.py](../src/engine/case_rag.py), suite: [eval_case_rag_suite.py](../scripts/eval_case_rag_suite.py)): the VLM never states a root cause. Its caption words from a fixed vocabulary are matched against labelled historical cases; with no supporting case it refuses and routes the image to manual review. The visual-grounded mode also refuses when the DINOv2 probe disagrees with the VLM's label.

  <a id="table-11"></a>**Table 11.** Case-RAG on images the VLM calls defective (development runs). *Wrong-type refusal* = share refused when the VLM names the wrong defect type (desired high); *correct-type match* = share answered with a matching case when the VLM is right (desired high). Source: `results/all_21_runs_comparison/case_rag_suite.md`.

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
- **Limitations**: single seed (the protocol plans three); one held-out draw of 14 types plus one logical set; all runs use the development recipe.
- **Follow-up**: [O13](#o13), [O14](#o14).

---

## <a id="s5"></a>5. Next Direction: Modular Front-Ends and Multi-Level Distillation

A design direction, not a result. The target is a task- and domain-specific inspection system, not a general-purpose VLM.

- **Architecture**: vision encoder → vision projector → LM projector → LM (+ LoRA).
  - The **vision projector** maps an encoder's features into a shared visual-token space (today: the 64-token cross-attention projector).
  - The **LM projector** maps that space into a given LM's embedding size. It is needed only when the hidden size differs (e.g. 2048 for the Qwen2.5-VL-3B LM vs. 1536 for Qwen2.5-1.5B); when sizes match, LoRA alone adapts the LM, and LoRA can be seen as part of the LM-side adaptation. LoRA itself cannot change dimensions.
  - Each part can be swapped or retrained without touching the others, and each can be the cheap part to fit a device ([3.5](#s3-5)).
- **Multi-level distillation**, one teacher signal per level:
  1. **Encoder level**: self-supervised features (DINOv2 is itself trained by self-distillation), optionally continued on in-domain unlabeled images ([O15](#o15)).
  2. **Token level**: the vision projector is pulled into the LM's embedding space by Stage 1 InfoNCE, already in use ([3.2](#s3-2)).
  3. **Output level**: a larger stitched model (DINOv2 + projector + Qwen2.5-VL-3B LM) teaches a smaller LM through a KL loss on answer tokens; Qwen2.5 and Qwen2.5-VL share one tokenizer, so token-level distillation is direct ([O18](#o18)).
- **Task-specialised encoders**: pick the vision encoder for the need, e.g. a location- or tracking-oriented encoder when object position matters (and later tracking). The native model's better localization MCQ score ([3.4](#s3-4)) is a first hint that DINOv2 + a 64-token projector gives up some spatial detail. Caveats: simply concatenating two encoders did not help here ([Appendix C3](#appendix-c3)); each encoder needs its own aligned projector; the swap test ([O11](#o11)) can check that the LM actually uses each new encoder ([O19](#o19)).

---

## <a id="findings"></a>Findings (Draft Contributions)

Each finding points back to the analysis and evidence that support it. Status: draft, not yet verified (see [Extra Analyses](extra_analyses.md)). 🔁 = evidence from development runs only.

- <a id="f1"></a>**F1. Accuracy hides a near-blind defect detector.** Without fine-tuning, reading defect presence from the classify answer gives 0.748 accuracy but labels almost every image defective (normal recall 0.133, balanced accuracy 0.557).
  - Evidence: [Table 1](#table-1) · Section: [1](#s1-results)
  - Limitations: single seed; Binary is classify-derived.
- <a id="f2"></a>**F2. LM-only adaptation fixes detection far more than fine-grained identification.** With the vision side frozen, a rank-8 LoRA on the LM trained 5 epochs raises detection (Binary balanced accuracy) from 0.557 to 0.870, but defect-type accuracy only from 0.268 to 0.455, well below a DINOv2 front-end on the same LM (0.695). The 4-way MCQ Defect Classification rises to 0.865 because it presupposes a defect and offers easy-to-eliminate options.
  - Evidence: [Table 1](#table-1), [Table 2](#table-2), [Table 4](#table-4), [Table A1](#table-a1) · Analysis: [T1](#t1-analysis)
  - Limitations: single seed.
- <a id="f3"></a>**F3. Without fine-tuning, the question format changes detection quality.** The same model reaches balanced accuracy 0.702 when asked Yes / No (MCQ) but 0.557 when presence is read from its defect-type choice.
  - Evidence: [Table 1](#table-1) · Section: [1](#s1-results)
  - Limitations: single seed; one model (Qwen2.5-VL-3B); one dataset (DS-MVTec).
- <a id="f4"></a>**F4. 🔁 An MLP as projector is not enough; the projector's alignment decides.** In development (Qwen2.5-1.5B LM), DINOv2 + MLP trained with LM loss alone stayed at native-zero level (detection 0.583, type acc 0.169) and the LM ignored the image ([swap ΔNLL](#diag-swap) 0.020), although the same features reach probe macro-F1 0.765.
  - Evidence: [Table D1](#table-d1) · Analysis: [Appendix D1](#appendix-d1)
  - Limitations: single seed; development LM only ([O14](#o14)).
- <a id="f5"></a>**F5. With the same LM, a DINOv2 front-end beats the native front-end, most on identification.** Both the frozen features (probe type acc 0.751 vs. 0.568) and the full system (type acc 0.695 vs. 0.455, McNemar p = 7e-8; 0.770 at 518px) favour DINOv2 + projector with two-stage alignment.
  - Evidence: [Table 3](#table-3), [Table 4](#table-4), [Table 5](#table-5) · Analysis: [T2](#t2), [3.1](#s3-1)
  - Limitations: single seed; probes differ in pooling and resolution; input resolution differs from native.
- <a id="f6"></a>**F6. After alignment, an LM LoRA helps and the LM uses the image more.** On the aligned 224px recipe, LoRA raises type acc 0.624 → 0.695 and swap ΔNLL 1.091 → 1.362. 🔁 Before alignment it can blind the LM (development: swap ΔNLL 0.382 → 0.008, type acc halved).
  - Evidence: [Table 4](#table-4), [Table D2](#table-d2) · Analysis: [3.3](#s3-3)
  - Limitations: single seed; LoRA and epoch count change together; the blinding case is a development run only.
- <a id="f7"></a>**F7. 🔁 The LM does not fill the open-set gap.** On 14 held-out defect types, a vision-only probe catches more unseen defects than the VLM (AUROC 0.988 vs. 0.962, or 0.875 with LoRA); the VLM describes them no better than copying the nearest training caption, forces them into the nearest seen type, and with LoRA calls more of them normal (misses 5% → 29%).
  - Evidence: [Table 9](#table-9), [Table 10](#table-10) · Analysis: [4.1](#s4-1), [4.2](#s4-2)
  - Limitations: single seed; one held-out draw; development recipe only ([O14](#o14)).
- <a id="f8"></a>**F8. InfoNCE alone is enough for Stage 1; the class-label CE is not what makes two-stage work.** InfoNCE-only matches the full Stage 1 on identification (type acc 0.690 vs. 0.695) and beats it on detection (0.964 vs. 0.933); CE-only is the worst (0.893 / 0.615) and leaves more token collapse.
  - Evidence: [Table 6](#table-6) · Analysis: [3.2](#s3-2)
  - Limitations: single seed; no step-matched one-stage control.- <a id="f9"></a>**F9. The better front-end is also the cheaper one.** Memory: the DINOv2 front-end has 7× fewer parameters than the native one (93.7M vs. 668.7M), cutting whole-model weights by 15% since the 3B LM dominates, and halves the KV cache (64 vs. 256 visual tokens). Compute: per image, 28× fewer front-end GFLOPs at 224px and 0.32× total prefill compute (0.39× at 518px).
  - Evidence: [Table 8](#table-8) · Analysis: [3.5](#s3-5)
  - Limitations: closed-form counts, not device measurements; decode cost not included; quantization not tested ([O16](#o16)).

---

## <a id="open-items"></a>Open Items

Kept here with their motivation for a later paper version. ✅ = done in Wave 13, with where the result now lives. ⬆ = priority for the next round: [O20](#o20) first. Details of planned runs: [Extra Analyses](extra_analyses.md).

- <a id="o1"></a>**O1. Caption-based binary.** Binary is now derived from the classify answer; the original idea was to derive presence from the caption (train a classifier on top, or map the generated caption / MCQ output to binary). Needs a clear mapping rule for free-form text. From: [Section 1](#where-defect-presence).
- <a id="o2"></a>**O2. ✅ Reasoning dimension.** Captions and per-type MCQ analysed in [3.4](#s3-4).
- <a id="o3"></a>**O3. External reference numbers.** MMAD paper results for the same MCQ types, and a one-line contrast with Qwen2.5-VL's model-card benchmarks (domain-drift context only).
- <a id="o4"></a>**O4. ✅ LoRA training length.** Native LoRA re-run for 5 epochs; val NLL flattens at epochs 4–5 ([T1](#t1), [Figure B1](#figure-b1)).
- <a id="o5"></a>**O5. Fine-tune the native vision encoder (T2a).** LM fixed, vision encoder adapted, the mirror image of T1. Open questions: loss (LM loss end to end, a vision-side contrastive / classification loss, or in-domain self-supervised training) and data (DS-MVTec train split only, or extra defect data). From: [T2a](#t2a).
- <a id="o6"></a>**O6. ✅ (partly) Stage 1: InfoNCE vs. CE.** InfoNCE-only and CE-only run ([3.2](#s3-2)). Still open: a step-matched one-stage control (same total steps without Stage 1), planned in `.staging/wave12_marp_and_roadmap/fair_gpu_retest_colab_plan.md`.
- <a id="o7"></a>**O7. ✅ 518px + LoRA.** With the main setup (VL-3B LM, L4 / bf16, 5 epochs) 518px + LoRA is the best run ([3.1](#s3-1)). The earlier drop was a development run on T4 / fp16 with the 1.5B LM ([Appendix D3](#appendix-d3)) and is not re-run.
- <a id="o8"></a>**O8. ✅ (partly) Probes for both encoders.** Qwen2.5-VL probe run ([T2](#t2)). Still open: matched pooling / resolution for the two probes, and more vision models (SigLIP, CLIP).
- <a id="o9"></a>**O9. ✅ Remove the LM confound.** Stitch re-run with the Qwen2.5-VL-3B language model ([3.1](#s3-1)).
- <a id="o10"></a>**O10. T3b: full end-to-end fine-tuning.** Unfreeze everything and train with the LM prediction loss, two arms on the same data and budget: native Qwen2.5-VL-3B vs. DINOv2 + projector + LM (DINOv2 unfrozen too). Asks whether the DINOv2 front-end still wins once the native encoder can also adapt. Needs more GPU memory than the frozen / LoRA runs. From: [T3b](#t3b).
- <a id="o11"></a>**O11. Swap test as a cheap health check.** The runs whose LM ignores the image are the worst. If this holds up, the swap test is a cheap signal for whether a VLM actually uses its visual input on a new domain, e.g. for picking one of several fine-tuned visual front-ends to plug into a fixed LM. To validate: run the native version (`scripts/native_swap_diagnostic.py`, implemented, not run), a label-free variant (random partner image, score the model's own answer), and more runs and seeds. From: [Section 3](#swap-tracks).
- <a id="o12"></a>**O12. When does an LM LoRA help?** Hypothesis: LoRA needs visual tokens aligned before it starts. Test with the main setup: a 5-epoch frozen-LM stitch (removes the epoch confound in [3.3](#s3-3)), a one-stage projector + LoRA, and the projector frozen after Stage 1 with only LoRA trained.
- <a id="o13"></a>**O13. ✅ (partly) Unseen defects: failure labels and location.** Failure labels and a five-direction location metric done ([4.2](#s4-2), [Table 10](#table-10)). Still open: seeds 1 and 2 (`configs/overlays/seed1.yaml`, `seed2.yaml`).
- <a id="o14"></a>**O14. Re-run development-only evidence with the main setup** (VL-3B LM, 5 epochs, L4 / bf16): (a) the projector build-up: MLP and one-stage cross-attention projector ([F4](#f4)); (b) one-stage projector + LoRA, the blinding case ([F6](#f6)); (c) all of Section 4: unseen, logical, few-shot and Case-RAG ([F7](#f7)).
- <a id="o15"></a>**O15. Domain SSL fine-tuning of DINOv2.** The DINOv2 used here is pretrained on general images (LVD-142M) and frozen; it has never seen defect images. Continue its self-supervised training on unlabeled in-domain images (DS-MVTec train split, or production images) before stitching, as NVIDIA does with NV-DINOv2 on fab images (reported up to +8.9% accuracy). Needs no labels and keeps the architecture, so the stitch recipe and any deployment path stay the same; it is the DINOv2 counterpart of [T2a](#t2a).
  - Side question, to be measured before it is claimed: the DINOv2 front-end may also be easier to deploy on an NPU (standard ViT ops, fixed input size, ~86M parameters vs. a larger native ViT with window attention and 2D RoPE). Quantify with the repo's FLOPs / KV-cache profiler or on-device latency; note that the 3B LM likely dominates total cost.
  - Smaller variant to try in the same probe: DINOv2 ViT-S/14 with registers (~22M parameters).
- <a id="o16"></a>**O16. On-device latency and memory, quantized vs. not.** [Table 8](#table-8) is analytic. Export the vision encoder, projector and LM separately and measure latency and peak memory per stage on Google AI Edge and Qualcomm AI Hub, unquantized and quantized (INT8 / INT4). Also check how much quantization costs in type acc and swap ΔNLL (whether the quantized LM still uses the image). From: [3.5](#s3-5).
- <a id="o17"></a>**O17. LM size.** In development, the text-only Qwen2.5-1.5B LM + LoRA reached type acc 0.629 with only 2 epochs ([Table D2](#table-d2)), close to the 3B LM's 0.695 with 5 epochs. Re-run the 1.5B LM with the main setup (5 epochs, L4 / bf16, same recipe). If it is close, a smaller LM with LoRA is enough for edge deployment; the LM base weights stay frozen, so no full fine-tuning is needed. From: [3.5](#s3-5).
- <a id="o18"></a>**O18. Output-level distillation to a smaller LM.** Only if O17 shows a clear gap: teacher = DINOv2 + projector + Qwen2.5-VL-3B LM (+ LoRA); student = the same encoder and vision projector, an LM projector to 1536-d, and Qwen2.5-1.5B + LoRA; loss = answer-token CE + KL to the teacher's distribution. The teacher's soft labels carry which defect types are confusable, which matters most for identification. From: [Section 5](#s5).
- <a id="o19"></a>**O19. Task-specialised vision encoder for location.** Swap in a location- or tracking-oriented encoder with its own aligned projector, and compare localization MCQ, caption location words and swap ΔNLL against DINOv2. From: [Section 5](#s5).
- <a id="o20"></a>**O20. ⬆ Priority: number of visual tokens, accuracy vs. cost.** The 64 queries were taken from Flamingo's setting (`num_queries: 64` in the config) and never tuned. Flamingo used 64 resampler outputs for a contrastively pretrained NFNet (CNN) encoder feeding a large general-purpose LM on web image-text data, not for DINOv2 or fine-grained defect inspection, so there is no reason to assume 64 fits here. 64 → 256 tokens roughly doubles the LM prefill (1076 → 2174 GFLOPs) and the KV cache (6.75 → 13.5 MiB per image), while weights (GiB) do not change ([Table 8](#table-8)). Sweep 32 / 64 / 128 / 256 queries, plus a grid-preserving projector (2×2 merge + MLP, two-stage trained), crossed with LM size (1.5B vs. 3B, [O17](#o17)). Watch localization MCQ and caption location words. Goal: a trade-off curve, so an application can pick a smaller LM with more tokens, or fewer tokens when position does not matter. Run before swapping encoders for location ([O19](#o19)), since the location gap may come from the projector, not the encoder. From: [3.4](#s3-4).

---

## <a id="notes"></a>Notes

- <a id="n1"></a>**N1. swap ΔNLL.** For each diagnostic sample, NLL(reference answer | swapped image) − NLL(reference answer | true image), averaged over samples. NLL is the mean per-token negative log-likelihood of the reference answer under teacher forcing. The swapped image is another test image of the same object with a different label (mode `different_label`); question and reference answer stay the same. Computed on a fixed subset of 96 test images (seed 0) after training. Code: `src/engine/diagnostics.py` (`image_swap_reports`). The same report gives **flip rate**: the fraction of letter answers (classify / MCQ) that change after the swap.
- <a id="n2"></a>**N2. val NLL.** Token-weighted mean NLL of the reference answers on the validation split, with the true image, after each epoch; the epoch with the lowest val NLL is kept. It measures how well the model fits the answers, not whether it uses the image, so it can fall while swap ΔNLL also falls (the LM fits language priors). Code: `src/engine/trainer.py` (`mean_answer_nll`). Values are comparable only between runs with the same LM.
- <a id="n3"></a>**N3. cross-image cosine.** Mean cosine similarity between the pooled visual tokens of different images, measured after the projector on the 96 diagnostic images. Raw DINOv2 features give 0.27; values near 1 mean the projector maps different images to nearly the same tokens (collapse). Code: `src/engine/diagnostics.py`.
- <a id="n4"></a>**N4. Unseen-defect detectors.** Each detector gives an anomaly score per test image: A = 1 − p(`good`) from the VLM's classify answer; B = margin of the DINOv2 ridge probe; C = largest patch distance to the nearest normal training patches (kNN); D = A OR C; E = A OR B. Each threshold is fixed on validation normal images at a 10% false-positive budget, then applied to test. Miss = share of unseen-defect test images not flagged; AUROC is threshold-free. Code: `src/engine/unseen_eval.py`.
- <a id="n5"></a>**N5. Description of unseen defects.** Morphology recall / precision: overlap of defect-shape words (fixed vocabulary in the config) between the generated caption and the reference caption. Location: the ground-truth mask cell and the caption's location words both become direction sets over top / bottom / left / right / center (a corner holds two directions), scored as macro-F1 over the five directions; "best constant" is the best of all 31 fixed direction sets on the same images. The kNN baseline copies the caption of the nearest training image. Computed on the unseen defects caught by detector D. Code: `scripts/unseen_failure_summary.py`.

---

## Appendix

### <a id="appendix-a"></a>Appendix A. Per-Object Detection and Identification (native zero → LoRA 5 epochs)

Back to: [Table 1](#table-1) / [Table 2](#table-2) (class-average columns, T1) · Computation and re-run: [Extra Analyses A6](extra_analyses.md#a6)

<a id="table-a1"></a>**Table A1.** Per-object detection and identification, native zero → LoRA 5 epochs. `#types` = defect types of the object (`good` excluded); `n def/norm` = defective / normal test images.

| object | #types | n def/norm | Detection: MCQ bal. acc<br>zero → **lora 5ep** | Detection: Binary bal. acc<br>zero → **lora 5ep** | Identification: type acc<br>zero → **lora 5ep** | Identification: MCQ cls<br>zero → **lora 5ep** |
|---|---|---|---|---|---|---|
| bottle | 3 | 12/4 | 0.83 → **0.92** | 0.50 → **0.88** | 0.33 → **0.33** | 0.22 → **0.89** |
| cable | 8 | 16/11 | 0.71 → **0.82** | 0.50 → **0.74** | 0.06 → **0.06** | 0.47 → **0.80** |
| capsule | 5 | 20/4 | 0.55 → **0.60** | 0.50 → **0.65** | 0.20 → **0.55** | 0.75 → **0.85** |
| carpet | 5 | 15/5 | 0.93 → **1.00** | 0.60 → **1.00** | 0.33 → **0.60** | 0.60 → **0.87** |
| grid | 5 | 10/3 | 0.95 → **1.00** | 0.50 → **0.95** | 0.20 → **0.10** | 0.60 → **0.90** |
| hazelnut | 4 | 12/8 | 0.88 → **1.00** | 0.50 → **1.00** | 0.50 → **0.92** | 0.75 → **1.00** |
| leather | 5 | 15/6 | 1.00 → **1.00** | 1.00 → **1.00** | 0.20 → **0.60** | 0.47 → **1.00** |
| metal_nut | 3 | 13/4 | 0.50 → **0.62** | 0.50 → **0.88** | 0.54 → **0.69** | 0.23 → **0.77** |
| pill | 6 | 24/1 | 0.96 → **0.50** | 0.50 → **0.50** | 0.12 → **0.33** | 0.33 → **0.79** |
| screw | 5 | 21/8 | 0.65 → **0.75** | 0.59 → **0.80** | 0.14 → **0.43** | 0.71 → **0.90** |
| tile | 5 | 15/6 | 0.50 → **0.80** | 0.50 → **0.97** | 0.53 → **0.60** | 0.60 → **0.87** |
| toothbrush | 1 | 6/2 | 0.42 → **0.42** | 0.50 → **0.67** | 1.00 → **0.83** | 0.83 → **0.83** |
| transistor | 4 | 8/12 | 0.52 → **0.75** | 0.50 → **0.73** | 0.25 → **0.50** | 0.62 → **0.88** |
| wood | 5 | 11/3 | 0.83 → **1.00** | 0.67 → **1.00** | 0.45 → **0.73** | 0.73 → **0.73** |
| zipper | 7 | 21/6 | 0.73 → **0.73** | 0.50 → **0.80** | 0.19 → **0.19** | 0.67 → **0.90** |
| **class avg** | | | 0.73 → **0.79** | 0.56 → **0.84** | 0.29 → **0.47** (14 obj) | 0.57 → **0.87** |

- Per-object test sets are small (tens of images); pill has 1 normal image and toothbrush 2, so their balanced accuracy is unstable.
- toothbrush has a single defect type; its type acc carries no identification signal and is left out of the type-acc class average.

### <a id="appendix-b"></a>Appendix B. Training Curves

Back to: [T1](#t1) · [3.2](#s3-2)

<a id="figure-b1"></a>**Figure B1.** Validation NLL over 5 epochs, same Qwen2.5-VL-3B LM + LoRA r8 (ring = epoch kept).

![Figure B1](figures/wave13_convergence_curves.png)

- Native LoRA 5ep: 0.794 → 0.613 → 0.543 → 0.519 → **0.512**; flat over epochs 4–5.
- The CE-only Stage 1 run spikes at epoch 2 (1.269) and ends highest (0.620).

<a id="figure-b2"></a>**Figure B2.** Earlier 2-epoch native LoRA run (`baseline_native_vlm_lora`, T4 / fp16, commit `ad26c60d`): train loss per step and val NLL. Its val NLL was still falling at epoch 2 (0.812 → 0.739), which motivated the 5-epoch re-run. Its results (detection 0.832, type acc 0.366, MCQ cls 0.814) are in [Extra Analyses A1–A2](extra_analyses.md#a1).

![Figure B2](figures/baseline_native_vlm_lora_train_curve.png)

### <a id="appendix-c"></a>Appendix C. Side Experiments (development LM)

All runs here use the development setup (Qwen2.5-1.5B LM, 2 epochs).

#### <a id="appendix-c1"></a>C1. Fixing the token norm alone ([stitch_dinov2_mlp_normgate](../configs/stitch_dinov2_mlp_normgate.yaml))

Back to: [Appendix D1](#appendix-d1)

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

Back to: [T2](#t2)

- **Idea**: combine a contrastive image-text encoder (SigLIP-B/16, good at global semantics) with DINOv2 (good at fine detail), as in Eagle / Prismatic / Cambrian and the *Mixture-of-Features* idea of *Eyes Wide Shut?*. Both encoders frozen; SigLIP's 14×14 grid is interpolated to DINOv2's 16×16 for channel concat.
- **Runs and result** (from `results/all_21_runs_comparison/combined_leaderboard.md`; each next to its DINOv2-only counterpart):

  | fusion | projector | dual macro-F1 | DINOv2-only macro-F1 | dual swap ΔNLL<sup>[N1](#n1)</sup> | DINOv2-only swap ΔNLL | GPU (dual) |
  |---|---|---|---|---|---|---|
  | [channel concat](../configs/stitch_dual_siglip_dinov2_concat.yaml) | MLP | 0.168 | 0.166 (mlp_qwen) | 0.053 | 0.020 | L4 |
  | [sequence concat, Eagle style](../configs/stitch_dual_eagle_style_seq.yaml) (452 tokens) | MLP per branch | 0.176 | 0.166 (mlp_qwen) | 0.029 | 0.020 | L4 |
  | [channel concat](../configs/stitch_dual_siglip_dinov2_resampler_2stage.yaml) | resampler + two-stage | 0.242 | 0.475 (resampler_2stage) | 0.371 | 0.754 | A100 |

  - Frozen-feature probe: dual 0.776 / 0.773 vs. DINOv2 alone 0.765 / 0.748: adding SigLIP barely changes what a linear classifier can read.
- **Reading**: with an MLP projector both fail the same way (the LM ignores the image), so those two rows say nothing about the encoders. With the cross-attention projector + two-stage, the dual front-end is clearly worse than DINOv2 alone (0.242 vs. 0.475) and the LM uses the image about half as much.
- **Why this is not a conclusion**: single seed; the cause of the drop was not investigated (candidates: SigLIP grid interpolation, the 1536-d concat squeezed by the projector's key / value projection, Stage 1 hyper-parameters tuned for DINOv2 only); no two-level metrics were computed for these runs. Kept as a side note: adding a semantic encoder did not help in this setup.

#### <a id="appendix-c4"></a>C4. Other one-stage projectors: single linear layer and 518px pixel-shuffle

Back to: [Appendix D1](#appendix-d1)

- **Runs**: [stitch_dinov2_linear_ablation](../configs/stitch_dinov2_linear_ablation.yaml) (one `Linear(768, 1536)` instead of the 2-layer MLP; tests the single-linear-projection bottleneck of an earlier project) and [stitch_dinov2_pixelshuffle_hires](../configs/stitch_dinov2_pixelshuffle_hires.yaml) (518px, 2×2 pixel-shuffle to 361 tokens, then a 2-layer MLP). Both trained with LM loss only, L4 / bf16.
- **Result** (from `results/all_21_runs_comparison/combined_leaderboard.md`):

  | run | tokens | visual / text norm ratio | cross-image cosine<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> | 86-way macro-F1 | caption BLEU-4 |
  |---|---|---|---|---|---|---|
  | mlp_qwen (2-layer MLP) | 256 | 101.6 | 0.775 | 0.020 | 0.166 | 0.131 |
  | linear_ablation | 256 | 49.6 | 0.589 | 0.028 | 0.155 | 0.066 |
  | pixelshuffle_hires (518px) | 361 | 293.3 | 0.921 | 0.045 | 0.168 | 0.288 |

- **Reading**: all three one-stage projectors leave the LM nearly blind (swap ΔNLL ≤ 0.05) and stay at native-zero classification. The 518px pixel-shuffle run writes better captions (BLEU-4 0.288) without better classification, so higher resolution alone does not fix the alignment problem.

### <a id="appendix-d"></a><a id="rq-2-1-t2b"></a><a id="rq-2-1-t2b-step2"></a>Appendix D. Development Runs: Stitch Recipe with a Qwen2.5-1.5B LM

Back to: [Section 3](#s3)

**Why these runs exist.** The stitch recipe was developed before the same-LM comparison. The plan was to use NVIDIA Eagle2-2B's language model, but Eagle2's code forces flash-attention for SigLIP and does not run on a T4, so its base LM, the text-only Qwen2.5-1.5B-Instruct, was loaded directly. All runs below use that LM, 2 epochs, and mixed GPUs; they show how the recipe of Section 3 was found. Their conclusions are marked 🔁 until re-run with the main setup ([O14](#o14)). Details and re-run: [Extra Analyses A5](extra_analyses.md#a5).

<a id="table-d1"></a>**Table D1.** Stitch build-up with the development LM. Detection = Binary balanced accuracy (pooled); identification = type acc (pooled, toothbrush excluded) and MCQ Defect Classification.

| step | run | LM | Det. bal. acc | type acc | MCQ cls | cross-image cos<sup>[N3](#n3)</sup> | swap ΔNLL<sup>[N1](#n1)</sup> | GPU / precision |
|---|---|---|---|---|---|---|---|---|
| ref | native zero | Qwen2.5-VL-3B, frozen | 0.557 | 0.268 | 0.567 | – | – | L4 / bf16 |
| ref | native lora (2 ep) | Qwen2.5-VL-3B, LoRA | 0.832 | 0.366 | 0.814 | – | – | T4 / fp16 |
| D1 | mlp_qwen | 1.5B, frozen | 0.583 | 0.169 | 0.637 | 0.775 | 0.020 | L4 / bf16 |
| D2 | resampler | 1.5B, frozen | 0.898 | 0.254 | 0.772 | 0.948 | 0.382 | L4 / bf16 |
| D2 | resampler_2stage | 1.5B, frozen | 0.847 | 0.437 | 0.777 | 0.554 | 0.754 | A100 / bf16 |
| D2 | resampler_hires518_2stage | 1.5B, frozen | 0.947 | 0.526 | 0.833 | 0.688 | 1.166 | A100 / bf16 |
| D3 | resampler_lora | 1.5B, LoRA | 0.622 | 0.122 | 0.823 | 0.844 | 0.008 | A100 / bf16 |
| D3 | resampler_2stage_lora | 1.5B, LoRA | 0.943 | 0.629 | 0.888 | 0.193 | 1.012 | A100 / bf16 |
| D3 | resampler_hires518_2stage_lora | 1.5B, LoRA | 0.872 | 0.258 | 0.781 | 0.091 | 0.619 | T4 / fp16 |

#### <a id="appendix-d1"></a>D1. 🔁 Why plain stitching fails: MLP projector, LM loss only

- [stitch_dinov2_mlp_qwen](../configs/stitch_dinov2_mlp_qwen.yaml): 2-layer MLP, each of 256 patches projected to one token, trained only through the frozen LM's answer NLL.
- Detection 0.583, type acc 0.169, at native-zero level; swap ΔNLL 0.020 and cross-image cosine 0.775 vs. 0.27 for raw DINOv2. The same features reach probe macro-F1 0.765, so the bottleneck is the projector's alignment, not DINOv2. Fixing the token norm alone does not help ([C1](#appendix-c1)); other one-stage projectors fail the same way ([C4](#appendix-c4)).

#### <a id="appendix-d2"></a>D2. 🔁 The cross-attention projector and two-stage fix different levels

- MLP projector → cross-attention projector ([stitch_dinov2_resampler](../configs/stitch_dinov2_resampler.yaml)): detection 0.583 → 0.898, type acc 0.169 → 0.254.
- one-stage → two-stage ([stitch_dinov2_resampler_2stage](../configs/stitch_dinov2_resampler_2stage.yaml), [518px](../configs/stitch_dinov2_resampler_hires518_2stage.yaml)): type acc 0.254 → 0.437 (0.526 at 518px); cross-image cosine 0.948 → 0.554; swap ΔNLL 0.382 → 0.754.
- Every one-stage run collapsed (cross-image cosine 0.92–0.96), which is why two-stage alignment was introduced.

#### <a id="appendix-d3"></a>D3. 🔁 Adding the LM LoRA: gain after alignment, blinding before

<a id="table-d2"></a>**Table D2.** Same projector recipe, frozen LM → LM LoRA (development LM, 2 epochs).

| recipe | Det. bal. acc | type acc | MCQ cls | swap ΔNLL<sup>[N1](#n1)</sup> | val NLL<sup>[N2](#n2)</sup> | GPU / precision |
|---|---|---|---|---|---|---|
| cross-attn projector, 1-stage, 224 | 0.898 → 0.622 | 0.254 → 0.122 | 0.772 → 0.823 | 0.382 → 0.008 | 0.987 → 0.828 | L4 → A100, bf16 |
| cross-attn projector, 2-stage, 224 | 0.847 → 0.943 | 0.437 → 0.629 | 0.777 → 0.888 | 0.754 → 1.012 | 1.299 → 0.731 | A100, bf16 |
| cross-attn projector, 2-stage, 518 | 0.947 → 0.872 | 0.526 → 0.258 | 0.833 → 0.781 | 1.166 → 0.619 | 1.006 → 0.921 | A100 bf16 → T4 fp16 |

- **Blinding before alignment**: on the one-stage recipe, val NLL improves while swap ΔNLL falls to 0.008 and type acc halves: the LoRA lets the LM fit answer format and language priors instead of using the image. A lower val NLL is not evidence of a better model here.
- **Gain after alignment**: on the two-stage 224px recipe, LoRA raises type acc and swap ΔNLL, the same direction as with the VL-3B LM ([3.3](#s3-3)).
- **518px drop**: the only T4 / fp16 run (4 fp16 overflow skips) while its frozen pair ran on A100 / bf16. With the main setup, 518px + LoRA is the best run ([3.1](#s3-1)), so this drop is not treated as a property of 518px.
