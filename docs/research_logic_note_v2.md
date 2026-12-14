# Research Logic Note (Revised v2)

## Motivation

We examine when, where and how a general-purpose VLM fails when applied to domain-specific tasks, such as industrial defect inspection, and how far replacing its visual front-end can recover fine-grained identification under deployment constraints. This note follows four research questions and concludes with an edge-oriented design direction:

1. [Where does the native VLM fail?](#s1) Zero-shot audit of the native model across detection, identification and description.
2. [Why does it fail?](#s2) Disentangling the LM readout bottleneck from visual feature degradation.
3. [How to fix it for seen tasks?](#s3) Aligning a self-supervised visual front-end to the LM, testing joint LoRA adaptation, and profiling spatial and computational trade-offs.
4. [Where does the fine-tuned system still fail?](#s4) Stress-testing on unseen structural and logical defect types, and evaluating system-level safeguards.
5. [Next direction](#s5): edge quantization fidelity on compact configurations (`1.5B` LM + 36 visual tokens), in-domain self-supervised pretraining and region-level spatial alignment.

### Task Setup

We conduct our experiments on an industrial defect detection dataset (the DS-MVTec subset of MMAD, covering 15 object categories and 86 `category/defect` labels), focusing on three core questions:

1. **Defect detection**: can the model tell whether a defect is present?
2. **Defect-type identification**: when a defect is present, can it identify the exact defect type?
3. **Do we really need a VLM, or is a robust vision encoder already sufficient?** What does attaching an LLM actually buy us? Can it outperform a trained visual classifier, identify an unseen defect outside the training set, or at least describe its visual morphology and location?

**Scope.** The broader project plan includes CNN backbones and Wafer / Medical-Imaging datasets. Work to date evaluates ViT-based architectures (Qwen2.5-VL-3B<sup>[[1]](#fn-1)</sup>, Qwen2.5-1.5B, DINOv2) on DS-MVTec. All experiments use a single split and training seed (`seed = 0`); paired exact McNemar tests therefore measure sample-level differences on the fixed test split rather than variance across training seeds.

<a id="fn-1"></a>
<details>
  <summary>[1]</summary>
  Why Qwen2.5-VL rather than Qwen3-VL: Qwen2.5-VL feeds visual tokens into the language decoder through a single entry point, the projector output that replaces the image placeholder embeddings. Swapping the visual front-end therefore changes one interface and leaves the decoder untouched. Qwen3-VL (DeepStack) also injects multi-level ViT features into several early decoder layers, so a front-end swap would have to replace or drop those extra paths as well, and the comparison would no longer isolate the front-end.
</details>

**Experimental generations.**
- **Main setup (Waves 13–14)**: all primary comparisons in Sections 2–4 share the Qwen2.5-VL-3B language model, 5 training epochs, L4 GPUs and `bf16` precision (code commits `8f4e2e2` for native zero-shot, `3078560` for Wave 13 runs and `8a74a1a` / `caf84f9` for Wave 14 runs and spatial probes; evaluation logic is identical across these commits and verified by manifest SHA256 checks).
- **Separate setting, pure vision + pure LLM**: pairing DINOv2 with the text-only `Qwen2.5-1.5B-Instruct` LM is a different setting from the VL-3B story told here. Its runs (2-epoch development runs and one 5-epoch run) are kept in [Appendices C–E](#appendix-c) and treated as a future direction ([Section 5](#s5)).
- ⏳ marks an offline diagnostic metric pending GPU execution ([O11](#o11)); no conclusions depend on unfilled cells.

---

## <a id="s1"></a>1. Where Does the Native VLM Fail? (Zero-Shot Baseline)

**Question**: how does an off-the-shelf general-purpose VLM behave on a domain-specific visual task without adaptation, and which capabilities break first?

We first evaluate the native model zero-shot across binary detection, fine-grained identification and free-form description to establish where the real failure modes lie before we dive into their cause.

### Experiments

- **Model**: [baseline_native_vlm_zero](../configs/baseline_native_vlm_zero.yaml): `Qwen2.5-VL-3B-Instruct` at 448×448 input resolution, evaluated zero-shot on the DS-MVTec test split (302 images: 219 defective, 83 normal).
- **Evaluation dimensions**:
  1. <a id="where-defect-presence"></a>**Defect Presence (binary detection): does the model distinguish defective from normal parts under domain shift?** We measure presence through two readouts<sup>[2]</sup>:
     - **MCQ**: MMAD `Anomaly Detection` questions (*"Is there any defect in the object?"*, Yes / No; `mcq.accuracy_by_type["Anomaly Detection"]`).
     - **Binary**: derived from the multi-way classify answer by mapping predicted `good` to normal and any defect label to defective (`classify.anomaly_accuracy`; caption-derived binary remains an open option, [O1](#o1)).
  2. <a id="where-defect-type"></a>**Defect Type (fine-grained identification): when a defect is present, can it name the exact type?**
     - **type acc**: on defective images only, the fraction where the classify prompt picks the exact defect label among all labels of that object (`good` included; toothbrush is excluded because it has only one defect type, leaving 14 objects and 213 defective images).
     - **MCQ Defect Classification**: MMAD 4-way question that presupposes a defect is present.
     - **86-way macro-F1** (`classify.macro_f1`), weighting all 86 `category/defect` classes equally.
  3. <a id="where-reasoning"></a>**Reasoning and description: does the LM add structured information beyond a class label?** Evaluated via caption BLEU-4, ROUGE-L, location and morphology keyword recall, and MCQ Defect Localization / Description. Fine-tuned results are analysed in [Section 3.1](#s3-1), while open-set behaviour on unseen defect types is evaluated in [Section 4](#s4).
  <details>
    <summary>[2]</summary>
    positive class = defective; since 72.5% of test images are defective, balanced accuracy is the primary metric
  </details>
### <a id="s1-results"></a>Results & Analysis (native zero-shot)

To see whether the native VLM does better than guessing, each task view is scored against its random baseline:

| dimension | metric | native zero-shot | random baseline |
|---|---|---:|---:|
| Defect Presence (MCQ) | bal. acc (pooled) / normal recall | 0.702 / 0.578 | 0.500 |
| Defect Presence (Binary) | acc / bal. acc / normal recall | 0.748 / 0.557 / 0.133 | 0.500 |
| Defect Type (classify, n = 213) | `type acc` / 86-way macro-F1 | 0.268 / 0.155 | 0.169<sup>[[3]](#fn-3)</sup> / 0.001 |
| Defect Type (MCQ, 4-way) | Defect Classification acc | 0.567 | 0.250 |
| Reasoning & Description | caption BLEU-4 / ROUGE-L | 0.007 / 0.154 | – |
| Reasoning & Description | location / morphology keyword recall | 0.016 / 0.075 | 0.279 / 0.219<sup>[[3]](#fn-3)</sup> |

- **Raw accuracy masks a near-blind detector.** Binary accuracy reaches 0.748 only because the model labels almost every image defective: normal recall is 0.133, pulling balanced accuracy down to 0.557 ([F1](#f1)).
- **Prompt framing shifts zero-shot detection.** Asking Yes / No directly (MCQ) yields 0.702 balanced accuracy, whereas inferring presence from a defect-type option list drops balanced accuracy to 0.557 ([F3](#f3)). Presenting a list of defect names biases the unadapted model towards selecting a defect.
- **Fine-grained identification and description are near floor.** `type acc` (0.268) sits barely above uniform-guess chance (0.169), 86-way macro-F1 is 0.155, and free-form captions carry almost no valid location or morphology terms (external benchmark context noted in [O3](#o3)).

The table mixes readouts of different difficulty, so [Figure 1](#figure-1) separates the MCQ and the free-form readout of each task view. Per-object breakdowns appear in [Table A1](#table-a1); full detection counts appear in [Table A2](#table-a2) and caption metrics in [Table 3](#table-3).

![Figure 1](figures/task_scatter/step1_native_vlm.png)

<a id="figure-1"></a>**Figure 1.** Native zero-shot on the four task views. Each panel plots the MCQ readout (x) against a free-form readout of the same task (y); dashed lines mark the random baseline of each axis. Caption keyword recall uses the reference caption of a random other test image as its random baseline (mean of 200 permutations), so a model whose captions avoid location or morphology terms can sit below it. Source: [`plot_task_scatter.py`](../scripts/plot_task_scatter.py) with [`task_scatter.json`](../configs/eval/task_scatter.json).

<a id="fn-3"></a>
<details>
  <summary>[3]</summary>
  How each random baseline is computed:

  - `type acc` (0.169): for one defective test image, a uniform guess over its object's labels (its defect types plus `good`) is correct with probability one over the number of labels. This probability is averaged over the 213 scored defective images from 14 objects; toothbrush, which has a single defect type, is excluded. Label counts are in [Table A1](#table-a1).
  - 86-way macro-F1 (0.001): always predicting the most frequent label (`transistor/good`, 12 of 302 images) gives 0.040 accuracy and 0.0009 macro-F1.
  - Balanced accuracy, Binary and MCQ Yes / No (0.500): any guess that ignores the image scores 0.500, because balanced accuracy averages the recall of the defective class and the normal class.
  - 4-option MCQ (0.250): a uniform guess over the four options. Every Classification, Localization and Description question has four options.
  - Caption keyword recall (0.279 / 0.219): each generated caption is replaced by the reference caption of another test image drawn at random, and keyword recall is scored against the true reference. The value is the mean over 200 random draws, i.e. how often the location or morphology words of an unrelated caption happen to match.
</details>

### <a id="s1-summary"></a>Summary

Applying the native VLM to the DS-MVTec subset, we find its incapability across tasks. On all four task views in [Figure 1](#figure-1), the MCQ readout sits well above its random baseline, while the free-form readout is barely above random for presence and type and below random for caption keywords. The native VLM can often recognise the right answer among options but rarely produces it on its own. As a VLM involves interpreting the visual tokens into the word embedding space and reasoning over them, the next step further investigates which of the two causes the failure ([Section 2](#s2)).

---

## <a id="s2"></a>2. Why Does the Native VLM Fail? (Vision Feature vs. LM Readout)

**<a id="rq-2-1"></a>Question**: does the native model fail because its language decoder lacks domain vocabulary and format alignment, or because its visual front-end (vision encoder and projector) discards subtle defect cues?

Test T1 adapts only the LM on frozen native visual tokens; Test T2 removes the LM altogether and probes the frozen visual features directly.

### <a id="t1"></a>T1. How much does the LM readout matter?

If the native visual tokens already encode the defect signal, adapting the LM to the inspection vocabulary and option format should recover both detection and identification.

- **Experiment**: [baseline_native_vlm_lora](../configs/baseline_native_vlm_lora.yaml) with the `epochs5` and `bf16` overlays: 5 epochs, checkpoint selected by validation NLL (val NLL 0.794 → 0.512, plateauing across epochs 4–5; [Figure B1](#figure-b1)).

  To test the LM readout alone, only LoRA adapters inside the LM are trained ([Figure 2](#figure-2)).

  ![Figure 2](figures/Framework_LoRA.png)

  <a id="figure-2"></a>**Figure 2.** LM adaptation setup. The visual front-end (vision encoder, i.e. the ViT, and projector, i.e. Qwen2.5-VL's 2×2 patch merger + MLP) and the language decoder (the LM) stay frozen; only the rank-8 LoRA adapters on `q_proj` and `v_proj` of all 36 decoder layers are trained.

- **<a id="rq-2-1-t1-analysis"></a><a id="t1-analysis"></a>Result & Analysis** (recomputed from `predictions.jsonl` via [Extra Analyses A1](extra_analyses.md#a1), [A2](extra_analyses.md#a2), [A6](extra_analyses.md#a6)) *(supports [F2](#f2))*:

  To see whether adapting the LM fixes each failure found in Section 1, [Figure 3](#figure-3) adds native + LoRA to the same four task views as [Figure 1](#figure-1).

  ![Figure 3](figures/task_scatter/step2_adapt_lm.png)

  <a id="figure-3"></a>**Figure 3.** Adapting the LM with LoRA on the native VLM, on the same four task views as [Figure 1](#figure-1). Native zero-shot is kept for comparison; axes and random baselines follow [Figure 1](#figure-1).

  - **LoRA on the LM removes the format bias in detection.** Relative to native zero-shot, Binary balanced accuracy rises by 56% and MCQ balanced accuracy by 19%<sup>[[4]](#fn-4)</sup>. Most of the Binary gain comes from normal recall, which grows 6.5-fold: zero-shot labels almost every image as defective, and LoRA teaches the LM to answer `good`. The cost is an 11% drop in defective recall.
  - **Identification improves but stays limited.** `type acc` rises by 70%, yet the adapted model still names the exact defect for fewer than half of the defective images ([Table A1](#table-a1) per object).
  - **MCQ Defect Classification overstates identification.** It rises by 53% and ends almost twice as high as `type acc`, because MMAD's 4-way question is an easier test of the same skill: it states that a defect exists and often offers options that cannot occur on the object, which the LM can rule out from the wording alone<sup>[[5]](#fn-5)</sup>.
- **Conclusion**: Adapting the LM alone recovers detection, so the zero-shot detection failure is largely a readout problem. Exact identification still lags, which leaves open whether the native visual tokens carry enough defect detail; [T2](#t2) tests this directly.

<a id="fn-4"></a><a id="fn-5"></a>
<details>
  <summary>[4–5]</summary>

  **[4]**

  Relative values are (LoRA − zero-shot) / zero-shot.

  - Balanced accuracy: Binary 0.557 → 0.870; MCQ 0.702 → 0.836.
  - Binary normal recall 0.133 → 0.867 (false positives 72 → 11); defective recall 0.982 → 0.872.
  - `type acc` 0.268 → 0.455 (n = 213); MCQ Defect Classification 0.567 → 0.865 (n = 215).

  Detailed metrics, including accuracy, precision and recall per class, macro-F1, class-averaged balanced accuracy and confusion counts, are in [Appendix A](#appendix-a): [Table A2](#table-a2) for detection and [Table A3](#table-a3) for identification.

  **[5]**

  Our classify prompt lists every label of the object, `good` included, and does not say that a defect is present. For a bottle the options are `good`, `broken_large`, `broken_small` and `contamination`, so every wrong option is a sibling defect of the same part.

  MMAD's Defect Classification question removes `good` and often fills the other options with defects from other objects. For `bottle/broken_large/000.png` it asks *"There is a defect in the object. What is the type of the defect?"* with the options *Foggy appearance*, *Color fading*, *Broken large* and *Scratched surface*. Only *Broken large* is a bottle defect in DS-MVTec, so the LM can pick it by excluding the other three from their wording, without having to tell `broken_large` from `broken_small` or `contamination`.
</details>

### <a id="t2"></a><a id="rq-2-1-t2"></a>T2. How much does the vision side matter?

T1 leaves open why `type acc` stalls at 0.455: either the native visual tokens simply lack fine-grained defect information, or the LM still fails to extract all information present in its own tokens. Unlike the LM, a frozen visual front-end can be checked without building a VLM: a linear probe on its output shows how much defect information can be read out at all, so the two front-ends can be compared directly.

- **Experiment**: closed-form ridge classification over the 86 `category/defect` classes (including the 15 `category/good` classes), with regularisation $\lambda$ selected on the validation split and no LM involved:
  - <a id="rq-2-1-t2-qwen-probe"></a><a id="t2-qwen-probe"></a>**Qwen2.5-VL probe** ([baseline_qwen25_vl_linear_probe](../configs/baseline_qwen25_vl_linear_probe.yaml)): the 256 post-projector tokens that the native LM receives for a 448×448 image, pooled by `mean + max`<sup>[[6]](#fn-6)</sup>.
  - **DINOv2 probe**: frozen DINOv2 ViT-B/14 at 224×224, pooled by `CLS + mean + max`<sup>[[6]](#fn-6)</sup>. DINOv2 is self-supervised and keeps local patch detail, and it is already used for semiconductor defect inspection<sup>[[7]](#fn-7)</sup>.

  To take the LM out of the comparison, both front-ends feed the same linear classifier ([Figure 4](#figure-4)).

  ![Figure 4](figures/Framework_CompareVision.png)

  <a id="figure-4"></a>**Figure 4.** Linear-probe comparison of two frozen visual front-ends. Each front-end encodes the same test image at its own resolution; the pooled features feed the same closed-form ridge classifier, which predicts one of the 86 `category/defect` labels. No language model is involved.

- **Result & Analysis** (source: `results/wave13_frozen_e5_summary/wave13_report.md` and `probe_predictions.jsonl`) *(supports [F5](#f5), [F10](#f10))*:

  If the probe on native tokens beats native + LoRA, the LM loses information that the tokens carry. If the DINOv2 probe beats the native probe, the native tokens carry less. [Table 1](#table-1) puts the three side by side.

  | system | Det. bal. acc | type acc | 86-way acc | 86-way macro-F1 | cross-object errors | trained on train split | front-end params | front-end GFLOPs |
  |---|---|---|---|---|---|---|---|---|
  | native zero-shot (448px) | 0.557 | 0.268 | 0.245 | 0.155 | 0 / 302* | no | 668.7M | 1,342.9 |
  | native + LM LoRA 5ep (448px) | 0.870 | 0.455 | 0.576 | 0.486 | 0 / 302* | yes (LM LoRA) | 668.7M | 1,342.9 |
  | Qwen2.5-VL tokens + ridge probe (448px) | 0.882 | 0.568 | 0.669 | 0.586 | 0 / 302† | yes (ridge) | 668.7M | 1,342.9 |
  | DINOv2 + ridge probe (224px) | **0.940** | **0.751** | **0.808** | **0.762** | **0 / 302**† | yes (ridge) | **86.6M** | **47.1** |

  <a id="table-1"></a>**Table 1.** Frozen-feature ridge probes vs. the native VLM on the same 302 test images. Front-end cost is per image<sup>[[8]](#fn-8)</sup>. Cross-object errors: \* the object category is given in the prompt, so none can occur; † measured, as the probe chooses among all 86 labels.

  - **Visual representation bottleneck**: frozen DINOv2 features at 224px beat Qwen2.5-VL's 448px post-projector tokens on every metric in [Table 1](#table-1), although the native front-end is 7.7× larger and costs 28.5× more GFLOPs per image. A possible reason is the training signal. The native ViT learns only through image-text objectives, where captions rarely name small texture defects, and its 2×2 patch merging pools neighbouring patches before the LM sees them. DINOv2 learns from images alone, by self-distillation with a masked-patch objective, which keeps local texture.
  - **Residual LM readout loss**: even on its own post-projector tokens, native + LoRA matches the ridge probe on binary detection (Binary accuracy, paired exact McNemar p = 1.00) but trails significantly on fine-grained identification (`type acc`: discordant pairs 34 vs. 58, p = 0.016; 86-way accuracy: p = 0.0078). The VLM is given the object category in its prompt while the ridge probe classifies across all 86 labels blindly, but neither probe makes a cross-object error, so this difference does not skew the comparison.
  - **To keep in mind**: pooling (`mean + max` vs. `CLS + mean + max`) and resolution (448px vs. 224px) are not yet matched between the two probes ([O8](#o8)); a T4 repeat of the Qwen probe gives 0.599 macro-F1.

- **Conclusion**: Most of the identification gap sits in the native visual tokens. A linear probe on frozen DINOv2 features names the defect far more often than one on the native tokens, at a fraction of the front-end cost. A smaller share is the LM readout, since native + LoRA still trails a probe on its own tokens for identification.

<a id="fn-6"></a><a id="fn-7"></a><a id="fn-8"></a>
<details>
  <summary>[6–8]</summary>

  **[6]**

  - Qwen2.5-VL probe: the native ViT has no CLS token, so only `mean + max` pooling is available.
  - DINOv2 probe: checkpoint `facebook/dinov2-with-registers-base` (ViT-B/14 with 4 register tokens). The probe is computed in-run on the exact same split; the standalone [baseline_dinov2_linear_probe](../configs/baseline_dinov2_linear_probe.yaml) gives 0.765 macro-F1.

  **[7]**

  T.-H. Lin, H.-J. Chen, Y.-C. Wei et al., "GenAI applications of vision-language models for semiconductor defect classification," in *Metrology, Inspection, and Process Control XXXIX*, Proc. SPIE 13426, pp. 88–102 (2025). [doi:10.1117/12.3064772](https://doi.org/10.1117/12.3064772)

  **[8]**

  Front-end cost counts the visual front-end only, at the resolution in each row: the native ViT + projector at 448×448 and the frozen DINOv2 `ViT-B/14` at 224×224. Pooling and the ridge classifier are negligible and not counted. With the 7.14M `q64` cross-attention resampler of Section 3, the DINOv2 front-end is 93.7M params and 48.5 GFLOPs at 224px, or 308.5 GFLOPs at 518px ([Table G1](#table-g1)).
</details>

### <a id="s2-contributions"></a>Summary

Both sides contribute to the failure, but not equally. Adapting the LM alone fixes detection, so the zero-shot detection failure is mainly a readout problem ([F2](#f2)). For identification, the native visual tokens are the larger bottleneck: a frozen DINOv2 front-end with a linear probe already outperforms the native front-end at a fraction of its cost ([F5](#f5)), while the LM still under-reads the native tokens by a smaller margin ([F10](#f10)). The next step therefore replaces the native visual front-end with frozen DINOv2 and a lightweight projector, connected to the same Qwen2.5-VL-3B LM ([Section 3](#s3)).

---

## <a id="s3"></a>3. How to Fix It for Seen Tasks? (Visual Front-End Alignment and Joint Adaptation)

Section 2 locates most of the identification gap in the native visual tokens: a linear probe on frozen DINOv2 features reads out far more defect detail. A probe, however, only outputs a class label. This section builds the VLM on that front-end, keeping the same Qwen2.5-VL-3B LM, and aims to adapt the visual embedding so that the LM can read the same detail out end-to-end, as labels, captions and answers to questions ([Section 3.1](#s3-1)). We tried two different projectors, first an MLP and then a cross-attention resampler, as well as how they are trained. [Section 3.1](#s3-1) reports the main result on all four task views, [Section 3.2](#s3-ablations) ablates the training stages, the Stage 1 objective and the projector form, and [Section 3.3](#swap-tracks) tests whether the swap indicator can also rank models. If the visual front-end can align with the LM embedding space, a defect-aware VLM can be built from an off-the-shelf encoder and an unchanged LM by training only the projector. Furthermore, because DINOv2 is pretrained without labels, this setup can later be extended by self-supervised fine-tuning on unlabeled factory images<sup>[[9]](#fn-9)</sup>.

<a id="fn-9"></a>
<details>
  <summary>[9]</summary>
  DINOv2 can continue its self-supervised training on unlabeled in-domain images before stitching, following NV-DINOv2 on fab images. The native VLM front-end learns from image-text pairs, so adapting it the same way would need captions for the new images. All runs here use the general-purpose checkpoint; in-domain continuation is left to [O15](#o15).
</details>

**Framework**: frozen DINOv2 (`ViT-B/14` with 4 registers, 86.6M params) → trainable *projector* → Qwen2.5-VL-3B language decoder (3,086M params), optionally adapted with the same rank-8 LoRA as in T1. Our primary projector is a single-layer **cross-attention resampler** (7.14M params at 64 queries): $Q$ learnable queries arranged on a 2D sin-cos anchor grid attend to the $N$ DINOv2 patch tokens (position codes added to queries and keys only), followed by a pre-norm FFN and output projection to the LM hidden size (`2048`), compressing any input resolution into $Q$ visual tokens. As the naive baseline we use a per-patch **2-layer MLP projector** (`mlp2`, 256 tokens at 224px), the standard connector of LLaVA-style VLMs, and a grid-preserving **2×2 pixel-shuffle + MLP projector** (64 tokens at 224px)<sup>[[10]](#fn-10)</sup>.

<a id="fn-10"></a>
<details>
  <summary>[10]</summary>
  Why the MLP is only the naive baseline: it maps each DINOv2 patch to one LM token on its own, so it neither pools nor compresses, and the token count grows with resolution (1,369 tokens at 518px). It works on the VL-3B decoder, whose input layer was pretrained on MLP-merged ViT patch tokens. Even on VL-3B, a one-stage MLP trails the two-stage cross-attention resampler on `type acc` (p = 0.011) while sending 4× as many tokens ([Section 3.2.3](#s3-6)). A two-stage MLP has not been run yet ([O21](#o21)), so the comparison does not yet separate the projector from the Stage 1 alignment.
</details>

![Figure 5](figures/Framework_Dino.png)

<a id="figure-5"></a>**Figure 5.** Two-stage stitching on a frozen DINOv2 front-end. (a) Stage 1 trains only the cross-attention resampler, aligning its mean-pooled output with the mean LM word embedding of the reference caption through InfoNCE; the 86-way CE head is optional ([Section 3.2.2](#s3-2)). (b) Stage 2 trains the resampler, and optionally the LM LoRA, with the answer NLL, keeping the Stage 1 losses as 0.1× anchors.

**Two-stage alignment recipe**:
- **Why single-stage LM training fails on cross-attention**: trained end-to-end with next-token LM loss alone, the cross-attention resampler suffers severe token collapse, mapping distinct images to nearly collinear representations (cross-image cosine 0.882, [Table 4](#table-4)).
- **Stage 1 (projector pre-alignment, 10 epochs, no LM forward pass)**: align the mean-pooled projected visual tokens to the mean frozen LM word embedding of the reference training caption via symmetric InfoNCE (weight 1.0), optionally paired with an 86-way cross-entropy auxiliary linear head on `category/defect` (weight 1.0, discarded after Stage 1).
- **Stage 2 (generative training, 5 epochs)**: standard teacher-forced LM answer NLL, retaining `0.1 × InfoNCE` and `0.1 × frozen Stage 1 CE head` as regularisation anchors (projector lr `5e-4`, optional LM LoRA lr `1e-4`). Among the projector and training combinations evaluated, two-stage cross-attention achieves the highest defect identification accuracy and transfers without modification to both the VLM's LM and a text-only LM ([Section 3.2.3](#s3-6), [Appendix E](#appendix-e)).

<a id="diag-swap"></a>**An additional check: does the LM actually use the image? (task-agnostic swap indicator)** Task scores need labels, and even with labels they cannot tell whether a VLM answers from the image or from language priors. We therefore add the **swap indicator**: each image is replaced with another one, and how much the answer changes shows how much the LM relies on the image. It does not depend on any task's scoring rule, so the same check applies to classify, MCQ and caption answers. Its main number is **swap ΔNLL**<sup>[[11]](#fn-11)</sup> (near 0 = the LM ignores the image). The version used here still needs labels: the partner image is a same-object image of a different defect class (`different_label`), and the answer scored is the reference answer. A label-free variant (`random_label_free`) swaps with a random image and scores the model's own greedy answer; it is evaluated for the native runs and pending for the stitch runs (⏳, [O11](#o11)). The companion **cross-image cosine**<sup>[[12]](#fn-12)</sup> needs no labels (near 1 = different images map to nearly the same tokens, i.e. projector collapse).

<a id="fn-11"></a><a id="fn-12"></a>
<details>
  <summary>[11–12]</summary>

  **[11]**

  `swap ΔNLL`: under teacher forcing, the increase in the NLL of the reference answer when the true image is replaced by another test image of the same object with a different defect label (`different_label`), averaged over the 503 task samples of a fixed 96-image test subset (`seed = 0`; `src/engine/diagnostics.py`). In `random_label_free` mode the partner image is drawn at random, and the answer scored is the model's own argmax letter or greedy caption on the true image.

  An LM that cannot use the image should score 0. A sanity run with shuffled image-answer pairs gives −0.002, as expected ([Appendix C2](#appendix-c2)).

  **[12]**

  `cross-image cosine`: the mean pairwise cosine similarity of mean-pooled visual tokens across the same 96 test images, after the projector (`src/engine/diagnostics.py`). Raw frozen DINOv2 tokens give 0.274; values near 1.0 mean that different images map to nearly the same tokens.
</details>

### <a id="s3-1"></a><a id="s3-4"></a>3.1 Main result: swap the front-end, keep the LM

- **Experiment**: compare native zero-shot and native LoRA (448px) against three 5-epoch two-stage DINOv2 runs sharing the exact same Qwen2.5-VL-3B LM: [stitch_dinov2_resampler_2stage_vl3b](../configs/stitch_dinov2_resampler_2stage_vl3b.yaml) (224px, frozen LM, `epochs5`), [stitch_dinov2_resampler_2stage_lora_vl3b](../configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml) (224px, + LoRA) and [stitch_dinov2_resampler_hires518_2stage_lora_vl3b](../configs/stitch_dinov2_resampler_hires518_2stage_lora_vl3b.yaml) (518px, DINOv2's native pretraining resolution yielding 1,369 patches compressed into 64 tokens, + LoRA).
- **Result & Analysis** (sources: `results/wave13_frozen_e5_summary/wave13_report.md`, `reasoning_report.md`, Wave 14 manifests and `results/w14l4_final_evals/native_swap_{zero,lora_e5}.json`) *(supports [F5](#f5), [F6](#f6), [F11](#f11))*:

  We first check whether the probe gains of Section 2 carry over to the full VLM on every task view ([Figure 6](#figure-6)).

  ![Figure 6](figures/task_scatter/step3_swap_vision.png)

  <a id="figure-6"></a>**Figure 6.** Swapping the vision front-end for DINOv2 + projector with the same Qwen2.5-VL-3B LM (224px frozen LM, 224px + LoRA and 518px + LoRA), on the same four task views as [Figure 1](#figure-1). Native zero-shot and native + LoRA are kept for comparison; hollow markers denote a frozen LM and the star denotes 518px.

  - **Overview.** On presence, type and appearance, all three DINOv2 runs sit above and to the right of both native points. On location they write better captions but answer the MCQ less accurately than native + LoRA, which [Table 3](#table-3) breaks down.

  The scatter shows the direction but not the size of each gain, nor whether the LM actually uses the image. [Table 2](#table-2) adds the metrics, the swap indicator and the front-end cost.

  | front-end | LM | Det. bal. acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos<sup>[[12]](#fn-12)</sup> | swap ΔNLL<sup>[[11]](#fn-11)</sup> | label-free swap ΔNLL | front-end params | front-end GFLOPs |
  |---|---|---|---|---|---|---|---|---|---|---|
  | native, 448px (zero-shot) | frozen | 0.557 | 0.268 | 0.567 | 0.155 | ⏳ | 0.069 | 0.230 | 668.7M | 1,342.9 |
  | native, 448px | LoRA | 0.870 | 0.455 | 0.865 | 0.486 | ⏳ | 0.362 | 0.490 | 668.7M | 1,342.9 |
  | DINOv2 + projector, 224px (64 tok) | frozen | 0.966 | 0.737 | 0.935 | 0.727 | 0.527 | 1.601 | ⏳ | 93.7M | 48.5 |
  | DINOv2 + projector, 224px (64 tok) | LoRA | 0.933 | 0.695 | 0.949 | 0.705 | 0.134 | 1.362 | ⏳ | 93.7M | 48.5 |
  | DINOv2 + projector, **518px** (64 tok) | LoRA | **0.978** | **0.770** | **0.963** | **0.776** | 0.134 | 1.389 | ⏳ | 93.7M | 308.5 |

  <a id="table-2"></a>**Table 2.** Same Qwen2.5-VL-3B LM behind each visual front-end (302 test images). Every row except native zero-shot is trained for 5 epochs. Front-end cost is per image at the listed resolution; every row shares the same 3,086M LM (LoRA merged at inference)<sup>[[8]](#fn-8)</sup>.

  - **Replacing the visual front-end unlocks fine-grained identification.** With the LM held fixed, `type acc` rises by 53\~69% over native + LoRA across the three DINOv2 runs (all p < 1e-7<sup>[[13]](#fn-13)</sup>), and swap ΔNLL rises by 276\~342%, so the LM now relies on the image. The 518px run gives the largest gain (+69% `type acc`).

  - **After Stage 1 alignment, LM LoRA adds no identification gain.** Relative to the frozen-LM run, adding LoRA leaves `type acc` and every MCQ type statistically unchanged, and lowers 86-way accuracy by 6% (p = 0.034) and binary accuracy by 3% (p = 0.039)<sup>[[13]](#fn-13)</sup>. It does lower validation NLL by 12% and cross-image cosine by 75%, so a better NLL here does not mean better identification. An earlier apparent gain from LoRA ([Table B1](#table-b1)) compared 2 epochs against 5. Adapting the front-end alone already beats adapting the LM alone by 62% in `type acc`.

  While [Figure 6](#figure-6) shows one keyword metric per reasoning view, [Table 3](#table-3) further considers caption quality and MCQ accuracy by question type to find where the native model still leads.

  | run | BLEU-4 | ROUGE-L | location R / P | morphology R / P | MCQ Anomaly | MCQ Classification | MCQ Localization | MCQ Description |
  |---|---|---|---|---|---|---|---|---|
  | native zero-shot (448px) | 0.007 | 0.154 | 0.016 / 0.043 | 0.075 / 0.081 | 0.758 | 0.567 | 0.712 | 0.733 |
  | native + LoRA 5ep (448px) | 0.380 | 0.620 | 0.510 / 0.625 | 0.638 / 0.586 | 0.887 | 0.865 | **0.920** | 0.908 |
  | stitch 224px, frozen LM (64 tok) | 0.519 | 0.754 | 0.614 / 0.665 | 0.784 / **0.861** | 0.960 | 0.935 | 0.840 | 0.922 |
  | stitch 224px + LoRA (64 tok) | 0.548 | 0.752 | 0.623 / 0.667 | 0.793 / 0.820 | 0.950 | 0.949 | 0.854 | 0.931 |
  | stitch 224px + LoRA (**36 tok**) | 0.544 | 0.770 | 0.621 / – | 0.793 / – | 0.960 | **0.972** | 0.858 | 0.935 |
  | stitch 224px + LoRA (**144 tok**) | **0.559** | **0.772** | 0.595 / – | **0.803** / – | 0.967 | 0.926 | 0.868 | **0.945** |
  | stitch 518px + LoRA (64 tok) | 0.538 | 0.769 | **0.651 / 0.675** | 0.737 / 0.826 | **0.974** | 0.963 | 0.858 | 0.931 |
  | stitch 224px, InfoNCE-only (64 tok) | 0.538 | 0.760 | 0.634 / 0.679 | 0.808 / 0.827 | 0.967 | 0.949 | 0.840 | 0.940 |

  <a id="table-3"></a>**Table 3.** Caption generation quality and MCQ accuracy by question type (same VL-3B LM). The last three rows are ablation runs from [Section 3.2](#s3-ablations). Constant-letter blind floors for the 4-way MCQs: Anomaly Detection 0.503 (constant-text floor 0.725), Classification 0.256 (text 0.074), Localization 0.307 (text 0.042), Description 0.263 (text 0.009).

  - **Captions improve, but the LM fails to read the spatial coordinates.** Every aligned DINOv2 run beats native + LoRA on caption ROUGE-L, morphology recall and caption location recall ([Table 3](#table-3)), yet trails it on MCQ Defect Localization by 7\~9%. While this looks like DINOv2 + projector losing the defect position, more or fewer queries do not close the gap ([Section 3.2.3](#s3-6)), and [Appendix F](#appendix-f) shows that a linear probe can still read the defect position out of the projector output. So it is the LM that cannot read the position. In the stitched model the visual tokens enter the LM as a flat 1D sequence with plain 1D RoPE, whereas native Qwen2.5-VL gives each visual token a 2D position through M-RoPE and is pretrained on spatial grounding. Stage 1 InfoNCE also matches one global mean vector to the caption, so nothing teaches the LM which token covers which region ([F11](#f11)).

  To check whether the VLM reads out as much as its own features allow, [Figure 7](#figure-7) sets the macro-F1 and caption ROUGE-L of each front-end against a linear probe and nearest-neighbour caption retrieval on the same features.

  ![Figure 7](figures/wave14_same_lm_comparison.png)

  <a id="figure-7"></a>**Figure 7.** 86-way classify macro-F1 and caption ROUGE-L across visual front-ends sharing the Qwen2.5-VL-3B LM (updated with the 5-epoch frozen-LM and 36-token Wave 14 runs; hatched probe ROUGE-L bars denote nearest-neighbour caption retrieval).

  - **Closing the LM readout gap.** Native + LoRA reads 20% less `type acc` out of its own tokens than a linear probe does (p = 0.016, [T2](#t2)). The aligned DINOv2 VLM shows no such loss: it is within 2% of its probe at 224px (p = 0.78) and 4% above it at 518px (p = 0.46)<sup>[[13]](#fn-13)</sup>.

- **Conclusion**: with the LM unchanged, swapping the visual front-end for DINOv2 + projector lifts identification and caption quality well beyond native + LoRA, at a small fraction of the front-end cost. Once the projector is aligned, LM LoRA brings no further gain at 224px. MCQ Defect Localization is the one view where the native model still leads.

<a id="fn-13"></a>
<details>
  <summary>[13]</summary>
  Relative values are (A − B) / B, with B the reference run named in the text.

  - Paired exact McNemar tests of each DINOv2 run against native + LoRA on the same test items (86-way classify, n = 302 / anomaly binary, n = 302 / `type acc`, n = 213 / all MCQ, n = 946):
    - 224px, frozen LM: p = 2.1e-13 / 4.2e-7 / 1.4e-11 / 0.047
    - 224px + LoRA: p = 6.9e-8 / 0.0019 / 7.3e-8 / 0.013
    - 518px + LoRA: p = 4.7e-14 / 7.8e-7 / 7.9e-12 / 3.1e-4

  - Frozen LM → + LoRA (224px): `type acc` 0.737 → 0.695 (discordant 21 / 12, p = 0.163); every MCQ type p ≥ 0.51; 86-way accuracy 0.805 → 0.758; Binary accuracy 0.967 → 0.940 (discordant 10 / 2, uncorrected p = 0.039); val NLL 0.538 → 0.476; cross-image cosine 0.527 → 0.134; swap ΔNLL 1.601 → 1.362.
  - VLM vs. linear probe on the same features, `type acc`: native + LoRA 0.455 vs. Qwen probe 0.568; DINOv2 224px frozen LM 0.737 vs. 224px probe 0.751 (discordant 25 / 28); DINOv2 518px + LoRA 0.770 vs. 518px in-run probe 0.742 (discordant 26 / 20). The 518px 86-way probe makes 8 / 302 cross-object errors, whereas the VLM prompt names the object.
</details>

### <a id="s3-ablations"></a>3.2 Ablations

Each ablation changes one part of the recipe in [Figure 5](#figure-5) and keeps the rest (VL-3B LM, 224px, 5 epochs, L4 / `bf16`, `seed = 0`, commit `8a74a1a`; [Extra Analyses A8](extra_analyses.md#a8), [A9](extra_analyses.md#a9)).

#### <a id="s3-3"></a><a id="t2b-lora"></a><a id="rq-2-1-t3"></a>3.2.1 One-stage vs. two-stage training

To see which part of the recipe is needed, [Table 4](#table-4) builds it up one step at a time, from one-stage projectors to two-stage cross-attention.

  | projector | stages | LM | visual tokens | Det. bal. acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos<sup>[[12]](#fn-12)</sup> | swap ΔNLL<sup>[[11]](#fn-11)</sup> | best val NLL<sup>[N2](#n2)</sup> |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 2-layer MLP (`mlp2`) | one | frozen | 256 | 0.953 | 0.653 | 0.940 | 0.665 | 0.886 | 1.082 | 0.461 |
  | cross-attention | one | frozen | 64 | 0.904 | 0.310 | 0.856 | 0.368 | 0.882 | 0.458 | 0.625 |
  | cross-attention | one | LoRA | 64 | 0.633 | 0.113 | 0.800 | 0.170 | 0.591 | 0.007 | 0.624 |
  | cross-attention | **two** | **frozen** | 64 | **0.966** | **0.737** | 0.935 | **0.727** | 0.527 | **1.601** | 0.538 |
  | cross-attention (ref., [Table 2](#table-2)) | two | LoRA | 64 | 0.933 | 0.695 | **0.949** | 0.705 | **0.134** | 1.362 | **0.476** |

  <a id="table-4"></a>**Table 4.** Projector and alignment build-up on the VL-3B LM (224px).

- **Result & Analysis** *(supports [F4](#f4), [F6](#f6))*:
  - **A plain MLP works, but trails two-stage cross-attention.** On the VL-3B decoder, whose input layer was pretrained to consume MLP-merged ViT patch tokens, a one-stage 2-layer MLP projector already works, but its `type acc` is 11% below the two-stage frozen-LM cross-attention projector (p = 0.011) while it sends 4× as many tokens<sup>[[14]](#fn-14)</sup>.
  - **One-stage cross-attention collapses.** Trained with the LM loss alone, the resampler maps different images to nearly the same tokens: cross-image cosine is 67% higher than with Stage 1. Adding Stage 1 alignment raises `type acc` by 138% with the LM frozen<sup>[[14]](#fn-14)</sup>.
  - **Before alignment, LM LoRA actively blinds the model.** On the one-stage unaligned cross-attention projector, adding LM LoRA leaves validation NLL unchanged (−0.2%) while swap ΔNLL drops by 98% and `type acc` by 64%, to 33% below the random baseline ([Table 4](#table-4)).<sup>[[14]](#fn-14)</sup> When visual tokens are initially unaligned, LoRA gives the LM enough capacity to minimise NLL via text priors alone, starving the projector of gradients. Lower validation NLL is therefore not evidence of better visual grounding.

#### <a id="s3-2"></a>3.2.2 Stage 1 objective: contrastive text alignment vs. class-label supervision

Does two-stage alignment work because InfoNCE pulls visual tokens into the LM's word-embedding geometry, or simply because Stage 1 includes an 86-way supervised classification head?

- **Experiment**: repeat the 224px LoRA 5-epoch stitch run retaining only one Stage 1 loss (and its corresponding 0.1× Stage 2 anchor): `stage1_infonce_only` (`cls_weight = 0`) versus `stage1_ce_only` (`contrastive_weight = 0`).
- **Result & Analysis** *(supports [F8](#f8))*:

  Stage 1 has two losses, so [Table 5](#table-5) trains with each one alone to find which carries the gain.

  | Stage 1 objective | Det. bal. acc | Binary acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos<sup>[[12]](#fn-12)</sup> | swap ΔNLL<sup>[[11]](#fn-11)</sup> | best val NLL<sup>[N2](#n2)</sup> |
  |---|---|---|---|---|---|---|---|---|
  | InfoNCE + 86-way CE | 0.933 | 0.940 | 0.695 | 0.949 | 0.705 | 0.134 | 1.362 | 0.476 |
  | **InfoNCE only** | **0.964** | **0.970** | 0.690 | 0.949 | 0.694 | 0.161 | 1.401 | **0.424** |
  | 86-way CE only | 0.893 | 0.904 | 0.615 | 0.940 | 0.614 | 0.422 | 0.718 | 0.620 |

  <a id="table-5"></a>**Table 5.** Stage 1 objective ablation (224px, 64 tokens, VL-3B + LoRA, 5 epochs).

  - **Embedding-space alignment drives the gain, not the class-label head.** Relative to the full recipe, dropping the 86-way CE head leaves identification unchanged (`type acc` −0.7%, p = 1.00; MCQ Classification ±0%, p = 1.00), raises Binary accuracy by 3% (uncorrected p = 0.012) and lowers validation NLL by 11%<sup>[[14]](#fn-14)</sup>.
  - Conversely, training Stage 1 with the 86-way CE head alone lowers `type acc` by 12% (p = 0.036) and MCQ Localization by 9% (p = 0.009), triples cross-image cosine (+215%), halves swap ΔNLL (−47%) and makes validation NLL rise by 34% at epoch 2 instead of falling ([Figure B1](#figure-b1))<sup>[[14]](#fn-14)</sup>. Linear separability in an arbitrary hyperplane is insufficient; the tokens must land near the frozen LM's lexical embeddings before generative fine-tuning begins.
  - **To keep in mind**: Stage 1 InfoNCE still relies on domain reference captions rather than raw unlabeled images, and both Stage 1 losses operate on **mean-pooled** visual vectors, an architectural detail that directly affects spatial localization ([Section 3.1](#s3-4)). A step-matched single-stage control without Stage 1 remains open ([O6](#o6)).

#### <a id="s3-6"></a>3.2.3 Token budget and grid-preserving projector

[Section 3.1](#s3-1) left open whether 64 tokens limit localization. [Table 6](#table-6) varies the number of queries and replaces cross-attention with a grid-preserving pixel-shuffle projector.

  | projector | visual tokens | MCQ Localization | caption location recall |
  |---|---|---|---|
  | native + LoRA (reference) | 256 | **0.920** | 0.510 |
  | cross-attention, 6×6 (`q36`) | 36 | 0.858 | 0.621 |
  | cross-attention, 8×8 (`q64`) | 64 | 0.854 | **0.623** |
  | cross-attention, 12×12 (`q144`) | 144 | 0.868 | 0.595 |
  | 2×2 pixel-shuffle + MLP | 64 | 0.788 | 0.581 |

  <a id="table-6"></a>**Table 6.** Localization against token budget and projector form (DINOv2 rows: two-stage + LoRA, VL-3B, 224px, 5 epochs). Only the localization metrics are listed, with native + LoRA as reference; the full table is [Table F2](#table-f2).

- **Result & Analysis** *(supports [F11](#f11))*:
  - **Token count does not limit localization.** Across 36, 64 and 144 queries, MCQ Localization varies by less than 2% (sd 0.007) and stays 6\~7% below native + LoRA. More queries do not raise caption location recall either. Keeping the patch grid with pixel-shuffle lowers MCQ Localization by 8% against `q64`. The gap is therefore not caused by compression, which points back to the LM reading positions ([Section 3.1](#s3-1), [O24](#o24)). The other metrics stay close across query counts, except `type acc`, where 36 queries score 9% above 64 (p = 0.035)<sup>[[14]](#fn-14)</sup>.

<a id="fn-14"></a>
<details>
  <summary>[14]</summary>
  Relative values are (A − B) / B, with B the reference run named in the text.

  - One-stage MLP vs. two-stage frozen-LM cross-attention: `type acc` 0.653 vs. 0.737 (discordant 14 / 32, p = 0.011); vs. two-stage + LoRA 0.695 (p = 0.25); 256 vs. 64 tokens; MLP swap ΔNLL 1.082.
  - One-stage vs. two-stage cross-attention, frozen LM: cross-image cosine 0.882 vs. 0.527; `type acc` 0.310 vs. 0.737.
  - One-stage cross-attention, frozen LM → + LoRA: val NLL 0.625 → 0.624; swap ΔNLL 0.458 → 0.007; `type acc` 0.310 → 0.113 (random baseline 0.169).
  - InfoNCE-only vs. full Stage 1: `type acc` 0.690 vs. 0.695 (discordant 20 / 21); MCQ Classification 0.949 vs. 0.949; Binary accuracy 0.970 vs. 0.940 (discordant 10 / 1); val NLL 0.424 vs. 0.476.
  - CE-only vs. full Stage 1: `type acc` 0.615 vs. 0.695 (discordant 21 / 38); MCQ Localization 0.778 vs. 0.854; cross-image cosine 0.422 vs. 0.134; swap ΔNLL 0.718 vs. 1.362; val NLL 0.946 at epoch 1 → 1.269 at epoch 2.
  - `q36` vs. `q64`: `type acc` 0.756 vs. 0.695 (discordant 23 / 10); vs. 224px frozen LM 0.737; vs. 518px 0.770. Pixel-shuffle + MLP: 0.535.
</details>

### <a id="swap-tracks"></a><a id="t2b-swap-tracks"></a>3.3 The swap indicator as a check for an LM that ignores the image (not a fine-grained model selector)

To see whether the swap indicator can also rank models, [Figure 8](#figure-8) plots `type acc` against swap ΔNLL for every 5-epoch VL-3B run.

  ![Figure 8](figures/wave14_swap_blinding_gate.png)

  <a id="figure-8"></a>**Figure 8.** Defect-type accuracy (`type acc`) versus image sensitivity (`swap ΔNLL`) across all 11 5-epoch VL-3B stitch configurations and the 2 native VL-3B baselines (96-image diagnostic subset).

Across the 11 VL-3B 5-epoch stitch runs, `swap ΔNLL` correlates strongly with both `type acc` and 86-way macro-F1 (Spearman $\rho = 0.855$). However, [Figure 8](#figure-8) reveals two distinct regimes that bound how this metric should be used in practice:
1. **Collapse / blinding regime (`swap ΔNLL < 0.5`)**: reliably flags runs where the LM ignores the visual prefix, catching unaligned LoRA blinding (`0.007` → `type acc` 0.113) and single-stage cross-attention collapse (`0.458` → 0.310), even when validation NLL looks normal (0.624).
2. **Aligned saturation plateau (`swap ΔNLL ≥ 1.35`)**: once Stage 1 InfoNCE establishes visual grounding, higher `swap ΔNLL` **no longer predicts higher accuracy**. For instance, 224px frozen-LM has the highest `swap ΔNLL` (1.601, `type acc` 0.737) and InfoNCE-only reaches 1.401 (`type acc` 0.690), whereas 518px + LoRA achieves the highest `type acc` (0.770, macro-F1 0.776) at `swap ΔNLL = 1.389`. In addition, the label-free variant (`random_label_free`) scores 0.230 even on the near-blind zero-shot native model because free-text caption tokens shift under random image swaps (`free_text ΔNLL = 0.597`).

**Practical role**: the swap indicator should be used as a **fast, training-free check** (e.g., to detect modality collapse after projector training or post-training INT4 quantization, [O16](#o16)), rather than as a fine-grained ranking criterion among already-aligned front-ends ([O11](#o11)).

---

## <a id="s4"></a><a id="rq-3-1"></a>4. Where Does the Fine-Tuned System Still Fail? (Unseen Defects and System Mitigation)

In real production lines, new defect modes appear after deployment without labelled examples. To stress-test open-set generalisation, we hold out **14 structural defect types** (seed-0 draw; protocol in `docs/wave6_unseen_protocol.md`) from training and validation, evaluating on 83 normal, 174 seen-defect and 256 unseen-defect test images. A second split holds out all **6 logical anomaly types** (85 unseen test images, such as misplaced components or swapped cables).

The stitched VLM learns its notion of "defective" only from seen defect classes, so it may call an unseen defect `good`. To see whether that happens, and whether a signal outside the LM catches what the VLM misses, we compared five anomaly detectors on the same frozen DINOv2 embeddings: the DINOv2-stitched VLM, a linear probe on the pooled DINOv2 features that bypasses the LM, a patch-level nearest-neighbour (kNN) detector on the DINOv2 patches that needs no defect labels at all, and two cascades that flag an image when either of their parts does (stitched VLM or kNN, stitched VLM or probe)<sup>[[15]](#fn-15)</sup>. All results are reported using the main setup (518px DINOv2 + two-stage cross-attention + Qwen2.5-VL-3B LM, 5 epochs, L4 / `bf16`), retrained from scratch for each hold-out with the held-out types removed from training and validation: frozen LM and + LoRA on the structural hold-out, + LoRA on the logical hold-out, and a 3-shot reference run that adds three labelled images per held-out type.

<a id="fn-15"></a>
<details>
  <summary>[15]</summary>
  How each detector scores an image (`src/engine/unseen_eval.py`):

  - **Stitched VLM**: one minus the probability that the VLM gives to `good` when it answers the classify question.
  - **Probe** (DINOv2 ridge probe): the probe's score for the most likely seen defect of the same object, minus its score for `good`. The LM is not used.
  - **kNN** (patch-level): every patch of the image and of the normal training images of the same object is encoded by the run's frozen DINOv2. Each image patch is matched to its nearest normal patch by Euclidean distance in this DINOv2 feature space, and the image score is the largest of these distances. Neither defect labels nor the LM are used.
  - **Cascades** (VLM or kNN, VLM or probe): an image is flagged when either of the two detectors flags it.

  Each threshold is set so that 10% of the validation normal images are flagged, and is then applied once to the test set.
</details>

### <a id="s4-1"></a><a id="u1"></a>4.1 Detecting unseen defects

A defect type never seen in training should still be flagged as abnormal. This subsection asks whether the DINOv2 embeddings can detect unseen defects, whichever way they are read out.

- **Experiment**: every detector scores each test image. Its threshold is set on the validation normal images only, so that 10% of them are flagged, and is then applied once to the test set. An unseen defect counts as missed when its score stays at or below the threshold. We report the misses, the false-alarm rate on normal test images at the same threshold, and the threshold-free AUROC between normal and defective test images. Detectors are compared on the same unseen defects with paired exact McNemar tests.
- **Result & Analysis** (sources: `unseen_report.json` of each run and `results/wave14_summary/unseen_failure_summary.md`) *(supports [F7](#f7))*:

  [Table 7](#table-7) reveals how many unseen defects each detector misses at a fixed false-alarm rate on normal parts.

  | run | VLM miss (test FPR) | probe miss (test FPR) | kNN miss (test FPR) | VLM-or-probe miss / FPR | VLM AUROC | probe AUROC |
  |---|---|---|---|---|---|---|
  | **VL-3B (5ep)** frozen LM | **10 / 256 (3.9%)** (0.13) | 12 / 256 (4.7%) (0.02) | 29 / 256 (11.3%) (0.11) | 3 / 256 / 0.14 | 0.971 | **0.986** |
  | **VL-3B (5ep)** + LoRA | 14 / 256 (5.5%) (0.19) | **12 / 256 (4.7%)** (0.02) | 29 / 256 (11.3%) (0.11) | 4 / 256 / 0.22 | 0.965 | **0.986** |
  | **VL-3B (5ep)** logical + LoRA | 17 / 85 (20.0%) (0.14) | **8 / 85 (9.4%)** (0.10) | 18 / 85 (21.2%) (0.11) | 5 / 85 / 0.20 | 0.886 | **0.965** |
  | **VL-3B (5ep)** ref: 3-shot + LoRA | 6 / 214 (2.8%) (0.11) | **1 / 214 (0.5%)** (0.07) | 26 / 214 (12.1%) (0.11) | 0 / 214 / 0.16 | 0.985 | **0.992** |

  <a id="table-7"></a>**Table 7.** Catching unseen defects at the 10% validation-FPR threshold (VLM = DINOv2-stitched VLM; all detectors in a row share the run's frozen DINOv2), plus threshold-free AUROC against normal test images (`n = 83`).

  - **The VLM catches unseen structural defects as well as the DINOv2 probe.** On the 256 unseen structural defects, the frozen-LM and LoRA VL-3B runs are statistically tied with each other (p = 0.42) and with the ridge probe (p = 0.80 and 0.81), and miss 66% and 52% fewer defects than unsupervised patch kNN (p = 0.0019 and 0.028). The probe is better calibrated, though: at the same validation threshold, the VLM's false-alarm rate on normal test images is 5.5\~8× the probe's<sup>[[16]](#fn-16)</sup>.
  - **Logical anomalies are the real detection blind spot.** With the 6 logical anomaly classes held out, `VL-3B + LoRA` misses 2.1× as many as the ridge probe (p = 0.035) and calls 36.5% of them `good`; `cable/cable_swap` (12 / 12) and `transistor/misplaced` (9 / 10) are almost always called `good`, and non-center direction F1 drops to 0.14<sup>[[16]](#fn-16)</sup>. Locally valid textures in an invalid global layout defeat both local patch kNN and the aligned VLM.

- **Conclusion**: the aligned VLM flags unseen structural defects as reliably as the DINOv2 probe, though its threshold is less well calibrated on normal parts. Logical anomalies are its blind spot: it misses twice as many as the probe.

### <a id="s4-2"></a><a id="u2"></a>4.2 Identifying unseen defects

Flagging an unseen defect is not enough for inspection. This subsection asks whether the stitched VLM can also identify it: name it, describe it, and follow a defect name given in the prompt.

- **Experiment**: three readouts on the same hold-out runs.
  - **Naming**: the classify question lists only the seen labels of the object plus `good`, so an unseen defect cannot be named exactly. We record which seen label it receives.
  - **Description**: on the unseen defects caught by the VLM-or-kNN cascade, the VLM caption is scored against the reference caption on morphology keywords and on location directions<sup>[[17]](#fn-17)</sup>. The baseline copies the caption of the most similar training image in DINOv2 feature space.
  - **Prompted verification**: for each of 13 held-out structural types *C* (`pill/combined` excluded: only 2 normal training images; 39 episodes over reference draws), the model is asked *"Does this image show the defect C?"*. Positives are test images of *C*, easy negatives are normal images of the same object, and hard negatives are seen defects of the same object. The score is how much more likely the model answers Yes than No, and the threshold is set on validation normal images. The one-shot arms also see one positive and one normal reference image, and the DINOv2 arm compares the image with those references without any LM (`results/w14l4_final_evals/promptable_oneshot_vl3b.json`).
- **Result & Analysis** *(supports [F7](#f7))*:
  - **Closed-set sibling forcing.** The novel defect name is not among the classify options, so exact naming of unseen types is 0%. The VLM maps an unseen defect onto a visually similar seen defect of the same part, e.g. `bottle/broken_small → broken_large` (73% frozen, 100% LoRA), `hazelnut/crack → cut` (72% / 89%) and `capsule/scratch → faulty_imprint` (43% / 78%). About 10% of unseen structural defects escape as `good` (9.8% frozen, 10.5% LoRA), mostly subtle deformations such as `transistor/bent_lead` (70% / 40%).

  It cannot name an unseen defect, but it may still describe one. [Table 8](#table-8) checks whether the VLM describes the caught unseen defects better than copying the nearest training caption.

  | run | morphology recall (VLM / kNN) | morphology precision (VLM / kNN) | location 5-dir F1 (VLM / kNN / best const) | location **non-center 4-dir F1** (VLM / kNN / best const) |
  |---|---|---|---|---|
  | **VL-3B (5ep)** frozen LM | **0.46** / 0.41 | **0.65** / 0.64 | 0.28 / 0.25 / 0.35 | **0.35** / 0.29 / 0.30 |
  | **VL-3B (5ep)** + LoRA | **0.60** / 0.41 | **0.71** / 0.64 | 0.33 / 0.25 / 0.35 | **0.39** / 0.29 / 0.30 |
  | **VL-3B (5ep)** logical + LoRA | **0.53** / 0.46 | **0.72** / 0.64 | 0.13 / 0.10 / 0.32 | 0.14 / 0.13 / 0.14 |
  | **VL-3B (5ep)** ref: 3-shot + LoRA | **0.84** / 0.72 | **0.88** / 0.82 | 0.30 / 0.27 / 0.35 | **0.37** / 0.32 / 0.30 |

  <a id="table-8"></a>**Table 8.** Describing unseen defects caught by the VLM-or-kNN cascade: VLM generated caption vs. copying the nearest training caption (kNN)<sup>[[17]](#fn-17)</sup>. `non-center 4-dir F1` excludes `center` so a constant `"center"` guess scores 0.00; *best const* is the highest possible score of any fixed image-blind direction set on the same images (`0.35` for 5-dir by predicting all directions; `0.30` for non-center; `0.32 / 0.14` on logical).

  - **Local visual descriptions transfer across defect classes.** On unseen structural defects, `VL-3B + LoRA` beats nearest-neighbour caption retrieval by 46% in morphology recall, 11% in morphology precision and 37% in non-center direction F1, and its direction F1 is 32% above the best image-blind constant answer<sup>[[16]](#fn-16)</sup>. Cracks, scratches and stains recur across objects, so the aligned LM describes what an unseen structural anomaly looks like and roughly where it sits, even without its class name.

  Naming the new defect in the prompt is the cheapest fix. [Table 9](#table-9) tests whether the VLM follows that name.

  | verification arm | AUROC vs. normal | AUROC vs. hard neg. (seen defects) | recall @ 10% val FPR | FPR on normal | **FPR on hard neg.** | wrong-cond. flip rate |
  |---|---|---|---|---|---|---|
  | native VL-3B, zero-shot (prompt only) | 0.873 | 0.635 | 0.340 | 0.074 | 0.250 | 0.409 |
  | native VL-3B, one-shot (prompt + pos/norm refs) | 0.859 | **0.704** | 0.640 | 0.100 | 0.310 | **0.853** |
  | **stitch VL-3B + LoRA, zero-shot** | **0.963** | 0.608 | **0.907** | 0.121 | **0.874** | 0.392 |
  | DINOv2 prototype, one-shot (no LM) | 0.886 | 0.681 | 0.717 | 0.124 | 0.463 | – |

  <a id="table-9"></a>**Table 9.** Prompted and one-shot verification of a named unseen defect type $C$ (thresholds calibrated at 10% validation-normal FPR, pooled; *wrong-cond. flip* = share of originally positive answers that flip to No when $C$ is replaced by a wrong defect name).

  - **The fine-tuned VLM ignores the condition name.** `stitch VL-3B + LoRA` separates defects from normal parts well, but **fires on 87.4% of seen hard-negative defects of the same object**. Fine-tuning turns the Yes / No query into a generic anomaly detector that answers *"Yes"* whenever any defect is visible. One positive and one normal reference image for native VL-3B, or a training-free DINOv2 prototype, lower the hard-negative false-alarm rate by 65% and 47%, though telling sibling defects apart stays noisy (AUROC 0.68\~0.70)<sup>[[16]](#fn-16)</sup>.

- **Conclusion**: the VLM cannot name an unseen defect and does not read a defect name given in the prompt, but it still describes what the defect looks like and roughly where it sits.

<a id="fn-17"></a>
<details>
  <summary>[17]</summary>
  - Morphology recall / precision: the share of morphology keywords (fixed vocabulary of defect shapes) in the reference caption that the generated caption also contains, and the share of the generated keywords that appear in the reference (`scripts/unseen_failure_summary.py`).
  - Location directions: the ground-truth mask centroid and each location word in the caption are mapped to directions among top, bottom, left, right and center on a 3×3 grid; a corner cell counts as two edge directions, and center is the middle cell only. `5-dir F1` averages F1 over the five directions; always predicting all five gives at most 0.35. `non-center 4-dir F1` averages over the four edge directions, so always answering center scores 0; the best constant answer scores 0.30.
</details>

### <a id="s4-3"></a>4.3 System-level mitigation

Because no single component solves open-set naming and logical anomalies, deployment needs layered safeguards.

- **Result & Analysis**:
  - **Vision-aided anomaly cascade (VLM or probe).** Adding the DINOv2 ridge probe to the VLM cuts misses by about 70% on both unseen structural and unseen logical defects, at a higher false-alarm rate on normal parts ([Table 7](#table-7))<sup>[[16]](#fn-16)</sup>. Where the normal false-alarm rate must stay low, the probe alone is the better primary gate.
  - **3-shot onboarding (retraining with 3 labelled images per new type).** Three examples per held-out class ([Table 7](#table-7), `ref: 3-shot + LoRA`) keep VLM misses on the remaining 214 test defects at 2.8% and lift exact naming of the new types from 0% to 43.5%<sup>[[16]](#fn-16)</sup>. This is lightweight retraining rather than open-set recognition, but 3 images per defect mode are cheap once an anomaly gate flags a new cluster.
  - **Visual-grounded Case-RAG refusal gate** ([case_rag.py](../src/engine/case_rag.py), [eval_case_rag_suite.py](../scripts/eval_case_rag_suite.py)). The VLM's caption keywords are matched against historical cases (proxied leave-one-out on the eval split); the `visual-grounded` mode also refuses and routes to manual review whenever the in-run DINOv2 probe disagrees with the VLM's class.

  The VLM cannot name an unseen defect, so a wrong label should be refused rather than trusted. [Table 10](#table-10) measures how often each gate does so.

  | VL-3B (5ep) run | gate mode | correct-type match (desired high) | wrong-type refusal (desired high) | normal FP refusal | unseen held-out refusal |
  |---|---|---|---|---|---|
  | stitch 224px + LoRA (`q64`) | text-only | 97.4% (149/153) | 0.0% (0/55) | 57.1% (4/7) | – |
  | stitch 224px + LoRA (`q64`) | **visual-grounded** | 84.3% (129/153) | **69.1% (38/55)** | **100.0% (7/7)** | – |
  | stitch 518px + LoRA (`q64`) | text-only | 95.3% (162/170) | 4.8% (2/42) | 0.0% (0/1) | – |
  | stitch 518px + LoRA (`q64`) | **visual-grounded** | 80.0% (136/170) | **57.1% (24/42)** | **100.0% (1/1)** | – |
  | unseen (structural) + LoRA | text-only | 98.6% (138/140) | 2.0% (5/250) | 33.3% (1/3) | 2.2% (5/229) |
  | unseen (structural) + LoRA | **visual-grounded** | 84.3% (118/140) | **60.4% (151/250)** | **100.0% (3/3)** | **59.8% (137/229)** |
  | unseen (logical) + LoRA | text-only | 97.5% (158/162) | 1.1% (1/93) | 50.0% (1/2) | 1.9% (1/54) |
  | unseen (logical) + LoRA | **visual-grounded** | 81.5% (132/162) | **54.8% (51/93)** | **100.0% (2/2)** | **50.0% (27/54)** |

  <a id="table-10"></a>**Table 10.** Case-RAG refusal performance on images flagged defective by the VLM (`results/wave14_case_rag_suite/case_rag_suite.md`, VL-3B 5-epoch runs; counts `k/n` in parentheses). *Unseen held-out refusal* is the share of flagged unseen defects safely routed to manual review rather than matched to a seen sibling's historical case (lower-bound estimate under `eval_loo`).

  - **A text-only gate trusts the VLM's own hallucination.** It refuses almost none of the VLM's wrong labels, because the caption agrees with the wrong label: 96.9% of flagged unseen structural defects retrieve a historical case from the wrong seen sibling. The DINOv2 cross-check refuses 59.8% of flagged unseen structural defects and every normal false positive, at the cost of passing 13\~16% fewer correct predictions automatically<sup>[[16]](#fn-16)</sup>.

- **Conclusion**: no single safeguard is enough. The probe cascade covers missed detections, a few labelled images fix naming, and an independent visual check catches labels that the caption alone would confirm.

<a id="fn-16"></a>
<details>
  <summary>[16]</summary>
  Relative values are (A − B) / B, with B the reference named in the text.

  - Unseen structural misses: VL-3B frozen 10 / 256, + LoRA 14 / 256 (discordant 9 / 5), ridge probe 12 / 256, patch kNN 29 / 256. Test false-alarm rate on normal images: VLM 0.133 / 0.193 vs. probe 0.024; AUROC 0.971 / 0.965 vs. 0.986.
  - Descriptions of unseen structural defects (`VL-3B + LoRA` vs. kNN): morphology recall 0.60 vs. 0.41; precision 0.71 vs. 0.64; non-center 4-dir F1 0.392 vs. 0.287, best image-blind constant 0.297.
  - Logical hold-out: VLM misses 17 / 85 (20.0%) vs. probe 8 / 85 (9.4%, discordant 3 / 12).
  - Hard-negative false-alarm rate: stitch 0.874; native one-shot 0.310; DINOv2 prototype 0.463.
  - VLM-or-probe cascade: unseen structural misses 3 / 256 (frozen) and 4 / 256 (LoRA) vs. 10 and 14 for the VLM alone; unseen logical 5 / 85 vs. 17; normal false-alarm rate 0.14 / 0.22 vs. 0.13 / 0.19.
  - 3-shot + LoRA: 6 / 214 misses (2.8%, on a different test set from the zero-shot runs); exact naming 93 / 214; morphology recall / precision 0.84 / 0.88.
  - Case-RAG: text-only refusal of wrong labels 0.0\~4.8% (seen) and 1.9\~2.2% (unseen) vs. visual-grounded 54.8\~69.1%; automatic pass-through of correct predictions 95.3\~98.6% (text-only) vs. 80.0\~84.3% (visual-grounded).
</details>

## <a id="s5"></a>5. Next Direction: Edge Quantization Fidelity, Domain SSL and Spatial Alignment

Two earlier hypotheses no longer hold: 36 queries already outperform 64 while retaining spatial coordinates in the projected tokens ([Table F1](#table-f1)). In addition, inserting an extra linear `LM projector` between a shared visual-token space and different LMs cannot avoid re-alignment because Stage 1 InfoNCE targets each LM's specific frozen word-embedding geometry directly.

A first 5-epoch run in the separate pure vision + pure LLM setting shows no significant `type acc` difference between the text-only `Qwen2.5-1.5B` LM and the VL-3B decoder ([Appendix E](#appendix-e)), so a smaller LM is a candidate for edge deployment rather than a settled result. The empirical bottlenecks point to four concrete steps for edge-cloud defect inspection:

1. **Compact edge deployment and quantization-blinding audit (`DINOv2 + q36 + Qwen2.5-1.5B`, [O16](#o16))**: combining `Qwen2.5-1.5B` with a 36-query cross-attention projector reduces whole-model weights to ~780 MiB at INT4 and total prefill compute to ~0.14× of native VL-3B (448px). Exporting the vision encoder, resampler and LM separately to Qualcomm AI Hub / Google AI Edge will measure real NPU latency and memory, while `swap ΔNLL` provides a direct check on whether INT8 / INT4 weight or activation quantization induces modality blinding. Testing `DINOv2 ViT-S/14` (~22M params) can compress the front-end further ([O15](#o15)).
2. **Region-level spatial alignment in Stage 1**: because global mean-pooled InfoNCE fails to teach the LM spatial readout (MCQ Localization 0.858 vs. native 0.920 despite intact token coordinates in [Table F1](#table-f1)), replace global pooling in Stage 1 with spatially anchored alignment, supervising the $6\times 6$ or $8\times 8$ query grid against training-free DINOv2 patch-kNN anomaly heatmaps (`kNN peak` non-center F1 0.572) or coarse quadrant location tokens before replacing the vision backbone ([O22](#o22)).
3. **In-domain self-supervised pretraining on unlabeled parts ([O15](#o15)) and global-layout features for logical anomalies**: continue DINOv2 SSL pretraining on unlabeled in-domain images (following NV-DINOv2) to sharpen subtle structural cues without annotation cost, and pair local patch features with object-part layout verification to address the 20% miss rate on logical anomalies (`cable_swap`, `misplaced`).
4. <a id="t-untested"></a>**Adapting the native vision encoder instead of replacing it**: Section 3 replaces the frozen visual front-end. Two higher-cost alternatives remain untested: fine-tuning the native Qwen2.5-VL vision encoder with the LM frozen (**T2a**, [O5](#o5)), and unfreezing all weights end-to-end across both architectures (**T3b**, [O10](#o10)).

---

## <a id="findings"></a>Findings (Consolidated Summary)

All findings reflect the 5-epoch L4 / `bf16` main setup (`seed = 0`).

- <a id="f1"></a>**F1. Raw accuracy hides a near-blind zero-shot defect detector.** Reading defect presence from zero-shot `Qwen2.5-VL-3B` classification gives 0.748 accuracy by labelling nearly every image defective (normal recall 0.133, balanced accuracy 0.557; [Table A2](#table-a2), [Section 1](#s1-results)).
- <a id="f2"></a>**F2. LM-only LoRA fixes detection bias but leaves fine-grained identification far below ceiling.** Freezing the native vision side and training a 5-epoch rank-8 LM LoRA lifts Binary balanced accuracy from 0.557 to 0.870, but `type acc` reaches only 0.455 (chance 0.169<sup>[[3]](#fn-3)</sup>; [Tables A2–A3](#table-a2), [T1](#t1-analysis)). MMAD's 4-way MCQ Defect Classification reaches 0.865 largely because it presupposes a defect and includes out-of-category distractors.
- <a id="f3"></a>**F3. Prompt framing alters zero-shot detection quality.** Zero-shot `Qwen2.5-VL-3B` reaches 0.702 balanced accuracy on explicit Yes/No Anomaly Detection MCQs versus 0.557 when presence is inferred from multi-way defect-type options ([Table A2](#table-a2), [Section 1](#s1-results)).
- <a id="f4"></a>**F4. Single-stage MLP stitching relies on VLM decoder priors, whereas two-stage cross-attention generalises across LMs.** On the multimodal-pretrained VL-3B decoder, a 1-stage MLP projector (256 tokens) reaches `type acc` 0.653 (`swap ΔNLL` 1.082), whereas on the text-only `Qwen2.5-1.5B` LM (2-epoch dev) it collapses to `type acc` 0.169 (`swap ΔNLL` 0.020). For the 64-token cross-attention projector, two-stage alignment lifts VL-3B `type acc` from 0.310 to 0.737 ([Table 4](#table-4), [Appendix E](#appendix-e)).
- <a id="f5"></a>**F5. Behind the same LM, a DINOv2 front-end outperforms the native front-end by +24 to +31 points on defect identification.** Frozen DINOv2 features carry substantially more defect detail than native post-projector tokens (ridge probe `type acc` 0.751 vs. 0.568, [Table 1](#table-1)), and the stitched VLM raises `type acc` from 0.455 (native LoRA, 448px) to 0.737 (224px frozen LM, p = 1.4e-11), 0.756 (224px `q36` + LoRA) and 0.770 (518px `q64` + LoRA, p = 7.9e-12; [Tables 2–3](#table-2), [Table 6](#table-6)).
- <a id="f6"></a>**F6. After Stage 1 alignment, LM LoRA adds no identification gain; before alignment, it blinds the LM.** At matched 5 epochs (224px, `q64`), frozen LM and +LoRA achieve statistically indistinguishable identification (`type acc` 0.737 vs. 0.695, p = 0.16), while LoRA slightly lowers binary accuracy (0.967 → 0.940, uncorrected p = 0.039) and `swap ΔNLL` (1.601 → 1.362). Applied to an unaligned 1-stage cross-attention projector, LoRA leaves val NLL flat (0.625 → 0.624) while collapsing `swap ΔNLL` to 0.007 and `type acc` to 0.113 ([Section 3.2.1](#s3-3), [Table 4](#table-4)).
- <a id="f7"></a>**F7. On unseen defects, the aligned VL-3B system transfers local visual morphology, but fails on open-set naming, prompted condition discrimination and logical anomalies.** On 256 unseen structural defects, 5-epoch VL-3B matches the DINOv2 probe in miss rate at the 10% val-FPR operating point (3.9% frozen, 5.5% LoRA vs. 4.7% probe, p ≥ 0.80; probe AUROC remains higher at 0.986 vs. 0.971 / 0.965 due to 0.024 test normal FPR) and beats kNN caption retrieval in both morphology recall/precision (0.60 / 0.71 vs. 0.41 / 0.64) and non-center location F1 (0.39 vs. 0.29). However, it forces novel defects into seen sibling labels, fires falsely on 87.4% of seen defects when queried by unseen defect name ([Table 9](#table-9)), and misses 20.0% of unseen logical anomalies (`cable_swap` 100% and `misplaced` 90% called `good`; [Section 4](#s4)).
- <a id="f8"></a>**F8. Contrastive embedding alignment (InfoNCE), rather than the 86-way class-label head, drives two-stage stitching.** Stage 1 InfoNCE-only matches InfoNCE + CE on identification (`type acc` 0.690 vs. 0.695, p = 1.00) and achieves lower val NLL (0.424 vs. 0.476), whereas CE-only drops `type acc` to 0.615 (p = 0.036) and halves `swap ΔNLL` to 0.718 ([Table 5](#table-5), [Section 3.2.2](#s3-2)).
- <a id="f9"></a>**F9. The higher-accuracy DINOv2 front-end is also substantially cheaper in parameters, KV cache and prefill GFLOPs.** DINOv2 + resampler uses 7.1× fewer front-end parameters (93.7M vs. 668.7M), 4×–7.1× smaller visual KV cache (64 or 36 tokens vs. 256; halving total KV cache at 128 text tokens), 27.7× fewer front-end GFLOPs at 224px (48.5 vs. 1342.9, projector included) and 0.27×–0.39× total prefill GFLOPs ([Table G1](#table-g1), [Appendix G](#s3-5)).
- <a id="f10"></a>**F10. Even after LM LoRA adaptation, the native VLM under-reads its own post-projector visual tokens on defect identification.** On the same 302 test images, a ridge probe on Qwen2.5-VL's post-projector tokens matches native LoRA on binary detection (0.868 vs. 0.871, p = 1.00) but significantly outperforms it on `type acc` (0.568 vs. 0.455, p = 0.016) and 86-way accuracy (0.669 vs. 0.576, p = 0.0078), with 0 / 302 cross-object errors ([Table 1](#table-1), [T2](#t2)).
- <a id="f11"></a>**F11. Thirty-six queries outperform 64 on identification, and the localization gap stems from global Stage 1 pooling rather than token compression.** Reducing cross-attention queries from 64 to 36 raises `type acc` from 0.695 to 0.756 (p = 0.035), while ridge coordinate probing confirms that projected tokens retain defect centroids as accurately as raw DINOv2 patch grids ([Tables 6–F1](#table-6), [Section 3.1](#s3-4)).
- <a id="f12"></a>**F12. With two-stage alignment, a text-only 1.5B LM matches the 3.09B VLM decoder at 0.44× model weights.** `Qwen2.5-1.5B` + DINOv2 (64 tokens, 5 epochs) reaches `type acc` 0.690 vs. 0.695 for `Qwen2.5-VL-3B` (p = 1.00), cutting whole-model weights to 780 MiB at INT4 and prefill compute to 0.16× of native 448px ([Table G1](#table-g1), [Appendix E](#appendix-e)).

---

## <a id="open-items"></a>Open Items

Priority items for the next iteration are marked ⬆.

- <a id="o16"></a>**O16. ⬆ Priority: Edge NPU latency, memory and INT8 / INT4 quantization-blinding audit.** Export DINOv2 (`ViT-B/14` and `ViT-S/14`), the `q36` resampler and `Qwen2.5-1.5B` / `VL-3B` to Qualcomm AI Hub and Google AI Edge; measure per-stage latency, peak RAM and whether INT8 / INT4 quantization degrades `type acc` or triggers modality collapse (`swap ΔNLL`). From: [Sections 3.5, 5](#s3-5).
- <a id="o22"></a>**O22. ⬆ Priority: Region-level Stage 1 spatial alignment.** Supervise the $6\times 6$ / $8\times 8$ query grid during Stage 1 using DINOv2 normal-kNN anomaly maps or coarse spatial quadrant objectives to close the MCQ Localization gap (0.858 → 0.920) without adding tokens. From: [Section 3.1](#s3-1), [Section 5](#s5).
- <a id="o24"></a>**O24. ⬆ Priority: 2D positions for the stitched LM, then coordinate supervision.** The stitched model feeds the query grid to the LM as a flat 1D sequence, while native Qwen2.5-VL gives each visual token a 2D position through M-RoPE. (a) Keep M-RoPE in the stitched decoder and give the 8×8 / 6×6 query grid its (row, column) position ids, with the same data and recipe, to test whether the missing 2D position causes the MCQ Localization gap. (b) If (a) helps but does not close the gap, add coordinate answers built from the DS-MVTec masks (centroid or quadrant) to Stage 2 and train them with LM LoRA. Localization MCQ answers are already in the training data, and LoRA alone moved MCQ Localization only from 0.840 to 0.854, so labels without 2D positions are unlikely to be enough. From: [Section 3.1](#s3-1), [Appendix F](#appendix-f).
- <a id="o15"></a>**O15. ⬆ Domain SSL continuation of DINOv2 (and `ViT-S/14` ~22M probe).** Continue self-supervised DINOv2 training on unlabeled in-domain images (DS-MVTec train split) prior to two-stage stitching, following NV-DINOv2, and benchmark the 22M `ViT-S/14` backbone. From: [Sections 2, 5](#s5).
- <a id="o11"></a>**O11. ✅ (partly) Label-free swap indicator (`random_label_free`) and native post-projector cosine.** Script and 38 unit tests implemented (`scripts/stitch_label_free_and_native_cosine.py`, commit `a5d7042`); GPU execution on the 11 finished VL-3B stitch runs and native ViT tower pending (⏳ in [Table 2](#table-2)). Repositioned as a modality-blinding sanity gate rather than an inter-model selector ([Figure 8](#figure-8)).
- <a id="o13"></a>**O13. ✅ (partly) Multi-seed unseen-defect splits (`seed1`, `seed2`).** Failure labels, non-center 4-direction location F1 and Wave 14 VL-3B evaluation completed ([Section 4](#s4)); held-out draws for seeds 1 and 2 (`configs/overlays/seed1.yaml`, `seed2.yaml`) remain to be run.
- <a id="o20"></a>**O20. ✅ (closed on VL-3B) Visual token budget vs. accuracy and cost.** Swept `36 / 64 / 144` queries plus `2×2 pixel-shuffle + MLP` and spatial coordinate probing ([Tables G1, 7, F1](#table-6)); `q36` outperforms `q64` on `type acc` (p = 0.035) and retains spatial coordinates. Optional extension: test `q36` on `Qwen2.5-1.5B` for the edge deployment profile ([O16](#o16)).
- <a id="o12"></a>**O12. ✅ (partly) When does LM LoRA help?** Matched 5-epoch frozen-LM vs. LoRA and 1-stage LoRA blinding verified on VL-3B ([Section 3.2.1](#s3-3)); optional third arm (freeze projector after Stage 1, train LoRA only) remains open.
- <a id="o6"></a>**O6. ✅ (partly) Stage 1 InfoNCE vs. CE and step-matched 1-stage control.** InfoNCE-only and CE-only completed ([Section 3.2.2](#s3-2)); a step-matched 1-stage run (15 generative epochs without Stage 1) remains open.
- <a id="o23"></a>**O23. Drop the CE head from the main recipe (InfoNCE-only Stage 1).** [Section 3.2.2](#s3-2) shows the 86-way CE head can be removed without loss, but only on the 224px + LoRA (64 tok) run. The other main runs (224px frozen LM, 518px + LoRA, 36 tokens and the unseen runs) still use InfoNCE + CE. Re-run them with `cls_weight: 0` and `aux_cls_weight: 0` so the reported recipe matches the simpler one.
- <a id="o8"></a>**O8. ✅ (partly) Matched-pooling / matched-resolution probes across additional encoders.** Qwen2.5-VL probe completed ([T2](#t2)); matching `mean + max` pooling at identical resolution across Qwen2.5-VL, DINOv2, SigLIP and CLIP remains open.
- <a id="o21"></a>**O21. Two-stage MLP and 5-epoch 1.5B MLP controls.** Run (a) 1-stage MLP on `Qwen2.5-1.5B` for 5 epochs on L4 / `bf16` and (b) 2-stage MLP on VL-3B to isolate projector architecture from Stage 1 alignment cleanly. From: [Section 3.2.3](#s3-6), [Appendix E](#appendix-e).
- <a id="o5"></a>**O5 / <a id="o10"></a>O10. Unfreezing the vision backbone (T2a / T3b).** Fine-tune the native vision encoder alone (T2a) or fine-tune native vs. stitched models end-to-end (T3b) under matched compute budgets. From: [Section 3.6](#t-untested).
- <a id="o18"></a>**O18. (Superseded) Output-level 3B → 1.5B distillation.** Deferred because direct 5-epoch training of `Qwen2.5-1.5B` already matches VL-3B (`type acc` 0.690 vs. 0.695, p = 1.00; [Table 6](#table-6)); revisit only if sub-1B student LMs (`0.5B`) open a large readout gap.
- <a id="o19"></a>**O19. Task-specialised spatial encoder.** Deferred behind [O22](#o22) since DINOv2 tokens already preserve defect centroids ([Table F1](#table-f1)).
- <a id="o1"></a>**O1. Caption-derived binary detection.** Map free-form captions to binary presence for comparison with classify-derived Binary.
- <a id="o3"></a>**O3. External reference benchmarks.** Add published MMAD baselines and Qwen2.5-VL model-card context.

---

## <a id="notes"></a>Notes

- <a id="n2"></a>**N2. `val NLL`.** Token-weighted mean reference-answer NLL on the validation split with the true image after each epoch (`src/engine/trainer.py::mean_answer_nll`), used for checkpoint selection. Comparable only across runs sharing the same LM tokenizer and decoder.

---

## Appendix

### <a id="appendix-a"></a>Appendix A. Per-Object Detection and Identification (native zero-shot → LM LoRA 5 epochs)

Back to: [T1](#t1) · Source: `results/per_object_breakdown/native_zero_vs_lora_e5.json` ([Extra Analyses A6](extra_analyses.md#a6))

| object | #types | n def/norm | Detection: MCQ bal. acc<br>zero → **lora 5ep** | Detection: Binary bal. acc<br>zero → **lora 5ep** | Identification: type acc<br>zero → **lora 5ep** | Identification: MCQ cls<br>zero → **lora 5ep** |
|---|---|---|---|---|---|---|
| bottle | 3 | 12 / 4 | 0.83 → **0.92** | 0.50 → **0.88** | 0.33 → **0.33** | 0.22 → **0.89** |
| cable | 8 | 16 / 11 | 0.71 → **0.82** | 0.50 → **0.74** | 0.06 → **0.06** | 0.47 → **0.80** |
| capsule | 5 | 20 / 4 | 0.55 → **0.60** | 0.50 → **0.65** | 0.20 → **0.55** | 0.75 → **0.85** |
| carpet | 5 | 15 / 5 | 0.93 → **1.00** | 0.60 → **1.00** | 0.33 → **0.60** | 0.60 → **0.87** |
| grid | 5 | 10 / 3 | 0.95 → **1.00** | 0.50 → **0.95** | 0.20 → **0.10** | 0.60 → **0.90** |
| hazelnut | 4 | 12 / 8 | 0.88 → **1.00** | 0.50 → **1.00** | 0.50 → **0.92** | 0.75 → **1.00** |
| leather | 5 | 15 / 6 | 1.00 → **1.00** | 1.00 → **1.00** | 0.20 → **0.60** | 0.47 → **1.00** |
| metal_nut | 3 | 13 / 4 | 0.50 → **0.62** | 0.50 → **0.88** | 0.54 → **0.69** | 0.23 → **0.77** |
| pill | 6 | 24 / 1 | 0.96 → **0.50** | 0.50 → **0.50** | 0.12 → **0.33** | 0.33 → **0.79** |
| screw | 5 | 21 / 8 | 0.65 → **0.75** | 0.59 → **0.80** | 0.14 → **0.43** | 0.71 → **0.90** |
| tile | 5 | 15 / 6 | 0.50 → **0.80** | 0.50 → **0.97** | 0.53 → **0.60** | 0.60 → **0.87** |
| toothbrush | 1 | 6 / 2 | 0.42 → **0.42** | 0.50 → **0.67** | 1.00 → **0.83** | 0.83 → **0.83** |
| transistor | 4 | 8 / 12 | 0.52 → **0.75** | 0.50 → **0.73** | 0.25 → **0.50** | 0.62 → **0.88** |
| wood | 5 | 11 / 3 | 0.83 → **1.00** | 0.67 → **1.00** | 0.45 → **0.73** | 0.73 → **0.73** |
| zipper | 7 | 21 / 6 | 0.73 → **0.73** | 0.50 → **0.80** | 0.19 → **0.19** | 0.67 → **0.90** |
| **class avg** | | | 0.73 → **0.79** | 0.56 → **0.84** | 0.29 → **0.47** (14 obj) | 0.57 → **0.87** |

<a id="table-a1"></a>**Table A1.** Per-object detection and identification, native zero-shot → LM LoRA (5 epochs). `#types` = defect categories excluding `good`; `n def/norm` = defective / normal test images.

- Per-object sample counts are small (`pill` has only 1 normal test image and `toothbrush` 2, making per-object balanced accuracy noisy). `toothbrush` has a single defect type and is excluded from the `type acc` average.

| readout | model | accuracy | defective P / R | normal P / R | macro-F1 | bal. acc (pooled) | bal. acc (class avg) | TP / FN / FP / TN |
|---|---|---|---|---|---|---|---|---|
| MCQ | zero | 0.758 | 0.838 / 0.826 | 0.558 / 0.578 | 0.700 | 0.702 | 0.73 | 181 / 38 / 35 / 48 |
| MCQ | **lora 5ep** | **0.887** | **0.900 / 0.950** | **0.845 / 0.723** | **0.852** | **0.836** | **0.79** | **208 / 11 / 23 / 60** |
| Binary | zero | 0.748 | 0.749 / 0.982 | 0.733 / 0.133 | 0.537 | 0.557 | 0.56 | 215 / 4 / 72 / 11 |
| Binary | **lora 5ep** | **0.871** | **0.946 / 0.872** | **0.720 / 0.867** | **0.847** | **0.870** | **0.84** | **191 / 28 / 11 / 72** |

<a id="table-a2"></a>**Table A2.** Detection (Defect Presence), native zero-shot vs. LM LoRA (5 epochs). Positive class = defective. Columns are pooled over the 302 test images except *bal. acc (class avg)*, the unweighted mean across the 15 object categories.

| readout | model | pooled | class avg |
|---|---|---|---|
| type acc (classify, defective images only, n = 213) | zero | 0.268 | 0.29 |
| type acc (classify, defective images only, n = 213) | **lora 5ep** | **0.455** | **0.47** |
| MCQ Defect Classification (4-way, n = 215) | zero | 0.567 | 0.57 |
| MCQ Defect Classification (4-way, n = 215) | **lora 5ep** | **0.865** | **0.87** |

<a id="table-a3"></a>**Table A3.** Identification (defect type), native zero-shot vs. LM LoRA (5 epochs).

### <a id="appendix-b"></a>Appendix B. Training Curves and 2-Epoch vs. 5-Epoch Controls

Back to: [T1](#t1) · [3.1](#s3-1) · [3.2](#s3-2) · [3.3](#s3-3)

![Figure B1](figures/convergence_grid_e5.png)

<a id="figure-b1"></a>**Figure B1.** Training curves of the seven 5-epoch runs on the Qwen2.5-VL-3B LM, one run per panel on a shared y scale: per-step train loss (light: raw, dark: 20-step moving average) and validation NLL at the end of each epoch; the ring marks the epoch kept by validation NLL. Both losses are the answer-token NLL. Source: [`plot_convergence_grid.py`](../scripts/plot_convergence_grid.py) with [`convergence_grid.json`](../configs/eval/convergence_grid.json).

- Every aligned run flattens between epochs 4 and 5 (`native LoRA`: 0.794 → 0.512; `stitch 224 frozen`: 0.931 → 0.538; `stitch 224 q64 + LoRA`: 0.811 → 0.476; `stitch 224 q36 + LoRA`: 0.757 → 0.443; `InfoNCE-only`: 0.776 → 0.424).
- The `Stage 1 CE-only` run spikes to 1.269 at epoch 2 before settling at 0.620, reflecting initial embedding mismatch when Stage 1 lacks contrastive lexical alignment.

| epochs | Det. bal. acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos<sup>[[12]](#fn-12)</sup> | swap ΔNLL<sup>[[11]](#fn-11)</sup> | best val NLL |
|---|---|---|---|---|---|---|---|
| 2 | 0.929 | 0.624 | 0.902 | 0.611 | 0.621 | 1.091 | 0.817 |
| **5** | **0.966** | **0.737** | **0.935** | **0.727** | **0.527** | **1.601** | **0.538** |

<a id="table-b1"></a>**Table B1.** Effect of training length on frozen-LM stitch (`stitch_dinov2_resampler_2stage_vl3b`, 224px, L4 / `bf16`): 2 epochs (Wave 13) vs. 5 epochs (Wave 14).

### <a id="appendix-c"></a>Appendix C. Pure Vision + Pure LLM Setting: Side Experiments (Qwen2.5-1.5B, 2 Epochs)

Appendices C–E collect a separate setting: DINOv2 stitched onto the text-only `Qwen2.5-1.5B-Instruct` LM. The two-stage recipe was first developed here (2 epochs, mixed GPUs), before the main study moved to the Qwen2.5-VL-3B decoder so that the native and the stitched models share one LM. The runs are kept for three reasons. [Appendix C](#appendix-c) holds side experiments that ruled out simpler fixes (norm rescaling, dual encoders, a single linear projection) and the shuffled-caption sanity check behind the swap indicator. [Appendix D](#appendix-d) holds the 2-epoch runs of the recipe, including the unseen-defect hold-outs. [Appendix E](#appendix-e) runs the same recipes on both LMs, to see whether the recipe depends on a multimodal-pretrained decoder. The setting itself is treated as a future direction ([Section 5](#s5)).

#### <a id="appendix-c1"></a>C1. Rescaling visual token norms alone ([stitch_dinov2_mlp_normgate](../configs/stitch_dinov2_mlp_normgate.yaml))

- **Setup**: adds RMSNorm plus a learnable scalar gate initialised to the frozen LM's word-embedding RMS onto the 1-stage 2-layer MLP projector (`Qwen2.5-1.5B`), testing whether the ~100× visual-to-text norm mismatch caused 1-stage MLP failure.
- **Result**: norm ratio drops from `101.6` to **`1.1`**, yet cross-image cosine worsens (`0.775 → 0.964`), `swap ΔNLL` remains near zero (`0.020 → 0.017`) and 86-way macro-F1 stays flat (`0.166 → 0.185`). Norm matching without directional embedding alignment does not prevent modality ignorance.

#### <a id="appendix-c2"></a>C2. Shuffled image-answer sanity check ([sanity_permuted_captions](../configs/sanity_permuted_captions.yaml))

- **Setup**: identical to `stitch_dinov2_mlp_qwen`, but training image-answer pairs undergo a random derangement so visual features carry zero mutual information with targets.
- **Result**: `swap ΔNLL = −0.002`, flip rate `0.059`, cross-image cosine `0.995`, 86-way macro-F1 `0.120` (in-run probe trained on shuffled labels: `0.020`), confirming zero split leakage and validating the `swap ΔNLL ≈ 0` floor.

#### <a id="appendix-c3"></a>C3. Dual vision encoders: SigLIP + DINOv2

- **Setup**: fuse `SigLIP-B/16` (interpolated from 14×14 to 16×16) with `DINOv2` via channel concatenation or Eagle-style sequence concatenation (452 tokens).
- **Result**: while frozen-feature linear probing improves marginally (`0.765 → 0.776` macro-F1), two-stage resampler stitching drops from `0.475` (DINOv2 alone, `swap ΔNLL` 0.754) to `0.242` (dual concat, `swap ΔNLL` 0.371). Because Stage 1 hyperparameters and key/value width (`768`) were not retuned for `1536-d` concatenated inputs, this drop is recorded as an unoptimised negative trial rather than a fundamental limit of dual encoders.

#### <a id="appendix-c4"></a>C4. Single linear projection and 1-stage 518px pixel-shuffle

- **Result**: both `Linear(768, 1536)` (`swap ΔNLL` 0.028, macro-F1 0.155) and 1-stage 518px `2×2 pixel-shuffle + MLP` (361 tokens, `swap ΔNLL` 0.045, macro-F1 0.168) leave the text-only 1.5B LM blind to the image without Stage 1 alignment.

### <a id="appendix-d"></a><a id="rq-2-1-t2b"></a><a id="rq-2-1-t2b-step2"></a>Appendix D. Pure Vision + Pure LLM Setting: 2-Epoch Runs on Qwen2.5-1.5B

Back to: [Section 4](#s4) · Details: [Extra Analyses A5](extra_analyses.md#a5)

2-epoch runs of the pure vision + pure LLM setting introduced in [Appendix C](#appendix-c).

These 2-epoch runs on text-only `Qwen2.5-1.5B-Instruct` across mixed GPUs motivated the two-stage recipe before Waves 13–14 standardised on 5 epochs and L4 / `bf16`.

| step | run | LM | Det. bal. acc | type acc | MCQ cls | cross-image cos<sup>[[12]](#fn-12)</sup> | swap ΔNLL<sup>[[11]](#fn-11)</sup> | GPU / precision |
|---|---|---|---|---|---|---|---|---|
| D1 | `mlp_qwen` (1-stage) | 1.5B, frozen | 0.583 | 0.169 | 0.637 | 0.775 | 0.020 | L4 / bf16 |
| D2 | `resampler` (1-stage) | 1.5B, frozen | 0.898 | 0.254 | 0.772 | 0.948 | 0.382 | L4 / bf16 |
| D2 | `resampler_2stage` | 1.5B, frozen | 0.847 | 0.437 | 0.777 | 0.554 | 0.754 | A100 / bf16 |
| D2 | `resampler_hires518_2stage` | 1.5B, frozen | 0.947 | 0.526 | 0.833 | 0.688 | 1.166 | A100 / bf16 |
| D3 | `resampler_lora` (1-stage) | 1.5B, LoRA | 0.622 | 0.122 | 0.823 | 0.844 | 0.008 | A100 / bf16 |
| D3 | `resampler_2stage_lora` | 1.5B, LoRA | 0.943 | 0.629 | 0.888 | 0.193 | 1.012 | A100 / bf16 |
| D3 | `resampler_hires518_2stage_lora` | 1.5B, LoRA | 0.872 | 0.258 | 0.781 | 0.091 | 0.619 | T4 / fp16 (4 overflow skips) |

<a id="table-d1"></a>**Table D1.** Development stitch progression (`Qwen2.5-1.5B`, 2 epochs).

| recipe (1.5B, 2 epochs) | Det. bal. acc | type acc | MCQ cls | swap ΔNLL<sup>[[11]](#fn-11)</sup> | val NLL<sup>[N2](#n2)</sup> | GPU / precision |
|---|---|---|---|---|---|---|
| cross-attn, 1-stage, 224px | 0.898 → 0.622 | 0.254 → 0.122 | 0.772 → 0.823 | 0.382 → 0.008 | 0.987 → 0.828 | L4 → A100, bf16 |
| cross-attn, 2-stage, 224px | 0.847 → 0.943 | 0.437 → 0.629 | 0.777 → 0.888 | 0.754 → 1.012 | 1.299 → 0.731 | A100, bf16 |
| cross-attn, 2-stage, 518px | 0.947 → 0.872 | 0.526 → 0.258 | 0.833 → 0.781 | 1.166 → 0.619 | 1.006 → 0.921 | A100 bf16 → T4 fp16 |

<a id="table-d2"></a>**Table D2.** Frozen LM → LM LoRA pairs in the 2-epoch 1.5B development runs.

- Note how the 518px T4 / `fp16` degradation (driven by `fp16` gradient overflows, subsequently hardened in Wave 12) and the apparent 2-epoch LoRA jump (`0.437 → 0.629`) were both resolved once Wave 13–14 standardized on 5-epoch `bf16` training.

#### <a id="appendix-d3"></a>D3. Unseen-defect hold-outs on the 1.5B LM (2 epochs)

Same hold-outs and detectors as [Section 4.1](#s4-1).

| run | VLM miss (test FPR) | probe miss (test FPR) | kNN miss (test FPR) | VLM-or-probe miss / FPR | VLM AUROC | probe AUROC |
|---|---|---|---|---|---|---|
| *dev (1.5B, 2ep)* frozen LM | 13 / 256 (5.1%) (0.10) | 9 / 256 (3.5%) (0.05) | 28 / 256 (10.9%) (0.10) | 2 / 256 / 0.13 | 0.962 | 0.988 |
| *dev (1.5B, 2ep)* + LoRA | 74 / 256 (28.9%) (0.14) | 9 / 256 (3.5%) (0.05) | 28 / 256 (10.9%) (0.10) | 5 / 256 / 0.18 | 0.875 | 0.988 |
| *dev (1.5B, 2ep)* logical + LoRA | 23 / 85 (27.1%) (0.13) | 6 / 85 (7.1%) (0.10) | 18 / 85 (21.2%) (0.10) | 3 / 85 / 0.19 | 0.839 | 0.966 |
| *dev (1.5B, 2ep)* ref: 3-shot + LoRA | 2 / 214 (0.9%) (0.17) | 1 / 214 (0.5%) (0.10) | 25 / 214 (11.7%) (0.10) | 0 / 214 / 0.23 | 0.991 | 0.994 |

<a id="table-d3"></a>**Table D3.** Catching unseen defects with the 2-epoch 1.5B LM ([Table 7](#table-7) layout). With LoRA, the VLM's miss rate on unseen structural defects jumps from 5.1% to 28.9%; this does not happen on the 5-epoch VL-3B runs.

| run | morphology recall (VLM / kNN) | morphology precision (VLM / kNN) | location 5-dir F1 (VLM / kNN / best const) | location **non-center 4-dir F1** (VLM / kNN / best const) |
|---|---|---|---|---|
| *dev (1.5B, 2ep)* frozen LM | 0.21 / 0.41 | 0.43 / 0.64 | 0.17 / 0.25 / 0.35 | – |
| *dev (1.5B, 2ep)* + LoRA | 0.43 / 0.41 | 0.51 / 0.64 | 0.20 / 0.24 / 0.35 | – |

<a id="table-d4"></a>**Table D4.** Describing unseen defects with the 2-epoch 1.5B LM ([Table 8](#table-8) layout). Unlike VL-3B + LoRA, the 1.5B runs do not beat nearest-neighbour caption retrieval on morphology recall.

### <a id="appendix-e"></a>Appendix E. Multimodal-Pretrained LM (VL-3B) vs. Text-Only LM (Qwen2.5-1.5B)

Back to: [Section 3.2](#s3-ablations) · [F4](#f4) · [F12](#f12)

| projector, stages, LM adaptation | VL-3B LM (5ep, L4 / bf16):<br>Det. / type acc / swap ΔNLL | text-only 1.5B LM:<br>Det. / type acc / swap ΔNLL | 1.5B run setting |
|---|---|---|---|
| 2-layer MLP, 1-stage, frozen | 0.953 / 0.653 / 1.082 | 0.583 / 0.169 / 0.020 | dev, 2ep, L4 / bf16 ([O21](#o21)a open for 5ep) |
| cross-attention, 1-stage, frozen | 0.904 / 0.310 / 0.458 | 0.898 / 0.254 / 0.382 | dev, 2ep, L4 / bf16 |
| cross-attention, 1-stage, LoRA | 0.633 / 0.113 / 0.007 | 0.622 / 0.122 / 0.008 | dev, 2ep, A100 / bf16 |
| cross-attention, 2-stage, frozen | 0.966 / 0.737 / 1.601 | 0.847 / 0.437 / 0.754 | dev, 2ep, A100 / bf16 |
| **cross-attention, 2-stage, LoRA** | **0.933 / 0.695 / 1.362** | **0.952 / 0.690 / 1.371** | **matched main setup, 5ep, L4 / bf16 (Wave 14)** |

<a id="table-e1"></a>**Table E1.** Pairing the DINOv2 front-end (224px) with the Qwen2.5-VL-3B decoder vs. text-only `Qwen2.5-1.5B-Instruct`.

- **Matched 5-epoch two-stage run, all metrics.** At 64 tokens, the text-only `Qwen2.5-1.5B-Instruct` shows no significant difference from the 3.09B `Qwen2.5-VL-3B` decoder on Binary detection (0.957 vs. 0.940, discordant 8 / 3, p = 0.23), `type acc` (0.690 vs. 0.695, discordant 21 / 22, p = 1.00), MCQ Classification (0.916 vs. 0.949, p = 0.14) or MCQ Localization (0.811 vs. 0.854, p = 0.16). Over all 946 MCQ questions it is significantly lower (0.904 vs. 0.924, p = 0.045), and it is lower on MCQ Classification, Localization and caption location recall (0.575 vs. 0.623), so no significant difference is not the same as equal, and the 1.5B differs from VL-3B in both multimodal pretraining and size. Its other metrics: Det. bal. acc 0.952, 86-way macro-F1 0.691, swap ΔNLL 1.371, best val NLL 0.543.
- When both training length (5 epochs) and two-stage alignment are matched (bottom row), the text-only `1.5B` LM matches the `3.09B` VLM decoder within random noise (`type acc` McNemar p = 1.00). Multimodal pretraining of the language decoder helps only when attaching a raw 1-stage MLP projector without Stage 1 lexical alignment.

### <a id="appendix-f"></a>Appendix F. Spatial Coordinate Probe on Projector Outputs

Back to: [Section 3.1](#s3-1) · [Section 3.2.3](#s3-6) · [F11](#f11)

MCQ Defect Localization is the one view where native + LoRA beats every aligned DINOv2 run. An initial hypothesis blamed the compression into 64 resampler tokens. Two Wave 14 experiments test it:

1. **Query-count and grid-preserving sweep ([Table 6](#table-6))**: expanding the resampler from 64 (`8×8`) to 144 (`12×12`) queries barely moves MCQ Localization (0.854 → 0.868, p = 0.63) and slightly lowers caption location recall (0.623 → 0.595). Conversely, halving the visual budget to **36 (`6×6`) queries** maintains MCQ Localization (0.858) while **significantly improving `type acc` over 64 queries** (0.756 vs. 0.695, discordant 23 / 10, p = 0.035; macro-F1 0.772). Replacing cross-attention with an explicit grid-preserving `2×2 pixel-shuffle + MLP` (64 tokens, two-stage trained) actually drops MCQ Localization to 0.788 and `type acc` to 0.535.
2. **Spatial coordinate ridge probe ([Table F1](#table-f1), `scripts/spatial_coordinate_probe.py`)**: predicting ground-truth defect mask centroids `(cx, cy)` on defective test images (n = 219) directly from frozen projector outputs shows that `proj: cross-attention q36` (L2 error 0.141, non-center direction F1 0.510) and `q64` (518px L2 0.138, non-center F1 0.549) preserve defect coordinates **at least as well as raw average-pooled DINOv2 patch grids** (`16×16` raw grid L2 0.143, non-center F1 0.445; training-free normal-patch `kNN peak` reaches 0.572 non-center F1).

| feature representation | tokens | MAE | L2 | 3×3 cell acc | 5-dir F1 | non-center 4-dir F1 |
|---|---|---|---|---|---|---|
| constant `center` baseline | – | 0.126 | 0.202 | 0.525 | 0.138 | 0.000 |
| raw DINOv2 grid 6×6, 224px | 36 | 0.087 | 0.138 | 0.621 | 0.541 | 0.487 |
| raw DINOv2 grid 8×8, 224px | 64 | 0.087 | 0.139 | 0.621 | 0.532 | 0.477 |
| raw DINOv2 grid 16×16, 224px | 256 | 0.090 | 0.143 | **0.626** | 0.508 | 0.445 |
| raw DINOv2 grid 8×8, 518px | 64 | **0.085** | **0.137** | 0.616 | 0.550 | 0.503 |
| proj: cross-attention `q36`, 224px | 36 | 0.089 | 0.141 | 0.575 | 0.546 | 0.510 |
| proj: cross-attention `q64`, 224px | 64 | 0.096 | 0.151 | 0.607 | 0.561 | 0.523 |
| proj: cross-attention `q144`, 224px | 144 | 0.097 | 0.151 | 0.575 | 0.494 | 0.442 |
| proj: 1-stage MLP, 224px | 256 | 0.089 | 0.143 | 0.575 | 0.373 | 0.289 |
| proj: cross-attention `q64`, 518px | 64 | 0.087 | 0.138 | 0.616 | 0.587 | 0.549 |
| DINOv2 patch `kNN peak`, 224px (no training) | – | 0.104 | 0.164 | 0.575 | **0.591** | **0.572** |

<a id="table-f1"></a>**Table F1.** Spatial coordinate ridge probe on defective test images (n = 219; train / val = 788 / 219, $\lambda$ selected on val; `@224px` / `@518px` use `bf16` features matching the stitch runs). Lower MAE / L2 is better; `non-center F1` averages over the four edge directions so a constant `center` guess scores 0.000<sup>[[17]](#fn-17)</sup>.

- **Mechanism conclusion**: the projector does not erase spatial coordinates; rather, **the LM is never taught how to read spatial coordinates out of the resampled grid**. Native Qwen2.5-VL benefits from large-scale 2D-RoPE spatial grounding pretraining between its native ViT and LM, whereas our Stage 1 InfoNCE pools all $Q$ queries into a single global mean vector before matching the caption, providing zero region-to-word supervision ([F11](#f11)).

Full token-budget table for [Section 3.2.3](#s3-6):

| projector | LM | visual tokens | Det. bal. acc | type acc | MCQ cls | 86-way macro-F1 | MCQ Localization | caption loc. recall | swap ΔNLL<sup>[[11]](#fn-11)</sup> | best val NLL<sup>[N2](#n2)</sup> |
|---|---|---|---|---|---|---|---|---|---|---|
| cross-attention, **6×6 (`q36`)** | VL-3B | **36** | 0.956 | **0.756** | **0.972** | **0.772** | 0.858 | 0.621 | **1.490** | **0.443** |
| cross-attention, 8×8 (`q64`, ref.) | VL-3B | 64 | 0.933 | 0.695 | 0.949 | 0.705 | 0.854 | **0.623** | 1.362 | 0.476 |
| cross-attention, 12×12 (`q144`) | VL-3B | 144 | **0.962** | 0.746 | 0.926 | 0.767 | **0.868** | 0.595 | 1.406 | 0.444 |
| 2×2 pixel-shuffle + MLP | VL-3B | 64 | 0.956 | 0.535 | 0.907 | 0.544 | 0.788 | 0.581 | 0.929 | 0.471 |

<a id="table-f2"></a>**Table F2.** Query-token budget and grid-preserving pixel-shuffle projector (all two-stage + LoRA, VL-3B, 224px, 5 epochs). The text-only 1.5B LM run is in [Appendix E](#appendix-e). Back to [Section 3.2.3](#s3-6).

### <a id="appendix-g"></a><a id="s3-5"></a>Appendix G. Memory and Compute Cost across Front-Ends and LM Sizes

Back to: [Section 3.1](#s3-1) · [F9](#f9)

- **Method**: closed-form parameter, weight-memory, KV-cache and prefill-GFLOPs accounting for a single image plus a 128-token text prompt ([scripts/frontend_cost.py](../scripts/frontend_cost.py) and [scripts/benchmark_latency.py](../scripts/benchmark_latency.py), extended here to include the exact `2 × MACs` GFLOPs of the cross-attention resampler, the 36-token variant and the `Qwen2.5-1.5B` stitch run; LoRA weights assumed merged at inference).

| configuration | LM | front-end params | whole-model weights bf16 / INT8 / INT4 (MiB) | visual tokens | KV cache vis / +128 text (MiB) | front-end GFLOPs (encoder + proj) | LM prefill GFLOPs (+128 text) | total prefill GFLOPs |
|---|---|---|---|---|---|---|---|---|
| native, 448px (run setting) | VL-3B | 668.7M (1.00×) | 7161 / 3581 / 1790 | 256 | 9.00 / 13.50 | 1342.9 (1.00×) | 2174.3 | 3517.2 (1.00×) |
| native, 224px (not evaluated) | VL-3B | 668.7M (1.00×) | 7161 / 3581 / 1790 | 64 | 2.25 / 6.75 | 331.7 (0.25×) | 1076.3 | 1408.0 (0.40×) |
| DINOv2 + resampler, 224px (`q64`) | VL-3B | 93.7M (0.14×) | 6065 / 3032 / 1516 | 64 | 2.25 / 6.75 | 48.5 (47.1 + 1.4; 0.04×) | 1076.3 | 1124.8 (0.32×) |
| DINOv2 + resampler, 224px (**`q36`**) | VL-3B | 93.7M (0.14×) | 6065 / 3032 / 1516 | **36** | **1.27 / 5.77** | **48.1** (47.1 + 1.1; **0.04×**) | **918.0** | **966.1 (0.27×)** |
| DINOv2 + resampler, 518px (`q64`) | VL-3B | 93.7M (0.14×) | 6065 / 3032 / 1516 | 64 | 2.25 / 6.75 | 308.5 (304.2 + 4.3; 0.23×) | 1076.3 | 1384.8 (0.39×) |
| DINOv2 + resampler, 224px (`q64`) | **1.5B** | **92.5M (0.14×)** | **3121 / 1560 / 780** | 64 | 1.75 / 5.25 | 48.3 (47.1 + 1.3; 0.04×) | **509.5** | **557.8 (0.16×)** |

<a id="table-g1"></a>**Table G1.** Analytic per-image memory and prefill compute (relative numbers against native 448×448). KV cache is reported as `visual-only / total with 128 text tokens` at `bf16`. Front-end GFLOPs include both the vision encoder and the projector.

- **Analysis** *(supports [F9](#f9))*:
- **Front-end vs. whole-model footprint**: replacing the native ViT + projector cuts visual front-end parameters by 7.1× (668.7M → 93.7M) and visual-token KV cache by 4× at 64 tokens (9.00 → 2.25 MiB) or 7.1× at 36 tokens (1.27 MiB). When paired with a 128-token prompt (`64 + 128 = 192` vs. `256 + 128 = 384` total tokens), total prefill KV cache and LM prefill GFLOPs drop by half. Because the 3.09B decoder dominates weight storage, total weights with VL-3B drop by 15.3% (7.00 → 5.92 GiB at `bf16`); pairing the same front-end with `Qwen2.5-1.5B` cuts total weights by **56.4%** (to 3.05 GiB at `bf16`, or **780 MiB at INT4**) and total prefill compute to **0.16×** (557.8 GFLOPs).
- **Compute efficiency**: including the resampler's 1.41 GFLOPs at 224px (4.25 GFLOPs at 518px), the 224px DINOv2 front-end requires **27.7× fewer GFLOPs** than native 448px, bringing total prefill compute down to 0.32× (`q64`) or 0.27× (`q36`). Even at 518px, total prefill compute remains 0.39× of native 448px while lifting `type acc` from 0.455 to 0.770. Hardware latency and quantized accuracy on edge NPUs remain to be measured ([O16](#o16)).
