# Peer Review and Author Rebuttal

**Manuscript:** *Align Before You Adapt: Diagnosing a Frozen DINOv2-to-LLM Stitch for Industrial Defect Inspection under Val-Locked Escape Budgets* (`.staging/wave10_docs/technical_paper_en.md`)

**Venue simulated:** CVPR main track / IEEE Transactions on Semiconductor Manufacturing (T-SM)

**How this document was produced.** The three reviews are written to be adversarial. Each one attacks what that reviewer's community would attack first. The rebuttal only cites numbers read from files in this repository during the review. Each number names its source file. Two re-analyses were run for this rebuttal, both CPU-only and read-only: (a) re-locking the detector thresholds at stricter budgets from the existing `unseen_predictions.jsonl` files, and (b) a cross-GPU comparison of the frozen-feature probe from the existing `run_manifest.json` files. At the paper's own 10% budget, (a) reproduces every count in Table 4 exactly. Neither re-analysis is pre-registered, and the rebuttal labels both as post-hoc.

---

## Reviewer 1: Semiconductor Fab Deployment (TSMC-style yield / ADC engineering)

### Summary

The paper stitches a frozen DINOv2-B/14 to a frozen Qwen2.5-1.5B through a 64-token cross-attention resampler. It argues that a vision-side alignment stage (InfoNCE plus an 86-class cross-entropy anchor) is what lets LLM-LoRA help rather than hurt. It then evaluates escape of held-out defect types under thresholds locked on 83 validation normal images at a 10% FPR budget, and proposes a retrieval gate that refuses to give a root cause when a frozen probe disagrees with the VLM. Section 7 turns these results into a seven-point "Fab Deployment Blueprint".

The engineering hygiene is unusually good for a VLM paper: SHA256-audited frozen weights, expected-vs-actual sample counts and thresholds that never see test data. My concern is the distance between what was measured and what the title and Section 7 imply for a fab.

### Major weaknesses

**W1.1. No evidence that anything transfers from DS-MVTec to SEM/AOI review images.** DS-MVTec is colour object photography of bottles, cables, hazelnuts and screws. Fab review images are grayscale SEM crops with charging artefacts and die-to-die (D2D) difference images, where the "defect" is a residual against a reference die. They also carry repeater signatures that cancel under D2D differencing and wafer-map context the crop does not contain. Section 6 lists these as limitations, yet Section 7 is titled "Fab Deployment Blueprint" and makes recommendations such as "Known-type ADC goes to a supervised classifier on frozen features (probe Macro-F1 0.765, 86-way)". That number is a DS-MVTec number. No experiment touches a semiconductor image, a public SEM set, or even a grayscale conversion of DS-MVTec.

**W1.2. A 10% FPR budget is not a fab operating point, and the protocol cannot express a 1% one.** At a review station, overkill (false alarms sent to human review) is typically budgeted below 1% per layer; anything near 10% floods the queue. The paper locks every detector at β = 0.10 on n = 83 validation normals (k = 8). Two problems follow:

- With 83 normals, the smallest non-zero budget the `lock_threshold` rule can express is 1/83 = 1.2%. With zero flagged normals, the 95% Clopper-Pearson upper bound on the true FPR is still about 4.3%. Certifying FPR < 1% with zero observed false alarms takes roughly 370 normal images.
- The headline "E misses 0 of 214 new-type images after 3-shot onboarding" comes at a **test** FPR of 22.9% (19/83), more than twice the locked validation budget. Table 4 shows D and E at test FPRs of 13.3% to 25.3% in every run. An OR of two detectors locked at 10% each was always going to land near 20%, and the paper acknowledges this for D. The escape numbers that look deployable are bought with an overkill rate no fab would accept, and the paper never shows the miss rate at a realistic budget.

**W1.3. Latency and throughput are unmeasured.** The only timing is the whole-run wall-clock (15.7 minutes on an A100, Section 6). A review station has a takt time per image. The VLM path needs a DINOv2 forward, a 1.5B-parameter prefill and, for the caption, up to 96 decoded tokens (`eval.caption_max_new_tokens: 96`). The proposed E detector also runs the probe, and the Case-RAG path adds retrieval. Without p50/p95 latency per image at batch 1 and at a realistic batch on a specified GPU, Section 7 cannot be costed. A blueprint without a latency figure is not a blueprint.

**W1.4. The operational cost of 3-shot onboarding is hidden.** Section 5.4 frames 3-shot onboarding as cheap: "three labelled groups per new type". In this implementation it is a full retrain of the stitched model, with 10 Stage-1 epochs, 2 Stage-2 epochs and re-evaluation, plus verified captions and GT masks for the new type. In a fab, a new defect type appears after a tool change or a process split. A model that needs a full retrain cycle, plus a caption-writing engineer, for every new type is a cost the paper should count. The paper's own numbers say the probe does the onboarding work anyway (probe recall 0.411 vs VLM 0.360; B alone misses 1 of 214).

**W1.5. Threshold transfer from val to test is unstable at n = 83.** The VLM detector A is locked at 8/83 false alarms on validation, but flags 14/83 test normals on fewshot3 and 12/83 on unseen_lora. In a fab, the validation set is last week's lot and the test set is this week's. A detector whose FPR nearly doubles between two draws from the same distribution needs a drift monitor before deployment, and the paper does not discuss one.

### Minor issues

1. Section 7 item 3 says E is "thresholded on validation normals at a false-positive budget set by review capacity". The paper only evaluates β = 0.10. A deployment recommendation should show at least the curve.
2. Image-level miss rate is not the fab metric. Fabs track lot-level and wafer-level escape, and a defect type that repeats across a lot is caught if any instance is caught. A paragraph on how image-level misses map to lot-level escape would help.
3. "Root cause" in Section 3.5 means a retrieved caption of a similar historical image. In a fab, root cause means a process step or tool, and that link does not exist in DS-MVTec. The term should be qualified.
4. Table 4 reports test FPR without confidence intervals, although `unseen_report.json` stores them.

### Questions for the authors

1. What is the miss rate of E and D at a validation budget of 0 or 1 false alarms out of 83?
2. What is the per-image latency of the A, B and E paths, and of a 96-token caption, on a T4 and on an inference-class GPU?
3. How long does 3-shot onboarding take end to end, from new labels to a re-locked threshold? How much of E's 0/214 is due to B alone?
4. Have you run any experiment on grayscale input, even a grayscale DS-MVTec, to see whether the 2-stage result survives losing colour?

### Rating

**2 / 5 (Weak Reject).** Confidence 4/5. The diagnostic content is sound, but the deployment framing is not supported by the evidence, and the one operating point evaluated is outside any fab's overkill budget.

---

## Reviewer 2: Multimodal / VLM Representation Learning

### Summary

The authors connect a frozen DINOv2-with-registers ViT-B/14 to Qwen2.5-1.5B-Instruct. They compare linear, MLP, pixel-shuffle, dual-encoder and cross-attention resampler projectors, and report that a 2×2 Stage × LoRA ablation reverses the sign of LoRA's effect (−0.182 without alignment, +0.166 with it). An image-swap ΔNLL diagnostic shows that the 1-stage LoRA model ignores image content. They also report a 69.5× ratio between the norms of visual and text tokens and argue that it is harmless because of Qwen2's pre-RMSNorm.

### Major weaknesses

**W2.1. The 69× norm argument is a hypothesis presented as an explanation.** Section 5.2 says the direction of a visual token "matters to the sublayers while its magnitude mostly lives in the residual stream", and supports this with two runs: the RMSNorm-gate MLP (ratio 1.1, Macro-F1 0.185) and the champion (ratio 69.5, 0.641). These two runs differ in projector (MLP-256 vs resampler-64), training (1-stage vs 2-stage) and LoRA (off vs on). They cannot isolate the norm. The mechanism also has a consequence the paper does not discuss. A visual token with L2 norm ≈ 64 enters a residual stream where text tokens have norm ≈ 0.92. Each sublayer then adds an update computed from the *normalised* token, an update of roughly text-token scale, so the visual token's residual stays dominated by its input embedding through many layers. If so, visual tokens act mostly as fixed keys and values and are barely transformed by the LLM. That may be why a single resampler works, or it may cap what the model can learn. Either way it needs measuring: per-layer residual norm and attention mass on the visual positions, and the champion recipe rerun with `output_norm: rmsnorm_gate`.

**W2.2. Why the two-stage recipe works is under-analysed against LLaVA and BLIP-2.** LLaVA trains its projector first on caption NLL through the frozen LLM, then unfreezes. BLIP-2 trains the Q-Former with ITC, ITM and image-grounded generation before connecting it to the LLM. The paper's Stage 1 is closest to BLIP-2's ITC, but with two differences that matter:

- The text target is the *mean of frozen input-embedding rows* of the caption, a bag-of-tokens vector with no contextualisation. DS-MVTec captions are templated ("The upper left corner has a small breakage defect…"), so these targets probably cluster by template more than by meaning.
- A cross-entropy head over the **86 evaluation labels** is trained with weight 1.0, reaching 0.841 validation class accuracy. Stage 1 is therefore partly a supervised classifier for exactly the labels the classify task asks about. The Stage-2 auxiliary CE (weight 0.1) then keeps the projector close to that classifier.

Without an ablation of InfoNCE only, CE only and both, the reader cannot tell whether "alignment" or "label injection" prevents the collapse. If it is label injection, the comparison against LLaVA-style projectors trained only on caption and QA NLL is not like-for-like.

**W2.3. Selection bias across stitched designs.** Table 2 shows 13 stitched designs (plus a sanity run) on the same 302-image test set. The champion 0.641 is the maximum, chosen on test. Model selection *within* a run uses validation NLL, but the choice *between* designs does not use validation at all. With a median of three test images per label, picking the best of 13 on test inflates the winner. The paper mentions this in Section 6 but still uses 0.641 in the abstract and against the native baseline, which got one configuration.

**W2.4. The "1.5B vs 3B" comparison counts parameters on the wrong axis.** The difference that matters is not LLM size:

| | Stitched champion | Native Qwen2.5-VL-3B + LoRA |
| :--- | :--- | :--- |
| Trainable parameters | 7,049,984 (projector 5,960,448 + LoRA 1,089,536) | 1,843,200 (LoRA only) |
| Visual tokens per image | 64 | 256 (200,704 px = 448², 14 px patches, 2×2 merge) |
| Vision tower | DINOv2-B (≈86M, frozen) | Qwen2.5-VL ViT (≈0.67B, frozen) |
| Label-supervised stage | 10 epochs with an 86-way CE head | none |
| Optimizer steps | 170 (Stage 1) + 690 (Stage 2) | 690 |
| Hardware / precision | A100, bf16 | T4, fp16 |

The stitched model trains about 3.8× more parameters, gets an extra label-supervised stage, and its trainable projector can adapt to the visual domain, whereas the native model's visual path is frozen end to end. "A smaller LLM beats a larger one" is not what this table shows.

**W2.5. Diagnostic sample size.** The swap test uses 96 test images (503 swap samples), and the cross-image cosine is computed on the same 96. The 1-stage LoRA conclusion ("detects that an image is present, not what it shows") rests on a ΔNLL of 0.008 against 0.672 for the zero-image swap. That is a large contrast and probably safe, but no interval is given for any diagnostic.

### Minor issues

1. Section 3.1: "With width W = 768 = D_v the key/value projection is the identity, so K = LN(X)." `kv_proj` is the identity (`src/models/projector.py:151`), but every `ResamplerLayer` still applies its own `k_proj` and `v_proj` (`Linear(768, 768)`, `projector.py:110, 120–121`) before attention. The formula hides this; the text says the opposite.
2. Section 3.3 gives the Stage-1 warmup (5%) but not the Stage-2 warmup, which is 3% (`train.warmup_ratio: 0.03`, about 17–20 steps).
3. The temperature τ = 0.07 is fixed, not learnt as in CLIP. With soft multi-positive targets and many identical normal captions per batch, the effective number of negatives per batch varies. A short note on batch composition (normals per batch of 64) would help.
4. Related work omits the line on modality gap and token-norm mismatch in LLaVA-style models. W2.1 sits directly in that line.

### Questions for the authors

1. What happens to the champion recipe with `output_norm: rmsnorm_gate` (resampler, 2-stage, LoRA)?
2. What are the Macro-F1 values of Stage 1 with contrastive weight 0, and with CE weight 0?
3. What validation metric would you use to select among the 13 designs, and which design would it select?
4. Can you report attention mass on visual positions per layer for the champion and the 1-stage LoRA run?

### Rating

**3 / 5 (Borderline).** Confidence 4/5. The 2×2 ablation and the swap diagnostic are a useful contribution. The mechanism claims (norm, alignment) are under-tested, and the native comparison is framed on the wrong axis.

---

## Reviewer 3: Statistical Rigour and Reproducibility Audit

### Summary

I audited the manuscript against the repository (`results/*/run_manifest.json`, `unseen_report.json`, `train_steps.jsonl`, `case_rag_suite.md`). The provenance machinery is strong: config SHA256, git commit, pinned dataset hashes, per-tensor freeze digests and sample-count asserts. My concerns are about which comparisons the data can support, not about whether the data are real.

### Major weaknesses

**W3.1. The A100-bf16 vs T4-fp16 confound reaches further than Section 6 admits, and one sentence is vacuous.**

- Section 6 says "every Ampere run records 0 overflow skips, while the T4 runs record 1 to 5". The GradScaler is constructed with `enabled=precision == "fp16"` (`src/engine/trainer.py:110`). Under bf16 there is no scaler and no skip counter, so 0 is true by construction, not a measurement. The same goes for "It trains without overflow" (Section 5.2) for the bf16 champion. The guards only check that loss and weights are finite.
- The confound is not limited to fp16 vs bf16. The manifests show that the frozen-feature ridge probe, which involves no LLM and no training noise, gives test Macro-F1 **0.7645 on L4/bf16** (`20261201-071440-full/baseline_dinov2_linear_probe__bf16`) and **0.7484 on A100/bf16** (`20261206-063945-full/stitch_dinov2_resampler_2stage_lora__bf16`). These runs share the config, torch 2.14.1, transformers 4.57.6, DINOv2 commit `a1d738cc`, the records SHA256 and the split. Only the GPU differs (the code commit differs too, but `git diff 8f4e2e2 42e2a42` touches none of the probe or preprocessing code). The abstract's "0.765" is the L4 number. The champion's own A100 run shows **0.748**.
- The champion vs its 518 px LoRA variant (0.641 vs 0.309) and the champion vs native LoRA (0.641 vs 0.404) both cross GPU and precision, so neither comparison can be attributed to the method.

**W3.2. Stage-1 asymmetry confounds the 2×2.** The 2-stage cells receive 170 extra optimizer steps with a label-supervised 86-way CE at lr 10⁻³. The 1-stage cells receive none. "Alignment helps LoRA" and "170 more steps of supervised training help LoRA" are not separated. A 1-stage run with a matched step budget, or a Stage 1 without the CE head, is needed.

**W3.3. Single seed; Rule 5 pending.** All 21 runs use `run.seed: 0`. The paired bootstrap interval for champion vs 518 px frozen, about [0.016, 0.128], resamples test images. It says nothing about training variance, which is what the 0.641 vs 0.309 discrepancy suggests is large. Rule 5, the only rule designed to catch this, is `pending_multi_seed` in all four held-out runs. The `seed1.yaml` and `seed2.yaml` overlays exist and have not been run.

**W3.4. The leave-one-out case bank inflates match rates and the threshold was never locked.**

- The bank is the eval split's own GT captions, queried leave-one-*image*-out (`exclude = [row["sample_id"]]`, `src/engine/case_rag.py:459`). The split groups images by `merged_group` (same `source_image` or same image hash, `src/data/split_guard.py`). Any sibling of the query image in the same merged group stays in the bank. The paper argues that unseen-type *refusal* rates are lower bounds. That is plausible, but the *match* rates (95.0% on the champion) are then upper bounds, and the paper does not say so.
- `min_score = 0.35` with equal weights on label, location and morphology (`DEFAULT_WEIGHTS`, `case_rag.py:79`) sits 0.017 above the label-only score of 1/3. In effect the gate matches whenever the label agrees and at least one controlled-vocabulary word is shared, or, with a *different* label, when the two Jaccards sum to 1.05 or more. That is a structural rule, not a tuned threshold. The paper should say this rather than "not tuned on test, but … not locked on validation".

**W3.5. Multiple testing.** Across the four held-out runs the paper reports 13 exact McNemar tests: A vs C on unseen (4), D vs E on unseen (4) and seen (4), and VLM vs probe on new types (1). It also applies 5 reading rules per run, and shows a per-category F1 heatmap over 15 categories and 86 labels with a median of 3 test images per label. No correction is applied or discussed. The D-vs-E result on logical anomalies (p = 0.002) is the paper's main positive escape finding, so it should be shown to survive correction.

**W3.6. FPR estimated on 83 normals.** One image is 1.2 points. The 5-point limit of Rule 3 is four images. Val-to-test drift of detector A (8/83 → 14/83 on fewshot3) is the same size as that limit.

**W3.7. Reproducibility gaps in the code.**

- Every config loads `revision: main` for DINOv2, Qwen2.5-1.5B and Qwen2.5-VL-3B. The manifest records the resolved commit (`a1d738cc…`, `989aa798…`, `66285546…`), so a published run can be audited after the fact. A re-run of the same config SHA256 next month, however, may load different weights.
- `torch.use_deterministic_algorithms` is never set. `answer_nll` uses `index_add` on CUDA (`src/models/stitched_vlm.py:202`), and the SDPA backward is non-deterministic, so a seed-0 rerun is not expected to be bitwise identical.

### Minor issues

1. ECE with 10 bins on about 300 test items per run leaves several bins with fewer than 10 items. Report bin counts or use adaptive bins.
2. Section 3.4 calls the protocol pre-registered. Give the commit hash of `docs/wave6_unseen_protocol.md` and show that it predates the first held-out run.
3. Table 4 shows rates without intervals. `unseen_report.json` stores Clopper-Pearson intervals; show them.

### Questions for the authors

1. Which of the 13 McNemar tests survive Holm correction?
2. Can you state the hardware noise floor of a deterministic stage, for example the probe, across L4, A100 and T4?
3. Will seeds 1 and 2 be run before submission, and on which GPU?
4. Can the case bank be rebuilt from the train split (`bank_source="train_split"` already exists in `run_case_rag`), with exclusion by `merged_group`?

### Rating

**2 / 5 (Weak Reject).** Confidence 5/5. Data integrity is good. Three headline comparisons (champion vs 518 px LoRA, champion vs native, probe vs champion) cross hardware, and the statistics need multiple-testing control and seeds.

---

## Author Rebuttal

We thank the three reviewers. Most of their points are correct, and several can be answered from artifacts already in the repository without new GPU runs. Where a point needs new runs we say so and list the runs in the checklist. Re-analyses done for this rebuttal are marked **[post-hoc]**; they were not part of the pre-registered protocol.

### To Reviewer 1

**R1.1 (domain gap).** Agreed. Nothing in the paper measures SEM/AOI transfer. We will rename Section 7 from "Fab Deployment Blueprint" to "Deployment hypotheses for a review station". Every item will be marked as measured on DS-MVTec only, and the abstract sentence "what a fab would actually deploy" goes. We will not add a grayscale DS-MVTec experiment to this submission. It would test loss of colour but not D2D residuals or charging, so it would not answer the question it appears to answer.

**R1.2 (10% budget; 1% operating point).** The reviewer is right, and the re-analysis below makes the point more sharply than the paper did. **[post-hoc]** We re-locked all three thresholds from the stored `unseen_predictions.jsonl` scores, using the same `lock_threshold` rule (k = 0, 1, 2, 4, 8 val false alarms out of 83). At k = 8 it reproduces every count in Table 4 exactly. Unseen misses / test false alarms (out of 83):

| Run (unseen N) | Detector | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 (paper) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| unseen_frozen (256) | D = A∨C | 101 / 1 | 12 / 5 | 3 / 8 | 2 / 8 | 1 / 15 |
| | E = A∨B | 164 / 1 | 17 / 4 | 12 / 4 | 10 / 4 | 2 / 11 |
| unseen_lora (256) | D | 92 / 0 | 63 / 2 | 18 / 8 | 13 / 14 | 8 / 19 |
| | E | 160 / 0 | 106 / 1 | 85 / 3 | 27 / 10 | 5 / 15 |
| unseen_logical (85) | D | 52 / 0 | 28 / 2 | 19 / 9 | 16 / 10 | 13 / 18 |
| | E | 78 / 0 | 32 / 1 | 22 / 4 | 7 / 8 | 3 / 16 |
| fewshot3 (214) | D | 25 / 0 | 5 / 8 | 3 / 12 | 1 / 16 | 0 / 21 |
| | E | 27 / 0 | 7 / 7 | 3 / 8 | 0 / 13 | 0 / 19 |

At the strictest lock (k = 0: no validation false alarm, 0–1 test false alarms), E lets 160 to 164 of 256 zero-shot unseen defects escape, and 27 of 214 after 3-shot onboarding. The "0 of 214" result needs k ≥ 4, which means 13 or more test false alarms (≥ 15.7%). We will add this table to Section 5.4 and say plainly that our escape numbers hold at a 10–25% overkill rate, not at a fab budget.

Even k = 0 does not certify a 1% budget: with 0/83 the 95% Clopper-Pearson upper bound is 4.3%, and bounding the FPR below 1% with zero observed false alarms needs about 370 normal images. We will state this sample-size requirement in Section 6.

**R1.3 (latency).** Agreed; it was not measured. The companion engineering audit (`codebase_fp16_and_engineering_audit.md`, Section 3) gives a static estimate. A classify or detection query needs one prefill and no decoding: roughly 0.48 TFLOP per image for the 224 px stitched model, 0.74 TFLOP at 518 px and about 3.3 TFLOP for native Qwen2.5-VL-3B at 448². Caption decoding is memory-bound, at roughly 10 ms per token on a T4 at batch 1 for the 1.5B LLM. These are estimates, and we will label them as such. The same audit specifies `scripts/benchmark_latency.py`; its measured p50/p95 numbers on a T4 are a precondition for keeping any deployment language.

**R1.4 (3-shot onboarding cost).** Agreed. On a T4, the fewshot3 run took 45 minutes end to end (manifest timestamps 18:05:54 → 18:50:57 UTC), covering Stage 1, Stage 2, evaluation and diagnostics. The reviewer's reading of our numbers is also right. B alone misses 1 of 214 new-type images at k = 8, and the probe beats the VLM on new-type recall (0.411 vs 0.360; McNemar p = 0.207, not significant). We will rewrite Section 7, item 4: onboarding means refitting the ridge probe, which takes seconds on CPU. The VLM is not retrained for a new type unless its captions are needed.

**R1.5 (val→test FPR drift).** Agreed, and the drift is in the data: A goes from 8/83 on validation to 14/83 on test in fewshot3 and to 12/83 in unseen_lora. We will add Clopper-Pearson intervals on test FPR to Table 4. Section 7 will state that a deployed threshold needs a running FPR monitor on known-good images.

**Minor.** "Root cause" will become "nearest verified historical case". We will add a lot-level paragraph only as a stated limitation, since DS-MVTec has no lot structure.

### To Reviewer 2

**R2.1 (69× norm).** Agreed: it is a hypothesis, and the two runs cited cannot isolate it. We will rewrite the Section 5.2 paragraph to say that the RMSNorm-gate run and the champion differ in projector, training and LoRA, so the comparison does not isolate the norm. The reviewer's residual-stream point is a good one, and we will not speculate on it without data. The engineering audit adds a per-layer residual-norm and visual-attention-mass hook to the diagnostics. The rerun of the champion with `output_norm: rmsnorm_gate` is in the checklist.

One related fact belongs in the paper. The fp16 overflow skips on the T4 runs are not evidence about the norm in either direction. All 21 stitched skips fall at optimizer steps 2–54, while the loss scale halves down from its default of 2^16, and none occur in the remaining 514–636 steps of any run. The frozen-LLM and LoRA held-out runs skip first at the same step 6, with near-identical losses (2.671 and 2.653), after five warmup steps in which LoRA has barely moved. The audit (§1) traces the trigger to the GradScaler's initial scale and the location to the fp16 backward of the frozen decoder. It cannot yet name the op, and it does not exclude the visual tokens: the stitched backward produces activation-gradient elements at least 4–16 times larger than the native model's. Its gradient probe (patch P2) settles this in one short GPU run.

**R2.2 (why two-stage works; label injection).** The reviewer is right that Stage 1 contains an 86-way supervised CE on the evaluation labels and reaches 0.841 validation class accuracy. We cannot currently separate alignment from label injection. We will (i) state this explicitly in Section 3.2 and in the RQ1 conclusion, and (ii) add Stage-1 ablations with InfoNCE only (`cls_weight: 0`) and CE only (`contrastive_weight: 0`). Both are config-only changes. On the text target: the mean of input-embedding rows is a bag-of-tokens target, and DS-MVTec captions are templated. We will say so, and add BLIP-2's ITC to the related work as the closest prior Stage 1.

**R2.3 (selection bias).** Agreed. Each run selects its checkpoint by validation NLL, but the choice between designs was made on test. We did not compute validation Macro-F1 for the stitched designs, and we will not pretend otherwise. For the revision we will compute validation classify Macro-F1 for every design from the saved checkpoints, select the design on validation, and report its test number next to the test-selected 0.641. If they differ, the abstract will use the validation-selected one.

**R2.4 (parameter and compute accounting).** Agreed. We will adopt the reviewer's table, with the trainable-parameter numbers read from the manifests (`models.projector_params` 5,960,448; `models.lora.params` 1,089,536; native 1,843,200). We will reframe RQ2 from "1.5B vs 3B" to "a trainable visual adapter with label-supervised alignment vs a frozen native visual path". The "smaller LLM beats larger" reading will be removed.

**R2.5 (diagnostic intervals).** We will add bootstrap intervals over the 96 images for ΔNLL and the cross-image cosine.

**Minor.** (1) Correct: the Section 3.1 sentence will say that `kv_proj` is the identity but each layer still applies `k_proj` and `v_proj`. (2) The Stage-2 warmup (3%) will be stated. (3) Batch composition will be reported. (4) Related work will be extended.

### To Reviewer 3

**R3.1 (hardware confound; vacuous overflow sentence).** Both points are correct.

- The "0 overflow skips on Ampere" and "trains without overflow" sentences will be replaced by: "bf16 runs use no loss scaler; their guards only assert finite losses and weights at every step."
- **[post-hoc]** The noise floor the reviewer asks about, measured on the probe, which is deterministic given the features, at identical config, software and data hashes:

  | Resolution | L4 / bf16 | A100 / bf16 | T4 / fp16 |
  | :--- | ---: | ---: | ---: |
  | 224 px | 0.7645 (λ = 10) | 0.7484 (λ = 10) | – |
  | 518 px | 0.7792 (λ = 10) | 0.7727 (λ = 10) | 0.7781 (λ = 1) |

  On the frozen-feature path, the GPU changes test Macro-F1 by up to 0.016 at 224 px and 0.0065 at 518 px.

  The engineering audit (§4.1) found a second precision effect, this time in the readout. Option-letter log-probs come from the LLM head in the model dtype. Under bf16 they lie on a 0.125 grid, and 17 to 92 of the 1,248 scored questions per bf16 run end in an exact top-1 tie, against 2 to 12 per fp16 run. `pick_letter` breaks ties toward the lowest letter. On the champion this affects 17 questions (8 classify): 7 were credited and 4 lost by the tie-break. We will re-score every stitched run from its saved checkpoints with an fp32 readout (audit patch P6) and report both numbers. At 518 px, T4 fp16 lies between the two bf16 GPUs. This bounds the effect on the *vision* side only. It does not clear the LLM path, where 28 fp16 decoder layers are trained through. The 0.332 gap between the champion and its 518 px LoRA variant is twenty times this floor, but we cannot attribute that gap to resolution, precision or seed without the reruns. The paper will say exactly that.
- We will replace the abstract's "0.765" with the champion's own in-run probe, 0.748 on the same A100 features. The probe–champion gap becomes 0.107, not 0.124.
- The T4 skips are smaller than "1 to 5" suggests. All 21 skips across the five stitched T4 runs fall at optimizer steps 2–54, with zero in the remaining 514–636 steps of every run (`train_steps.jsonl`). They are at most 5 of 568 updates (0.9%), during or just after warmup. The native T4 run skipped once, at step 498 of 690. We do not think the skips explain 0.641 vs 0.309. We cannot prove that either, because fp16 also changes every forward activation.

**R3.2 (Stage-1 asymmetry).** Agreed. The 2×2 compares "2 epochs" against "10 image-only epochs plus 2 epochs", and the 10 epochs include an 86-way CE. The revision adds a step-matched 1-stage control, plus the CE-only and InfoNCE-only Stage-1 ablations from R2.2. Until then, RQ1 will be phrased as "an alignment stage with a label anchor", not "alignment".

**R3.3 (single seed).** Agreed. Seeds 1 and 2 of the four held-out configs, the champion, its 518 px variant and the native LoRA baseline are the first items in the checklist. All of them will run on one GPU type and precision. Rule 5 stays `pending_multi_seed` until then, and no ranking in the paper will be stated more strongly than "not distinguishable at one seed" where the bootstrap interval allows it.

**R3.4 (LOO bank and the 0.35 threshold).** Both points are correct. We will (i) say that match rates under `eval_loo` are upper bounds, (ii) change the exclusion from `sample_id` to `merged_group`, (iii) add `bank_source="train_split"` results, a mode that already exists in `run_case_rag`, as the primary number, and (iv) describe `min_score = 0.35` as what it is: with equal weights and no visual feature, label agreement scores 1/3, so 0.35 means "label agrees and at least one controlled-vocabulary word is shared". It also admits a case of a different label whose location and morphology Jaccards sum to 1.05 or more, a branch the paper does not mention (`case_rag.py:187–195`; audit §4.4).

**R3.5 (multiple testing).** **[post-hoc]** Holm–Bonferroni over all 13 McNemar p-values reported in the four `unseen_report.json` files:

| Test | p | Holm-adjusted | Survives α = 0.05 |
| :--- | ---: | ---: | :--- |
| A vs C unseen, unseen_lora (C better) | 6.7 × 10⁻⁷ | 8.7 × 10⁻⁶ | yes |
| A vs C unseen, fewshot3 (A better) | 5.6 × 10⁻⁶ | 6.8 × 10⁻⁵ | yes |
| D vs E unseen, unseen_logical (E better) | 0.00195 | 0.0215 | yes |
| A vs C unseen, unseen_frozen (A better) | 0.0237 | 0.237 | no |
| the other 9 (fewshot VLM vs probe, D vs E seen ×4, D vs E unseen ×3, A vs C logical) | 0.207 – 1.0 | ≥ 1 after adjustment | no |

The logical-anomaly result (E beats D) survives, as do both A-vs-C results that the reading rules rely on. The A-vs-C difference on unseen_frozen does not survive. It was used only by Rule 2, which compares counts and is not a significance test. We will put this table in the paper. The per-category heatmap will carry a caption saying that it is descriptive (median 3 images per label) and supports no per-category claim.

**R3.6 (83 normals).** Agreed; see R1.2 and R1.5. Rule 3's 5-point limit will be described as "four test images".

**R3.7 (reproducibility).** We will pin all three model revisions in the configs to the commits the manifests recorded (`a1d738cc…` DINOv2, `989aa798…` Qwen2.5-1.5B-Instruct, `66285546…` Qwen2.5-VL-3B-Instruct). This changes the config SHA256 of future runs, which the manifest records. We will add an opt-in `run.deterministic` switch for the reruns (see the engineering audit, Section 4). We will also state that the current runs are seed-controlled but not bitwise reproducible.

**Minor.** ECE bin counts will be reported. The protocol commit hash will be cited. Intervals will be added to Table 4.

---

## Submission-Readiness Revision Checklist

Status key: **[text]** = edit only; **[CPU]** = computable from existing artifacts; **[GPU]** = needs new runs.

### Blocking: no submission without these

- [ ] **[GPU]** Re-run on **one** GPU type and precision: champion (224 px 2-stage LoRA), its 518 px variant and native Qwen2.5-VL-3B LoRA, each with seeds 0, 1 and 2 (overlays `seed1.yaml` and `seed2.yaml`). Report mean ± range.
- [ ] **[GPU]** Seeds 1 and 2 for the four held-out configs; run `python -m src.engine.unseen_eval aggregate` to decide Rule 5.
- [ ] **[GPU]** Stage-1 ablations: InfoNCE only (`cls_weight: 0`), CE only (`contrastive_weight: 0`), and a step-matched 1-stage control.
- [ ] **[CPU]** Validation classify Macro-F1 for all 13 stitched designs from the saved checkpoints. Select the design on validation and report its test score.
- [ ] **[GPU, eval only]** Re-score every stitched run with an fp32 option-letter readout (audit patch P6), which removes the bf16 lowest-letter ties. Report old and new classify and MCQ numbers side by side.
- [ ] **[text]** Replace the abstract's probe number 0.765 (L4) with the in-run A100 value 0.748. Restate the gap as 0.107.
- [ ] **[text]** Remove "0 overflow skips on Ampere" and "trains without overflow"; say bf16 has no loss scaler.
- [ ] **[text]** Rename Section 7 to deployment hypotheses; remove "what a fab would actually deploy" from the abstract.
- [ ] **[CPU → text]** Add the k = 0…8 re-lock table (R1.2) and the ~370-normal sample-size statement.
- [ ] **[CPU → text]** Add the Holm table (R3.5).

### Strongly recommended

- [ ] **[GPU]** Champion recipe with `output_norm: rmsnorm_gate`; per-layer residual-norm and visual-attention-mass diagnostics.
- [ ] **[GPU]** `scripts/benchmark_latency.py` (spec in the engineering audit) on a T4 and one inference GPU: p50/p95 per image for A, B, E and a 96-token caption, plus peak VRAM.
- [ ] **[CPU]** Case-RAG with `bank_source="train_split"` and exclusion by `merged_group`. Describe `min_score = 0.35` as a structural rule.
- [ ] **[text]** Parameter and compute accounting table (R2.4); reframe RQ2.
- [ ] **[text]** Fix the Section 3.1 k/v projection sentence; state the Stage-2 warmup of 3%.
- [ ] **[text]** Intervals on Table 4 test FPR; ECE bin counts; protocol commit hash.

### Code and release hygiene (before the camera-ready tag)

- [ ] Pin `revision:` to the commit hashes recorded in the manifests for DINOv2, Qwen2.5-1.5B and Qwen2.5-VL-3B.
- [ ] Add a config-driven `train.fp16_scaler` (init scale, growth interval) and per-step `loss_scale` logging (patch P1 in the audit). Keep the field optional so existing config hashes do not change.
- [ ] Opt-in `run.deterministic` switch (patch P4).
- [ ] Replace `2.0 ** n` in `mcnemar_exact` with the log-space binomial CDF that already exists (patch P5).
