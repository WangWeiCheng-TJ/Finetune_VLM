# Research Note Structure Review: Current vs. Proposed

**Purpose of this document**: a self-contained brief for an independent reviewer. It compares the current structure of [research_logic_note.md](research_logic_note.md) with a proposed restructure, lists the trade-offs, and asks specific questions. The reviewer does not need the chat history; the note itself is the source of truth for numbers.

**Context**

- Project: can a VLM pretrained on general data be used for industrial defect inspection (DS-MVTec subset of MMAD)? Where does it fail, why, and how to fix it?
- Audience: a side project to support job applications (Applied Scientist / Research Engineer). A paper may follow later, so the structure should also survive that.
- Models: native Qwen2.5-VL-3B (zero-shot and LM-side LoRA); "stitch" models: frozen DINOv2 → trained projector (MLP or cross-attention resampler, one- or two-stage alignment) → frozen Qwen2.5-1.5B (optionally + LoRA); DINOv2 linear probe; unseen-defect and few-shot runs; Case-RAG refusal gate.
- All numbers are single-seed. Every finding is a draft.

---

## 1. Current Structure

```
Motivation (Where / Why / How)
1. Where does it fail?          dimensions: Defect Presence, Defect Type, Reasoning / Open-Set
2. Why does it fail?
   Diagnostic: image-swap test (swap ΔNLL)
   RQ2.1 Detection and Identification: Vision or LM?
     Observation (binary + classifier)
     Theory 1  LM side         native zero vs. native + LoRA            Tables 1, 2
     Theory 2  Vision side
       Path 2a  fine-tune native vision encoder                          not run
       Path 2b  replace visual front-end
         Step 1  DINOv2 probe (+ Qwen probe, not run)                    Table 3
         Step 2  stitch build-up: MLP → resampler → 2-stage → + LoRA     Tables 4, 5
     Theory 3  Both sides
       3a  light: projector + LM LoRA                                    Tables 6, 7 (repeat 4, 5)
       3b  full end-to-end fine-tuning                                   not run
3. How to solve it?
   list of configs (mostly already used in 2)
   RQ3.1 Unseen defect types (U1: can the LM fill the open-set gap; U2: how it breaks)   Tables 8, 9
Findings F1–F7 · Open Items O1–O13 · Notes N1–N5 · Appendix A–C
```

Every theory / path uses the same fields: Experiment → Controlled variable → Expected outcome → Metrics → Result → Analysis (Conclusion, Limitations) → Follow-up.

### Strengths

- **One causal chain in one place.** Theory 1 → 2 → 3 reads as a single diagnosis: LM alone fixes detection but not identification → the visual side is the bottleneck → but only with the right projector → combining both sides works if alignment comes first.
- **Uniform template.** Every theory has the same seven fields, so gaps are easy to spot.
- **Already written and cross-linked** (tables, findings, open items, notes, appendix all point at each other).

### Weaknesses

- **Section 2 is overloaded.** It holds both the diagnosis and the engineering of the fix (projector types, two-stage recipe, resolution, LoRA). Path 2b Step 2 and Theory 3a are mostly solution building, not cause finding.
- **Section 3 is nearly empty for seen defects.** Its config list duplicates runs already analysed in Section 2; only few-shot, Case-RAG and the unseen analysis are new.
- **Duplicated tables.** Tables 6 / 7 repeat rows of Tables 4 / 5.
- **Unseen defects sit awkwardly.** They are measured on the fine-tuned recipe, i.e. after the fix, yet Section 1 also lists Open-Set as an initial failure dimension.

---

## 2. Proposed Structure

**Boundary rule.** An experiment belongs to **Why** if it is designed to tell competing hypotheses apart (a controlled diagnostic). It belongs to **How** if it is designed to raise the metric, building on what Why found. A run that serves both is reported once in How and cited in Why.

```
Motivation
1. Where does it fail? (native model)
   detection (binary), identification (classifier); Reasoning: not done
2. Why does it fail? (theory + a few diagnostic experiments)
   Diagnostic tools: image-swap test, cross-image cosine
   T1  LM side: native zero vs. native + LoRA → detection recoverable, identification not      Tables 1, 2
   T2  Vision side:
       does the feature carry the signal?  DINOv2 probe vs. Qwen probe (Qwen probe not run)     Table 3
       why plain stitching fails: DINOv2 + MLP → LM ignores the image (swap ΔNLL ≈ 0), tokens collapse
   Mechanism: LM LoRA can blind the LM (val NLL ↓ while swap ΔNLL ↓)
   T2a / T3b listed as untested hypotheses
3. How to solve it? (seen defect types)
   3.1 visual front-end: resampler, two-stage alignment, 518px                                  Table 4
   3.2 adapt both sides: alignment first, then LM LoRA                                          Tables 5 (+6)
4. Where does the fine-tuned model still fail? Unseen defect types
   4.1 U1 can the LM fill the open-set gap?                                                     Tables 8, 9
   4.2 U2 without retraining, how does it break?
   4.3 How: few-shot onboarding, Case-RAG refusal gate, combined detectors (E = A OR B)
Findings · Open Items · Notes · Appendix (unchanged)
```

### Strengths

- **Why becomes short and theory-led**: hypotheses plus two or three decisive diagnostics. Easier to present in an interview ("we found the LM ignored the image, measured by one cheap test").
- **How tells an engineering story**: projector → alignment → LoRA, each step with its gain.
- **A second Where → How loop** for unseen defects matches how the work actually happened (fix first, then stress-test) and gives the negative open-set result (F7) a natural home that motivates Case-RAG.
- **Removes duplicated tables** (Tables 6 / 7 fold into How).

### Weaknesses / risks

- **The causal chain gets split.** Some evidence for Why (e.g. "the right projector fixes it, so alignment was the bottleneck") lives in How; Why must cite forward. Readers may need to jump.
- **Boundary cases.** The MLP-vs-resampler comparison is both a diagnostic (alignment matters) and a fix. The rule says "report in How, cite in Why", but the reader may expect it in Why.
- **Larger edit.** Most of Path 2b Step 2 and Theory 3 moves; all anchors and back-links must be updated (Findings, Open Items, Notes, extra-analyses log).
- **Section 4 may look like an afterthought** unless Section 1 announces it ("the fine-tuned model is re-tested on unseen types in Section 4").

---

## 3. How the Proposed Version Would Be Written

- **Section 2** keeps only: the swap-test definition; Theory 1 with Tables 1–2; Theory 2 as the probe question (Table 3) plus one paragraph on the MLP failure (numbers from Table 4 row (a), cited forward); the LoRA-blinding mechanism as a short paragraph citing Table 5; T2a and T3b as one-line hypotheses linked to Open Items.
- **Section 3** absorbs Path 2b Step 2 (Table 4 with Analysis) and Theory 3a (Table 5; Table 6 kept only if the "adapt one side vs. both" comparison is worth a separate table).
- **Section 4** takes RQ3.1 as is, plus few-shot and Case-RAG results (Case-RAG not yet summarised in the note).
- **Section 1** lists only native-model failure dimensions; its Open-Set item becomes a pointer to Section 4.
- Findings F1–F7, Open Items, Notes and Appendix stay; only anchors change.

---

## 4. Questions for the Reviewer

1. Is the boundary rule (diagnostic → Why, metric-raising → How) the right one, or should Why keep the full causal chain including the fix that confirms it?
2. For a job-application audience (interviews, portfolio), which structure reads better? For a later paper?
3. Should unseen defects be a separate Section 4 (second Where → How loop) or a sub-section of How?
4. Is anything in the current note placed under the wrong question regardless of which structure is chosen?
5. Are any claims stronger than the single-seed evidence allows (see Findings F1–F7 and each Limitations block)?

---

## 5. Decision (2026-12-10)

Adopted the reviewer's variant of the four-section structure. Split rule: **Section 2 diagnoses the native VLM only; everything about building and debugging the stitch model (projector choice, alignment, swap-test diagnostics, LoRA blinding) stays in Section 3**, so no section cites a later one for its evidence. Also applied from the review:

- Section 1 now states the native zero-shot results inline (F1, F3) and keeps only a short scope note for CNN / Wafer / Medical Imaging; stitch and unseen config lists were removed from it.
- Orphan runs `stitch_dinov2_linear_ablation` and `stitch_dinov2_pixelshuffle_hires` moved to Appendix C4.
- F2 explains why MCQ Defect Classification rises to 0.81 while type acc stays at 0.37.
- F5 now says "two-stage alignment with class-anchor supervision" and "beats the frozen native front-end".
- F6 is based on the 224px pairs only; the 518px T4 / fp16 pair is excluded pending O7.
- The swap ΔNLL pattern is described, not reported as a correlation coefficient.
- Section 4.3 adds a Case-RAG result summary (Table 8).
- Old Tables 6 / 7 (duplicates) were merged into Table 5; old Tables 8 / 9 are now Tables 6 / 7.

