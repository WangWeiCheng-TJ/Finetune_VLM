# Codebase fp16 and Engineering Audit

**Scope.** `src/models/projector.py`, `src/models/lora.py`, `src/models/stitched_vlm.py`, `src/engine/stage1_align.py`, `src/engine/trainer.py`, `src/engine/native_trainer.py`, `src/engine/unseen_eval.py`, `src/engine/case_rag.py`, `src/engine/evaluator.py`, `src/config.py`, `colab/colab_runner.py`. Run artifacts: every `train_steps.jsonl`, `predictions.jsonl`, `val_classify_logprobs.jsonl`, `unseen_predictions.jsonl` and `run_manifest.json` under `results/2026*/`, with the six T4 runs (`results/20261206-140023-hires518-2stage-lora/` and `results/20261207-*/`) read step by step.

**Method and limits.** Every number below comes from a read-only CPU pass over these files with `D:\Program\python.exe`, or from a static count on the model configurations. No GPU was used and no model weights were loaded. Qwen2.5-1.5B is not in the local Hugging Face cache, so the overflowing fp16 op could not be reproduced. Section 1 says exactly which parts of the diagnosis are shown by code and logs, and which part still needs one instrumented GPU run (patch P2). The patches in Section 2 are proposals in unified-diff form. None of them has been applied to any file.

Line numbers refer to commit `6c8e58a`.

---

## 0. Findings at a glance

| ID | Finding | Evidence | Effect on reported numbers | Patch |
| :--- | :--- | :--- | :--- | :--- |
| F1 | T4 overflow skips are triggered by the GradScaler's default initial scale 2^16; all 21 stitched skips fall at optimizer steps 2–54, none later | `trainer.py:110`; 6 step logs (§1.2) | 3–5 lost updates of 568–690 per run (≤ 0.9%) | P1, P2 |
| F2 | The overflowing tensor is an fp16 activation gradient inside the frozen Qwen2.5 decoder backward. The resampler, InfoNCE and LoRA branch run in fp32 and are ruled out by code | §1.1 | none by itself | P2 |
| F3 | Under bf16 the option-letter log-probs sit on a 0.125 grid; 17–92 of 1,248 scored questions per bf16 run end in an exact top-1 tie, which `pick_letter` breaks toward the lowest letter | `stitched_vlm.py:215`, `evaluator.py:258`; §4.1 | champion: 17 ties, 7 credited and 4 lost by tie-breaking. A precision-dependent readout artifact on every bf16 vs fp16 comparison | P6 |
| F4 | Gradient clipping at 1.0 binds on 90–100% of optimizer steps in every resampler and LoRA run, bf16 and fp16 alike; one global norm couples the projector and LoRA step sizes | `trainer.py:141`; §4.2 | nominal learning rates are not the effective ones | P7 |
| F5 | On a skipped step the LR schedule does not advance, so fp16 runs end their cosine k steps early | `trainer.py:152–153`, `native_trainer.py:230–231` | negligible (k ≤ 5) but asymmetric across precisions | P1 (logged) |
| F6 | `mcnemar_exact` raises `OverflowError` once b + c ≥ 1024 | `unseen_eval.py:116` | none today (b + c ≤ 513); a crash on a fab-sized test set | P5 |
| F7 | Seed-0 reruns are not bitwise reproducible: CUDA `index_add`, SDPA backward, `revision: main` | `stitched_vlm.py:202`, configs | run-to-run noise of unknown size | P4 |
| F8 | Colab precision is chosen by the GPU Colab assigns (bf16 overlay only on capability ≥ 8.0); resume reuses a completed run without checking the code commit | `configs/overlays/bf16.yaml`, `colab_runner.py:124` | the hardware confound in the paper is structural, not accidental | P8 |
| F9 | Stage 2 runs DINOv2 twice per micro-batch (LM loss and `Stage2Aux`); native evaluation computes full-sequence logits for a last-token readout | `stitched_vlm.py:187`, `stage1_align.py:272`, `evaluator.py:222` | training and eval time only | §3.4 |
| F10 | Case-RAG `min_score = 0.35` with equal weights is a structural rule; the LOO bank excludes by `sample_id`, not `merged_group` | `case_rag.py:79, 187–195, 459` | match rates are upper bounds | §4.4 |

---

## 1. Root cause of the T4 fp16 overflow

### 1.1 Where fp16 lives in the training graph

On the T4 every run loads `vision.dtype: float16` and `llm.dtype: float16` with `train.precision: fp16` (all six manifests; `max_overflow_skips: 50`). There is no `torch.autocast` anywhere in the trainers: each module runs in the dtype of its own weights. The table walks the Stage 2 graph from pixels to loss.

| Tensor / op | dtype on T4 | Where | Can it overflow fp16? |
| :--- | :--- | :--- | :--- |
| DINOv2 forward | fp16, `no_grad` | `stitched_vlm.py:145–150` | Forward only. Output cast to fp32 at `:150`; no backward ever runs through it. |
| Resampler, incl. QK^T / √d | **fp32** | `projector.py:122`; projector cast to fp32 at `stitched_vlm.py:425`, inputs `.float()` at `:150` | No. |
| InfoNCE logits cos/τ | **fp32** | `stage1_align.py:98`; `v` is `.float()` at `:118`, targets fp32 at `:75` | No. \|logit\| ≤ 1/0.07 = 14.3, and Stage 1 has no GradScaler at all (`stage1_align.py:196`, plain `backward`). |
| Projector output → LLM input | fp32 → **fp16** | `stitched_vlm.py:181` (`visual.to(text.dtype)`) | Forward values: no. Token L2 norm 64–110 gives a per-element RMS of 1.6–2.8. |
| LoRA branch | **fp32**, sum cast to base dtype | `lora.py:53–54` | No. |
| Decoder forward, 28 layers | fp16 | `stitched_vlm.py:189` | Did not happen. A forward overflow makes the loss non-finite, and `trainer.py:120–121` raises on that; no run raised. |
| lm_head on answer positions | fp16, then `.float()` | `stitched_vlm.py:199` | Gradient into the logits is S·(p − y)/(4N) ≤ S/(4N), with N the micro-batch's answer tokens. At S = 2^16 and N ≥ 8 that is ≤ 2048. No. |
| Auxiliary InfoNCE + frozen-head CE | fp32 | `stage1_align.py:264–282` | No. |
| **Decoder backward: activation gradients** | **fp16, multiplied by the loss scale S** | everything between `stitched_vlm.py:199` and `:181` | **Yes. This is the only fp16 tensor that carries a gradient.** |

The GradScaler is `torch.amp.GradScaler(model.device.type, enabled=precision == "fp16")` (`trainer.py:110`, `native_trainer.py:190`) with torch's defaults: init scale 2^16, backoff 0.5, growth interval 2000. Every run has 568–690 optimizer steps, so the scale can only go down. A skip is detected as `scaler.get_scale() < scale_before` (`trainer.py:147`), which is the right test.

One consistency check on the logs: across all 19 step logs on disk, every step with `grad_norm: null` is also `skipped: true`, so no non-finite gradient was ever applied.

### 1.2 What the six T4 step logs show

| Run | Steps | Skips | Skipped steps | Loss scale after the skips | Largest finite pre-clip grad norm, steps ≤ 60 / > 60 |
| :--- | ---: | ---: | :--- | ---: | :--- |
| 518 px 2-stage + LoRA | 690 | 4 | 2, 9, 14, 32 | 2^12 = 4096 | 208.4 / 246.9 |
| unseen_frozen | 568 | 5 | 6, 14, 17, 28, 35 | 2^11 = 2048 | 440.1 / 18.7 |
| unseen_lora | 568 | 5 | 6, 12, 20, 25, 46 | 2^11 = 2048 | 907.5 / 201.0 |
| unseen_logical | 650 | 4 | 2, 26, 49, 54 | 2^12 = 4096 | 76.0 / 210.7 |
| fewshot3 | 598 | 3 | 10, 11, 40 | 2^13 = 8192 | 77.5 / 96.2 |
| native Qwen2.5-VL-3B + LoRA | 690 | 1 | 498 | 2^15 = 32768 | 2.7 / 5.2 |

Five readings follow.

1. **The skips are the scaler calibrating itself.** All 21 stitched skips fall at optimizer steps 2–54. The remaining 514–636 steps of every run contain none, although late steps reach large gradients at the lowered scale: 132.4 at step 424 of the 518 px LoRA run, 201.0 at step 240 of unseen_lora and 210.7 at step 241 of unseen_logical, all without a skip. Overflow is not a late-training instability. The scale starts too high and halves 3–5 times until it fits.
2. **A skip is not a large-norm step.** The logged `grad_norm` is the global L2 over the fp32 parameter gradients after unscaling (`trainer.py:140–141`). The neighbours of skipped steps are ordinary: step 13 of the 518 px run has norm 6.36 and step 14 skips. What a skip records is that one fp16 activation-gradient element exceeded 65504/S somewhere in the decoder backward.
3. **This bounds the element size.** At the last skip the scale was 2·S_final, so some unscaled activation-gradient element exceeded 65504/(2·S_final). After it, every element stayed below 65504/S_final. Unseen_frozen and unseen_lora: above 16 at the last skip, below 32 afterwards. The 518 px and logical runs: above 8, below 16. Fewshot3: above 4, below 8. The native run passed 497 steps at 2^16, so its elements stayed below 1.0 until step 498. The stitched backward therefore produces activation-gradient elements at least 4–16 times larger than the native one does.
4. **The skip is data-dependent and does not need LoRA.** unseen_frozen and unseen_lora share seed, split and Stage 1, so they see the same micro-batches. Both skip at step 6 with near-identical losses (2.6708 and 2.6532), while LoRA has had five warmup steps at a LoRA learning rate of at most 3.5 × 10⁻⁵. The frozen-LLM run skips at the same place.
5. **Large gradients are a property of the recipe, not of fp16.** bf16 runs have no scaler but log the same pre-clip norms. The A100 champion reaches 324.8, the 224 px 2-stage frozen run 1256.4 and the L4 MLP+RMSNorm-gate run 3776.8. Only fp16 turns them into skips.

### 1.3 Diagnosis

**Trigger, shown by code and logs:** the default GradScaler init scale of 2^16 (`trainer.py:110`) is 8–32 times too high for the activation gradients of the stitched model's fp16 decoder backward. The scaler fixes this itself within the first 54 steps by halving 3–5 times. Its growth interval of 2000 is longer than any run, so the scale then stays where it landed.

**Location, shown by code:** the overflowing element is an fp16 activation gradient in the backward pass of the frozen Qwen2.5 decoder, between the answer positions and the 64 visual positions. The Resampler's QK^T (`projector.py:122`), the InfoNCE logits divided by τ (`stage1_align.py:98`) and the LoRA branch (`lora.py:53`) all run in fp32 and cannot be the source. The forward pass, including the 69× visual tokens entering the decoder at `stitched_vlm.py:181`, stayed finite: `trainer.py:120–121` would have raised otherwise.

**Not established: which op inside the decoder.** The scaler only reports `found_inf` over the fp32 parameter gradients, so the logs cannot name a layer or op. Two hypotheses make different, checkable predictions:

- **H1, attention concentration on the visual keys.** In the attention backward, dV_j = Σ_i P_ij dO_i sums the upstream gradient of every later query i, weighted by the attention it pays to key j. If the 64 out-of-distribution visual tokens absorb a large share of attention mass, their value gradients grow with the number of text positions behind them. Prediction: high attention mass on the visual positions in the middle layers (P3), and the largest |grad| at the `v_proj` inputs of those positions (P2).
- **H0, a generic Qwen2.5 fp16 backward near the 2^16 boundary.** The native run, which has no stitched tokens, overflowed once at 2^16. On that reading the decoder's own backward peaks near 1.0 per element, and the stitched graph adds a factor of 4–16 somewhere not yet identified.

**The visual-token norm is not shown to be the cause.** The final loss scales show no relation to the end-of-training norm ratio: fewshot3 (ratio 67.1) settled at 8192, while unseen_frozen (106.3) and unseen_lora (69.1) both settled at 2048. The RMSNorm Jacobian at a large-norm position is also *smaller* (∝ w/rms), so a large norm by itself damps the gradient entering that position's sublayers. The norm is not excluded either, because the stitched-only factor of 4–16 is unexplained. P2 and P3 together settle this in one GPU run of about 60 optimizer steps.

### 1.4 Does it explain any result in the paper?

Probably not, and the paper should not suggest it does. The skips remove 3–5 of 568–690 updates (0.5–0.9%), all inside the first 54 steps. With clipping active on nearly every step (§4.2) each update is a direction of length at most lr, so a lost update weighs no more than any other. What does differ between an A100/bf16 run and a T4/fp16 run is every forward activation, the DINOv2 features the probe and the resampler see, and the readout grid of the option letters (§4.1). These are where the champion-vs-518 px gap (0.641 vs 0.309) could hide. Only same-precision reruns will separate them.

---

## 2. Patch proposals (not applied)

Each patch is opt-in or behaviour-preserving for existing configs. Optional config fields stay absent from existing YAML files, so existing `config_sha256` values do not change: `_check_section` keeps absent optional fields absent (`config.py:369`).

### P1. Configurable GradScaler and per-step `loss_scale` logging

```diff
--- a/src/config.py
+++ b/src/config.py
@@ TRAIN = {
     "precision": F("str", choices=("fp32", "bf16", "fp16")),
     "max_overflow_skips": F("int"),
+    # fp16 only; absent = torch defaults (init_scale 2**16, growth_interval 2000). Inactive under bf16/fp32.
+    "fp16_scaler": F("section", optional=True, schema={
+        "init_scale": F("float"),
+        "growth_interval": F("int"),
+    }),
     "select_by": F("str", choices=("val_loss", "last")),
--- a/src/engine/trainer.py
+++ b/src/engine/trainer.py
@@ def lr_lambda(step: int, total: int, warmup: int, scheduler: str) -> float:
     return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
 
 
+def scaler_kwargs(train_cfg) -> dict:
+    """GradScaler settings from the optional ``train.fp16_scaler`` section; {} keeps the torch defaults."""
+    if "fp16_scaler" not in train_cfg:
+        return {}
+    s = train_cfg.fp16_scaler
+    return {"init_scale": s.init_scale, "growth_interval": s.growth_interval}
+
+
@@ def train_projector(...):
-    scaler = torch.amp.GradScaler(model.device.type, enabled=precision == "fp16")
+    scaler = torch.amp.GradScaler(model.device.type, enabled=precision == "fp16", **scaler_kwargs(train_cfg))
@@
                 step_rec = {"step": step, "epoch": epoch, "loss": sum(window) / len(window), "lr": lr_used,
                             "grad_norm": grad_norm if math.isfinite(grad_norm) else None,  # inf on fp16 overflow
-                            "skipped": bool(skipped)}
+                            "skipped": bool(skipped), "loss_scale": scale_before}  # None under bf16 / fp32
--- a/src/engine/native_trainer.py
+++ b/src/engine/native_trainer.py
@@
-from src.engine.trainer import lr_lambda
+from src.engine.trainer import lr_lambda, scaler_kwargs
@@
-    scaler = torch.amp.GradScaler(model.device.type, enabled=precision == "fp16")
+    scaler = torch.amp.GradScaler(model.device.type, enabled=precision == "fp16", **scaler_kwargs(train_cfg))
@@
                 rec = {"step": step, "epoch": epoch, "loss": sum(window) / len(window), "lr": lr_used,
-                       "grad_norm": grad_norm if math.isfinite(grad_norm) else None, "skipped": bool(skipped)}
+                       "grad_norm": grad_norm if math.isfinite(grad_norm) else None, "skipped": bool(skipped),
+                       "loss_scale": scale_before}
```

Suggested values for new fp16 stitched runs, from §1.2: `init_scale: 2048.0`, `growth_interval: 1000`. 2048 is the lowest scale any of the five stitched runs settled at, and none of them skipped after reaching its final scale. A growth interval longer than the run keeps the scale fixed unless an overflow occurs. This is a prediction from five runs, not a guarantee. The underflow cost is negligible: unscaled gradients below about 3 × 10⁻¹¹ (fp16 subnormal 6 × 10⁻⁸ divided by 2048) flush to zero.

Compatibility: under bf16, `enabled=False` makes the kwargs inert. The only existing test that reads step-record keys checks a subset (`tests/test_two_stage_alignment.py:162`), so the extra `loss_scale` key does not break it. Logging `loss_scale` also records the schedule shift of F5, since the LR schedule does not advance on a step where the scale drops.

### P2. Gradient probe to name the overflowing op (debug only)

A new module, called only from a debug script, never from the pipeline:

```diff
--- /dev/null
+++ b/src/engine/grad_probe.py
@@
+"""Debug-only: per-module max |activation gradient| of the frozen decoder, in unscaled units.
+
+Used to locate fp16 overflow (audit F1/F2). Records, for every backward pass, the max |grad_output| and whether it is
+finite, for each decoder layer's self_attn, mlp and the layer itself, plus the visual-token gradient at the splice.
+"""
+from __future__ import annotations
+
+import contextlib
+
+import torch
+
+
+@contextlib.contextmanager
+def activation_grad_probe(model, scale_fn):
+    """``scale_fn()`` returns the current loss scale (1.0 without a scaler). Yields a list of records
+    {"module", "max_abs", "finite"} appended in backward order."""
+    records, handles = [], []
+
+    def watch(name, module):
+        def hook(_mod, _grad_in, grad_out):
+            g = grad_out[0]
+            if g is not None:
+                records.append({"module": name, "max_abs": float(g.detach().abs().max()) / scale_fn(),
+                                "finite": bool(torch.isfinite(g).all())})
+        handles.append(module.register_full_backward_hook(hook))
+
+    for i, layer in enumerate(model.llm.get_decoder().layers):
+        watch(f"layer{i}", layer)
+        watch(f"layer{i}.self_attn", layer.self_attn)
+        watch(f"layer{i}.mlp", layer.mlp)
+    try:
+        yield records
+    finally:
+        for h in handles:
+            h.remove()
```

Use: wrap the first 60 optimizer steps of the 518 px LoRA config on a T4 (fp16, default scaler). The first record with `finite: false`, read in backward order, names the op. A bf16 run of the same steps on an Ampere GPU gives the unscaled magnitudes for comparison, and the native run gives the H0 baseline. Visual-position gradients come from `visual.register_hook` in `StitchedVLM.splice` under the same flag. Full backward hooks fire on tuple outputs of the HF decoder layers; on a CUDA graph or `torch.compile` path they may not, and neither is used here.

### P3. Per-layer residual norm and attention mass on visual positions

This answers Reviewer 2's W2.1 and tests H1. Add to `src/engine/diagnostics.py`:

```diff
+@torch.no_grad()
+def layer_profile(model, batch) -> dict:
+    """Per decoder layer: mean residual L2 norm at visual vs text positions, and the mean attention mass that
+    text queries after the image put on the 64 visual keys. Needs ``llm.attn_implementation: eager``."""
+    ids = batch["input_ids"].to(model.device)
+    am = batch["attention_mask"].to(model.device)
+    vis = ids == IMAGE_TOKEN_ID                                                   # [B, L]
+    embeds = model.splice(ids, model.visual_embeds(batch["pixel_values"]))
+    out = model.llm.get_decoder()(inputs_embeds=embeds, attention_mask=am, use_cache=False,
+                                  output_hidden_states=True, output_attentions=True)
+    after = (vis.cumsum(1) == vis.sum(1, keepdim=True)) & ~vis & am.bool()       # text positions after the image
+    rows = []
+    # hidden_states[1:] are the layer outputs; HF applies the final RMSNorm to the last one
+    for layer, (h, a) in enumerate(zip(out.hidden_states[1:], out.attentions)):  # a: [B, H, L, L]
+        norms = h.float().norm(dim=-1)                                            # [B, L]
+        vis_mass = (a.float().mean(1) * vis[:, None, :]).sum(-1)                  # [B, L]: mass each query puts on visual keys
+        rows.append({"layer": layer, "visual_norm": float(norms[vis].mean()),
+                     "text_norm": float(norms[am.bool() & ~vis].mean()),
+                     "visual_attention_mass": float(vis_mass[after].mean())})
+    return {"layers": rows}
```

SDPA does not return attention weights, so this runs as a separate diagnostic overlay with `llm.attn_implementation: eager` on the 96 diagnostic images. The overlay is recorded as a deviation by the existing overlay mechanism.

### P4. Opt-in determinism

```diff
--- a/src/config.py
+++ b/src/config.py
@@ RUN = {
     "deviated_from": F("str", nullable=True),
+    "deterministic": F("bool", optional=True),  # absent = false; existing config hashes unchanged
 }
--- a/src/engine/pipeline.py
+++ b/src/engine/pipeline.py
@@
-def set_seed(seed: int) -> None:
+def set_seed(seed: int, deterministic: bool = False) -> None:
     """Seed Python, NumPy and torch (CPU and every GPU) with ``run.seed``."""
     random.seed(seed)
     np.random.seed(seed)
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
+    if deterministic:  # an op without a deterministic kernel raises; switch the config, do not catch it
+        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
+        torch.use_deterministic_algorithms(True)
+        torch.backends.cudnn.benchmark = False
--- a/src/models/stitched_vlm.py
+++ b/src/models/stitched_vlm.py
@@ def answer_nll(self, batch: dict, visual_override: str | None = None):
         token_nll = F.cross_entropy(logits, targets[mask], reduction="none")
-        rows = mask.nonzero()[:, 0]
-        sums = torch.zeros(mask.shape[0], device=self.device, dtype=token_nll.dtype).index_add(0, rows, token_nll)
+        # dense [B, T] then a row sum: same values, no atomic adds (index_add on CUDA is order-dependent)
+        dense = torch.zeros(mask.shape, device=self.device, dtype=token_nll.dtype).masked_scatter(mask, token_nll)
+        sums = dense.sum(dim=1)
         return sums, mask.sum(dim=1)
```

`masked_scatter` fills in row-major order, which is the order `logits = ...(hidden[:, :-1][mask])` produced, so the per-row sums are the same up to summation order. The existing equality test against HF's `labels=` loss uses a tolerance and should pass. Under `deterministic: true`, the SDPA backward may refuse to run; the intended response is `llm.attn_implementation: eager` in the rerun config, recorded as a deviation.

### P5. Log-space exact McNemar

```diff
--- a/src/engine/unseen_eval.py
+++ b/src/engine/unseen_eval.py
@@ def mcnemar_exact(b: int, c: int) -> float:
     n = b + c
     if n == 0:
         return 1.0
-    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)
+    return min(1.0, 2.0 * binom_cdf(min(b, c), n, 0.5))  # log-space: no float overflow for n >= 1024
```

Checked on CPU against the current code: maximum relative difference 6.7 × 10⁻¹³ over b < 300 and c < 300 (every 7th c). The known answers in `tests/test_unseen_defect_escape.py:183–187` hold: (0, 0) → 1.0, (1, 1) → 1.0 exactly, (0, 6) and (2, 10) within `pytest.approx`. The paper's 6.67 × 10⁻⁷ for (20, 66) is unchanged. The current code raises `OverflowError: int too large to convert to float` at (600, 600); the patched one returns 1.0.

### P6. fp32 readout of the option letters

This removes the tie artifact of F3 (§4.1). Every classify, MCQ and detector-A score in the paper comes from this readout.

```diff
--- a/src/models/stitched_vlm.py
+++ b/src/models/stitched_vlm.py
@@ def next_token_logprobs(self, batch: dict, visual_override: str | None = None) -> torch.Tensor:
         h = hidden[torch.arange(hidden.shape[0], device=self.device), idx]
-        return torch.log_softmax(self.llm.get_output_embeddings()(h).float(), dim=-1)
+        head = self.llm.get_output_embeddings()
+        # fp32 matmul: under bf16 the head's own output lies on a 0.125 grid at |logit| 16-32 (audit F3)
+        return torch.log_softmax(F.linear(h.float(), head.weight.float(),
+                                          None if head.bias is None else head.bias.float()), dim=-1)
--- a/src/engine/evaluator.py
+++ b/src/engine/evaluator.py
@@
 import torch
+import torch.nn.functional as F
 from torch.utils.data import DataLoader
@@ def letter_scores(self, samples: list[dict], visual_override: str | None = None) -> dict[str, dict]:
         for s in samples:
-            logits = self.model(**self._inputs(s)).logits[0, -1].float()
+            h = self.model.model(**self._inputs(s)).last_hidden_state[0, -1].float()  # no full-sequence logits
+            logits = F.linear(h, self.model.lm_head.weight.float())
             logp = torch.log_softmax(logits, dim=-1)
```

The fp32 copy of the 151,936 × 1536 head is a 0.93 GB temporary per call on the 1.5B model (1.24 GB for the 3B). That fits a T4 at evaluation batch 8; caching one fp32 copy per scorer avoids the repeated cast. On the `tiny_random` fp32 backend the result is bit-identical, so CPU tests are unaffected. Existing predictions keep their values. Stitched runs can be re-scored from the saved `projector.pt` and `lora.pt` without retraining. The native path assumes the transformers 4.57 layout that `native_parts` already relies on (`model.model`, `model.lm_head`); that should be checked against the installed version before use.

### P7. Per-group gradient norms

```diff
--- a/src/engine/trainer.py
+++ b/src/engine/trainer.py
@@
                 scaler.unscale_(opt)
+                group_norms = [float(torch.nn.utils.get_total_norm([p.grad for p in g["params"] if p.grad is not None]))
+                               for g in opt.param_groups]  # unscaled, before clipping; [projector] or [projector, LoRA]
                 grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, train_cfg.grad_clip))
@@
                 if lora:
                     step_rec["lora_lr"] = lrs_used[1]
+                    step_rec["grad_norm_projector"], step_rec["grad_norm_lora"] = group_norms
```

This adds no behaviour. It makes the coupling of F4 measurable: the effective LoRA step is `lora_lr · ‖g_lora‖ / max(1, ‖g_total‖)`.

### P8. Resume must not mix code commits

```diff
--- a/colab/colab_runner.py
+++ b/colab/colab_runner.py
@@
-def _try_load_completed(run_dir: Path, expected_cfg_sha: str, verify_manifest_fn) -> dict | None:
+def _try_load_completed(run_dir: Path, expected_cfg_sha: str, verify_manifest_fn,
+                        expected_commit: str | None = None) -> dict | None:
@@
     if m.get("status") != "completed" or m.get("config_sha256") != expected_cfg_sha:
         return None
+    if expected_commit is not None and (m.get("git") or {}).get("commit") != expected_commit:
+        return None  # same config, different code: rerun instead of silently mixing commits in one session
@@
-            existing = _try_load_completed(run_dir, config_sha256(cfg), verify_manifest)
+            existing = _try_load_completed(run_dir, config_sha256(cfg), verify_manifest, bundle["git_commit"])
```

An incomplete or mismatched run is then archived by the existing `_archive_incomplete`, so no logs are lost.

---

## 3. Latency and VRAM bottleneck profile

Nothing here is measured. These are static counts from the model configurations, with the assumptions stated, so that `scripts/benchmark_latency.py` has numbers to confirm or refute. FLOPs count a multiply-add as 2.

### 3.1 Architecture constants

| Component | Constants used |
| :--- | :--- |
| DINOv2-B/14 + 4 registers | 12 layers, width 768, MLP 3072; 224 px → 256 patches + 5 prefix tokens; 518 px → 1369 + 5 |
| 64-token resampler | 1 cross-attention layer, width 768, 12 heads, FFN 1536, out 768 → 1536; 5,960,448 parameters |
| Qwen2.5-1.5B | 28 layers, hidden 1536, MLP 8960, 12 query heads and 2 KV heads of 128; 1.310B non-embedding parameters; vocabulary 151,936 |
| Qwen2.5-VL-3B ViT | 32 layers, width 1280, SwiGLU 3420, 4 full-attention and 28 windowed (64-token) layers; 448² → 1024 patches → 256 tokens after the 2 × 2 merger |
| Qwen2.5-3B LM | 36 layers, hidden 2048, MLP 11008, 16 query heads and 2 KV heads of 128; 2.775B non-embedding parameters |

Text tokens per query (system prompt, template, question and options) are set to 100. Classify prompts with few options are shorter and MCQ prompts longer; the LLM term scales linearly with length.

### 3.2 FLOPs per image for one classify or detection query (prefill, last-token readout)

| Stage | Stitched 224 px | Stitched 518 px | Native Qwen2.5-VL-3B, 448² |
| :--- | ---: | ---: | ---: |
| Vision tower | 47.1 GFLOP | 304.2 GFLOP (attention 69.6) | 1,343 GFLOP |
| Projector / merger | 1.3 | 4.1 | (in the row above) |
| LLM prefill, linear layers | 430 (L = 164) | 430 (L = 164) | 1,975 (L = 356) |
| LLM attention | 2.3 | 2.3 | 18.7 |
| Readout head, last position | 0.47 | 0.47 | 0.62 |
| **Total** | **≈ 0.48 TFLOP** | **≈ 0.74 TFLOP** | **≈ 3.3 TFLOP** |

The 64-token resampler is what keeps the LLM cost flat across resolutions. At 518 px the 1,369 patch tokens never reach the LLM, and DINOv2 becomes 41% of the query (304 of 741 GFLOP). The native model sends 256 visual tokens into a larger LLM and runs a 0.67B-parameter ViT. Its vision tower alone costs 2.8 times the whole 224 px stitched query.

The current native evaluator computes logits at every position and keeps only the last (`evaluator.py:222`). That costs 221 GFLOP and about 108 MB of fp16 logits per query that are thrown away; P6 removes both.

### 3.3 Memory and decoding

| | Stitched (1.5B) | Native (3B) |
| :--- | ---: | ---: |
| Weights, fp16/bf16 | ≈ 3.3 GB (LLM 3.09 + DINOv2 0.17 + projector 0.024 in fp32) | ≈ 7.5 GB |
| KV cache per token | 28 × 2 × 2 × 128 × 2 B = 28 KB | 36 × 2 × 2 × 128 × 2 B = 36 KB |
| KV cache, prompt + 96 caption tokens | 260 tok → 7.5 MB | 452 tok → 16.7 MB |
| Decode lower bound per token, batch 1 (weight bytes / bandwidth) | T4 (320 GB/s): 9.6 ms; A100-80GB (2.0 TB/s): 1.5 ms | T4: 19.3 ms; A100: 3.0 ms |

Grouped-query attention with two KV heads keeps the cache under 20 MB per sequence in both models, so KV memory is not a bottleneck at any realistic review-station batch. Weights are. The native model needs 7.5 GB before activations, about half a T4.

**Where the time goes.** The classify and detection paths (detectors A, B and E) need one prefill and no decoding. At batch 1 on a T4 the prefill is bounded below by one read of the LLM weights, about 9.6 ms, and by compute at peak fp16 throughput, 7.4 ms (224 px), 11.4 ms (518 px) and 51 ms (native). Real kernels at batch 1 usually reach well below peak, so the measured figures should land several times above these bounds. The caption path is different: it is memory-bound decoding. The champion's test captions average 17.7 words and 96 characters (`predictions.jsonl`), about 22 tokens, so roughly 0.21 s at batch 1 on a T4, and up to 0.92 s if a caption runs to `caption_max_new_tokens: 96`. **The caption, not the vision tower, dominates review-station latency**, by an order of magnitude over the classify prefill. That matters for the blueprint. Detector E and the Case-RAG gate need the predicted label and the controlled-vocabulary words, which can come from a short constrained decode rather than a free caption.

**Training-time waste.** Stage 2 runs DINOv2 on the micro-batch for the LM loss (`stitched_vlm.py:187`) and again on its distinct images for `Stage2Aux` (`stage1_align.py:118, 272`). At 518 px that is about 1.2 TFLOP of extra forward per micro-batch of 4, against roughly 6 TFLOP for the rest of the step, so about 20% of Stage 2 compute. At 224 px it is about 4%. Returning the visual tokens from `model.loss` and pooling them in the aux term removes it. This is efficiency only: DINOv2 is frozen and has no dropout, so both passes produce the same features.

### 3.4 Design spec: `scripts/benchmark_latency.py`

**Purpose.** Measured p50/p95 latency and peak VRAM per image for each deployable path, on a named GPU and precision, recorded with the same provenance as a training run.

**CLI.**

```
python scripts/benchmark_latency.py --run-dir results/<session>/<run> --device cuda \
    --paths vision,projector,classify,detector_a,detector_b,detector_e,caption \
    --batch-sizes 1 8 --n-images 200 --n-warmup 20 --out results/latency/<gpu>_<run>.json
```

**Inputs.** `--run-dir` holds a completed run. Its `run_manifest.json` must pass `verify_manifest`, and the checkpoints (`projector.pt`, `lora.pt`, the probe) are loaded through `load_projector` / `load_lora` with the SHA256 values from the manifest. The model configuration, dtype and overlays come from the manifest's config, never from CLI flags. A different precision means a different run directory. `--n-images` test images are drawn in a fixed sorted order from the run's own test split.

**Timing.**
- `torch.cuda.Event(enable_timing=True)` pairs around each stage, with `torch.cuda.synchronize()` before reading. CPU preprocessing (PIL decode, resize, normalise) is timed separately with `time.perf_counter`.
- Per image and path: `preprocess`, `vision`, `projector`, `prefill`, `readout`; for `caption`, also `decode_per_token` and `n_generated`.
- `--n-warmup` untimed iterations first; `torch.backends.cudnn.benchmark` stays at its default and is recorded.
- Peak VRAM per path from `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()`.

**Output.** A JSON with `environment` (GPU name, capability, driver, torch, transformers), `git` (commit, dirty flag), `config_sha256`, checkpoint SHA256 values, `precision`, and, for each path and batch size, `p50_ms`, `p95_ms`, `p99_ms`, `mean_ms`, `peak_vram_mb` and `n_timed`. The script asserts `n_timed == n_images` for every path; a mismatch fails the run, with no partial file written. A short `.md` table goes next to the JSON.

**Failure policy.** No `try/except` around model calls. A path that cannot run on the device (OOM at batch 8 on a T4, say) fails the whole invocation. The remaining paths are then run in a separate invocation, and the failed one is reported with its reason, following the repo's skip-the-whole-run rule.

**Tests (CPU, `tiny_random` backend).** (1) Schema and `n_timed` counts on a toy run directory. (2) A run directory whose manifest fails `verify_manifest` is refused. (3) `--paths caption` reports `n_generated ≤ caption_max_new_tokens`. (4) The written JSON carries the run's `config_sha256` unchanged.

**Runs to make.** Champion and 518 px variant on a T4 (fp16) and on one Ampere GPU (bf16); native LoRA on the same two. Batch sizes 1 and 8.

---

## 4. Code quality, edge cases and reproducibility

### 4.1 bf16 readout quantization and the lowest-letter tie (F3)

`next_token_logprobs` applies the LLM's own head in the model dtype and casts to fp32 afterwards (`stitched_vlm.py:215`); the native scorer does the same (`evaluator.py:222`). Option logits on this task sit around 16–32 in magnitude. There the spacing between representable values is 2^-6 = 0.0156 in fp16 and 2^-3 = 0.125 in bf16. The stored letter log-probs show exactly this. In the fp16 runs, the coarsest power-of-two grid that holds every pairwise difference between option log-probs is 2^-6 for 229–290 rows per run of `val_classify_logprobs.jsonl`. In the bf16 runs it is 2^-3 for 930–1019 of the 1,248 scored rows per run.

On a 0.125 grid, two options often receive exactly the same logit. `pick_letter` resolves ties with `max(sorted(scores), ...)`, so the earliest letter wins (`evaluator.py:258`).

| Run (precision) | Scored option questions | Exact top-1 ties | of which classify | Answer in the tie, credited / lost |
| :--- | ---: | ---: | ---: | :--- |
| champion, 2-stage + LoRA (bf16) | 1,248 | 17 | 8 | 7 / 4 |
| linear, LLaVA-1 style (bf16) | 1,248 | 92 | 38 | lost 30 |
| 1-stage + LoRA (bf16) | 1,248 | 61 | 53 | lost 14 |
| 2-stage frozen LLM (bf16) | 1,248 | 37 | 19 | lost 16 |
| 518 px 2-stage + LoRA (fp16) | 1,248 | 5 | 3 | 0 / 1 |
| native Qwen2.5-VL-3B + LoRA (fp16) | 1,248 | 3 | 2 | lost 0 |
| native zero-shot (bf16) | 1,248 | 55 | 17 | lost 17 |

Across the 14 bf16 runs, ties occur on 17–92 questions (1.4–7.4%); across the six fp16 runs, on 2–12. This affects classify accuracy, Macro-F1, MCQ accuracy and detector A in a way that depends on precision and on option order. It does not reverse any headline comparison by itself: the champion has 8 classify ties out of 302 images. It is, however, one more difference between an A100/bf16 run and a T4/fp16 run that the paper does not list. P6 removes it at the readout without retraining.

The threshold lock itself is unaffected on the held-out runs: in all four `unseen_predictions.jsonl`, the 83 validation normal A scores are 83 distinct values, so `lock_threshold` (`unseen_eval.py:138–152`) never meets a tie at its cut.

### 4.2 Clipping binds on nearly every step (F4)

| Runs | Steps with pre-clip norm > 1.0 |
| :--- | :--- |
| resampler + LoRA, all six (bf16 and fp16) | 99.5–100% |
| resampler frozen-LLM 2-stage, 224 / 518 px (bf16) and unseen_frozen (fp16) | 99.1% / 95.9% / 96.4% |
| MLP (LLaVA-1.5 style), linear | 98.3%, 100% |
| MLP + RMSNorm gate, permuted-caption sanity | 45.5%, 46.8% |
| native Qwen2.5-VL-3B + LoRA | 89.7% |

With `grad_clip: 1.0`, the stitched Stage 2 is in practice normalised-gradient descent: each update has length lr · ‖g‖ / max(1, ‖g‖) ≈ lr. Two consequences follow. The learning rates in the configs are upper bounds on step length, not step sizes. And because `clip_grad_norm_` runs over one list of projector and LoRA parameters (`trainer.py:141`), the LoRA step shrinks whenever the projector gradient is large. The projector sees the 69× visual-token scale, so a large share of the norm probably sits there, but the logs do not split it. P7 records both norms. Until then, "LoRA lr 1e-4" in the paper should be read as nominal.

### 4.3 Learning-rate schedule on skipped steps (F5)

On a skip, `sched.step()` is not called (`trainer.py:152–153`, `native_trainer.py:230–231`). The step counter still advances, so an fp16 run with k skips uses the scheduled learning rates of steps 0 … total − k − 1 and never reaches the last k values of the cosine. For k ≤ 5 near the end of a cosine this is a difference of order 10⁻⁷ in learning rate and has no practical effect. It is still an asymmetry between precisions; P1's `loss_scale` field makes it visible in the logs.

### 4.4 Case-RAG scoring and the leave-one-out bank (F10)

`score` is the weighted mean of the available components (`case_rag.py:187–195`), with all weights 1.0 (`:79`). Without features there are three components, so a case scores (label + J_loc + J_morph) / 3. The threshold `min_score = 0.35` therefore admits:

- a case with the **same label** when J_loc + J_morph ≥ 0.05, i.e. practically any shared controlled-vocabulary word;
- a case with a **different label** when J_loc + J_morph ≥ 1.05, e.g. both Jaccards above about 0.53.

The second branch means the text-only gate can match across labels when two templated captions share most of their words. With a visual feature the denominator becomes 4, and the same 0.35 means something different again. The reviewer's description in W3.4 ("label agrees and at least one word is shared") covers the first branch only.

`eval_loo` excludes the query by `sample_id` (`case_rag.py:459`). The split keeps every `merged_group` on one side (`src/data/split_guard.py:75`), so a test query's siblings from the same source image remain in the bank. Match rates under `eval_loo` are therefore upper bounds. `bank_source="train_split"` already exists and is the cleaner primary number.

### 4.5 Smaller edge cases

- **`mcnemar_exact` overflow (F6).** See P5. The function is also called by `scripts/error_forensics.py` through the same import, so P5 covers both.
- **LoRA delta precision.** `lora.py:54` adds the fp32 delta to the base output after casting it to the base dtype. Small deltas below half a unit in the last place of `out` vanish in the forward sum: relative 2^-11 in fp16 and 2^-8 in bf16. The gradient is unaffected, so training still moves `lora_B`. Early forward effects of LoRA are, however, quantized eight times more coarsely under bf16 than under fp16. This is not a bug, since the next layer runs in the base dtype anyway, but it is a further precision-dependent difference.
- **`jaccard` on two empty sets returns 0** (`case_rag.py:132–135`). This is deliberate ("no words is no evidence") and correct for refusal. It also means that a caption with no controlled-vocabulary words can match only by label, i.e. never at 0.35 with three components.

### 4.6 Reproducibility (F7)

- **Model revisions.** Every config loads `revision: main` for DINOv2, Qwen2.5-1.5B and Qwen2.5-VL-3B. The manifests record the resolved commits, so published runs remain auditable, but a rerun of the same `config_sha256` can load different weights. Pinning the recorded commits changes future config hashes, which the manifest already records.
- **Non-deterministic kernels.** `index_add` on CUDA (`stitched_vlm.py:202`) and the SDPA backward use atomics. `torch.use_deterministic_algorithms` is never set (searched across `src/`, `scripts/`, `colab/`). P4 addresses both, opt-in.
- **RNG streams.** Data order uses its own seeded `torch.Generator` (`trainer.py:94`, `stage1_align.py:172`, `native_trainer.py:191`), independent of the global RNG that LoRA dropout draws from. This is good design: changing the dropout rate does not change the data order.
- **Precision follows hardware (F8).** `configs/overlays/bf16.yaml` is applied by the notebook only when the GPU reports capability ≥ 8.0. The meaning of a run therefore depends on which GPU Colab assigns, which is how the champion (A100, bf16) and its 518 px variant (T4, fp16) ended up on different precisions. `colab/compare_sessions.py` has no GPU or precision field, so a comparison table can mix them without a flag. For the reruns, require an explicit precision per comparison set and refuse to compare across precisions without a marker.
- **Resume across commits (F8).** `_try_load_completed` (`colab_runner.py:115–128`) accepts a completed run when status and `config_sha256` match, regardless of code commit. Table 1 of the paper lists two commits each for the A100 and T4 runs. P8 makes a resumed session rerun such a run instead of reusing it.

### 4.7 What holds up

The audit also checked for the failure modes this codebase was built to prevent, and found none of them in the T4 or A100 artifacts:

- no step applied a non-finite gradient (every `grad_norm: null` is a recorded skip);
- no run exceeded `max_overflow_skips: 50` (maximum 5);
- the forward-loss guard (`trainer.py:120–121`) and the post-step weight checks (`:155–161`) never fired;
- detector thresholds are locked on 83 distinct validation scores per run, with no ties at the cut;
- the per-tensor freeze audit passes in the manifest of every training run (19 of 19; the probe and zero-shot runs train nothing).

The engineering debt is in what the logs do not record (loss scale, per-group norms, per-op gradients) and in the readout dtype. The guards themselves hold.
