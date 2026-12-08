"""Wave 11: parameter, KV-cache and prefill-cost profile of the key models, plus an optional GPU micro-benchmark.

    python scripts/benchmark_latency.py --analytic [--cuda-bench] [--results-root results]
        [--out-dir results/all_21_runs_comparison] [--text-tokens 128] [--iters 50] [--warmup 10]

``--analytic`` (CPU, deterministic, no weight download). Four profiles (``PROFILES``), each tied to a config in
``configs/`` and to the run names whose manifests hold its measured wall-clock time:

1. ``dinov2_mlp2_224``: DINOv2 ViT-B/14 at 224 px, 2-layer MLP, 256 visual tokens, Qwen2.5-1.5B.
2. ``dinov2_resampler_224_lora`` (champion): 224 px, 64-query Resampler, Qwen2.5-1.5B + LoRA r=8.
3. ``dinov2_resampler_518_2stage``: 518 px, 64-query Resampler, Qwen2.5-1.5B (frozen LLM).
4. ``native_qwen25_vl_3b_lora``: Qwen2.5-VL-3B-Instruct + LoRA r=8 at 224 px, 518 px and at the run's own pixel
   budget (``native_vlm.min_pixels == max_pixels``: every image becomes 448 x 448).

Per row:

- ``vision_patches`` / ``vision_seq_len``: patches of the vision tower and its attention length (DINOv2 adds CLS and
  4 registers; Qwen2.5-VL's ViT sees the patches only, resized by ``smart_resize`` to a multiple of 28 px).
- ``llm_visual_tokens``: visual prefix of the LLM (the stitched projector's ``num_output_tokens``, built from the config
  on CPU; Qwen2.5-VL merges 2 x 2 patches into one token). ``llm_seq_len`` adds ``--text-tokens`` (prompt + answer;
  for Qwen2.5-VL it also covers ``<|vision_start|>`` / ``<|vision_end|>``).
- ``trainable_params``: what the run trains and inference loads (projector + LoRA, or LoRA only); the Stage 1 class
  head of a two-stage run is a training-only auxiliary and is left out. ``total_params``: vision + projector + LLM +
  LoRA. Public checkpoint sizes come from ``ARCH`` (the dimensions of each checkpoint's ``config.json``); the closed
  forms equal the parameter count of the HF modules, and the projector / LoRA counts are cross-checked against the
  run manifests (``manifest_check``).
- ``kv_cache_bytes``: prefill KV cache of one image, ``2 (K, V) x layers x kv_heads x head_dim x 2 bytes x
  llm_seq_len`` (fp16 / bf16).
- ``llm_prefill_attention_gflops``: ``4 x layers x T^2 x heads x head_dim`` (QK^T and AV, dense, causal masking not
  discounted); ``llm_prefill_linear_gflops``: ``2 x T x`` decoder linear weights (embedding and LM head excluded).
  ``vision_gflops``: patch embedding, linear layers and attention of the vision tower (Qwen2.5-VL: window attention
  of 8 x 8 patches except the 4 full-attention blocks; merger included). The projector is left out (under 1 % of
  the LLM prefill). ``rel_*`` columns divide by the champion row.

``wall_clock``: ``finished_at - started_at`` of every completed run manifest under ``--results-root`` whose run name a
profile lists, with its GPU. Whole runs (training, evaluation, diagnostics), on different GPUs: a record of what the
runs cost, not a per-image latency.

``--cuda-bench`` (GPU, e.g. Colab): per profile, the projector built from its config (random weights) and a randomly
initialised LLM with the real dimensions (``Qwen2ForCausalLM``; for Qwen2.5-VL the 3B text decoder only, without the
ViT); one image's prefill of ``llm_seq_len`` tokens through ``inputs_embeds``. Reports p50 / p95 / p99 latency over
``--iters`` timed runs after ``--warmup`` and ``torch.cuda.max_memory_allocated()``. Without CUDA it stops with an
error.

Outputs ``<out-dir>/latency_profile.json`` and ``latency_profile.md`` (overwritten: derived from configs and manifests).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.manifest import git_info  # noqa: E402

# Dimensions of the public checkpoints (their config.json); the closed forms below reproduce the HF module counts
# (86,583,552 / 1,543,714,304 / 3,754,622,976 parameters).
ARCH = {
    "facebook/dinov2-with-registers-base": {
        "kind": "dinov2", "hidden": 768, "layers": 12, "heads": 12, "intermediate": 3072, "patch": 14,
        "registers": 4, "pos_embed_image_size": 518},
    "Qwen/Qwen2.5-1.5B-Instruct": {
        "kind": "qwen2", "hidden": 1536, "layers": 28, "heads": 12, "kv_heads": 2, "head_dim": 128,
        "intermediate": 8960, "vocab": 151936, "tied_embeddings": True},
    "Qwen/Qwen2.5-VL-3B-Instruct": {
        "kind": "qwen25_vl",
        "vision": {"hidden": 1280, "layers": 32, "heads": 16, "intermediate": 3420, "patch": 14, "temporal_patch": 2,
                   "spatial_merge": 2, "window_patches": 8, "fullatt_blocks": [7, 15, 23, 31], "out_hidden": 2048},
        "text": {"kind": "qwen2", "hidden": 2048, "layers": 36, "heads": 16, "kv_heads": 2, "head_dim": 128,
                 "intermediate": 11008, "vocab": 151936, "tied_embeddings": True},
        "processor_min_pixels": 3136, "processor_max_pixels": 12845056},
}
PROFILES = (
    {"name": "dinov2_mlp2_224", "config": "configs/stitch_dinov2_mlp_qwen.yaml",
     "run_names": ["stitch_dinov2_mlp_qwen__bf16"]},
    {"name": "dinov2_resampler_224_lora", "config": "configs/stitch_dinov2_resampler_2stage_lora.yaml",
     "run_names": ["stitch_dinov2_resampler_2stage_lora__bf16"], "champion": True},
    {"name": "dinov2_resampler_518_2stage", "config": "configs/stitch_dinov2_resampler_hires518_2stage.yaml",
     "run_names": ["stitch_dinov2_resampler_hires518_2stage__bf16"]},
    {"name": "native_qwen25_vl_3b_lora", "config": "configs/baseline_native_vlm_lora.yaml",
     "run_names": ["baseline_native_vlm_lora"], "image_sizes": [224, 518]},
)
KV_BYTES = 2  # fp16 / bf16
REL_KEYS = ("kv_cache_bytes", "llm_prefill_attention_gflops", "llm_prefill_gflops", "total_prefill_gflops")


# ---------------------------------------------------------------- closed-form parameter counts

def dinov2_params(a: dict) -> int:
    """Dinov2WithRegistersModel: embeddings (CLS, mask token, registers, position table of the pretraining size,
    patch conv), ``layers`` blocks (2 LayerNorms, qkv, output projection, MLP, 2 layer scales), final LayerNorm."""
    d, f, p = a["hidden"], a["intermediate"], a["patch"]
    grid = a["pos_embed_image_size"] // p
    emb = d + d + a["registers"] * d + (1 + grid * grid) * d + (3 * p * p * d + d)
    block = 2 * 2 * d + 3 * (d * d + d) + (d * d + d) + 2 * d + (d * f + f) + (f * d + d)
    return emb + a["layers"] * block + 2 * d


def qwen2_decoder_linear_weights(a: dict) -> int:
    """Weights of the linear layers of all decoder blocks (q, k, v, o and the gated MLP), biases excluded."""
    d, kv = a["hidden"], a["kv_heads"] * a["head_dim"]
    return a["layers"] * (2 * d * a["heads"] * a["head_dim"] + 2 * d * kv + 3 * d * a["intermediate"])


def qwen2_params(a: dict) -> int:
    """Qwen2ForCausalLM: embedding (tied LM head unless ``tied_embeddings`` is false), blocks with q/k/v biases and
    two RMSNorms, final RMSNorm."""
    d, q, kv = a["hidden"], a["heads"] * a["head_dim"], a["kv_heads"] * a["head_dim"]
    emb = a["vocab"] * d * (1 if a["tied_embeddings"] else 2)
    return emb + qwen2_decoder_linear_weights(a) + a["layers"] * (q + 2 * kv + 2 * d) + d


def qwen25_vl_vision_params(v: dict) -> int:
    """Qwen2.5-VL ViT: Conv3d patch embedding (no bias), blocks (2 RMSNorms, qkv, proj, gated MLP with biases),
    patch merger (RMSNorm, Linear(4d, 4d), Linear(4d, out))."""
    d, f = v["hidden"], v["intermediate"]
    patch_in = 3 * v["temporal_patch"] * v["patch"] ** 2
    block = 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + 2 * (d * f + f) + (f * d + d)
    m = d * v["spatial_merge"] ** 2
    merger = d + (m * m + m) + (m * v["out_hidden"] + v["out_hidden"])
    return patch_in * d + v["layers"] * block + merger


def lora_params(llm: dict, rank: int, targets: list[str]) -> int:
    """r x (in + out) per targeted projection, in every decoder layer."""
    d = llm["hidden"]
    shapes = {"q_proj": (d, llm["heads"] * llm["head_dim"]), "k_proj": (d, llm["kv_heads"] * llm["head_dim"]),
              "v_proj": (d, llm["kv_heads"] * llm["head_dim"]), "o_proj": (llm["heads"] * llm["head_dim"], d)}
    unknown = sorted(set(targets) - set(shapes))
    if unknown:
        raise ValueError(f"no closed form for LoRA targets {unknown}")
    return llm["layers"] * sum(rank * sum(shapes[t]) for t in targets)


# ---------------------------------------------------------------- geometry and FLOPs

def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2.5-VL processor resize: both sides to multiples of ``factor`` (round), then scaled into
    [min_pixels, max_pixels] keeping the aspect ratio (same steps as ``transformers``' ``smart_resize``)."""
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def window_square_sum(side: int, window: int) -> int:
    """sum over the windows of (tokens in the window)^2 for a ``side x side`` grid cut into ``window``-sized tiles
    (the last tile of a side may be partial)."""
    tiles = [window] * (side // window) + ([side % window] if side % window else [])
    s = sum(t * t for t in tiles)
    return s * s


def dinov2_gflops(a: dict, image_size: int) -> float:
    """Patch embedding + per-block linear layers (2 x T x weights) + attention (4 x T^2 x d)."""
    d, f, p = a["hidden"], a["intermediate"], a["patch"]
    patches = (image_size // p) ** 2
    t = patches + 1 + a["registers"]
    flops = 2 * patches * 3 * p * p * d + a["layers"] * (2 * t * (4 * d * d + 2 * d * f) + 4 * t * t * d)
    return flops / 1e9


def qwen25_vl_vision_gflops(v: dict, h: int, w: int) -> float:
    """Patch embedding, blocks (window attention on 8 x 8 patch tiles, full attention in ``fullatt_blocks``), merger."""
    d, f = v["hidden"], v["intermediate"]
    gh, gw = h // v["patch"], w // v["patch"]
    if gh != gw:
        raise ValueError("square images only")
    t = gh * gw
    patch_in = 3 * v["temporal_patch"] * v["patch"] ** 2
    n_full = len(v["fullatt_blocks"])
    linear = 2 * t * (4 * d * d + 3 * d * f)
    attn = n_full * 4 * t * t * d + (v["layers"] - n_full) * 4 * window_square_sum(gh, v["window_patches"]) * d
    m = d * v["spatial_merge"] ** 2
    merger = 2 * (t // v["spatial_merge"] ** 2) * (m * m + m * v["out_hidden"])
    return (2 * t * patch_in * d + v["layers"] * linear + attn + merger) / 1e9


def llm_prefill(a: dict, seq_len: int) -> dict:
    """Prefill cost of one sequence: KV cache bytes, attention and linear GFLOPs."""
    kv_bytes = 2 * a["layers"] * a["kv_heads"] * a["head_dim"] * KV_BYTES * seq_len
    attn = 4 * a["layers"] * seq_len * seq_len * a["heads"] * a["head_dim"] / 1e9
    linear = 2 * seq_len * qwen2_decoder_linear_weights(a) / 1e9
    return {"kv_cache_bytes": kv_bytes, "kv_cache_mib": kv_bytes / 2 ** 20, "llm_prefill_attention_gflops": attn,
            "llm_prefill_linear_gflops": linear, "llm_prefill_gflops": attn + linear}


# ---------------------------------------------------------------- profile rows

def _stitched_row(prof: dict, cfg, text_tokens: int) -> dict:
    from src.models.projector import build_projector

    va, la = ARCH[cfg.vision.model_id], ARCH[cfg.llm.model_id]
    if cfg.vision.keep_cls or cfg.vision.keep_registers or cfg.vision.patch_pool != 1:
        raise ValueError(f"{prof['name']}: the profile assumes patch tokens only, unpooled")
    patches = (cfg.vision.image_size // va["patch"]) ** 2
    projector = build_projector(cfg, va["hidden"], la["hidden"])
    n_visual = projector.num_output_tokens(patches)
    proj_params = sum(p.numel() for p in projector.parameters())
    lora = cfg.llm.lora if "lora" in cfg.llm else None
    lp = 0 if lora is None else lora_params(la, lora.rank, list(lora.target_modules))
    seq = n_visual + text_tokens
    row = {"profile": prof["name"], "variant": prof["name"], "config": prof["config"], "image_size": cfg.vision.image_size,
           "vision_model": cfg.vision.model_id, "llm_model": cfg.llm.model_id, "projector": cfg.projector.kind,
           "lora_rank": None if lora is None else lora.rank, "vision_patches": patches,
           "vision_seq_len": patches + 1 + va["registers"], "llm_visual_tokens": n_visual, "llm_seq_len": seq,
           "projector_params": proj_params, "lora_params": lp, "trainable_params": proj_params + lp,
           "total_params": dinov2_params(va) + proj_params + qwen2_params(la) + lp,
           "vision_gflops": dinov2_gflops(va, cfg.vision.image_size), **llm_prefill(la, seq)}
    return row


def _native_rows(prof: dict, cfg, text_tokens: int) -> list[dict]:
    arch = ARCH[cfg.native_vlm.model_id]
    v, la = arch["vision"], arch["text"]
    lora = cfg.native_vlm.lora
    lp = lora_params(la, lora.rank, list(lora.target_modules))
    factor = v["patch"] * v["spatial_merge"]
    variants = [(f"{prof['name']}@{s}", s, arch["processor_min_pixels"], arch["processor_max_pixels"])
                for s in prof["image_sizes"]]
    n = cfg.native_vlm
    if n.min_pixels == n.max_pixels:  # the run pins the pixel budget: every image lands on the same square
        side = math.isqrt(n.max_pixels)
        variants.append((f"{prof['name']}@run_config", side, n.min_pixels, n.max_pixels))
    rows = []
    for name, size, lo, hi in variants:
        h, w = smart_resize(size, size, factor, lo, hi)
        patches = (h // v["patch"]) * (w // v["patch"])
        n_visual = patches // v["spatial_merge"] ** 2
        seq = n_visual + text_tokens
        rows.append({"profile": prof["name"], "variant": name, "config": prof["config"], "image_size": size,
                     "resized_to": [h, w], "vision_model": n.model_id, "llm_model": f"{n.model_id} (text decoder)",
                     "projector": "qwen25_vl_patch_merger", "lora_rank": lora.rank, "vision_patches": patches,
                     "vision_seq_len": patches, "llm_visual_tokens": n_visual, "llm_seq_len": seq,
                     "projector_params": 0, "lora_params": lp, "trainable_params": lp,
                     "total_params": qwen25_vl_vision_params(v) + qwen2_params(la) + lp,
                     "vision_gflops": qwen25_vl_vision_gflops(v, h, w), **llm_prefill(la, seq)})
    return rows


def profile_rows(profiles=PROFILES, text_tokens: int = 128, repo_root: Path = REPO_ROOT) -> list[dict]:
    """Every profile variant with its counts, sizes and FLOPs; ``rel_*`` relative to the champion row."""
    from src.config import load_config

    if text_tokens < 1:
        raise ValueError(f"text_tokens must be >= 1, got {text_tokens}")
    rows = []
    for prof in profiles:
        cfg = load_config(Path(repo_root) / prof["config"])
        if cfg.run.kind == "native_vlm":
            rows += _native_rows(prof, cfg, text_tokens)
        elif cfg.run.kind == "stitch":
            rows.append(_stitched_row(prof, cfg, text_tokens))
        else:
            raise ValueError(f"{prof['name']}: run kind {cfg.run.kind!r} has no profile")
        if prof.get("champion"):
            rows[-1]["champion"] = True
    champs = [r for r in rows if r.get("champion")]
    if len(champs) != 1:
        raise ValueError(f"need exactly one champion profile, got {len(champs)}")
    for r in rows:
        r["champion"] = bool(r.get("champion"))
        r["total_prefill_gflops"] = r["vision_gflops"] + r["llm_prefill_gflops"]
    for r in rows:
        for k in REL_KEYS:
            r[f"rel_{k}"] = r[k] / champs[0][k]
    return rows


# ---------------------------------------------------------------- manifests: wall clock and cross-check

def wall_clock(results_root, profiles=PROFILES) -> dict:
    """profile -> completed runs (session, run, GPU, dtype, seconds) found under ``results_root/<session>/<run>/``."""
    root = Path(results_root)
    out = {p["name"]: [] for p in profiles}
    wanted = {name: p["name"] for p in profiles for name in p["run_names"]}
    for mpath in sorted(root.glob("*/*/run_manifest.json")):
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("run_name") not in wanted or m.get("status") != "completed":
            continue
        secs = (datetime.fromisoformat(m["finished_at"]) - datetime.fromisoformat(m["started_at"])).total_seconds()
        cfg = m["config"]
        dtype = (cfg.get("llm") or cfg.get("native_vlm") or {}).get("dtype")
        mo = m.get("models") or {}
        out[wanted[m["run_name"]]].append({
            "session": mpath.parent.parent.name, "run_name": m["run_name"], "gpu": m["environment"].get("gpu"),
            "dtype": dtype, "seconds": secs, "started_at": m["started_at"],
            "manifest_projector_params": mo.get("projector_params"),
            "manifest_lora_params": (mo.get("lora") or {}).get("params"),
            "manifest_n_visual_tokens": mo.get("n_visual_tokens")})
    return out


def manifest_check(rows: list[dict], clocks: dict) -> list[dict]:
    """Analytic projector / LoRA / visual-token counts against the counts each stitched run recorded."""
    checks = []
    for r in rows:
        for run in clocks.get(r["profile"], []):
            if run["manifest_projector_params"] is None:
                continue  # native runs record no projector (the merger is part of the frozen checkpoint)
            got = {"projector_params": run["manifest_projector_params"],
                   "lora_params": run["manifest_lora_params"] or 0,
                   "llm_visual_tokens": run["manifest_n_visual_tokens"]}
            checks.append({"variant": r["variant"], "run_name": run["run_name"], "session": run["session"],
                           "matches": all(r[k] == v for k, v in got.items()),
                           "analytic": {k: r[k] for k in got}, "manifest": got})
    return checks


# ---------------------------------------------------------------- optional GPU micro-benchmark

def build_dummy_llm(arch: dict, dtype, device: str):
    """Randomly initialised ``Qwen2ForCausalLM`` with the real dimensions (no download)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=arch["vocab"], hidden_size=arch["hidden"], intermediate_size=arch["intermediate"],
                      num_hidden_layers=arch["layers"], num_attention_heads=arch["heads"],
                      num_key_value_heads=arch["kv_heads"], tie_word_embeddings=arch["tied_embeddings"])
    torch.manual_seed(0)
    with torch.device(device):  # initialise on the device: a 3B random init on the CPU takes minutes
        return Qwen2ForCausalLM._from_config(cfg, attn_implementation="sdpa", dtype=dtype).eval()


def percentiles(ms: list[float]) -> dict:
    """p50 / p95 / p99 / mean of a list of milliseconds (linear interpolation)."""
    import numpy as np

    a = np.asarray(ms, dtype=np.float64)
    if a.size == 0 or not np.isfinite(a).all():
        raise ValueError("need at least one finite timing")
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "n": int(a.size)}


def cuda_bench(rows: list[dict], iters: int = 50, warmup: int = 10, device: str = "cuda",
               repo_root: Path = REPO_ROOT) -> dict:
    """Projector + LLM prefill latency per row (one image, batch 1, bf16 LLM, fp32 projector as in training)."""
    import torch

    from src.config import load_config
    from src.models.projector import build_projector

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--cuda-bench needs a CUDA device (run it on Colab); --analytic runs on CPU")
    if iters < 1 or warmup < 0:
        raise ValueError(f"need iters >= 1 and warmup >= 0, got {iters}, {warmup}")
    cuda = device.startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize()

    out = {"device": torch.cuda.get_device_name(0) if cuda else device, "torch": torch.__version__,
           "iters": iters, "warmup": warmup, "llm_dtype": "bfloat16", "rows": []}
    llms = {}
    for r in rows:
        cfg = load_config(Path(repo_root) / r["config"])
        native = cfg.run.kind == "native_vlm"
        la = ARCH[cfg.native_vlm.model_id]["text"] if native else ARCH[cfg.llm.model_id]
        key = json.dumps(la, sort_keys=True)
        if key not in llms:
            llms.clear()  # one random LLM on the device at a time
            if cuda:
                torch.cuda.empty_cache()
            llms[key] = build_dummy_llm(la, torch.bfloat16, device)
        llm = llms[key]
        projector, feats = None, None
        if not native:
            va = ARCH[cfg.vision.model_id]
            torch.manual_seed(cfg.run.seed)
            projector = build_projector(cfg, va["hidden"], la["hidden"]).to(device).eval()
            feats = torch.randn(1, r["vision_patches"], va["hidden"], device=device)
        text = torch.randn(1, r["llm_seq_len"] - r["llm_visual_tokens"], la["hidden"], device=device,
                           dtype=torch.bfloat16)
        vis_native = torch.randn(1, r["llm_visual_tokens"], la["hidden"], device=device, dtype=torch.bfloat16)

        @torch.no_grad()
        def step():
            vis = vis_native if projector is None else projector(feats).to(torch.bfloat16)
            return llm(inputs_embeds=torch.cat([vis, text], dim=1), use_cache=True).logits[:, -1]

        for _ in range(warmup):
            step()
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(iters):
            sync()
            t0 = time.perf_counter()
            step()
            sync()
            times.append((time.perf_counter() - t0) * 1e3)
        rec = {"variant": r["variant"], "llm_seq_len": r["llm_seq_len"], "with_projector": projector is not None,
               **percentiles(times),
               "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None}
        out["rows"].append(rec)
    return out


# ---------------------------------------------------------------- report

def build_profile(results_root, text_tokens: int = 128, profiles=PROFILES, repo_root: Path = REPO_ROOT) -> dict:
    rows = profile_rows(profiles, text_tokens, repo_root)
    clocks = wall_clock(results_root, profiles)
    checks = manifest_check(rows, clocks)
    bad = [c for c in checks if not c["matches"]]
    if bad:
        raise AssertionError(f"analytic counts disagree with the run manifests: {bad}")
    return {"generated_by": "scripts/benchmark_latency.py", "git": git_info(repo_root),
            "params": {"text_tokens": text_tokens, "kv_dtype_bytes": KV_BYTES,
                       "results_root": Path(results_root).as_posix()},
            "architectures": ARCH, "profiles": [dict(p) for p in profiles], "rows": rows, "wall_clock": clocks,
            "manifest_check": checks}


def _m(x: float) -> str:
    return f"{x / 1e6:,.1f}M"


def profile_markdown(rep: dict) -> str:
    """Chinese report: one table of counts and costs, one of measured run times, the GPU bench when present."""
    t = rep["params"]["text_tokens"]
    lines = ["# Wave 11延遲、KV cache與參數量剖析", "",
             f"- 文字預算：每張圖{t}個token(prompt + 答案)；KV cache以fp16/bf16(2 bytes)計",
             "- FLOPs是解析式：LLM prefill的attention算dense QK^T與AV，不扣causal mask；linear不含embedding與LM head；"
             "projector不計(低於LLM prefill的1%)",
             "- rel欄位除以冠軍`dinov2_resampler_224_lora`", "",
             "| variant | 解析度 | 視覺patch | LLM視覺token | LLM序列 | 可訓練參數 | 總參數 | KV cache(MiB) | rel KV | "
             "LLM attention GFLOPs | rel attention | 視覺塔GFLOPs | prefill總GFLOPs | rel總量 |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        res = r["image_size"] if "resized_to" not in r else f"{r['image_size']}→{r['resized_to'][0]}"
        lines.append(f"| `{r['variant']}`{' (冠軍)' if r['champion'] else ''} | {res} | {r['vision_patches']} | "
                     f"{r['llm_visual_tokens']} | {r['llm_seq_len']} | {_m(r['trainable_params'])} | "
                     f"{_m(r['total_params'])} | {r['kv_cache_mib']:.2f} | {r['rel_kv_cache_bytes']:.2f}x | "
                     f"{r['llm_prefill_attention_gflops']:.2f} | {r['rel_llm_prefill_attention_gflops']:.2f}x | "
                     f"{r['vision_gflops']:.1f} | {r['total_prefill_gflops']:.1f} | {r['rel_total_prefill_gflops']:.2f}x |")
    lines += ["", "`native_qwen25_vl_3b_lora@run_config`是Wave 7實際的設定：`min_pixels = max_pixels = 448 x 448`，"
              "每張圖都變成256個視覺token。", "", "## 整個run的實測時間(manifest的finished_at - started_at)", "",
              "含訓練、評估與診斷，GPU不同，只能當成本紀錄，不是單張延遲。", "",
              "| profile | session | run | GPU | dtype | 秒 |", "| :--- | :--- | :--- | :--- | :--- | ---: |"]
    for prof, runs in rep["wall_clock"].items():
        if not runs:
            lines.append(f"| `{prof}` | - | 找不到completed manifest | - | - | - |")
        for x in runs:
            lines.append(f"| `{prof}` | `{x['session']}` | `{x['run_name']}` | {x['gpu']} | {x['dtype']} | "
                         f"{x['seconds']:.0f} |")
    checks = rep["manifest_check"]
    lines += ["", f"解析式的projector參數、LoRA參數與視覺token數對照{len(checks)}個stitch run的manifest："
              f"{sum(c['matches'] for c in checks)}個一致。", ""]
    bench = rep.get("cuda_bench")
    if bench:
        lines += [f"## GPU micro-benchmark({bench['device']}，torch {bench['torch']}，"
                  f"{bench['iters']}次計時、{bench['warmup']}次暖機)", "",
                  "隨機初始化、真實維度的LLM(bf16)單張prefill；stitch列含fp32 projector，原生列只有3B文字decoder。", "",
                  "| variant | LLM序列 | p50 ms | p95 ms | p99 ms | max_memory_allocated(MiB) |",
                  "| :--- | ---: | ---: | ---: | ---: | ---: |"]
        for b in bench["rows"]:
            mem = "-" if b["max_memory_allocated_mib"] is None else f"{b['max_memory_allocated_mib']:.0f}"
            lines.append(f"| `{b['variant']}` | {b['llm_seq_len']} | {b['p50_ms']:.2f} | {b['p95_ms']:.2f} | "
                         f"{b['p99_ms']:.2f} | {mem} |")
        lines.append("")
    return "\n".join(lines)


def write_outputs(rep: dict, out_dir) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath, mpath = out_dir / "latency_profile.json", out_dir / "latency_profile.md"
    jpath.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    mpath.write_text(profile_markdown(rep), encoding="utf-8", newline="\n")
    return jpath, mpath


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parameter / KV-cache / prefill profile of the key models.")
    ap.add_argument("--analytic", action="store_true", help="closed-form profile (CPU, deterministic)")
    ap.add_argument("--cuda-bench", action="store_true", help="also time projector + random-weight LLM prefill on CUDA")
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "all_21_runs_comparison"))
    ap.add_argument("--text-tokens", type=int, default=128)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args(argv)
    if not (args.analytic or args.cuda_bench):
        ap.error("pick --analytic and / or --cuda-bench")
    rep = build_profile(args.results_root, args.text_tokens)
    if args.cuda_bench:
        rep["cuda_bench"] = cuda_bench(rep["rows"], args.iters, args.warmup)
    jpath, mpath = write_outputs(rep, args.out_dir)
    champ = next(r for r in rep["rows"] if r["champion"])
    print(json.dumps({"json": jpath.as_posix(), "md": mpath.as_posix(), "champion": champ["variant"],
                      **{r["variant"]: {"kv_mib": round(r["kv_cache_mib"], 2),
                                        "rel_attention": round(r["rel_llm_prefill_attention_gflops"], 2),
                                        "rel_total": round(r["rel_total_prefill_gflops"], 2)} for r in rep["rows"]}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
