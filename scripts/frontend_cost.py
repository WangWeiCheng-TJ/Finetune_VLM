"""Memory and compute cost of the native vs. DINOv2 visual front-ends, with the same Qwen2.5-VL-3B LM behind both.

Closed-form counts only (CPU, no weights, no torch): reuses the parameter / FLOPs formulas of
``scripts/benchmark_latency.py`` (verified there against the HF module counts). The projector size and the number of
visual tokens of each stitch variant are read from the Wave 13 run manifests, not rebuilt.

Two cost families, reported separately:
  memory  : weight bytes of the visual front-end, the LM and the whole model at bf16 / INT8 / INT4, and the bf16 KV
            cache of one image's prefill (visual tokens + ``--text-tokens``). LoRA is assumed merged at inference.
  compute : GFLOPs of the visual front-end (encoder + merger / projector) and of the LM prefill for one image.

On-device latency and memory are NOT measured here (planned: Google AI Edge / Qualcomm AI Hub).

Usage:
  python scripts/frontend_cost.py --out-dir results/frontend_cost [--text-tokens 128]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from benchmark_latency import (ARCH, dinov2_gflops, dinov2_params, llm_prefill, qwen2_params,  # noqa: E402
                               qwen25_vl_vision_gflops, qwen25_vl_vision_params, smart_resize)

QWEN = "Qwen/Qwen2.5-VL-3B-Instruct"
DINO = "facebook/dinov2-with-registers-base"
STITCH_RUNS = {  # variant -> run dir holding the manifest (projector_params, n_visual_tokens, image_size)
    "stitch_dinov2_224": "results/w13l4-vl3b-2stage-lora-e5/stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5",
    "stitch_dinov2_518": "results/w13l4-vl3b-hires518-lora-e5/stitch_dinov2_resampler_hires518_2stage_lora_vl3b__bf16__epochs5",
}
NATIVE_RUN = "results/w13l4-native-lora-e5/baseline_native_vlm_lora__bf16__epochs5"
BYTES = {"bf16": 2, "int8": 1, "int4": 0.5}


def mib(n_bytes: float) -> float:
    return n_bytes / 2 ** 20


def row(name, frontend_params, frontend_gflops, n_visual, text_tokens, note):
    lm = ARCH[QWEN]["text"]
    lm_params = qwen2_params(lm)
    pre = llm_prefill(lm, n_visual + text_tokens)
    r = {"variant": name, "note": note, "frontend_params": frontend_params, "lm_params": lm_params,
         "total_params": frontend_params + lm_params, "llm_visual_tokens": n_visual,
         "llm_seq_len": n_visual + text_tokens, "kv_cache_mib_bf16": pre["kv_cache_mib"],
         "frontend_gflops": frontend_gflops, "llm_prefill_gflops": pre["llm_prefill_gflops"],
         "total_gflops": frontend_gflops + pre["llm_prefill_gflops"]}
    for k, b in BYTES.items():
        r[f"frontend_weights_mib_{k}"] = mib(frontend_params * b)
        r[f"total_weights_mib_{k}"] = mib((frontend_params + lm_params) * b)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--text-tokens", type=int, default=128)
    a = ap.parse_args()

    v = ARCH[QWEN]["vision"]
    native_cfg = json.loads((REPO_ROOT / NATIVE_RUN / "run_manifest.json").read_text(encoding="utf-8"))["config"]
    nv = native_cfg["native_vlm"]
    assert nv["min_pixels"] == nv["max_pixels"], "native run must pin the pixel budget"
    factor = v["patch"] * v["spatial_merge"]
    rows = []
    for label, size, lo, hi in [("native_run_config_448", int(nv["max_pixels"] ** 0.5), nv["min_pixels"], nv["max_pixels"]),
                                ("native_at_224", 224, ARCH[QWEN]["processor_min_pixels"], ARCH[QWEN]["processor_max_pixels"])]:
        h, w = smart_resize(size, size, factor, lo, hi)
        n_vis = (h // v["patch"]) * (w // v["patch"]) // v["spatial_merge"] ** 2
        rows.append(row(label, qwen25_vl_vision_params(v), qwen25_vl_vision_gflops(v, h, w), n_vis, a.text_tokens,
                        f"Qwen2.5-VL ViT + merger at {h}x{w}"))
    d = ARCH[DINO]
    for label, run in STITCH_RUNS.items():
        m = json.loads((REPO_ROOT / run / "run_manifest.json").read_text(encoding="utf-8"))
        size = m["config"]["vision"]["image_size"]
        assert m["config"]["llm"]["model_id"] == QWEN, f"{run}: LM is not {QWEN}"
        proj, n_vis = m["models"]["projector_params"], m["models"]["n_visual_tokens"]
        # projector GFLOPs are left out, as in benchmark_latency (under 1% of the LM prefill)
        rows.append(row(label, dinov2_params(d) + proj, dinov2_gflops(d, size), n_vis, a.text_tokens,
                        f"DINOv2-B/14 at {size}px + resampler ({proj:,} params)"))
    base = rows[0]
    for r in rows:
        for k in ("frontend_params", "total_params", "kv_cache_mib_bf16", "frontend_gflops", "llm_prefill_gflops",
                  "total_gflops"):
            r[f"rel_{k}"] = r[k] / base[k]

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                                cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    rep = {"script": "scripts/frontend_cost.py", "git_commit": commit, "text_tokens": a.text_tokens,
           "reference_row": base["variant"], "rows": rows}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "frontend_cost.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

    lines = [f"# Front-end memory and compute (same Qwen2.5-VL-3B LM, {a.text_tokens} text tokens)", "",
             "## Memory", "",
             "| variant | front-end params | front-end weights bf16 / INT8 / INT4 (MiB) | total weights bf16 / INT8 / INT4 (MiB) | visual tokens | KV cache bf16 (MiB) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['frontend_params'] / 1e6:.1f}M ({r['rel_frontend_params']:.2f}x) | "
                     f"{r['frontend_weights_mib_bf16']:.0f} / {r['frontend_weights_mib_int8']:.0f} / {r['frontend_weights_mib_int4']:.0f} | "
                     f"{r['total_weights_mib_bf16']:.0f} / {r['total_weights_mib_int8']:.0f} / {r['total_weights_mib_int4']:.0f} | "
                     f"{r['llm_visual_tokens']} | {r['kv_cache_mib_bf16']:.2f} ({r['rel_kv_cache_mib_bf16']:.2f}x) |")
    lines += ["", "## Compute (one image, prefill)", "",
              "| variant | front-end GFLOPs | LM prefill GFLOPs | total GFLOPs |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['frontend_gflops']:.1f} ({r['rel_frontend_gflops']:.2f}x) | "
                     f"{r['llm_prefill_gflops']:.1f} ({r['rel_llm_prefill_gflops']:.2f}x) | "
                     f"{r['total_gflops']:.1f} ({r['rel_total_gflops']:.2f}x) |")
    lines += ["", f"Relative values are against `{base['variant']}`. LM params {rows[0]['lm_params'] / 1e6:.1f}M. "
              "Decode cost per generated token is the same LM in every row and is not included."]
    (a.out_dir / "frontend_cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
