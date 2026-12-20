# How Far Does Replacing the Visual Front-End Take a VLM? A Case Study in Industrial Defect Inspection

Wei-Cheng Wang

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25393651.svg)](https://doi.org/10.5281/zenodo.25393651)

General-purpose vision-language models (VLMs) often underperform on industrial inspection, and fine-tuning the whole model does not show which part is to blame. We propose an isolate-replace-align protocol. It tests the language model (LM) and the visual front-end separately, replaces the part that limits the task and aligns the new front-end to the same LM. We apply it to Qwen2.5-VL-3B on the DS-MVTec subset of MMAD (15 objects, 86 *category/defect* labels).

![Isolate-replace-align protocol](docs/figures/overview.jpg)

## Main results

- Adapting only the LM with LoRA recovers defect detection (binary balanced accuracy +56%), but the adapted model still misses the exact defect type on more than half of the defective images.
- A linear probe on the native visual tokens identifies more defect types than the adapted LM does. A frozen DINOv2 probe outperforms the native one on every detection and identification metric with a 7.7× smaller front-end, so the visual tokens are the larger bottleneck.
- Replacing the native front-end with frozen DINOv2 behind the same LM raises defect-type accuracy by 62% over native + LoRA at 224px, with 7× fewer front-end parameters and 28× fewer GFLOPs. At 518px the gain reaches 69% at 4.4× fewer GFLOPs.
- The replacement depends on Stage 1 alignment against the LM's word embeddings. Without it, the cross-attention projector maps different images to nearly the same tokens. Once the projector is aligned, LM LoRA adds no further identification gain.
- The swap indicator measures how much the answer likelihood drops when the image is swapped for another image of the same object. It needs only forward passes, flags collapsed runs whose validation NLL looks normal and correlates with 86-way macro-F1 at Spearman ρ = 0.855 across 11 stitched runs. A label-free variant reaches 0.77.
- On defect types held out of training, the grafted VLM detects and describes new structural defects but labels them as seen defect types. A hierarchical workflow with a DINOv2 probe, human review of disagreements and three-example onboarding reduces missed unseen defects by about 70% and raises exact naming of new types from 0% to 43.5%.
- Two gaps remain. The grafted VLM reads its visual tokens as a flat 1D sequence and trails native + LoRA by 6.7-8.7% on MCQ Defect Localization. It also misses logical anomalies 2.1× as often as the probe.

![Swapping the visual front-end behind the same LM](docs/figures/task_scatter_iccv/step3_swap_vision.png)

*Every system behind the same Qwen2.5-VL-3B LM on four tasks. Each panel plots the multiple-choice readout (x) against a free-form readout of the same task (y). Orange squares are the native front-end and blue circles DINOv2, and dashed lines mark the random baselines.*

## Paper

- The [preprint of 19 December 2026](docs/preprint/replacing_visual_front_end_vlm_2026-12-19.pdf) is the paper with its supplementary material, in the ICCV two-column layout.

## Repository

| Path | Content |
| :--- | :--- |
| `src/` | data loading and splits, the stitched and native VLMs, training (two-stage alignment, LoRA), evaluation and diagnostics |
| `configs/` | one YAML per run, with every result-defining parameter, plus overlays in `configs/overlays/` |
| `configs/eval/` | one JSON per analysis or figure script |
| `scripts/` | analyses, statistics and figures used by the paper |
| `colab/` | packing, running and pulling GPU sessions on Colab |
| `tests/` | CPU tests with tiny random models and a synthetic MMAD fixture, so no weights are downloaded |
| `docs/` | the preprint, the unseen-defect protocol and figures |

Run results (`results/`, `runs/`) and model weights are not in the repository.

## Reproducing

```powershell
# tests (CPU, about 11 minutes, any warning fails)
python -m pytest tests/ -v

# pack the code for Colab (the working tree must be clean), run colab/run_colab_gpu.ipynb, then pull the session back
python colab/pack_for_colab.py --out-dir dist --drive-dir "<Drive>/finetune_vlm/bundles"
python colab/pull_from_colab.py --src "<Drive>/finetune_vlm/runs/<session>.zip" --dest results

# redraw a paper figure from pulled results, e.g. the hierarchical workflow trade-off
python scripts/sweep_layered_gate.py --config configs/eval/layered_gate_sweep.json

# release checks: configs load, docs style, no local absolute paths, packing covers every import
python scripts/verify_release.py
```

Every run records its config, checkpoint hashes, git commit and expected against actual sample counts in `run_manifest.json`. `colab/pull_from_colab.py` checks them again and fails on any mismatch. Frozen weights are SHA256-checked before and after training. A run that cannot finish as configured is skipped whole with its reason recorded, and samples are never skipped inside a run.

## Data and license

The experiments use the DS-MVTec subset of [MMAD](https://github.com/jam-cc/MMAD), built on MVTec AD, which is distributed under CC BY-NC-SA 4.0. Derived data and model checkpoints follow the same non-commercial license. The code is released under the MITNC-1.0 license (`LICENSE`).

## Citation

```bibtex
@misc{wang2026replacing,
  title     = {How Far Does Replacing the Visual Front-End Take a {VLM}? A Case Study in Industrial Defect Inspection},
  author    = {Wang, Wei-Cheng},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25393651},
  url       = {https://doi.org/10.5281/zenodo.25393651},
  note      = {Preprint}
}
```
