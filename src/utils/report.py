"""Session-level Markdown report: one table row per run, built only from verified ``run_manifest.json`` files.

Used by ``colab/colab_runner.py`` (written next to the runs on Drive) and ``colab/pull_from_colab.py``
(written again after the local re-verification). Missing values print as ``-``; nothing is filtered.
"""
from __future__ import annotations

SWAP_MODES = ("normal", "different_label", "random", "zero")


def fmt(x, digits: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def get(d: dict, *path):
    """Nested lookup that returns None for any missing level."""
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def connector(m: dict) -> str:
    """How a run feeds vision into the LLM: the projector kind, or ``dual <fusion> (<towers>, <head>)``;
    an LLM-LoRA run adds `` + LLM-LoRA r<rank>``."""
    cfg = m.get("config", {})
    if "projector" not in cfg:
        return "-"
    kind = cfg["projector"]["kind"]
    lora = cfg.get("llm", {}).get("lora")
    suffix = "" if lora is None else f" + LLM-LoRA r{lora['rank']}"
    if "fusion" not in cfg:
        return kind + suffix
    return (f"dual {cfg['fusion']['kind']} ({cfg['vision_semantic']['family']} + {cfg['vision']['family']}, {kind})"
            + suffix)


def summarize(session: dict, manifests: dict[str, dict], problems: dict[str, list[str]]) -> str:
    """``session`` is ``colab_session.json``; ``manifests`` maps run name -> manifest of completed runs."""
    lines = [f"# 實驗結果與卡關點診斷對照表(session `{session['session']}`)", "",
             f"- bundle commit：`{session['bundle_git_commit']}`(dirty={session['bundle_git_dirty']})",
             f"- device：`{session['device']}`；overlays：{', '.join(session.get('overlays') or []) or '無'}", ""]
    lines += ["## 1. Run總覽", "", "| run | kind | 接法 | 視覺token | status | config SHA256 | 偏離規格 | 驗證 |",
              "| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |"]
    for r in session["runs"]:
        m = manifests.get(r["run_name"])
        devs = "<br>".join(m["deviations"]) if m and m["deviations"] else "無"
        check = "OK" if not problems.get(r["run_name"]) else "FAIL: " + "; ".join(problems[r["run_name"]])
        lines.append(f"| {r['run_name'] or r['config']} | {m['run_kind'] if m else '-'} | "
                     f"{connector(m) if m else '-'} | {fmt(get(m, 'models', 'n_visual_tokens')) if m else '-'} | "
                     f"{r['status']} | {m['config_sha256'][:12] if m else '-'} | {devs} | {check if m else '-'} |")
    lines += ["", "## 2. 指標", "",
              "| run | N(test圖) | 分類Macro-F1 | 分類Acc | 多數類Acc | 異常判定Acc | MCQ Acc | BLEU-4 | ROUGE-L | "
              "位置詞recall | 型態詞recall | Probe Macro-F1 | kNN caption BLEU-4 | kNN caption ROUGE-L |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, m in manifests.items():
        ev = get(m, "metrics", "eval") or {}
        n_test = get(m, "data", "split_sizes", get(m, "config", "eval", "split") or "test")
        lines.append("| " + " | ".join([
            name, fmt(n_test), fmt(get(ev, "classify", "macro_f1")), fmt(get(ev, "classify", "accuracy")),
            fmt(get(ev, "classify", "majority_class_accuracy")), fmt(get(ev, "classify", "anomaly_accuracy")),
            fmt(get(ev, "mcq", "accuracy")), fmt(get(ev, "caption", "bleu4")), fmt(get(ev, "caption", "rouge_l_f1")),
            fmt(get(ev, "caption", "keywords_location", "recall")),
            fmt(get(ev, "caption", "keywords_morphology", "recall")),
            fmt(get(m, "metrics", "probe", "test_macro_f1")),
            fmt(get(m, "metrics", "probe", "knn_caption_baseline", "bleu4")),
            fmt(get(m, "metrics", "probe", "knn_caption_baseline", "rouge_l_f1"))]) + " |")
    lines += ["", "## 3. MCQ各題型(模型Acc vs. 盲猜下限：固定選同一字母 / 固定回答同一句)", "",
              "| run | 題型 | Acc | 常數字母 | 常數答案文字 | N |", "| :--- | :--- | ---: | ---: | ---: | ---: |"]
    for name, m in manifests.items():
        mcq = get(m, "metrics", "eval", "mcq") or {}
        for t, acc in (mcq.get("accuracy_by_type") or {}).items():
            lines.append(f"| {name} | {t} | {fmt(acc)} | {fmt(get(mcq, 'constant_letter_accuracy_by_type', t))} | "
                         f"{fmt(get(mcq, 'constant_text_accuracy_by_type', t))} | {fmt(get(mcq, 'n_by_type', t))} |")
    lines += ["", "## 4. 卡關診斷", "",
              "| run | 視覺/文字norm比 | DINOv2跨圖cos | 語意端跨圖cos | Projector後跨圖cos | ΔNLL normal | "
              "ΔNLL diff-label | ΔNLL random | ΔNLL zero | 翻轉率 diff-label | 判讀 |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for name, m in manifests.items():
        if m["run_kind"] != "stitch":
            continue
        dg = m["diagnostics"]
        swap = dg.get("swap", {})
        lines.append("| " + " | ".join([
            name, fmt(get(dg, "norm", "ratio_visual_to_text")),
            fmt(get(dg, "cosine", "vision", "pooled_cosine_mean")),
            fmt(get(dg, "cosine", "vision_semantic", "pooled_cosine_mean")),  # dual-encoder runs only
            fmt(get(dg, "cosine", "projected", "pooled_cosine_mean")),
            *[fmt(get(swap, mode, "delta_nll_mean")) for mode in SWAP_MODES],
            fmt(get(swap, "different_label", "flip_rate")), "<br>".join(dg.get("verdict", []))]) + " |")
    skipped = [r for r in session["runs"] if r["status"] != "completed"]
    lines += ["", "## 5. 跳過的run", ""]
    if not skipped:
        lines.append("無")
    for r in skipped:
        reason = (r["reason"] or "").strip().splitlines()[-1:] or ["(no log)"]
        lines.append(f"- `{r['run_name'] or r['config']}`(returncode={r['returncode']})：{reason[0]}")
    return "\n".join(lines) + "\n"
