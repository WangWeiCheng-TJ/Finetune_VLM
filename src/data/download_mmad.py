"""Download a filtered slice of MMAD (``jiang-cc/MMAD``) and cache it with SHA256 bookkeeping.

MMAD ships one zip per source subset (``DS-MVTec.zip`` 1.66 GB, ``VisA.zip`` 1.92 GB, ...) plus the
annotation file ``mmad.json``: a dict keyed by query image path, e.g.
``DS-MVTec/bottle/image/broken_large/000.png`` -> {image_path, conversation[{Question, Options, Answer,
type, annotation}], mask_path, similar_templates, random_templates}. Only the requested subset zip
is downloaded; only the selected categories (and at most ``max_images_per_label`` images per
category/defect label) are extracted into the cache, so the Google Drive cache stays in the hundreds of MB.

Captions come either from ``DS-MVTec/captions.xlsx`` (columns ``Path``, ``object description``,
``defect description``; defect images only) or from the per-image ``.txt`` files inside the zip.
A defect image without a caption raises: nothing is skipped silently.

Ground-truth masks (``mask_path`` in ``mmad.json``, relative to the category folder, e.g.
``rbg_mask/broken_large/000_rbg_mask.png``; null for normal images) are extracted next to the
images. They are only used by the heatmap tool, never by training or metrics; a mask that the
annotation names but the archive lacks still raises.

Checked against ``jiang-cc/MMAD`` commit 13e5c0e4 (2026-12-01): 8366 queries / 39670 questions;
DS-MVTec has 1669 queries (15 categories, 86 category/defect labels, 443 normal), 1226 masks and
1226 caption rows, and every query image, mask and ``.txt`` named by ``mmad.json`` is in the zip.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shutil
import warnings
import zipfile
from pathlib import Path
from typing import Callable

from src.config import Cfg, data_signature, load_config_with_overlays
from src.utils.manifest import now_iso, sha256_bytes, sha256_file

Fetch = Callable[[str], Path]  # filename inside the HF dataset repo -> local path


def hf_fetcher(repo_id: str, revision: str, hf_cache_dir: str | None) -> Fetch:
    """Return a fetch function backed by ``huggingface_hub.hf_hub_download``."""
    from huggingface_hub import hf_hub_download

    def fetch(filename: str) -> Path:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, repo_type="dataset",
                                    cache_dir=hf_cache_dir))

    return fetch


def parse_key(key: str) -> dict:
    """Split an MMAD query key into subset/category/defect/file name."""
    parts = key.split("/")
    if len(parts) < 4:
        raise ValueError(f"unexpected MMAD key format: {key!r}")
    return {"subset": parts[0], "category": parts[1], "defect": parts[-2], "filename": parts[-1]}


def canonical_source_id(key: str) -> str:
    """Physical source image id. DS-MVTec re-annotates MVTec-AD images, so both map to ``mvtec/...``."""
    k = parse_key(key)
    family = {"DS-MVTec": "mvtec", "MVTec-AD": "mvtec"}.get(k["subset"], k["subset"].lower())
    stem = k["filename"].rsplit(".", 1)[0]
    return f"{family}/{k['category']}/{k['defect']}/{stem}"


def select_query_keys(annotation: dict, subset: str, categories: list[str], max_per_label: int | None,
                      seed: int) -> list[str]:
    """Deterministically pick the query keys of ``subset`` restricted to ``categories``.

    With ``max_per_label`` set, at most that many images are drawn per (category, defect) label
    (seeded per label), so a quick subset keeps every label and the stratified group split still
    finds >= 3 groups per label. ``None`` keeps every query image.
    """
    by_label: dict[str, dict[str, list[str]]] = {c: {} for c in categories}
    for key in annotation:
        k = parse_key(key)
        if k["subset"] == subset and k["category"] in by_label:
            by_label[k["category"]].setdefault(k["defect"], []).append(key)
    empty = [c for c, labels in by_label.items() if not labels]
    if empty:
        raise ValueError(f"no MMAD queries for subset {subset!r}, categories {empty}")
    selected = []
    for cat in categories:
        for defect in sorted(by_label[cat]):
            keys = sorted(by_label[cat][defect])
            if max_per_label is not None and len(keys) > max_per_label:
                keys = sorted(random.Random(f"{seed}:{cat}/{defect}").sample(keys, max_per_label))
            selected.extend(keys)
    return selected


def load_xlsx_captions(blob: bytes) -> dict[str, str]:
    """``captions.xlsx`` -> {``category/defect/file.png``: defect description}.

    MMAD's ``DS-MVTec/captions.xlsx`` prefixes filenames in four categories (capsule, hazelnut, metal_nut,
    wood) with ``<global_id>_<cat_id>_`` (e.g. ``capsule/crack/03534_00002_000.png`` -> ``000.png``);
    stripping leading ``\\d+_`` groups restores the exact 1-to-1 key for all 1,226 defect images.
    """
    import pandas as pd

    with warnings.catch_warnings():  # openpyxl cannot parse this file's print header/footer; cells are unaffected
        warnings.filterwarnings("ignore", message="Cannot parse header or footer", category=UserWarning)
        df = pd.read_excel(io.BytesIO(blob))
    needed = {"Path", "defect description"}
    if not needed <= set(df.columns):
        raise ValueError(f"captions.xlsx lacks columns {sorted(needed - set(df.columns))}")
    out = {}
    for path, text in zip(df["Path"], df["defect description"]):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty defect description for {path!r}")
        parts = str(path).strip().replace("\\", "/").split("/")
        if len(parts) >= 3:
            parts[-1] = re.sub(r"^(?:\d+_)+", "", parts[-1])
        key = "/".join(parts)
        if key in out:
            raise ValueError(f"duplicate caption row for {key!r} (raw {path!r})")
        out[key] = " ".join(text.split())
    return out


def _caption_for(key: str, data_cfg: Cfg, xlsx: dict[str, str] | None, zf: zipfile.ZipFile) -> str:
    """Caption of one query image: the xlsx ``defect description`` (normal images get
    ``data.normal_caption``) or the image's ``.txt`` from the archive; a missing caption raises."""
    k = parse_key(key)
    if data_cfg.caption_source == "ds_captions_xlsx":
        if k["defect"] == "good":
            return data_cfg.normal_caption
        ckey = f"{k['category']}/{k['defect']}/{k['filename']}"
        if ckey not in xlsx:
            raise KeyError(f"no caption row {ckey!r} in {data_cfg.caption_file}")
        return xlsx[ckey]
    member = key.rsplit(".", 1)[0] + ".txt"
    text = zf.read(member).decode("utf-8").strip()  # KeyError if the .txt is missing
    if not text:
        raise ValueError(f"empty caption file {member}")
    return " ".join(text.split())


def prepare_dataset(cfg: Cfg, cache_root: str | Path, fetch: Fetch) -> tuple[list[dict], dict]:
    """Download (or reuse) the configured MMAD slice. Returns ``(records, data_manifest)``.

    Cache layout: ``<cache_root>/<subset>_<data signature>/{records.jsonl, data_manifest.json,
    images/...}``. A cache hit re-hashes every image against ``records.jsonl`` before reuse.
    """
    d = cfg.data
    sig = data_signature(cfg)
    out_dir = Path(cache_root) / f"{d.subset}_{sig}"
    records_path, manifest_path = out_dir / "records.jsonl", out_dir / "data_manifest.json"
    if records_path.exists() and manifest_path.exists():
        return _load_cached(out_dir, sig)

    ann_path = fetch(d.annotation_file)
    ann_sha = sha256_file(ann_path)
    if ann_sha != d.annotation_sha256:
        raise ValueError(f"{d.annotation_file} SHA256 {ann_sha} != config {d.annotation_sha256}")
    annotation = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    keys = select_query_keys(annotation, d.subset, d.categories, d.max_images_per_label, d.selection_seed)

    archive_path = fetch(d.archive_file)
    archive_sha = sha256_file(archive_path)
    if d.archive_sha256 is not None and archive_sha != d.archive_sha256:
        raise ValueError(f"{d.archive_file} SHA256 {archive_sha} != config {d.archive_sha256}")
    records = []
    with zipfile.ZipFile(archive_path) as zf:
        names = set(zf.namelist())
        absent = [k for k in keys if k not in names]
        if absent:
            raise FileNotFoundError(f"{len(absent)} selected images missing from {d.archive_file}: {absent[:5]}")
        xlsx = load_xlsx_captions(zf.read(d.caption_file)) if d.caption_source == "ds_captions_xlsx" else None
        for key in keys:
            blob = zf.read(key)
            dst = out_dir / "images" / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(blob)
            k = parse_key(key)
            entry = annotation[key]
            mask_rel, mask_sha = None, None
            if entry.get("mask_path"):
                member = f"{k['subset']}/{k['category']}/{entry['mask_path']}"
                mask_blob = zf.read(member)  # KeyError if the archive lacks a mask the annotation names
                mask_dst = out_dir / "images" / member
                mask_dst.parent.mkdir(parents=True, exist_ok=True)
                mask_dst.write_bytes(mask_blob)
                mask_rel, mask_sha = f"images/{member}", sha256_bytes(mask_blob)
            records.append({
                "sample_id": key,
                "image_relpath": f"images/{key}",
                "image_sha256": sha256_bytes(blob),
                "subset": k["subset"],
                "category": k["category"],
                "defect": k["defect"],
                "label": f"{k['category']}/{k['defect']}",
                "is_anomalous": k["defect"] != "good",
                "group_id": canonical_source_id(key),
                "mask_relpath": mask_rel,
                "mask_sha256": mask_sha,
                "caption": _caption_for(key, d, xlsx, zf),
                "mcq": [{"type": c["type"], "question": c["Question"], "options": dict(c["Options"]),
                         "answer": c["Answer"]} for c in entry["conversation"]],
            })
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    per_cat: dict[str, int] = {}
    for r in records:
        per_cat[r["category"]] = per_cat.get(r["category"], 0) + 1
    manifest = {
        "signature": sig, "created_at": now_iso(), "hf_repo_id": d.hf_repo_id, "hf_revision": d.hf_revision,
        "annotation_file": d.annotation_file, "annotation_sha256": ann_sha, "archive_file": d.archive_file,
        "archive_sha256": archive_sha, "archive_sha256_checked": d.archive_sha256 is not None,
        "caption_source": d.caption_source, "n_records": len(records), "per_category": per_cat,
        "n_masks": sum(r["mask_relpath"] is not None for r in records), "records_sha256": sha256_file(records_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return records, manifest


def _load_cached(out_dir: Path, sig: str) -> tuple[list[dict], dict]:
    """Reuse a cache directory after re-verifying the records file and every image hash."""
    manifest = json.loads((out_dir / "data_manifest.json").read_text(encoding="utf-8"))
    if manifest["signature"] != sig:
        raise ValueError(f"cache {out_dir} has signature {manifest['signature']}, expected {sig}")
    records_path = out_dir / "records.jsonl"
    if sha256_file(records_path) != manifest["records_sha256"]:
        raise ValueError(f"{records_path} changed since it was written")
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line]
    for r in records:
        if sha256_file(out_dir / r["image_relpath"]) != r["image_sha256"]:
            raise ValueError(f"cached image {r['image_relpath']} does not match its SHA256")
        if r["mask_relpath"] is not None and sha256_file(out_dir / r["mask_relpath"]) != r["mask_sha256"]:
            raise ValueError(f"cached mask {r['mask_relpath']} does not match its SHA256")
    if len(records) != manifest["n_records"]:
        raise AssertionError(f"cache holds {len(records)} records, manifest says {manifest['n_records']}")
    return records, manifest


def dataset_dir(cfg: Cfg, cache_root: str | Path) -> Path:
    """Cache folder of this config's data slice: ``<cache_root>/<subset>_<data signature>``."""
    return Path(cache_root) / f"{cfg.data.subset}_{data_signature(cfg)}"


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)  # copyfile avoids Drive FUSE copystat/utime errors
    os.replace(tmp, dst)


def _ensure_file(dst: Path, expected_sha: str | None, source_fn: Callable[[], Path], label: str) -> Path:
    """Return ``dst`` if present with matching SHA256; otherwise fetch via ``source_fn`` and copy atomically."""
    if dst.exists() and (expected_sha is None or sha256_file(dst) == expected_sha):
        return dst
    src = source_fn()
    actual = sha256_file(src)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"{label} SHA256 {actual} != config {expected_sha}")
    if src.resolve() != dst.resolve():
        _copy_atomic(src, dst)
    return dst


def sync_mirror(cfg: Cfg, mirror_dir: str | Path, fetch: Fetch) -> Path:
    """Keep a 2-file mirror (annotation json + subset zip) on persistent storage (e.g. Google Drive).

    Each file is verified against the config SHA256 and written atomically, avoiding thousands of small
    extracted PNGs on Drive FUSE.
    """
    d = cfg.data
    root = Path(mirror_dir)
    root.mkdir(parents=True, exist_ok=True)
    _ensure_file(root / d.annotation_file, d.annotation_sha256, lambda: fetch(d.annotation_file), d.annotation_file)
    _ensure_file(root / d.archive_file, d.archive_sha256, lambda: fetch(d.archive_file), d.archive_file)
    return root


def mirror_fetcher(mirror_dir: str | Path, stage_dir: str | Path | None = None,
                   expected_hashes: dict[str, str | None] | None = None) -> Fetch:
    """Serve files from ``mirror_dir``, optionally staging each file sequentially to local ``stage_dir`` first."""
    src_root = Path(mirror_dir)
    stage_root = Path(stage_dir) if stage_dir is not None else None
    hashes = expected_hashes or {}

    def fetch(filename: str) -> Path:
        src = src_root / filename
        if not src.exists():
            raise FileNotFoundError(f"{filename} not found in mirror {src_root}")
        if stage_root is None:
            return src
        return _ensure_file(stage_root / filename, hashes.get(filename), lambda: src, filename)

    return fetch


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--overlay", action="append", default=[], help="same overlays as the runs (e.g. quick_subset)")
    ap.add_argument("--cache-dir", required=True, help="extracted dataset cache root (local SSD recommended)")
    ap.add_argument("--mirror-dir", default=None,
                    help="persistent 2-file mirror folder (e.g. Google Drive); avoids storing extracted PNGs on Drive")
    ap.add_argument("--hf-cache-dir", default=None, help="huggingface_hub download cache (local disk)")
    ap.add_argument("--log-file", default=None, help="optional path (e.g. on Drive) to record progress and errors")
    args = ap.parse_args(argv)

    log_file = args.log_file or (str(Path(args.mirror_dir).parent / "logs" / "download_mmad.log")
                                 if args.mirror_dir else None)

    def _log(msg: str) -> None:
        print(msg, flush=True)
        if log_file:
            p = Path(log_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
                fh.flush()

    try:
        cfg, _ = load_config_with_overlays(args.config, args.overlay)
        out = dataset_dir(cfg, args.cache_dir)
        local_hit = (out / "records.jsonl").exists() and (out / "data_manifest.json").exists()
        hf = hf_fetcher(cfg.data.hf_repo_id, cfg.data.hf_revision, args.hf_cache_dir)
        if args.mirror_dir and not local_hit:
            _log(f"[download_mmad] syncing 2-file mirror {args.mirror_dir} ...")
            sync_mirror(cfg, args.mirror_dir, hf)
            stage_dir = Path(args.hf_cache_dir) / "mirror" if args.hf_cache_dir else None
            hashes = {cfg.data.annotation_file: cfg.data.annotation_sha256,
                      cfg.data.archive_file: cfg.data.archive_sha256}
            _log(f"[download_mmad] staging from mirror to {stage_dir or args.mirror_dir} and extracting to {out} ...")
            fetch = mirror_fetcher(args.mirror_dir, stage_dir=stage_dir, expected_hashes=hashes)
        else:
            fetch = hf
        records, manifest = prepare_dataset(cfg, args.cache_dir, fetch)
        _log(json.dumps({"dataset_dir": str(out), "local_cache_hit": local_hit,
                         "mirror_dir": args.mirror_dir, "n_records": len(records),
                         "per_category": manifest["per_category"]}, indent=2))
    except BaseException:
        import traceback

        _log(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
