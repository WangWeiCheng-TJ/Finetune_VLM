"""Synthetic MMAD-shaped fixture (Dummy Fixture of the design brief).

Writes ``mmad.json``, ``DS-MVTec.zip`` (PNG images + per-image ``.txt`` captions + ``captions.xlsx``
+ ground-truth masks) with the same key layout as the real ``jiang-cc/MMAD`` release, so the
downloader, the split guard and the whole pipeline can run offline on CPU. Defects are drawn where
the caption says they are: a bright line for ``scratch`` and a dark disk for ``hole``, placed in one
of four image quadrants; the mask marks exactly the drawn pixels.

``mmad.json`` is byte-deterministic for given arguments (its SHA256 is pinned in
``configs/overlays/toy_tiny.yaml``); the zip uses a fixed timestamp, but PNG/XLSX bytes may differ
between Pillow/openpyxl versions, so the toy overlay leaves ``data.archive_sha256`` null.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.utils.manifest import sha256_file

LABELS = ("good", "scratch", "hole")
QUADRANTS = {"top left": (0, 0), "top right": (0, 1), "bottom left": (1, 0), "bottom right": (1, 1)}
ZIP_DATE = (2024, 1, 1, 0, 0, 0)


def _draw(rng: np.random.Generator, size: int, tint: int, defect: str,
          quadrant: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (RGB uint8 [size, size, 3], defect mask bool [size, size])."""
    img = np.full((size, size, 3), 120, dtype=np.int16)
    img[..., tint % 3] += 40
    img += rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    mask = np.zeros((size, size), dtype=bool)
    half = size // 2
    r0, c0 = quadrant[0] * half, quadrant[1] * half
    if defect == "scratch":
        for t in range(half - 4):
            mask[r0 + 2 + t, c0 + 2 + t] = True
            mask[r0 + 2 + t, min(c0 + 3 + t, size - 1)] = True
        img[mask] = 250
    elif defect == "hole":
        yy, xx = np.mgrid[:size, :size]
        cy, cx = r0 + half // 2, c0 + half // 2
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= (half // 4) ** 2
        img[mask] = 15
    return np.clip(img, 0, 255).astype(np.uint8), mask


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def make_toy_mmad(root: str | Path, categories: tuple[str, ...] = ("widget", "gadget"), n_per_label: int = 6,
                  image_size: int = 56, seed: int = 0) -> dict:
    """Create the fixture under ``root``. Returns paths and the annotation SHA256."""
    import pandas as pd

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    annotation, members, caption_rows = {}, {}, []
    quadrant_names = list(QUADRANTS)
    for ci, cat in enumerate(categories):
        for defect in LABELS:
            for i in range(n_per_label):
                qname = quadrant_names[(i + ci) % 4]
                arr, mask = _draw(rng, image_size, ci, defect, QUADRANTS[qname])
                key = f"DS-MVTec/{cat}/image/{defect}/{i:03d}.png"
                members[key] = _png(arr)
                mask_path = None
                if defect == "good":
                    long_caption = f"A {cat} with a uniform surface. No defect is visible."
                else:
                    shape = "thin bright line" if defect == "scratch" else "round dark hole"
                    long_caption = f"A {cat} with a {defect} defect at the {qname}, shaped like a {shape}."
                    caption_rows.append({"Path": f"{cat}/{defect}/{i:03d}.png",
                                         "object description": f"A {cat} on a gray background.",
                                         "defect description": f"The {qname} has a {defect}, a {shape}."})
                    mask_path = f"rbg_mask/{defect}/{i:03d}_rbg_mask.png"
                    members[f"DS-MVTec/{cat}/{mask_path}"] = _png(mask.astype(np.uint8) * 255)
                members[key[:-4] + ".txt"] = (" " + long_caption).encode("utf-8")
                conv = [{"Question": "Is there any defect in the object?",
                         "Answer": "B" if defect == "good" else "A",
                         "Options": {"A": "Yes.", "B": "No."}, "type": "Anomaly Detection", "annotation": True}]
                if defect != "good":
                    options = {"A": "Scratch.", "B": "Hole.", "C": "Stain.", "D": "Crack."}
                    conv.append({"Question": "There is a defect in the object. What is the type of the defect?",
                                 "Answer": "A" if defect == "scratch" else "B", "Options": options,
                                 "type": "Defect Classification", "annotation": True})
                    loc_opts = {"A": "Top left.", "B": "Top right.", "C": "Bottom left.", "D": "Bottom right."}
                    conv.append({"Question": "There is a defect in the object. Where is the defect?",
                                 "Answer": "ABCD"[quadrant_names.index(qname)], "Options": loc_opts,
                                 "type": "Defect Localization", "annotation": True})
                annotation[key] = {"image_path": f"image/{defect}/{i:03d}.png", "conversation": conv,
                                   "mask_path": mask_path, "similar_templates": [], "random_templates": []}
    xlsx = io.BytesIO()
    pd.DataFrame(caption_rows).to_excel(xlsx, index=False)
    members["DS-MVTec/captions.xlsx"] = xlsx.getvalue()

    ann_path = root / "mmad.json"
    ann_path.write_bytes(json.dumps(annotation, indent=1).encode("utf-8"))  # bytes: LF on every OS, so the hash is portable
    zip_path = root / "DS-MVTec.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(members):
            zf.writestr(zipfile.ZipInfo(name, date_time=ZIP_DATE), members[name])
    return {"annotation": ann_path, "archive": zip_path, "annotation_sha256": sha256_file(ann_path),
            "n_images": len(annotation)}


def toy_fetcher(paths: dict):
    """Fetch function serving the fixture files (stands in for ``hf_hub_download``)."""
    table = {"mmad.json": Path(paths["annotation"]), "DS-MVTec.zip": Path(paths["archive"])}

    def fetch(filename: str) -> Path:
        return table[filename]

    return fetch
