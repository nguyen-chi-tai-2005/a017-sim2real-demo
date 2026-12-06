"""Ground-Truth Schema Alignment & Split Filtering Adapter for Evaluation (Lead 1).

Reconciles TV3's `TV3_delivery` COCO packages with the repository's canonical
0..9 BDD100K 10-class evaluation protocol without mutating TV3's original files:
  1. Category ID alignment: maps 1-indexed `categories` (1..10) -> canonical 0..9 IDs by class name.
  2. `Van` mapping policy:
     - `"car"` (canonical `configs/taxonomy_bdd100k.yaml`: Van -> car [2])
     - `"truck"` (TV3 provisional mapping: Van -> truck [3], for sensitivity comparison)
  3. Tiny-box policy (`min_box_side_px`):
     - `4.0` (canonical `configs/taxonomy_bdd100k.yaml`, filters 1-3px rendering artifacts)
     - `0.0` (unfiltered sensitivity check keeping all 468 raw boxes)
  4. Split filtering (`all`, `train`, `val`, `test`) preserving images with 0 GT annotations.
"""

from __future__ import annotations

import copy
from typing import Any

from src.data.prepare_datasets import build_coco_categories
from src.data.taxonomy import UNIFIED_CLASSES, passes_min_size_rule

NAME_TO_CANONICAL_ID: dict[str, int] = {name.lower(): cid for cid, name in UNIFIED_CLASSES.items()}


def normalize_coco_gt(
    raw_coco: dict[str, Any],
    van_policy: str = "car",
    min_box_side_px: float = 4.0,
    split: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a canonicalized 0..9 BDD100K COCO GT dictionary and normalization audit stats."""
    if van_policy not in {"car", "truck"}:
        raise ValueError(f"van_policy must be 'car' or 'truck', got {van_policy!r}")

    src_cat_id_to_canonical: dict[int, int] = {}
    for c in raw_coco.get("categories", []):
        cname = str(c["name"]).strip().lower()
        if cname in NAME_TO_CANONICAL_ID:
            src_cat_id_to_canonical[int(c["id"])] = NAME_TO_CANONICAL_ID[cname]

    is_one_indexed = sorted(c["id"] for c in raw_coco.get("categories", [])) == list(range(1, 11))

    all_images = copy.deepcopy(raw_coco.get("images", []))
    if split and split.lower() != "all":
        target_split = split.lower()
        images = [im for im in all_images if str(im.get("split", "")).lower() == target_split]
    else:
        images = all_images

    kept_img_ids = {int(im["id"]) for im in images}
    images_with_anns: set[int] = set()

    normalized_anns: list[dict[str, Any]] = []
    remapped_van_count = 0
    filtered_tiny_count = 0
    raw_split_ann_count = 0

    for ann in raw_coco.get("annotations", []):
        img_id = int(ann["image_id"])
        if img_id not in kept_img_ids:
            continue
        raw_split_ann_count += 1

        bbox = [float(v) for v in ann["bbox"]]
        if min_box_side_px > 0.0 and not passes_min_size_rule(bbox, min_side_px=min_box_side_px):
            filtered_tiny_count += 1
            continue

        raw_cid = int(ann["category_id"])
        canonical_cid = src_cat_id_to_canonical.get(raw_cid, raw_cid)

        src_lbl = str(ann.get("source_label", "")).strip()
        if src_lbl == "Van":
            target_van_cid = 2 if van_policy == "car" else 3
            if canonical_cid != target_van_cid:
                remapped_van_count += 1
            canonical_cid = target_van_cid

        new_ann = copy.deepcopy(ann)
        new_ann["category_id"] = canonical_cid
        normalized_anns.append(new_ann)
        images_with_anns.add(img_id)

    zero_gt_image_ids = sorted(kept_img_ids - images_with_anns)

    norm_coco = {
        "info": copy.deepcopy(raw_coco.get("info", {})),
        "categories": build_coco_categories(),
        "images": images,
        "annotations": normalized_anns,
    }
    norm_stats = {
        "split_filter": split or "all",
        "detected_1_indexed_categories": is_one_indexed,
        "van_policy": van_policy,
        "min_box_side_px": min_box_side_px,
        "num_images_kept": len(images),
        "zero_gt_image_ids_kept": zero_gt_image_ids,
        "raw_annotations_in_split": raw_split_ann_count,
        "remapped_van_annotations": remapped_van_count,
        "filtered_sub_min_side_annotations": filtered_tiny_count,
        "final_annotations_evaluated": len(normalized_anns),
    }
    return norm_coco, norm_stats
