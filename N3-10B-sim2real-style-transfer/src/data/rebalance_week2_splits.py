"""Create a leakage-free balanced train/val/test split for Week 2 core Sim data (VKITTI2 + SHIFT).

Fixes the split skew in `sim_week2_bdd10.json` where all 80 SHIFT images were placed in `val`
(leaving `train` and `test` with only 2/10 classes: car and truck), while excluding partial-label
sources (`carla`, `urbansyn`) from the clean mAP benchmark.

Splits strictly by scene / video_id (0 frame leakage):
- VKITTI2 (180 imgs): preserves original scene splits (train=108, val=36, test=36).
- SHIFT (80 imgs, 5 video_ids x 16 frames):
    - train: eba5-a5bd, 9590-c27a, 5f10-cded (48 imgs -> 6 classes)
    - val:   67a8-fc7d (16 imgs -> 5 classes)
    - test:  7fa4-4737 (16 imgs -> 6 classes)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

SHIFT_SPLIT_BY_VIDEO: dict[str, str] = {
    "eba5-a5bd": "train",
    "9590-c27a": "train",
    "5f10-cded": "train",
    "67a8-fc7d": "val",
    "7fa4-4737": "test",
}


def build_balanced_core_coco(
    src_coco_path: Path,
    out_coco_path: Path,
    include_sources: set[str] | None = None,
) -> dict:
    include_sources = include_sources or {"vkitti2", "shift"}
    data = json.loads(src_coco_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}

    kept_images = []
    kept_ids = set()
    img_split: dict[int, str] = {}

    for im in data.get("images", []):
        src = im.get("source_dataset") or im.get("source")
        if src not in include_sources:
            continue
        new_im = dict(im)
        if src == "shift":
            vid = new_im.get("video_id")
            if vid not in SHIFT_SPLIT_BY_VIDEO:
                raise ValueError(f"Unexpected SHIFT video_id: {vid}")
            new_im["split"] = SHIFT_SPLIT_BY_VIDEO[vid]
        kept_images.append(new_im)
        kept_ids.add(new_im["id"])
        img_split[new_im["id"]] = new_im["split"]

    kept_anns = [a for a in data.get("annotations", []) if a["image_id"] in kept_ids]

    out_data = {
        "info": {
            **(data.get("info") or {}),
            "description": "Week 2 balanced core Sim dataset (VKITTI2 + SHIFT, scene/video-disjoint splits)",
            "rebalanced_from": str(src_coco_path),
            "shift_split_by_video": SHIFT_SPLIT_BY_VIDEO,
            "excluded_partial_label_sources": ["carla", "urbansyn"],
        },
        "licenses": data.get("licenses", []),
        "categories": data.get("categories", []),
        "images": kept_images,
        "annotations": kept_anns,
    }

    out_coco_path.parent.mkdir(parents=True, exist_ok=True)
    out_coco_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary stats
    split_imgs = Counter(img_split.values())
    split_cls: dict[str, Counter] = defaultdict(Counter)
    for a in kept_anns:
        split_cls[img_split[a["image_id"]]][cats[a["category_id"]]] += 1

    return {
        "out_path": str(out_coco_path),
        "total_images": len(kept_images),
        "total_annotations": len(kept_anns),
        "images_per_split": dict(split_imgs),
        "classes_per_split": {sp: dict(split_cls[sp]) for sp in ("train", "val", "test")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced leakage-free Week 2 core COCO split.")
    parser.add_argument(
        "--src",
        default="data/processed/sim_week2_merged/sim_week2_bdd10.json",
        help="Input merged COCO JSON.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/sim_week2_merged/sim_week2_balanced_core_bdd10.json",
        help="Output balanced core COCO JSON.",
    )
    args = parser.parse_args()
    summary = build_balanced_core_coco(Path(args.src), Path(args.out))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
