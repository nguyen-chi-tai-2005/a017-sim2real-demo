"""Geometric & Semantic Consistency Gate for Stylized Synthetic Labels (Lead 1).

Audits (and optionally exports a filtered copy of) synthetic ground-truth annotations
whose underlying object disappeared or warped heavily during style transfer.
Note per evaluation protocol: always report preservation statistics separately;
never silently drop corrupted GT from the primary mAP denominator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.taxonomy import UNIFIED_CLASSES, compute_box_iou_xywh
from src.evaluation.gt_normalization import normalize_coco_gt


def filter_corrupted_gt_annotations(
    coco_gt: dict[str, Any],
    stylized_verif_preds: list[dict[str, Any]],
    min_consistency_iou: float = 0.50,
    require_same_class: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit GT annotations on stylized images that remain geometrically consistent.

    Args:
        coco_gt: Original simulator COCO Ground Truth dictionary.
        stylized_verif_preds: Detector predictions extracted from the stylized image.
        min_consistency_iou: Minimum IoU required to confirm the object was not erased/warped.
        require_same_class: If True, also require predicted category_id to match GT category_id.
    """
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for p in stylized_verif_preds:
        preds_by_img.setdefault(int(p["image_id"]), []).append(p)

    kept_anns: list[dict[str, Any]] = []
    dropped_anns: list[dict[str, Any]] = []
    per_class_counts: dict[str, dict[str, Any]] = {
        cname: {"total_gt": 0, "preserved_gt": 0, "corrupted_gt": 0, "preservation_rate_pct": "N/A"}
        for cname in UNIFIED_CLASSES.values()
    }

    for ann in coco_gt.get("annotations", []):
        cid = int(ann["category_id"])
        cname = UNIFIED_CLASSES.get(cid, str(cid))
        if cname in per_class_counts:
            per_class_counts[cname]["total_gt"] += 1

        img_preds = preds_by_img.get(int(ann["image_id"]), [])
        if require_same_class:
            candidates = [p for p in img_preds if int(p["category_id"]) == cid]
        else:
            candidates = img_preds

        best_iou = max(
            (compute_box_iou_xywh(ann["bbox"], p["bbox"]) for p in candidates),
            default=0.0,
        )
        if best_iou >= min_consistency_iou:
            kept_anns.append(ann)
            if cname in per_class_counts:
                per_class_counts[cname]["preserved_gt"] += 1
        else:
            dropped_anns.append(ann)
            if cname in per_class_counts:
                per_class_counts[cname]["corrupted_gt"] += 1

    for cname, cstats in per_class_counts.items():
        tot = int(cstats["total_gt"])
        if tot > 0:
            cstats["preservation_rate_pct"] = round(int(cstats["preserved_gt"]) / tot * 100.0, 2)

    total = len(coco_gt.get("annotations", []))
    preservation_rate = (len(kept_anns) / total * 100.0) if total > 0 else 100.0
    filtered_coco = {**coco_gt, "annotations": kept_anns}
    stats: dict[str, Any] = {
        "min_consistency_iou": min_consistency_iou,
        "require_same_class": require_same_class,
        "total_sim_gt": total,
        "kept_sim_gt": len(kept_anns),
        "dropped_hallucinated_gt": len(dropped_anns),
        "label_preservation_rate_pct": round(preservation_rate, 2),
        "per_class": per_class_counts,
    }
    return filtered_coco, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit label preservation after style transfer.")
    parser.add_argument("--gt", required=True, help="Original Sim COCO GT JSON.")
    parser.add_argument("--pred-after", required=True, help="Predictions JSON on stylized images.")
    parser.add_argument("--iou-thr", type=float, default=0.50)
    parser.add_argument("--same-class", action="store_true", help="Require class match in addition to Box IoU.")
    parser.add_argument("--out-stats", default="outputs/metrics/consistency_audit.json")
    parser.add_argument("--out-filtered-gt", default=None, help="Optional path to save filtered COCO GT.")
    args = parser.parse_args()

    with open(args.gt, "r", encoding="utf-8") as f:
        raw_coco_gt = json.load(f)
    coco_gt, gt_norm_stats = normalize_coco_gt(raw_coco_gt, van_policy="car", min_box_side_px=4.0)
    with open(args.pred_after, "r", encoding="utf-8") as f:
        preds_after = json.load(f)

    filtered_coco, stats = filter_corrupted_gt_annotations(
        coco_gt,
        preds_after,
        min_consistency_iou=args.iou_thr,
        require_same_class=args.same_class,
    )
    stats["gt_normalization"] = gt_norm_stats

    out_stats = Path(args.out_stats)
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    with open(out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    if args.out_filtered_gt:
        out_gt = Path(args.out_filtered_gt)
        out_gt.parent.mkdir(parents=True, exist_ok=True)
        with open(out_gt, "w", encoding="utf-8") as f:
            json.dump(filtered_coco, f, indent=2, ensure_ascii=False)

    print(
        f"Label Preservation Rate (@IoU>={args.iou_thr:.2f}): "
        f"{stats['label_preservation_rate_pct']:.2f}% "
        f"({stats['kept_sim_gt']}/{stats['total_sim_gt']} GT boxes preserved) -> {out_stats}"
    )


if __name__ == "__main__":
    main()
