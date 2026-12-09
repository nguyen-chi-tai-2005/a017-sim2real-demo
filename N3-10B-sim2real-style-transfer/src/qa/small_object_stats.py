"""Thống kê FN/FP vật thể nhỏ (<32x32 px, chuẩn COCO) trước/sau style transfer (TV5)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.evaluation.gt_normalization import normalize_coco_gt
from src.qa.visualize_comparison import _group, match_tp_fp_fn

SMALL_AREA = 32 * 32


def _area(b: dict) -> float:
    return float(b["bbox"][2]) * float(b["bbox"][3])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred-before", required=True)
    ap.add_argument("--pred-after", required=True)
    ap.add_argument("--out-csv", default="outputs/metrics/small_object_errors.csv")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--iou", type=float, default=0.50)
    a = ap.parse_args()

    gt, _ = normalize_coco_gt(json.loads(Path(a.gt).read_text(encoding="utf-8")))
    pb = _group(json.loads(Path(a.pred_before).read_text(encoding="utf-8")), a.conf)
    pa = _group(json.loads(Path(a.pred_after).read_text(encoding="utf-8")), a.conf)

    gt_by_img: dict[int, list] = {}
    for ann in gt["annotations"]:
        gt_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    rows = []
    for im in gt["images"]:
        iid = int(im["id"])
        gts = gt_by_img.get(iid, [])
        row = {"image": Path(im["file_name"]).name, "gt_small": sum(_area(g) < SMALL_AREA for g in gts)}
        for tag, preds in (("before", pb), ("after", pa)):
            _tp, fp, fn = match_tp_fp_fn(gts, preds.get(iid, []), a.iou)
            row[f"{tag}_fn_small"] = sum(_area(g) < SMALL_AREA for g in fn)
            row[f"{tag}_fn_total"] = len(fn)
            row[f"{tag}_fp_small"] = sum(_area(p) < SMALL_AREA for p in fp)
        row["delta_fn_small"] = row["after_fn_small"] - row["before_fn_small"]
        rows.append(row)

    rows.sort(key=lambda r: -r["delta_fn_small"])
    out = Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def tot(key: str) -> int:
        return sum(int(r[key]) for r in rows)
    print(f"GT nhỏ: {tot('gt_small')}")
    print(f"FN nhỏ trước: {tot('before_fn_small')} -> sau: {tot('after_fn_small')}")
    print(f"FP nhỏ trước: {tot('before_fp_small')} -> sau: {tot('after_fp_small')}")
    print("Top 5 ảnh tăng FN nhỏ nhiều nhất:")
    for r in rows[:5]:
        print(f"  {r['image']}: {r['before_fn_small']} -> {r['after_fn_small']} ({r['delta_fn_small']:+d})")
    print(f"CSV -> {out}")


if __name__ == "__main__":
    main()