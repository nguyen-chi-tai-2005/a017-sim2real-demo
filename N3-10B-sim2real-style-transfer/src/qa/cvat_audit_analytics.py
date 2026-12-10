"""TV5 Week 2 Multi-Method Small-Object QA & CVAT Audit Sheet Analytics.

Compares TP/FP/FN and small-object (<32x32 px) errors across multiple style transfer
methods (`Raw Sim`, `FDA beta=0.005/0.01/0.03`, `SD1.5 ControlNet s=0.40`), classifies
rescue vs degradation cases, builds a stratified 40-image CVAT audit sheet, and computes
Human-in-the-loop vs Auto Retention analytics when CVAT review columns are filled.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.evaluation.gt_normalization import normalize_coco_gt
from src.qa.matching import match_tp_fp_fn

SMALL_AREA_PX = 32 * 32


def _area(box: dict[str, Any]) -> float:
    return float(box["bbox"][2]) * float(box["bbox"][3])


def _group_active_preds(
    preds: list[dict[str, Any]],
    active_classes: set[int],
    conf_thr: float,
) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for p in preds:
        if float(p.get("score", 0.0)) >= conf_thr and int(p["category_id"]) in active_classes:
            grouped.setdefault(int(p["image_id"]), []).append(p)
    return grouped


def _retention_pct(tp: int, fp: int) -> float | None:
    denom = tp + fp
    if denom == 0:
        return None
    return round(100.0 * tp / denom, 2)


def analyze_methods_and_build_cvat_sheet(
    gt_path: str | Path,
    pred_raw_path: str | Path,
    method_preds: dict[str, str | Path],
    out_csv: str | Path,
    out_summary_json: str | Path,
    conf_thr: float = 0.40,
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    """Compare methods per image on small/total objects and export stratified CVAT audit CSV."""
    raw_gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    gt, _ = normalize_coco_gt(raw_gt, van_policy="car", min_box_side_px=4.0, split="all")
    active_classes = {int(a["category_id"]) for a in gt["annotations"]}

    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in gt["annotations"]:
        gt_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    raw_preds = _group_active_preds(
        json.loads(Path(pred_raw_path).read_text(encoding="utf-8")), active_classes, conf_thr
    )
    loaded_methods = {
        name: _group_active_preds(
            json.loads(Path(path).read_text(encoding="utf-8")), active_classes, conf_thr
        )
        for name, path in method_preds.items()
    }

    rows: list[dict[str, Any]] = []
    totals: dict[str, dict[str, int]] = {
        "raw": {"tp": 0, "fp": 0, "fn": 0, "fn_small": 0, "fp_small": 0},
        **{
            m: {"tp": 0, "fp": 0, "fn": 0, "fn_small": 0, "fp_small": 0, "rescue_imgs": 0, "degraded_imgs": 0}
            for m in loaded_methods
        },
    }
    gt_small_total = 0
    gt_total = 0

    for im in gt["images"]:
        iid = int(im["id"])
        gts = gt_by_img.get(iid, [])
        n_small = sum(_area(g) < SMALL_AREA_PX for g in gts)
        gt_small_total += n_small
        gt_total += len(gts)

        tp_r, fp_r, fn_r = match_tp_fp_fn(gts, raw_preds.get(iid, []), iou_thr)
        fn_small_r = sum(_area(g) < SMALL_AREA_PX for g in fn_r)
        fp_small_r = sum(_area(p) < SMALL_AREA_PX for p in fp_r)
        totals["raw"]["tp"] += len(tp_r)
        totals["raw"]["fp"] += len(fp_r)
        totals["raw"]["fn"] += len(fn_r)
        totals["raw"]["fn_small"] += fn_small_r
        totals["raw"]["fp_small"] += fp_small_r

        row: dict[str, Any] = {
            "image_id": iid,
            "file_name": Path(im["file_name"]).name,
            "split": im.get("split", "all"),
            "gt_total": len(gts),
            "gt_small": n_small,
            "tp_raw": len(tp_r),
            "fp_raw": len(fp_r),
            "fn_raw": len(fn_r),
            "fn_small_raw": fn_small_r,
            "auto_ret_raw_pct": _retention_pct(len(tp_r), len(fp_r)) or "",
        }

        for m, mpreds in loaded_methods.items():
            tp_m, fp_m, fn_m = match_tp_fp_fn(gts, mpreds.get(iid, []), iou_thr)
            fn_small_m = sum(_area(g) < SMALL_AREA_PX for g in fn_m)
            fp_small_m = sum(_area(p) < SMALL_AREA_PX for p in fp_m)
            delta_tp = len(tp_m) - len(tp_r)
            delta_fn_small = fn_small_m - fn_small_r

            totals[m]["tp"] += len(tp_m)
            totals[m]["fp"] += len(fp_m)
            totals[m]["fn"] += len(fn_m)
            totals[m]["fn_small"] += fn_small_m
            totals[m]["fp_small"] += fp_small_m
            if delta_tp > 0 or delta_fn_small < 0:
                totals[m]["rescue_imgs"] += 1
            elif delta_tp < 0 or delta_fn_small > 0:
                totals[m]["degraded_imgs"] += 1

            row[f"tp_{m}"] = len(tp_m)
            row[f"fp_{m}"] = len(fp_m)
            row[f"fn_{m}"] = len(fn_m)
            row[f"delta_fn_small_{m}"] = delta_fn_small
            row[f"auto_ret_{m}_pct"] = _retention_pct(len(tp_m), len(fp_m)) or ""

        # Assign CVAT review priority & case label
        fda_delta = int(row.get("delta_fn_small_fda_001", 0))
        cn_delta = int(row.get("delta_fn_small_controlnet", 0))
        if fda_delta < 0:
            case_cat = "FDA_small_rescue"
            priority = "P1_high"
        elif cn_delta > 0 or n_small >= 8:
            case_cat = "CN_small_degradation" if cn_delta > 0 else "High_density_small"
            priority = "P1_high"
        elif n_small >= 3:
            case_cat = "Moderate_small_objects"
            priority = "P2_medium"
        else:
            case_cat = "Low_small_density"
            priority = "P3_low"

        row["case_category"] = case_cat
        row["cvat_priority"] = priority
        row["human_keep_boxes"] = ""
        row["human_adjust_boxes"] = ""
        row["human_delete_boxes"] = ""
        row["human_add_boxes"] = ""
        row["human_retention_pct"] = ""
        row["cvat_reviewer_notes"] = ""
        rows.append(row)

    # Sort by priority then small GT count descending
    prio_rank = {"P1_high": 0, "P2_medium": 1, "P3_low": 2}
    rows.sort(key=lambda r: (prio_rank[r["cvat_priority"]], -int(r["gt_small"]), int(r["image_id"])))

    out_csv_p = Path(out_csv)
    out_csv_p.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "gt_path": str(gt_path),
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
        "num_images": len(rows),
        "gt_total": gt_total,
        "gt_small_total": gt_small_total,
        "priority_counts": {
            p: sum(1 for r in rows if r["cvat_priority"] == p) for p in ("P1_high", "P2_medium", "P3_low")
        },
        "methods": {
            m: {
                **stats,
                "auto_retention_pct": _retention_pct(stats["tp"], stats["fp"]),
                "small_fn_rate_pct": round(100.0 * stats["fn_small"] / gt_small_total, 2)
                if gt_small_total > 0
                else 0.0,
            }
            for m, stats in totals.items()
        },
        "top_rescue_cases": [
            {
                "file_name": r["file_name"],
                "split": r["split"],
                "gt_small": r["gt_small"],
                "tp_raw": r["tp_raw"],
                "tp_fda_001": r.get("tp_fda_001"),
                "tp_controlnet": r.get("tp_controlnet"),
            }
            for r in rows
            if r["case_category"] == "FDA_small_rescue"
        ][:5],
        "top_degradation_cases": [
            {
                "file_name": r["file_name"],
                "split": r["split"],
                "gt_small": r["gt_small"],
                "fn_small_raw": r["fn_small_raw"],
                "delta_fn_small_controlnet": r.get("delta_fn_small_controlnet"),
                "delta_fn_small_fda_001": r.get("delta_fn_small_fda_001"),
            }
            for r in rows
            if r["case_category"] == "CN_small_degradation"
        ][:5],
    }
    out_json_p = Path(out_summary_json)
    out_json_p.parent.mkdir(parents=True, exist_ok=True)
    out_json_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def compute_human_cvat_summary(audit_csv_path: str | Path) -> dict[str, Any]:
    """Summarize completed human CVAT review rows (Keep/Adjust/Delete/Add -> Human Retention %)."""
    path = Path(audit_csv_path)
    reviewed = 0
    keep = adjust = delete = add = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("human_keep_boxes", "")).strip() == "":
                continue
            reviewed += 1
            keep += int(row["human_keep_boxes"])
            adjust += int(row.get("human_adjust_boxes") or 0)
            delete += int(row.get("human_delete_boxes") or 0)
            add += int(row.get("human_add_boxes") or 0)
    total_prelabels = keep + adjust + delete
    return {
        "reviewed_images": reviewed,
        "keep_boxes": keep,
        "adjust_boxes": adjust,
        "delete_boxes": delete,
        "add_boxes": add,
        "human_strict_retention_pct": round(100.0 * keep / total_prelabels, 2)
        if total_prelabels > 0
        else None,
        "human_usable_retention_pct": round(100.0 * (keep + adjust) / total_prelabels, 2)
        if total_prelabels > 0
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TV5 Week 2 Multi-Method Small-Object QA & CVAT Audit Sheet generator."
    )
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred-raw", required=True)
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Method prediction pair `name=path/to/pred.json` (repeatable).",
    )
    parser.add_argument("--out-csv", default="outputs/metrics/cvat_audit_sheet.csv")
    parser.add_argument("--out-json", default="outputs/metrics/tv5_week2_qa_summary.json")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    method_map: dict[str, str] = {}
    for item in args.method:
        if "=" not in item:
            raise SystemExit(f"Expected name=path for --method, got: {item}")
        k, v = item.split("=", 1)
        method_map[k.strip()] = v.strip()

    summary = analyze_methods_and_build_cvat_sheet(
        gt_path=args.gt,
        pred_raw_path=args.pred_raw,
        method_preds=method_map,
        out_csv=args.out_csv,
        out_summary_json=args.out_json,
        conf_thr=args.conf,
        iou_thr=args.iou,
    )
    print(
        f"TV5 QA Audit complete: {summary['num_images']} imgs, {summary['gt_small_total']} small GT -> "
        f"{args.out_csv} & {args.out_json}"
    )


if __name__ == "__main__":
    main()
