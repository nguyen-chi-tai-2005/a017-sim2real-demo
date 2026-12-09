"""Official Evaluation Engine for Sim2Real Pre-label Quality (Lead 1).

Computes on standardized 10-class BDD100K 2D BBox schema:
  1. mAP@50, mAP@[50:95], AP_small, AP_medium, AP_large (with None/"N/A" when 0 GT in range)
  2. Full 10-class breakdown (num_gt, num_preds, AP50, AP@[50:95]; "N/A" when num_gt == 0)
  3. ΔmAP (After Style Transfer minus Before Style Transfer)
  4. Pre-label Retention Rate (Precision) & Retained Recall at fixed confidence/IoU thresholds,
     with explicit numerators & denominators
  5. Experiment metadata & checkpoint consistency verification
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.data.taxonomy import UNIFIED_CLASSES, compute_box_iou_xywh
from src.evaluation.gt_normalization import normalize_coco_gt


def load_evaluation_config(config_path: str | Path | None = "configs/experiment.yaml") -> dict[str, Any]:
    """Load evaluation defaults from experiment.yaml if present."""
    if not config_path:
        return {}
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        return {}
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f) or {}
    return dict(full_cfg.get("evaluation") or {})


def _match_predictions_per_class(
    gt_anns: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    iou_thr: float,
    area_range: tuple[float, float] = (0.0, float("inf")),
) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy confidence-sorted 1-to-1 matching for a single category."""
    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    num_valid_gt = 0
    for g in gt_anns:
        area = float(g.get("area", g["bbox"][2] * g["bbox"][3]))
        in_range = area_range[0] <= area < area_range[1]
        gt_by_img.setdefault(int(g["image_id"]), []).append(
            {**g, "_matched": False, "_ignore": not in_range}
        )
        if in_range:
            num_valid_gt += 1

    preds_sorted = sorted(preds, key=lambda x: float(x.get("score", 1.0)), reverse=True)
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, p in enumerate(preds_sorted):
        img_gts = gt_by_img.get(int(p["image_id"]), [])
        best_iou = 0.0
        best_gt: dict[str, Any] | None = None
        for g in img_gts:
            if g["_matched"]:
                continue
            iou = compute_box_iou_xywh(p["bbox"], g["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt = g

        if best_gt is not None and best_iou >= iou_thr:
            if not best_gt["_ignore"]:
                best_gt["_matched"] = True
                tp[idx] = 1.0
            else:
                best_gt["_matched"] = True  # Ignored area range: neither TP nor FP
        else:
            p_area = float(p["bbox"][2] * p["bbox"][3])
            if area_range[0] <= p_area < area_range[1]:
                fp[idx] = 1.0

    return tp, fp, num_valid_gt


def _compute_ap_101pt(tp: np.ndarray, fp: np.ndarray, num_gt: int) -> float | None:
    if num_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(num_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Make precision monotonically non-increasing from right to left
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls, recall_thresholds, side="left")
    sampled_prec = np.array([precisions[i] if i < len(precisions) else 0.0 for i in inds])
    return float(np.mean(sampled_prec))


def _fmt_metric(val: float | str | None) -> str:
    if val is None or val == "N/A":
        return "N/A"
    return f"{float(val):.2f}"


def _compute_delta(after_val: float | str | None, before_val: float | str | None) -> float | str:
    if after_val is None or before_val is None or after_val == "N/A" or before_val == "N/A":
        return "N/A"
    return round(float(after_val) - float(before_val), 2)


def evaluate_predictions(
    coco_gt: dict[str, Any],
    predictions: list[dict[str, Any]],
    retention_conf_thr: float = 0.40,
    retention_iou_thrs: tuple[float, ...] = (0.50, 0.75),
    detector_missing_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate COCO 2D BBox predictions against Ground Truth across all 10 BDD100K classes."""
    gt_images = coco_gt.get("images", [])
    valid_img_ids = {int(img["id"]) for img in gt_images}
    gt_anns = [g for g in coco_gt.get("annotations", []) if int(g["image_id"]) in valid_img_ids]
    valid_preds = [p for p in predictions if int(p["image_id"]) in valid_img_ids]

    iou_grid = np.round(np.arange(0.50, 0.96, 0.05), 2)
    area_ranges = {
        "all": (0.0, float("inf")),
        "small": (0.0, 32.0**2),
        "medium": (32.0**2, 96.0**2),
        "large": (96.0**2, float("inf")),
    }

    gt_by_cat: dict[int, list[dict[str, Any]]] = {}
    for g in gt_anns:
        gt_by_cat.setdefault(int(g["category_id"]), []).append(g)

    pred_by_cat: dict[int, list[dict[str, Any]]] = {}
    for p in valid_preds:
        pred_by_cat.setdefault(int(p["category_id"]), []).append(p)

    # Count GT per size bucket for transparent reporting
    area_gt_counts: dict[str, int] = {"small": 0, "medium": 0, "large": 0}
    for g in gt_anns:
        area = float(g.get("area", g["bbox"][2] * g["bbox"][3]))
        for a_name in ("small", "medium", "large"):
            lo, hi = area_ranges[a_name]
            if lo <= area < hi:
                area_gt_counts[a_name] += 1

    ap50_per_cat_active: dict[str, float] = {}
    ap50_per_cat_supported: dict[str, float] = {}
    per_class_full: dict[str, dict[str, Any]] = {}
    ap50_95_list: list[float] = []
    ap50_95_supported_list: list[float] = []
    area_ap_lists: dict[str, list[float]] = {"small": [], "medium": [], "large": []}
    missing_in_detector = detector_missing_classes or set()

    active_classes: list[str] = []
    missing_gt_classes: list[str] = []

    for cid, cname in UNIFIED_CLASSES.items():
        c_gts = gt_by_cat.get(cid, [])
        c_preds = pred_by_cat.get(cid, [])
        n_gt_cls = len(c_gts)
        n_pred_cls = len(c_preds)

        if n_gt_cls == 0:
            missing_gt_classes.append(cname)
            per_class_full[cname] = {
                "category_id": cid,
                "num_gt": 0,
                "num_preds": n_pred_cls,
                "AP50": "N/A",
                "AP50_95": "N/A",
            }
            continue

        active_classes.append(cname)
        cat_iou_aps: list[float] = []
        cls_ap50 = 0.0
        for iou_t in iou_grid:
            tp, fp, n_gt = _match_predictions_per_class(c_gts, c_preds, float(iou_t))
            ap = _compute_ap_101pt(tp, fp, n_gt)
            if ap is not None:
                cat_iou_aps.append(ap)
                if np.isclose(iou_t, 0.50):
                    cls_ap50 = round(ap * 100.0, 2)
                    ap50_per_cat_active[cname] = cls_ap50

        cls_ap50_95 = round(float(np.mean(cat_iou_aps)) * 100.0, 2) if cat_iou_aps else 0.0
        if cat_iou_aps:
            mean_cls_ap = float(np.mean(cat_iou_aps))
            ap50_95_list.append(mean_cls_ap)
            if cname not in missing_in_detector:
                ap50_95_supported_list.append(mean_cls_ap)
                ap50_per_cat_supported[cname] = cls_ap50

        per_class_full[cname] = {
            "category_id": cid,
            "num_gt": n_gt_cls,
            "num_preds": n_pred_cls,
            "AP50": cls_ap50,
            "AP50_95": cls_ap50_95,
        }

        for a_name in ("small", "medium", "large"):
            a_aps: list[float] = []
            for iou_t in iou_grid:
                tp, fp, n_gt = _match_predictions_per_class(
                    c_gts, c_preds, float(iou_t), area_range=area_ranges[a_name]
                )
                ap = _compute_ap_101pt(tp, fp, n_gt)
                if ap is not None:
                    a_aps.append(ap)
            if a_aps:
                area_ap_lists[a_name].append(float(np.mean(a_aps)))

    # Compute Pre-label Retention Rate (Precision) & Retained GT Recall at fixed thresholds.
    # Restrict predictions to annotated GT classes (`active_cat_ids`) so unannotated VKITTI2
    # categories (e.g., traffic lights/signs visible in RGB but absent from bbox.txt) are not
    # falsely penalized as FP; also record all-10-class raw count for transparency.
    active_cat_ids = set(gt_by_cat.keys())
    filtered_preds_all = [
        p for p in valid_preds if float(p.get("score", 1.0)) >= retention_conf_thr
    ]
    filtered_preds = [
        p for p in filtered_preds_all if int(p["category_id"]) in active_cat_ids
    ]
    retention_stats: dict[str, dict[str, Any]] = {}
    total_preds_conf = len(filtered_preds)
    total_preds_conf_all10 = len(filtered_preds_all)
    unannotated_class_preds_conf = total_preds_conf_all10 - total_preds_conf
    total_gt = len(gt_anns)

    f_pred_by_cat: dict[int, list[dict[str, Any]]] = {}
    for p in filtered_preds:
        f_pred_by_cat.setdefault(int(p["category_id"]), []).append(p)

    for r_iou in retention_iou_thrs:
        kept_tp = 0
        for cid in active_cat_ids:
            tp, _, _ = _match_predictions_per_class(
                gt_by_cat.get(cid, []), f_pred_by_cat.get(cid, []), float(r_iou)
            )
            kept_tp += int(np.sum(tp))

        fp_above_conf = max(0, total_preds_conf - kept_tp)
        missed_gt = max(0, total_gt - kept_tp)
        retain_rate = (kept_tp / total_preds_conf * 100.0) if total_preds_conf > 0 else 0.0
        retained_recall = (kept_tp / total_gt * 100.0) if total_gt > 0 else 0.0
        key = f"iou_{round(r_iou * 100)}"
        retention_stats[key] = {
            "conf_threshold": retention_conf_thr,
            "iou_threshold": float(r_iou),
            "retained_count": kept_tp,
            "false_positive_above_conf": fp_above_conf,
            "missed_gt_count": missed_gt,
            "total_prelabels_above_conf": total_preds_conf,
            "total_prelabels_above_conf_all10": total_preds_conf_all10,
            "unannotated_class_preds_above_conf": unannotated_class_preds_conf,
            "total_gt": total_gt,
            "precision_pct": round(retain_rate, 2),
            "retention_rate_pct": round(retain_rate, 2),
            "recall_pct": round(retained_recall, 2),
            "retained_gt_recall_pct": round(retained_recall, 2),
        }

    map50: float | str = (
        round(float(np.mean(list(ap50_per_cat_active.values()))), 2)
        if ap50_per_cat_active
        else ("N/A" if total_gt == 0 else 0.0)
    )
    map50_95: float | str = (
        round(float(np.mean(ap50_95_list) * 100.0), 2)
        if ap50_95_list
        else ("N/A" if total_gt == 0 else 0.0)
    )

    map50_supported: float | str = (
        round(float(np.mean(list(ap50_per_cat_supported.values()))), 2)
        if ap50_per_cat_supported
        else ("N/A" if total_gt == 0 else 0.0)
    )
    map50_95_supported: float | str = (
        round(float(np.mean(ap50_95_supported_list) * 100.0), 2)
        if ap50_95_supported_list
        else ("N/A" if total_gt == 0 else 0.0)
    )

    area_metrics: dict[str, float | str] = {}
    for a_name in ("small", "medium", "large"):
        if area_gt_counts[a_name] == 0:
            area_metrics[f"AP_{a_name}"] = "N/A"
        elif area_ap_lists[a_name]:
            area_metrics[f"AP_{a_name}"] = round(
                float(np.mean(area_ap_lists[a_name]) * 100.0), 2
            )
        else:
            area_metrics[f"AP_{a_name}"] = 0.0

    return {
        "num_images": len(gt_images),
        "num_gt": total_gt,
        "num_predictions_total": len(valid_preds),
        "num_predictions_above_conf": total_preds_conf,
        "active_gt_classes": active_classes,
        "missing_gt_classes": missing_gt_classes,
        "gt_counts_by_area": area_gt_counts,
        "mAP_50": map50,
        "mAP_50_95": map50_95,
        "mAP_50_detector_supported": map50_supported,
        "mAP_50_95_detector_supported": map50_95_supported,
        "detector_excluded_gt_classes": sorted(set(active_classes) & missing_in_detector),
        "AP_small": area_metrics["AP_small"],
        "AP_medium": area_metrics["AP_medium"],
        "AP_large": area_metrics["AP_large"],
        "per_class_AP50": ap50_per_cat_active,
        "per_class_10_bdd100k": per_class_full,
        "retention": retention_stats,
    }


def _extract_missing_detector_classes(
    meta_before: dict[str, Any] | None,
    meta_after: dict[str, Any] | None,
) -> set[str]:
    missing: set[str] = set()
    for meta in (meta_before, meta_after):
        if isinstance(meta, dict):
            cov = meta.get("class_coverage") or {}
            for cname in cov.get("missing_classes") or []:
                missing.add(str(cname))
    return missing


def extract_fid_summary(
    fid_payload: dict[str, Any] | None,
    after_method_hint: str | None = None,
) -> dict[str, Any] | None:
    """Extract Clean-FID Before/After summary from `measure_fid.py` JSON output."""
    if not fid_payload or not isinstance(fid_payload.get("results"), list):
        return None
    rows = [r for r in fid_payload["results"] if isinstance(r.get("FID"), (int, float))]
    if not rows:
        return None

    orig_row = next((r for r in rows if r.get("Method") == "Original Synthetic"), rows[0])
    cand_rows = [r for r in rows if r is not orig_row]
    if not cand_rows:
        return None

    chosen = None
    if after_method_hint:
        hint_l = after_method_hint.lower()
        chosen = next(
            (r for r in cand_rows if str(r.get("Method", "")).lower() in hint_l),
            None,
        )
    if chosen is None:
        chosen = min(cand_rows, key=lambda r: float(r["FID"]))

    fid_before = round(float(orig_row["FID"]), 2)
    fid_after = round(float(chosen["FID"]), 2)
    return {
        "before_method": orig_row.get("Method", "Original Synthetic"),
        "after_method": chosen.get("Method"),
        "fid_before": fid_before,
        "fid_after": fid_after,
        "delta_fid": round(fid_after - fid_before, 2),
        "image_counts": fid_payload.get("image_counts"),
        "exploratory": bool(fid_payload.get("exploratory", False)),
    }


def compare_before_after(
    coco_gt: dict[str, Any],
    preds_before: list[dict[str, Any]],
    preds_after: list[dict[str, Any]],
    retention_conf_thr: float = 0.40,
    retention_iou_thrs: tuple[float, ...] = (0.50, 0.75),
    metadata: dict[str, Any] | None = None,
    detector_missing_classes: set[str] | None = None,
    fid_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inferred_missing = detector_missing_classes
    if inferred_missing is None and metadata is not None:
        inferred_missing = _extract_missing_detector_classes(
            metadata.get("prelabeler_before_meta"),
            metadata.get("prelabeler_after_meta"),
        )

    before = evaluate_predictions(
        coco_gt,
        preds_before,
        retention_conf_thr=retention_conf_thr,
        retention_iou_thrs=retention_iou_thrs,
        detector_missing_classes=inferred_missing,
    )
    after = evaluate_predictions(
        coco_gt,
        preds_after,
        retention_conf_thr=retention_conf_thr,
        retention_iou_thrs=retention_iou_thrs,
        detector_missing_classes=inferred_missing,
    )

    per_class_delta: dict[str, dict[str, Any]] = {}
    for cname in UNIFIED_CLASSES.values():
        b_cls = before["per_class_10_bdd100k"][cname]
        a_cls = after["per_class_10_bdd100k"][cname]
        per_class_delta[cname] = {
            "num_gt": b_cls["num_gt"],
            "delta_AP50": _compute_delta(a_cls["AP50"], b_cls["AP50"]),
            "delta_AP50_95": _compute_delta(a_cls["AP50_95"], b_cls["AP50_95"]),
        }

    delta: dict[str, Any] = {
        "delta_mAP_50": _compute_delta(after["mAP_50"], before["mAP_50"]),
        "delta_mAP_50_95": _compute_delta(after["mAP_50_95"], before["mAP_50_95"]),
        "delta_mAP_50_detector_supported": _compute_delta(
            after["mAP_50_detector_supported"], before["mAP_50_detector_supported"]
        ),
        "delta_mAP_50_95_detector_supported": _compute_delta(
            after["mAP_50_95_detector_supported"], before["mAP_50_95_detector_supported"]
        ),
        "delta_AP_small": _compute_delta(after["AP_small"], before["AP_small"]),
        "delta_AP_medium": _compute_delta(after["AP_medium"], before["AP_medium"]),
        "delta_AP_large": _compute_delta(after["AP_large"], before["AP_large"]),
        "per_class": per_class_delta,
    }
    if "iou_50" in before["retention"] and "iou_50" in after["retention"]:
        delta["delta_retention_rate_iou50_pct"] = round(
            after["retention"]["iou_50"]["retention_rate_pct"]
            - before["retention"]["iou_50"]["retention_rate_pct"],
            2,
        )
        delta["delta_retained_recall_iou50_pct"] = round(
            after["retention"]["iou_50"]["retained_gt_recall_pct"]
            - before["retention"]["iou_50"]["retained_gt_recall_pct"],
            2,
        )

    out: dict[str, Any] = {"before": before, "after": after, "delta": delta}
    if fid_summary is not None:
        out["domain_gap_fid"] = fid_summary
    if metadata is not None:
        out["metadata"] = metadata
    return out


def _fmt_delta(val: float | str | None) -> str:
    if val is None or val == "N/A":
        return "N/A"
    return f"{float(val):+.2f}"


def format_markdown_summary(report: dict[str, Any], method_name: str = "Style Transfer") -> str:
    b, a, d = report["before"], report["after"], report["delta"]
    r_b = b["retention"]["iou_50"]
    r_a = a["retention"]["iou_50"]
    conf_thr = r_b.get("conf_threshold", 0.40)
    protocol = (report.get("metadata") or {}).get("protocol", "luong1_fixed_detector")
    col_before = (
        "Before (Sim-Trained on Real BDD100K)"
        if protocol == "luong2_real_target"
        else "Before (Sim Raw)"
    )
    col_after = (
        "After (Stylized-Trained on Real BDD100K)"
        if protocol == "luong2_real_target"
        else "After (Stylized)"
    )

    lines = [
        f"### Pre-label Evaluation Summary ({method_name})",
        "",
        f"- **Evaluation protocol:** `{protocol}`",
        (
            f"- **Dataset scope:** {b['num_images']} images, {b['num_gt']} GT boxes "
            f"({len(b['active_gt_classes'])}/10 active BDD100K classes; "
            f"0-GT classes marked `N/A`: {', '.join(b['missing_gt_classes']) or 'none'})"
        ),
        f"- **Retention operating point:** `conf >= {conf_thr:.2f}`, greedy 1-to-1 class-matched Box IoU",
        "",
        f"| Metric | {col_before} | {col_after} | Delta (After - Before) |",
        "| :--- | ---: | ---: | ---: |",
        f"| **mAP@[50:95] (%) [Primary]** | {_fmt_metric(b['mAP_50_95'])} | {_fmt_metric(a['mAP_50_95'])} | **{_fmt_delta(d['delta_mAP_50_95'])}** |",
        f"| **mAP@50 (%)** | {_fmt_metric(b['mAP_50'])} | {_fmt_metric(a['mAP_50'])} | **{_fmt_delta(d['delta_mAP_50'])}** |",
        f"| **AP_small (<32² px, n={b['gt_counts_by_area']['small']})** | {_fmt_metric(b['AP_small'])} | {_fmt_metric(a['AP_small'])} | **{_fmt_delta(d['delta_AP_small'])}** |",
        f"| **AP_medium (32²–96² px, n={b['gt_counts_by_area']['medium']})** | {_fmt_metric(b['AP_medium'])} | {_fmt_metric(a['AP_medium'])} | **{_fmt_delta(d['delta_AP_medium'])}** |",
        f"| **AP_large (>=96² px, n={b['gt_counts_by_area']['large']})** | {_fmt_metric(b['AP_large'])} | {_fmt_metric(a['AP_large'])} | **{_fmt_delta(d['delta_AP_large'])}** |",
        (
            f"| **Retention / Precision @IoU>=0.5 (%)** | "
            f"{r_b['retention_rate_pct']:.2f} ({r_b['retained_count']}/{r_b['total_prelabels_above_conf']}) | "
            f"{r_a['retention_rate_pct']:.2f} ({r_a['retained_count']}/{r_a['total_prelabels_above_conf']}) | "
            f"**{_fmt_delta(d.get('delta_retention_rate_iou50_pct'))}** |"
        ),
        (
            f"| **Retained GT Recall @IoU>=0.5 (%)** | "
            f"{r_b['retained_gt_recall_pct']:.2f} ({r_b['retained_count']}/{r_b['total_gt']}) | "
            f"{r_a['retained_gt_recall_pct']:.2f} ({r_a['retained_count']}/{r_a['total_gt']}) | "
            f"**{_fmt_delta(d.get('delta_retained_recall_iou50_pct'))}** |"
        ),
    ]
    if b.get("detector_excluded_gt_classes"):
        excl = ", ".join(b["detector_excluded_gt_classes"])
        lines.append(
            f"| **mAP@[50:95] Supported-Only (excl. {excl}) (%)** | "
            f"{_fmt_metric(b['mAP_50_95_detector_supported'])} | "
            f"{_fmt_metric(a['mAP_50_95_detector_supported'])} | "
            f"**{_fmt_delta(d['delta_mAP_50_95_detector_supported'])}** |"
        )
    fid_info = report.get("domain_gap_fid")
    if isinstance(fid_info, dict):
        lines.append(
            f"| **Clean-FID vs Real BDD100K (lower is better)** | "
            f"{_fmt_metric(fid_info.get('fid_before'))} | "
            f"{_fmt_metric(fid_info.get('fid_after'))} | "
            f"**{_fmt_delta(fid_info.get('delta_fid'))}** |"
        )

    lines.extend(
        [
            "",
            "#### Per-Class Breakdown (10 BDD100K Classes)",
            "",
            "| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |",
            "|---:|:---|---:|:---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cid, cname in UNIFIED_CLASSES.items():
        bc = b["per_class_10_bdd100k"][cname]
        ac = a["per_class_10_bdd100k"][cname]
        dc = d["per_class"][cname]
        lines.append(
            f"| {cid} | `{cname}` | {bc['num_gt']} | {bc['num_preds']} -> {ac['num_preds']} | "
            f"{_fmt_metric(bc['AP50'])} | {_fmt_metric(ac['AP50'])} | "
            f"{_fmt_metric(bc['AP50_95'])} | {_fmt_metric(ac['AP50_95'])} | "
            f"{_fmt_delta(dc['delta_AP50_95'])} |"
        )

    return "\n".join(lines)


def _load_sidecar_meta(pred_path: str | Path) -> dict[str, Any] | None:
    p = Path(pred_path)
    meta_file = p.with_name(f"{p.stem}.meta.json")
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def verify_comparison_integrity(
    meta_before: dict[str, Any] | None,
    meta_after: dict[str, Any] | None,
    protocol: str = "luong1_fixed_detector",
) -> list[str]:
    """Verify experimental invariants between Before and After runs.

    - `luong1_fixed_detector`: Same detector checkpoint & thresholds on Raw Sim vs Stylized Sim.
    - `luong2_real_target`: Different Sim-trained checkpoints evaluated on the exact same
      Real BDD100K target image set & inference thresholds.
    """
    warnings: list[str] = []
    if not meta_before or not meta_after:
        return warnings

    if protocol == "luong2_real_target":
        for key in (
            "image_dir",
            "coco_gt_path",
            "num_processed_images",
            "is_bdd10_weights",
            "confidence_threshold",
            "nms_iou_threshold",
        ):
            if meta_before.get(key) != meta_after.get(key):
                warnings.append(
                    f"Luồng 2 target mismatch in `{key}`: before={meta_before.get(key)!r} vs after={meta_after.get(key)!r}"
                )
        if (
            meta_before.get("detector_weights_sha256") is not None
            and meta_before.get("detector_weights_sha256") == meta_after.get("detector_weights_sha256")
        ):
            warnings.append(
                "Luồng 2 expects two distinct downstream checkpoints (Sim-raw vs Sim-stylized), "
                "but both sidecars have identical `detector_weights_sha256`."
            )
        return warnings

    for key in (
        "detector_weights",
        "detector_weights_sha256",
        "is_bdd10_weights",
        "infer_coco_rider",
        "confidence_threshold",
        "nms_iou_threshold",
    ):
        if key in {"detector_weights_sha256", "infer_coco_rider"} and (
            meta_before.get(key) is None or meta_after.get(key) is None
        ):
            continue
        if meta_before.get(key) != meta_after.get(key):
            warnings.append(
                f"Mismatch in pre-labeler `{key}`: before={meta_before.get(key)!r} vs after={meta_after.get(key)!r}"
            )
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ΔmAP and Pre-label Retention Rate.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    parser.add_argument("--gt", required=True, help="Path to Ground Truth BDD100K-aligned COCO JSON.")
    parser.add_argument("--pred-before", required=True, help="Predictions JSON before style transfer.")
    parser.add_argument("--pred-after", required=True, help="Predictions JSON after style transfer.")
    parser.add_argument("--method-name", default="Style Transfer")
    parser.add_argument("--conf-thr", type=float, default=None, help="Retention confidence threshold (overrides YAML).")
    parser.add_argument("--manifest", default=None, help="Optional split manifest path used for this run.")
    parser.add_argument(
        "--split",
        choices=["all", "train", "val", "test"],
        default="all",
        help="Evaluate on all images or a specific scene split from TV3 COCO GT.",
    )
    parser.add_argument(
        "--van-policy",
        choices=["car", "truck"],
        default="car",
        help="Map VKITTI2 Van to 'car' (canonical taxonomy_bdd100k.yaml) or 'truck' (TV3 provisional).",
    )
    parser.add_argument(
        "--min-box-side",
        type=float,
        default=4.0,
        help="Minimum GT bbox side in pixels (canonical 4.0px from taxonomy_bdd100k.yaml; set 0 to disable).",
    )
    parser.add_argument(
        "--protocol",
        choices=["luong1_fixed_detector", "luong2_real_target"],
        default=None,
        help="Evaluation protocol: fixed pre-labeler on Sim (Luồng 1) or Sim2Real detectors on Real BDD100K (Luồng 2).",
    )
    parser.add_argument(
        "--fid-json",
        default=None,
        help="Optional Clean-FID JSON output from `src.style_transfer.measure_fid` to merge into summary.",
    )
    parser.add_argument("--out-json", default="outputs/metrics/eval_summary.json")
    parser.add_argument("--out-md", default=None, help="Optional Markdown summary output path.")
    args = parser.parse_args()

    eval_cfg = load_evaluation_config(args.config)
    protocol = args.protocol or str(eval_cfg.get("protocol", "luong1_fixed_detector"))
    conf_thr = float(
        args.conf_thr
        if args.conf_thr is not None
        else eval_cfg.get("retention_conf_threshold", 0.40)
    )
    iou_thrs_raw = eval_cfg.get("retention_iou_thresholds", [0.50, 0.75])
    iou_thrs = tuple(float(x) for x in iou_thrs_raw)

    with open(args.gt, "r", encoding="utf-8") as f:
        raw_coco_gt = json.load(f)
    coco_gt, gt_norm_stats = normalize_coco_gt(
        raw_coco_gt,
        van_policy=args.van_policy,
        min_box_side_px=args.min_box_side,
        split=args.split,
    )
    with open(args.pred_before, "r", encoding="utf-8") as f:
        preds_before = json.load(f)
    with open(args.pred_after, "r", encoding="utf-8") as f:
        preds_after = json.load(f)

    fid_summary = None
    if args.fid_json:
        with open(args.fid_json, "r", encoding="utf-8") as f:
            fid_summary = extract_fid_summary(json.load(f), after_method_hint=args.method_name)

    meta_before = _load_sidecar_meta(args.pred_before)
    meta_after = _load_sidecar_meta(args.pred_after)
    integrity_warnings = verify_comparison_integrity(meta_before, meta_after, protocol=protocol)

    metadata = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "method_name": args.method_name,
        "config_path": args.config,
        "gt_path": args.gt,
        "gt_normalization": gt_norm_stats,
        "manifest_path": args.manifest,
        "pred_before_path": args.pred_before,
        "pred_after_path": args.pred_after,
        "fid_json_path": args.fid_json,
        "retention_conf_threshold": conf_thr,
        "retention_iou_thresholds": list(iou_thrs),
        "prelabeler_before_meta": meta_before,
        "prelabeler_after_meta": meta_after,
        "integrity_warnings": integrity_warnings,
    }

    report = compare_before_after(
        coco_gt,
        preds_before,
        preds_after,
        retention_conf_thr=conf_thr,
        retention_iou_thrs=iou_thrs,
        metadata=metadata,
        fid_summary=fid_summary,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_summary = format_markdown_summary(report, method_name=args.method_name)
    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_summary + "\n")

    if integrity_warnings:
        for w in integrity_warnings:
            print(f"[WARNING] {w}")
    print(md_summary)
    print(f"\nSaved full JSON metrics -> {out_path}")


if __name__ == "__main__":
    main()
