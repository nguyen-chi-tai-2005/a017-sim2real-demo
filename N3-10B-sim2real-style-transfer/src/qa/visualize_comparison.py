"""3-column TP/FP/FN QA comparison (TV5).

[Sim + GT] | [Sim + Pre-label: TP/FP/FN] | [Stylized + Pre-label: TP/FP/FN]
Colors: TP green, FP red, FN yellow (thin).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.data.taxonomy import UNIFIED_CLASSES
from src.evaluation.gt_normalization import normalize_coco_gt
from src.prelabeling.run_prelabeler import load_output_manifest, resolve_image_path

GREEN, RED, YELLOW, BLUE = (50, 200, 80), (230, 50, 50), (255, 210, 0), (60, 160, 255)


def _xyxy(b: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return x, y, x + w, y + h


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def match_tp_fp_fn(gts, preds, iou_thr=0.5):
    """Greedy per-class matching by descending score. Boxes are COCO xywh."""
    preds = sorted(preds, key=lambda p: -float(p.get("score", 1.0)))
    used: set[int] = set()
    tp, fp = [], []
    for p in preds:
        best, bi = 0.0, -1
        for i, g in enumerate(gts):
            if i in used or int(g["category_id"]) != int(p["category_id"]):
                continue
            v = _iou(p["bbox"], g["bbox"])
            if v > best:
                best, bi = v, i
        if bi >= 0 and best >= iou_thr:
            used.add(bi)
            tp.append(p)
        else:
            fp.append(p)
    fn = [g for i, g in enumerate(gts) if i not in used]
    return tp, fp, fn


def _rect(img, bbox, color, thick, label=None):
    x, y, w, h = [round(v) for v in bbox]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
    if label:
        cv2.putText(img, label, (x, max(14, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def _title(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(img, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def _legend(img, tp, fp, fn):
    s = f"TP={len(tp)} (green)  FP={len(fp)} (red)  FN={len(fn)} (yellow)"
    h = img.shape[0]
    cv2.rectangle(img, (0, h - 24), (img.shape[1], h), (20, 20, 20), -1)
    cv2.putText(img, s, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _name(cid: int) -> str:
    return UNIFIED_CLASSES.get(cid, str(cid))


def draw_gt_panel(rgb, gts, title):
    c = rgb.copy()
    for g in gts:
        _rect(c, g["bbox"], BLUE, 2, _name(int(g["category_id"])))
    _title(c, title)
    return c


def draw_match_panel(rgb, gts, preds, title, iou_thr):
    tp, fp, fn = match_tp_fp_fn(gts, preds, iou_thr)
    c = rgb.copy()
    for g in fn:
        _rect(c, g["bbox"], YELLOW, 1)
    for p in fp:
        _rect(c, p["bbox"], RED, 2, f"{_name(int(p['category_id']))} {p.get('score', 0):.2f}")
    for p in tp:
        _rect(c, p["bbox"], GREEN, 2, f"{_name(int(p['category_id']))} {p.get('score', 0):.2f}")
    _title(c, title)
    _legend(c, tp, fp, fn)
    return c


def _group(preds, thr):
    out: dict[int, list] = {}
    for p in preds:
        if float(p.get("score", 1.0)) >= thr:
            out.setdefault(int(p["image_id"]), []).append(p)
    return out


def render_comparison_panels(
    sim_dir,
    stylized_dir,
    coco_gt_path,
    pred_before_path,
    pred_after_path,
    out_dir,
    max_samples: int | None = 20,
    conf_thr: float = 0.40,
    iou_thr: float = 0.50,
    van_policy: str = "car",
    min_box_side: float = 4.0,
    split: str = "all",
    audit_csv_path: str | Path | None = None,
) -> int:
    raw = json.loads(Path(coco_gt_path).read_text(encoding="utf-8"))
    gt, _stats = normalize_coco_gt(
        raw, van_policy=van_policy, min_box_side_px=min_box_side, split=split
    )
    p_before = _group(json.loads(Path(pred_before_path).read_text(encoding="utf-8")), conf_thr)
    p_after = _group(json.loads(Path(pred_after_path).read_text(encoding="utf-8")), conf_thr)

    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in gt["annotations"]:
        gt_by_img.setdefault(int(a["image_id"]), []).append(a)

    sim_manifest = load_output_manifest(sim_dir)
    sty_manifest = load_output_manifest(stylized_dir)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    audit_rows: list[dict[str, Any]] = []
    for im in gt["images"]:
        if max_samples is not None and n >= max_samples:
            break
        iid = int(im["id"])
        fname = str(im["file_name"])
        base = Path(fname).name
        sp = resolve_image_path(sim_dir, fname, sim_manifest, iid)
        tp_ = resolve_image_path(stylized_dir, fname, sty_manifest, iid)
        if sp is None or tp_ is None:
            continue
        sim = np.asarray(Image.open(sp).convert("RGB"))
        sty = np.asarray(Image.open(tp_).convert("RGB"))
        if sty.shape != sim.shape:
            sty = cv2.resize(sty, (sim.shape[1], sim.shape[0]))
        gts = gt_by_img.get(iid, [])
        pb_img = p_before.get(iid, [])
        pa_img = p_after.get(iid, [])
        tp_b, fp_b, fn_b = match_tp_fp_fn(gts, pb_img, iou_thr)
        tp_a, fp_a, fn_a = match_tp_fp_fn(gts, pa_img, iou_thr)
        grid = np.concatenate(
            [
                draw_gt_panel(sim, gts, "1. Sim + GT"),
                draw_match_panel(sim, gts, pb_img, "2. Sim + Pre-label", iou_thr),
                draw_match_panel(sty, gts, pa_img, "3. Stylized + Pre-label", iou_thr),
            ],
            axis=1,
        )
        panel_name = f"compare_{Path(base).stem}.jpg"
        Image.fromarray(grid).save(out / panel_name, quality=92)
        n += 1
        audit_rows.append(
            {
                "image_id": iid,
                "file_name": base,
                "split": im.get("split", split),
                "gt_count": len(gts),
                "tp_before": len(tp_b),
                "fp_before": len(fp_b),
                "fn_before": len(fn_b),
                "tp_after": len(tp_a),
                "fp_after": len(fp_a),
                "fn_after": len(fn_a),
                "panel_file": panel_name,
                "human_retained_before": "",
                "human_retained_after": "",
                "cvat_notes": "",
            }
        )

    csv_target = Path(audit_csv_path) if audit_csv_path is not None else out / "cvat_audit_sheet.csv"
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "file_name",
        "split",
        "gt_count",
        "tp_before",
        "fp_before",
        "fn_before",
        "tp_after",
        "fp_after",
        "fn_after",
        "panel_file",
        "human_retained_before",
        "human_retained_after",
        "cvat_notes",
    ]
    with open(csv_target, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_rows)

    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 3-column TP/FP/FN QA grids.")
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--stylized-dir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred-before", required=True)
    ap.add_argument("--pred-after", required=True)
    ap.add_argument("--out-dir", default="outputs/qa_vis")
    ap.add_argument("--max-samples", type=int, default=40)
    ap.add_argument("--conf", "--conf-thr", dest="conf", type=float, default=0.40)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    ap.add_argument("--van-policy", choices=["car", "truck"], default="car")
    ap.add_argument("--min-box-side", type=float, default=4.0)
    ap.add_argument("--audit-csv", default=None)
    a = ap.parse_args()
    n = render_comparison_panels(
        a.sim_dir,
        a.stylized_dir,
        a.gt,
        a.pred_before,
        a.pred_after,
        a.out_dir,
        max_samples=a.max_samples if a.max_samples > 0 else None,
        conf_thr=a.conf,
        iou_thr=a.iou,
        van_policy=a.van_policy,
        min_box_side=a.min_box_side,
        split=a.split,
        audit_csv_path=a.audit_csv,
    )
    print(f"Rendered {n} comparison grids -> {a.out_dir}")


if __name__ == "__main__":
    main()