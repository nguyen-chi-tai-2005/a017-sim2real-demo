"""3-column TP/FP/FN QA comparison (TV5).

[Sim + GT] | [Sim + Pre-label: TP/FP/FN] | [Stylized + Pre-label: TP/FP/FN]
Colors: TP green, FP red, FN yellow (thin).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.data.taxonomy import UNIFIED_CLASSES
from src.evaluation.gt_normalization import normalize_coco_gt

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
    x, y, w, h = [int(round(v)) for v in bbox]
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
    sim_dir, stylized_dir, coco_gt_path, pred_before_path, pred_after_path, out_dir,
    max_samples=20, conf_thr=0.40, iou_thr=0.50, van_policy="car", min_box_side=4.0,
) -> int:
    raw = json.loads(Path(coco_gt_path).read_text(encoding="utf-8"))
    gt, _stats = normalize_coco_gt(raw, van_policy=van_policy, min_box_side_px=min_box_side)
    p_before = _group(json.loads(Path(pred_before_path).read_text(encoding="utf-8")), conf_thr)
    p_after = _group(json.loads(Path(pred_after_path).read_text(encoding="utf-8")), conf_thr)

    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in gt["annotations"]:
        gt_by_img.setdefault(int(a["image_id"]), []).append(a)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for im in gt["images"]:
        if n >= max_samples:
            break
        base = Path(im["file_name"]).name  # basename: 'images/x.jpg' -> 'x.jpg'
        sp, tp_ = Path(sim_dir) / base, Path(stylized_dir) / base
        if not (sp.exists() and tp_.exists()):
            continue
        sim = np.asarray(Image.open(sp).convert("RGB"))
        sty = np.asarray(Image.open(tp_).convert("RGB"))
        if sty.shape != sim.shape:
            sty = cv2.resize(sty, (sim.shape[1], sim.shape[0]))
        iid = int(im["id"])
        gts = gt_by_img.get(iid, [])
        grid = np.concatenate([
            draw_gt_panel(sim, gts, "1. Sim + GT"),
            draw_match_panel(sim, gts, p_before.get(iid, []), "2. Sim + Pre-label", iou_thr),
            draw_match_panel(sty, gts, p_after.get(iid, []), "3. Stylized + Pre-label", iou_thr),
        ], axis=1)
        Image.fromarray(grid).save(out / f"compare_{Path(base).stem}.jpg", quality=92)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 3-column TP/FP/FN QA grids.")
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--stylized-dir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred-before", required=True)
    ap.add_argument("--pred-after", required=True)
    ap.add_argument("--out-dir", default="outputs/qa_vis")
    ap.add_argument("--max-samples", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--iou", type=float, default=0.50)
    a = ap.parse_args()
    n = render_comparison_panels(
        a.sim_dir, a.stylized_dir, a.gt, a.pred_before, a.pred_after, a.out_dir,
        max_samples=a.max_samples, conf_thr=a.conf, iou_thr=a.iou,
    )
    print(f"Rendered {n} comparison grids -> {a.out_dir}")


if __name__ == "__main__":
    main()