"""Lightweight QA matching, shared by offline UI and batch visualization."""


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_tp_fp_fn(gts, preds, iou_thr=0.5):
    """Greedy per-class matching by descending score. Boxes are COCO xywh."""
    preds = sorted(preds, key=lambda p: -float(p.get("score", 1.0)))
    used = set()
    tp, fp = [], []
    for pred in preds:
        best, index = 0.0, -1
        for i, gt in enumerate(gts):
            if i in used or int(gt["category_id"]) != int(pred["category_id"]):
                continue
            overlap = _iou(pred["bbox"], gt["bbox"])
            if overlap > best:
                best, index = overlap, i
        if index >= 0 and best >= iou_thr:
            used.add(index)
            tp.append(pred)
        else:
            fp.append(pred)
    return tp, fp, [gt for i, gt in enumerate(gts) if i not in used]
