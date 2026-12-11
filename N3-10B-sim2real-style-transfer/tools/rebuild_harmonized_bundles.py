"""Rebuild klein_harmonized.png for the TEST 8 / VAL 8 bundles with the current (smooth-colour)
Klein-First pipeline, re-run the YOLOv8m paired detector diagnostic and redraw comparisons.

Klein candidates are reused unchanged (no new generation). Previous harmonized files are backed up
to ``_pre_smooth/`` first. Detector scores are not realism/hallucination scores.
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/demo_uploads"
os.environ["YOLO_CONFIG_DIR"] = str(BASE / "val8_harmonized/yolo_settings")
sys.path.insert(0, str(ROOT))
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import SETTINGS  # noqa: E402

from src.evaluation.evaluate_prelabel import evaluate_predictions  # noqa: E402
from src.evaluation.gt_normalization import normalize_coco_gt  # noqa: E402
from src.prelabeling.run_prelabeler import COCO80_TO_BDD10  # noqa: E402
from src.qa.matching import match_tp_fp_fn  # noqa: E402
from src.style_transfer.klein_protection import protect_batch  # noqa: E402

SETTINGS.update({"sync": False})
METHODS = {
    "original": "original.png",
    "klein_raw": "klein_candidate.png",
    "klein_guarded_old": "klein_guarded.png",
    "soft_fda_isp_tier1": "soft_fda_isp.png",
    "klein_harmonized_prev": "klein_harmonized_prev.png",
    "klein_harmonized_vivid": "klein_harmonized_vivid.png",
    "klein_harmonized_new": "klein_harmonized.png",
}
AB_ROWS = (("SIM goc (original)", "original.png", "original"), ("Klein tho (raw)", "klein_candidate.png", "klein_raw"),
           ("Harmonized CU", "klein_harmonized_prev.png", "klein_harmonized_prev"),
           ("Harmonized MOI - mau dashcam", "klein_harmonized.png", "klein_harmonized_new"),
           ("Harmonized - mau Klein", "klein_harmonized_vivid.png", "klein_harmonized_vivid"))
HARM_FILES = ("klein_harmonized.png", "ai_blend_mask_harmonized.png", "metadata_harmonized.json")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backup(folder: Path, split: str, ids: list[int]) -> None:
    for image_id in ids:
        dst = folder / str(image_id) / "_pre_smooth"
        if dst.exists():
            continue  # keep the very first backup
        dst.mkdir()
        for name in HARM_FILES:
            if (folder / str(image_id) / name).is_file():
                shutil.copy2(folder / str(image_id) / name, dst / name)
    dst = folder / "_pre_smooth"
    if not dst.exists():
        dst.mkdir()
        shutil.copy2(folder / f"assessment_{split}8.json", dst / f"assessment_{split}8.json")
        shutil.copytree(folder / "comparisons", dst / "comparisons")


def regenerate(folder: Path, ids: list[int]) -> None:
    originals = [Image.open(folder / str(i) / "original.png").convert("RGB") for i in ids]
    candidates = [Image.open(folder / str(i) / "klein_candidate.png").convert("RGB") for i in ids]
    started = time.perf_counter()
    results = protect_batch(ROOT, originals, candidates, mode="harmonized", with_vivid=True)
    per_image = round((time.perf_counter() - started) / len(ids), 2)
    for image_id, (image, mask, audit, vivid) in zip(ids, results, strict=True):
        item = folder / str(image_id)
        image.save(item / "klein_harmonized.png")
        vivid.save(item / "klein_harmonized_vivid.png")
        # klein_harmonized_prev.png ("Harmonized cũ") is rebuilt from the current Klein candidate by
        # rebuild_baselines.py (frozen b41e6a0 algorithm); do not overwrite it here.
        mask.save(item / "ai_blend_mask_harmonized.png")
        meta_path = item / "metadata_harmonized.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        meta.update({
            "training": False,
            "method": "klein_harmonized",
            "reused_candidate": True,
            "candidate_sha256": sha(item / "klein_candidate.png"),
            "source_sha256": sha(item / "original.png"),
            "protection": audit,
            "blend_mask_sha256": sha(item / "ai_blend_mask_harmonized.png"),
            "output_sha256": sha(item / "klein_harmonized.png"),
            "vivid_sha256": sha(item / "klein_harmonized_vivid.png"),
            "seconds": per_image,
        })
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"  {image_id}: klein_retained={audit['klein_retained_fraction']}", flush=True)


def assess(folder: Path, split: str, ids: list[int], model) -> dict:
    raw = json.loads((ROOT / "data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json").read_text())
    raw["images"] = [r for r in raw["images"] if r["id"] in set(ids)]
    raw["annotations"] = [r for r in raw["annotations"] if r["image_id"] in set(ids)]
    gt, _ = normalize_coco_gt(raw, van_policy="car", min_box_side_px=4)
    active = {r["category_id"] for r in gt["annotations"]}
    report_path = folder / f"assessment_{split}8.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    old_methods = report.get("methods", {})
    report["num_gt_boxes"] = len(gt["annotations"])
    report["harmonized_version"] = "klein_first_smooth_colour (material-aware rollback colour match, texture-aware edge gate, chroma smoothing)"
    report["methods"] = {}
    for method, fname in METHODS.items():
        predictions, counts = [], []
        for image in sorted(gt["images"], key=lambda r: r["id"]):
            image_id = image["id"]
            result = model.predict(str(folder / str(image_id) / fname), imgsz=640, conf=.001, iou=.7,
                                   device=0, verbose=False)[0]
            high = []
            for box in result.boxes:
                category = COCO80_TO_BDD10.get(int(box.cls.item()))
                if category not in active:
                    continue
                x0, y0, x1, y1 = box.xyxy[0].cpu().tolist()
                pred = {"image_id": image_id, "category_id": category,
                        "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(box.conf.item())}
                predictions.append(pred)
                if pred["score"] >= .4:
                    high.append(pred)
            annotations = [r for r in gt["annotations"] if r["image_id"] == image_id]
            tp, fp, fn = match_tp_fp_fn(annotations, high, .5)
            counts.append({"id": image_id, "TP": len(tp), "FP": len(fp), "FN": len(fn)})
        metrics = evaluate_predictions(gt, predictions)
        totals = {key: sum(row[key] for row in counts) for key in ("TP", "FP", "FN")}
        report["methods"][method] = {
            "totals": totals,
            "precision_at_04": round(100 * totals["TP"] / max(1, totals["TP"] + totals["FP"]), 2),
            "recall_at_04": round(100 * totals["TP"] / max(1, totals["TP"] + totals["FN"]), 2),
            "mAP_50_95": round(float(metrics["mAP_50_95"]), 2),
            "mAP_50": round(float(metrics["mAP_50"]), 2),
            "per_image": counts,
        }
        old = old_methods.get(method)
        old_s = f"  (before: {old['totals']} mAP50-95={old['mAP_50_95']})" if old else ""
        new = report["methods"][method]
        print(f"  {method:22s} {totals} P={new['precision_at_04']} R={new['recall_at_04']} "
              f"mAP50={new['mAP_50']} mAP50-95={new['mAP_50_95']}{old_s}", flush=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def draw_comparisons(folder: Path, split: str, ids: list[int]) -> None:
    for image_id in ids:
        item = folder / str(image_id)
        first = Image.open(item / "original.png").convert("RGB")
        bar = 28
        canvas = Image.new("RGB", (first.width, len(METHODS) * (first.height + bar)), "#19202c")
        draw = ImageDraw.Draw(canvas)
        for index, (method, fname) in enumerate(METHODS.items()):
            y = index * (first.height + bar)
            draw.text((10, y + 8), f"{image_id} | {method}", fill="white")
            canvas.paste(Image.open(item / fname).convert("RGB").resize(first.size), (0, y + bar))
        canvas.save(folder / "comparisons" / f"compare_{split}_{image_id}.jpg", quality=94)


def draw_ab(folder: Path, split: str, ids: list[int], report: dict) -> None:
    out = folder / "comparisons_smooth_ab"
    out.mkdir(exist_ok=True)
    for image_id in ids:
        item = folder / str(image_id)
        first = Image.open(item / "original.png").convert("RGB")
        bar = 26
        canvas = Image.new("RGB", (first.width, len(AB_ROWS) * (first.height + bar)), "#19202c")
        draw = ImageDraw.Draw(canvas)
        for index, (tag, fname, method) in enumerate(AB_ROWS):
            y = index * (first.height + bar)
            row = next(r for r in report["methods"][method]["per_image"] if r["id"] == image_id)
            draw.text((10, y + 7), f"{image_id} | {tag} | YOLO TP={row['TP']} FP={row['FP']} FN={row['FN']}", fill="white")
            canvas.paste(Image.open(item / fname).convert("RGB"), (0, y + bar))
        canvas.save(out / f"ab_{image_id}.jpg", quality=93)


def main() -> None:
    weight = ROOT / "weights/yolov8m.pt"
    expected = json.loads((ROOT / "outputs/klein_realism_pilot/validation_smoke.json").read_text())["checkpoint_sha256"]
    assert sha(weight) == expected, "YOLO checkpoint mismatch"
    model = YOLO(weight)
    for split in ("test", "val"):
        folder = BASE / f"{split}8_harmonized"
        ids = sorted(int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
        print(f"== {split.upper()} 8: {ids}", flush=True)
        backup(folder, split, ids)
        regenerate(folder, ids)
        report = assess(folder, split, ids, model)
        draw_comparisons(folder, split, ids)
        draw_ab(folder, split, ids, report)


if __name__ == "__main__":
    main()
