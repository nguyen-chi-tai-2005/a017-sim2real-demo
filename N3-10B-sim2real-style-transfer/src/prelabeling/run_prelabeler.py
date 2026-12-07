"""Pre-labeler Inference Runner exporting BDD100K 10-Class COCO Predictions JSON (Lead 1).

Runs a pre-trained 2D Object Detector (YOLO / RT-DETR, either COCO-80 or BDD100K-10 trained)
on a directory of images (raw Sim or Stylized), outputs standardized COCO predictions, and
optionally logs execution metadata (checkpoint, class coverage, thresholds, runtime).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.data.taxonomy import UNIFIED_CLASSES

# Standard COCO-80 index -> BDD100K 10-class ID
COCO80_TO_BDD10: dict[int, int] = {
    0: 0,   # person -> pedestrian
    1: 7,   # bicycle -> bicycle
    2: 2,   # car -> car
    3: 6,   # motorcycle -> motorcycle
    5: 4,   # bus -> bus
    6: 5,   # train -> train
    7: 3,   # truck -> truck
    9: 8,   # traffic light -> traffic light
    11: 9,  # stop sign -> traffic sign (partial: stop sign only in COCO-80)
}

COCO80_CLASS_COVERAGE_NOTES: dict[int, dict[str, str]] = {
    0: {"status": "supported", "source": "COCO[0] person (merges pedestrian & rider)"},
    1: {"status": "missing", "source": "None in COCO-80 (requires --bdd10-weights)"},
    2: {"status": "supported", "source": "COCO[2] car"},
    3: {"status": "supported", "source": "COCO[7] truck"},
    4: {"status": "supported", "source": "COCO[5] bus"},
    5: {"status": "supported", "source": "COCO[6] train"},
    6: {"status": "supported", "source": "COCO[3] motorcycle"},
    7: {"status": "supported", "source": "COCO[1] bicycle"},
    8: {"status": "supported", "source": "COCO[9] traffic light"},
    9: {"status": "partial", "source": "COCO[11] stop sign only (misses speed/warning/guide signs)"},
}


def load_prelabel_config(config_path: str | Path | None = "configs/experiment.yaml") -> dict[str, Any]:
    """Load prelabeling defaults from experiment.yaml if present."""
    if not config_path:
        return {}
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        return {}
    with open(cfg_file, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f) or {}
    return dict(full_cfg.get("prelabeling") or {})


def get_checkpoint_class_coverage(is_bdd10_weights: bool = False) -> dict[str, Any]:
    """Return structured 10-class BDD100K support & limitation summary for the active checkpoint."""
    per_class: dict[str, dict[str, Any]] = {}
    supported: list[str] = []
    partial: list[str] = []
    missing: list[str] = []

    for cid, cname in UNIFIED_CLASSES.items():
        if is_bdd10_weights:
            status = "supported"
            source = f"BDD100K[{cid}] {cname}"
        else:
            note = COCO80_CLASS_COVERAGE_NOTES[cid]
            status = note["status"]
            source = note["source"]

        per_class[cname] = {"category_id": cid, "status": status, "mapping_source": source}
        if status == "supported":
            supported.append(cname)
        elif status == "partial":
            partial.append(cname)
        else:
            missing.append(cname)

    return {
        "mapping_mode": "bdd100k_10class_direct" if is_bdd10_weights else "coco80_to_bdd100k",
        "supported_classes": supported,
        "partial_classes": partial,
        "missing_classes": missing,
        "per_class": per_class,
    }


def _compute_file_sha256(path_str: str) -> str | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_image_path(
    img_folder: Path,
    fname: str,
    manifest_map: dict[int, str],
    img_id: int,
) -> Path | None:
    """Resolve image path across nested (`images/foo.jpg`) and flat (`foo.jpg`) layouts."""
    if img_id in manifest_map:
        cand = img_folder / manifest_map[img_id]
        if cand.exists():
            return cand
    direct = img_folder / fname
    if direct.exists():
        return direct
    basename = img_folder / Path(fname).name
    if basename.exists():
        return basename
    return None


def run_yolo_prelabeler(
    image_dir: str | Path,
    coco_gt_path: str | Path,
    output_pred_json: str | Path,
    weights: str = "yolov8m.pt",
    conf: float = 0.25,
    nms_iou: float = 0.60,
    is_bdd10_weights: bool = False,
    imgsz: int | None = None,
    device: str | None = None,
    output_meta_json: str | Path | None = None,
    output_manifest_path: str | Path | None = None,
    detector: Any | None = None,
) -> list[dict[str, Any]]:
    """Run YOLO detector over images listed in coco_gt_path and write COCO predictions JSON."""
    with open(coco_gt_path, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)

    name_to_id = {img["file_name"]: int(img["id"]) for img in coco_gt["images"]}
    img_folder = Path(image_dir)

    manifest_map: dict[int, str] = {}
    auto_manifest = (
        Path(output_manifest_path)
        if output_manifest_path is not None
        else img_folder / "output_manifest.json"
    )
    if auto_manifest.exists():
        with open(auto_manifest, "r", encoding="utf-8") as f:
            entries = json.load(f)
        if isinstance(entries, list):
            for entry in entries:
                if "image_id" in entry and "file_name" in entry:
                    manifest_map[int(entry["image_id"])] = str(entry["file_name"])

    if detector is None:
        from ultralytics import YOLO

        model = YOLO(weights)
    else:
        model = detector

    predictions: list[dict[str, Any]] = []
    processed_images = 0
    missing_images: list[str] = []

    predict_kwargs: dict[str, Any] = {"conf": conf, "iou": nms_iou, "verbose": False}
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz
    if device is not None:
        predict_kwargs["device"] = device

    t_start = time.perf_counter()
    for fname, img_id in name_to_id.items():
        img_path = _resolve_image_path(img_folder, fname, manifest_map, img_id)
        if img_path is None:
            missing_images.append(fname)
            continue

        processed_images += 1
        results = model.predict(source=str(img_path), **predict_kwargs)
        for res in results:
            if res.boxes is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), score, raw_cid in zip(xyxy, confs, clss):
                mapped_cid = (
                    int(raw_cid) if is_bdd10_weights else COCO80_TO_BDD10.get(int(raw_cid))
                )
                if mapped_cid is None or mapped_cid not in UNIFIED_CLASSES:
                    continue
                w, h = float(x2 - x1), float(y2 - y1)
                if w <= 0.0 or h <= 0.0:
                    continue
                predictions.append(
                    {
                        "image_id": img_id,
                        "category_id": mapped_cid,
                        "bbox": [
                            round(float(x1), 2),
                            round(float(y1), 2),
                            round(w, 2),
                            round(h, 2),
                        ],
                        "score": round(float(score), 4),
                    }
                )
    elapsed_sec = time.perf_counter() - t_start

    out_path = Path(output_pred_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)

    meta_path = (
        Path(output_meta_json)
        if output_meta_json is not None
        else out_path.with_name(f"{out_path.stem}.meta.json")
    )
    meta_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image_dir": str(image_dir),
        "coco_gt_path": str(coco_gt_path),
        "output_pred_json": str(out_path),
        "detector_weights": weights,
        "detector_weights_sha256": _compute_file_sha256(weights),
        "is_bdd10_weights": is_bdd10_weights,
        "confidence_threshold": conf,
        "nms_iou_threshold": nms_iou,
        "imgsz": imgsz,
        "device": device or "auto",
        "num_manifest_images": len(name_to_id),
        "num_processed_images": processed_images,
        "num_missing_images": len(missing_images),
        "missing_images": missing_images,
        "num_predictions": len(predictions),
        "runtime_seconds": round(elapsed_sec, 4),
        "avg_ms_per_image": round((elapsed_sec / processed_images) * 1000.0, 2)
        if processed_images > 0
        else 0.0,
        "class_coverage": get_checkpoint_class_coverage(is_bdd10_weights=is_bdd10_weights),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2, ensure_ascii=False)

    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate COCO pre-labels on Sim or Stylized images.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    parser.add_argument("--image-dir", default=None, help="Directory containing source or stylized images.")
    parser.add_argument("--coco-gt", default=None, help="COCO GT JSON (for image_id mapping).")
    parser.add_argument("--out-pred", default=None, help="Output COCO predictions JSON.")
    parser.add_argument("--out-meta", default=None, help="Optional path for run metadata JSON.")
    parser.add_argument("--weights", default=None, help="Detector checkpoint (overrides experiment.yaml).")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (overrides experiment.yaml).")
    parser.add_argument("--nms-iou", type=float, default=None, help="NMS IoU threshold (overrides experiment.yaml).")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional inference image size.")
    parser.add_argument("--device", default=None, help="Optional inference device (e.g., cpu, cuda, mps).")
    parser.add_argument(
        "--bdd10-weights",
        action="store_true",
        help="Set if detector was trained directly on BDD100K 10 classes.",
    )
    parser.add_argument(
        "--print-coverage",
        action="store_true",
        help="Print 10-class BDD100K mapping & coverage table and exit.",
    )
    args = parser.parse_args()

    cfg = load_prelabel_config(args.config)
    weights = args.weights if args.weights is not None else cfg.get("detector_weights", "yolov8m.pt")
    conf = float(args.conf if args.conf is not None else cfg.get("confidence_threshold", 0.25))
    nms_iou = float(args.nms_iou if args.nms_iou is not None else cfg.get("nms_iou_threshold", 0.60))
    is_bdd10 = bool(args.bdd10_weights or cfg.get("is_bdd10_weights", False))

    if args.print_coverage:
        cov = get_checkpoint_class_coverage(is_bdd10_weights=is_bdd10)
        print(json.dumps({"detector_weights": weights, **cov}, indent=2, ensure_ascii=False))
        return

    if not (args.image_dir and args.coco_gt and args.out_pred):
        parser.error("--image-dir, --coco-gt, and --out-pred are required unless --print-coverage is set.")

    preds = run_yolo_prelabeler(
        image_dir=args.image_dir,
        coco_gt_path=args.coco_gt,
        output_pred_json=args.out_pred,
        weights=weights,
        conf=conf,
        nms_iou=nms_iou,
        is_bdd10_weights=is_bdd10,
        imgsz=args.imgsz,
        device=args.device,
        output_meta_json=args.out_meta,
    )
    print(f"Generated {len(preds)} pre-label predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
