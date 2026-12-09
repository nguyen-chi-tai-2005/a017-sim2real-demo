"""Pre-labeler Inference Runner exporting BDD100K 10-Class COCO Predictions JSON (Lead 1).

Runs a pre-trained 2D Object Detector (YOLO / RT-DETR / YOLO-World, either COCO-80,
BDD100K-10 trained with arbitrary class ordering, or 10-class open-vocabulary)
on a directory of images (raw Sim, Stylized Sim, or Real BDD100K), outputs standardized
0..9 COCO predictions, and logs execution metadata & class coverage sidecars.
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

# Canonical & alias class names for BDD100K-trained checkpoints (order-independent)
BDD10_NAME_SYNONYMS: dict[str, int] = {
    "pedestrian": 0,
    "person": 0,
    "other person": 0,
    "pedestrian walking": 0,
    "rider": 1,
    "bicyclist": 1,
    "motorcyclist": 1,
    "cyclist": 1,
    "rider on bicycle or motorcycle": 1,
    "car": 2,
    "van": 2,
    "automobile": 2,
    "truck": 3,
    "lorry": 3,
    "bus": 4,
    "train": 5,
    "tram": 5,
    "motorcycle": 6,
    "motor": 6,
    "motorbike": 6,
    "bicycle": 7,
    "bike": 7,
    "traffic light": 8,
    "traffic_light": 8,
    "trafficlight": 8,
    "traffic sign": 9,
    "traffic_sign": 9,
    "trafficsign": 9,
    "road traffic sign": 9,
    "sign": 9,
}

# Zero-shot open-vocabulary prompts aligned 0..9 with UNIFIED_CLASSES for YOLO-World
YOLO_WORLD_BDD10_PROMPTS: list[str] = [
    "pedestrian walking",
    "rider on bicycle or motorcycle",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "road traffic sign",
]

COCO80_CLASS_COVERAGE_NOTES: dict[int, dict[str, str]] = {
    0: {"status": "supported", "source": "COCO[0] person (merges pedestrian & rider)"},
    1: {"status": "missing", "source": "None in COCO-80 (requires --bdd10-weights or --yolo-world)"},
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


def normalize_detector_class_names(raw_names: Any) -> dict[int, str]:
    """Normalize Ultralytics `model.names` (dict or list) into `{int_id: str_name}`."""
    if isinstance(raw_names, dict):
        return {int(k): str(v).strip() for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(v).strip() for idx, v in enumerate(raw_names)}
    return {}


def resolve_model_class_map(
    model_names: dict[int, str] | None,
    is_bdd10_weights: bool = False,
    mapping_mode: str = "auto",
) -> tuple[str, dict[int, int]]:
    """Resolve raw detector class indices -> canonical 0..9 BDD100K IDs safely.

    Supports:
      - `bdd10` (or auto-detected BDD100K checkpoint): maps by class name so checkpoints
        with alphabetical or custom class orderings never corrupt category IDs.
      - `yolo_world`: 1-to-1 0..9 mapping over `YOLO_WORLD_BDD10_PROMPTS`.
      - `coco80`: standard 80-class COCO index mapping (`COCO80_TO_BDD10`).
    """
    mode = mapping_mode.strip().lower()
    if mode not in {"auto", "coco80", "bdd10", "yolo_world"}:
        raise ValueError(f"Unsupported mapping_mode: {mapping_mode!r}")

    names = model_names or {}
    lower_names = {cid: cname.lower().replace("-", " ") for cid, cname in names.items()}

    if mode == "yolo_world":
        return "yolo_world_10class", {i: i for i in UNIFIED_CLASSES}

    auto_detected_bdd10 = False
    if mode == "auto" and not is_bdd10_weights and names and len(names) <= 15:
        matched_targets = {
            BDD10_NAME_SYNONYMS[n] for n in lower_names.values() if n in BDD10_NAME_SYNONYMS
        }
        if (1 in matched_targets or 9 in matched_targets) and len(matched_targets) >= 5:
            auto_detected_bdd10 = True

    if mode == "bdd10" or is_bdd10_weights or auto_detected_bdd10:
        if not lower_names:
            return "bdd100k_10class_direct", {i: i for i in UNIFIED_CLASSES}
        resolved: dict[int, int] = {}
        for raw_cid, lname in lower_names.items():
            if lname in BDD10_NAME_SYNONYMS:
                resolved[raw_cid] = BDD10_NAME_SYNONYMS[lname]
        if not resolved:
            raise ValueError(
                f"BDD100K weights enabled, but none of model.names {names!r} matched BDD100K classes."
            )
        return "bdd100k_10class_named", resolved

    return "coco80_to_bdd100k", dict(COCO80_TO_BDD10)


def get_checkpoint_class_coverage(
    is_bdd10_weights: bool = False,
    mapping_mode: str = "auto",
    infer_coco_rider: bool = False,
    resolved_class_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Return structured 10-class BDD100K support & limitation summary for the active checkpoint."""
    mode = mapping_mode.strip().lower()
    is_full_10 = is_bdd10_weights or mode in {"bdd10", "yolo_world"}
    active_targets = set(resolved_class_map.values()) if resolved_class_map is not None else None

    per_class: dict[str, dict[str, Any]] = {}
    supported: list[str] = []
    partial: list[str] = []
    missing: list[str] = []

    for cid, cname in UNIFIED_CLASSES.items():
        if mode == "yolo_world":
            status = "supported"
            source = f"YOLOWorld[{cid}] prompt='{YOLO_WORLD_BDD10_PROMPTS[cid]}'"
        elif is_full_10:
            if active_targets is None or cid in active_targets:
                status = "supported"
                source = f"BDD100K[{cid}] {cname}"
            else:
                status = "missing"
                source = "Absent from custom detector model.names"
        else:
            note = COCO80_CLASS_COVERAGE_NOTES[cid]
            status = note["status"]
            source = note["source"]
            if cid == 1 and infer_coco_rider:
                status = "partial"
                source = "COCO[0] person + bicycle/motorcycle geometric overlap heuristic"

        per_class[cname] = {"category_id": cid, "status": status, "mapping_source": source}
        if status == "supported":
            supported.append(cname)
        elif status == "partial":
            partial.append(cname)
        else:
            missing.append(cname)

    resolved_mode_label = (
        "yolo_world_10class"
        if mode == "yolo_world"
        else ("bdd100k_10class_direct" if is_full_10 else "coco80_to_bdd100k")
    )
    return {
        "mapping_mode": resolved_mode_label,
        "infer_coco_rider": infer_coco_rider,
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


def load_output_manifest(
    img_folder: str | Path,
    output_manifest_path: str | Path | None = None,
) -> dict[int, str]:
    """Load `{image_id: file_name}` mapping if `output_manifest.json` exists in `img_folder`."""
    folder = Path(img_folder)
    auto_manifest = (
        Path(output_manifest_path)
        if output_manifest_path is not None
        else folder / "output_manifest.json"
    )
    manifest_map: dict[int, str] = {}
    if auto_manifest.exists():
        with open(auto_manifest, "r", encoding="utf-8") as f:
            entries = json.load(f)
        if isinstance(entries, list):
            for entry in entries:
                if "image_id" in entry and "file_name" in entry:
                    manifest_map[int(entry["image_id"])] = str(entry["file_name"])
    return manifest_map


def resolve_image_path(
    img_folder: str | Path,
    fname: str,
    manifest_map: dict[int, str] | None = None,
    img_id: int | None = None,
) -> Path | None:
    """Resolve image path across nested (`images/foo.jpg`), flat (`foo.jpg`), or manifest layouts."""
    folder = Path(img_folder)
    if manifest_map and img_id is not None and img_id in manifest_map:
        cand = folder / manifest_map[img_id]
        if cand.exists():
            return cand
    direct = folder / fname
    if direct.exists():
        return direct
    basename = folder / Path(fname).name
    if basename.exists():
        return basename
    nested = folder / "images" / Path(fname).name
    if nested.exists():
        return nested
    return None


_resolve_image_path = resolve_image_path


def disambiguate_coco_riders(
    image_preds: list[dict[str, Any]],
    min_overlap_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Reclassify COCO-80 `person` (0) overlapping `motorcycle` (6) or `bicycle` (7) as `rider` (1)."""
    cycles = [p for p in image_preds if int(p["category_id"]) in {6, 7}]
    if not cycles:
        return image_preds

    updated: list[dict[str, Any]] = []
    for pred in image_preds:
        if int(pred["category_id"]) != 0:
            updated.append(pred)
            continue

        px, py, pw, ph = [float(v) for v in pred["bbox"]]
        p_cx = px + 0.5 * pw
        p_area = max(pw * ph, 1e-6)
        is_rider = False

        for cyc in cycles:
            cx, cy, cw, ch = [float(v) for v in cyc["bbox"]]
            c_area = max(cw * ch, 1e-6)
            ix1, iy1 = max(px, cx), max(py, cy)
            ix2, iy2 = min(px + pw, cx + cw), min(py + ph, cy + ch)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            overlap_ratio = inter / min(p_area, c_area)
            horiz_aligned = (cx - 0.15 * cw) <= p_cx <= (cx + 1.15 * cw)
            vert_mounted = (py + ph) >= (cy + 0.15 * ch) and py <= (cy + 0.75 * ch)
            if overlap_ratio >= min_overlap_ratio and horiz_aligned and vert_mounted:
                is_rider = True
                break

        if is_rider:
            updated.append({**pred, "category_id": 1})
        else:
            updated.append(pred)
    return updated


def export_predictions_to_cvat_coco(
    coco_gt_path: str | Path,
    predictions: list[dict[str, Any]] | str | Path,
    output_cvat_coco_json: str | Path,
    min_conf: float = 0.40,
    use_basename_filenames: bool = True,
) -> dict[str, Any]:
    """Convert flat COCO prediction list into full COCO Instances 1.0 JSON for CVAT import."""
    from src.data.prepare_datasets import build_coco_categories

    with open(coco_gt_path, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)
    if isinstance(predictions, (str, Path)):
        with open(predictions, "r", encoding="utf-8") as f:
            pred_list = json.load(f)
    else:
        pred_list = predictions

    images: list[dict[str, Any]] = []
    valid_img_ids: set[int] = set()
    for im in coco_gt.get("images", []):
        iid = int(im["id"])
        valid_img_ids.add(iid)
        fname = Path(str(im["file_name"])).name if use_basename_filenames else str(im["file_name"])
        images.append(
            {
                "id": iid,
                "file_name": fname,
                "width": int(im["width"]),
                "height": int(im["height"]),
            }
        )

    annotations: list[dict[str, Any]] = []
    for ann_id, p in enumerate(pred_list, start=1):
        iid = int(p["image_id"])
        cid = int(p["category_id"])
        score = float(p.get("score", 1.0))
        if iid not in valid_img_ids or cid not in UNIFIED_CLASSES or score < min_conf:
            continue
        x, y, w, h = [round(float(v), 2) for v in p["bbox"]]
        annotations.append(
            {
                "id": ann_id,
                "image_id": iid,
                "category_id": cid,
                "bbox": [x, y, w, h],
                "area": round(w * h, 2),
                "iscrowd": 0,
                "attributes": {"score": round(score, 4)},
            }
        )

    cvat_coco = {
        "info": {"description": "BDD100K 10-class Pre-labels (CVAT COCO 1.0 Import)"},
        "licenses": [],
        "categories": build_coco_categories(),
        "images": images,
        "annotations": annotations,
    }
    out_p = Path(output_cvat_coco_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(cvat_coco, f, indent=2, ensure_ascii=False)
    return cvat_coco


def run_yolo_prelabeler(
    image_dir: str | Path,
    coco_gt_path: str | Path,
    output_pred_json: str | Path,
    weights: str = "yolov8m.pt",
    conf: float = 0.25,
    nms_iou: float = 0.60,
    is_bdd10_weights: bool = False,
    mapping_mode: str = "auto",
    infer_coco_rider: bool = False,
    imgsz: int | None = None,
    device: str | None = None,
    output_meta_json: str | Path | None = None,
    output_manifest_path: str | Path | None = None,
    detector: Any | None = None,
) -> list[dict[str, Any]]:
    """Run detector over images listed in coco_gt_path and write 10-class COCO predictions JSON."""
    with open(coco_gt_path, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)

    name_to_id = {img["file_name"]: int(img["id"]) for img in coco_gt["images"]}
    img_folder = Path(image_dir)
    manifest_map = load_output_manifest(img_folder, output_manifest_path=output_manifest_path)

    effective_mode = mapping_mode.strip().lower()
    if detector is None:
        if effective_mode == "yolo_world" or "world" in Path(weights).stem.lower():
            from ultralytics import YOLOWorld

            effective_mode = "yolo_world"
            model = YOLOWorld(weights)
            model.set_classes(YOLO_WORLD_BDD10_PROMPTS)
        elif "rtdetr" in Path(weights).stem.lower():
            from ultralytics import RTDETR

            model = RTDETR(weights)
        else:
            from ultralytics import YOLO

            model = YOLO(weights)
    else:
        model = detector
        if effective_mode == "yolo_world" and hasattr(model, "set_classes"):
            model.set_classes(YOLO_WORLD_BDD10_PROMPTS)

    model_names = normalize_detector_class_names(getattr(model, "names", None))
    resolved_mode, raw_to_bdd10 = resolve_model_class_map(
        model_names,
        is_bdd10_weights=is_bdd10_weights,
        mapping_mode=effective_mode,
    )
    effective_is_bdd10 = is_bdd10_weights or resolved_mode.startswith("bdd100k_")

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
        img_path = resolve_image_path(img_folder, fname, manifest_map, img_id)
        if img_path is None:
            missing_images.append(fname)
            continue

        processed_images += 1
        results = model.predict(source=str(img_path), **predict_kwargs)
        img_preds: list[dict[str, Any]] = []
        for res in results:
            if res.boxes is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), score, raw_cid in zip(xyxy, confs, clss):
                mapped_cid = raw_to_bdd10.get(int(raw_cid))
                if mapped_cid is None or mapped_cid not in UNIFIED_CLASSES:
                    continue
                w, h = float(x2 - x1), float(y2 - y1)
                if w <= 0.0 or h <= 0.0:
                    continue
                img_preds.append(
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
        if infer_coco_rider and resolved_mode == "coco80_to_bdd100k":
            img_preds = disambiguate_coco_riders(img_preds)
        predictions.extend(img_preds)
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
        "is_bdd10_weights": effective_is_bdd10,
        "mapping_mode": resolved_mode,
        "infer_coco_rider": bool(infer_coco_rider and resolved_mode == "coco80_to_bdd100k"),
        "resolved_class_map": {str(k): v for k, v in sorted(raw_to_bdd10.items())},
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
        "class_coverage": get_checkpoint_class_coverage(
            is_bdd10_weights=effective_is_bdd10,
            mapping_mode="yolo_world" if resolved_mode == "yolo_world_10class" else effective_mode,
            infer_coco_rider=bool(infer_coco_rider and resolved_mode == "coco80_to_bdd100k"),
            resolved_class_map=raw_to_bdd10,
        ),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2, ensure_ascii=False)

    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate COCO pre-labels on Sim, Stylized, or Real images.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    parser.add_argument("--image-dir", default=None, help="Directory containing source, stylized, or real images.")
    parser.add_argument("--coco-gt", default=None, help="COCO GT JSON (for image_id mapping).")
    parser.add_argument("--out-pred", default=None, help="Output COCO predictions JSON.")
    parser.add_argument("--out-meta", default=None, help="Optional path for run metadata JSON.")
    parser.add_argument("--weights", default=None, help="Detector checkpoint (overrides experiment.yaml).")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (overrides experiment.yaml).")
    parser.add_argument("--nms-iou", type=float, default=None, help="NMS IoU threshold (overrides experiment.yaml).")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional inference image size.")
    parser.add_argument("--device", default=None, help="Optional inference device (e.g., cpu, cuda, mps).")
    parser.add_argument(
        "--mapping-mode",
        choices=["auto", "coco80", "bdd10", "yolo_world"],
        default=None,
        help="Detector class mapping mode (`yolo_world` enables full 10-class zero-shot prompts).",
    )
    parser.add_argument(
        "--bdd10-weights",
        action="store_true",
        help="Set if detector was trained directly on BDD100K 10 classes (maps safely via model.names).",
    )
    parser.add_argument(
        "--yolo-world",
        action="store_true",
        help="Shortcut for --mapping-mode yolo_world (full 10-class BDD100K open-vocabulary pre-labeler).",
    )
    parser.add_argument(
        "--infer-coco-rider",
        action="store_true",
        help="Disambiguate COCO-80 `person` overlapping `bicycle`/`motorcycle` into `rider` (ID 1).",
    )
    parser.add_argument(
        "--out-cvat-coco",
        default=None,
        help="Optional full COCO 1.0 Dataset JSON path for 1-click CVAT annotation import.",
    )
    parser.add_argument(
        "--convert-existing-pred",
        default=None,
        help="Convert an existing predictions JSON + --coco-gt into --out-cvat-coco without running inference.",
    )
    parser.add_argument(
        "--cvat-min-conf",
        type=float,
        default=0.40,
        help="Minimum confidence threshold when exporting predictions for CVAT (default: 0.40).",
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
    infer_rider = bool(args.infer_coco_rider or cfg.get("infer_coco_rider", False))
    mapping_mode = (
        "yolo_world"
        if args.yolo_world
        else (args.mapping_mode if args.mapping_mode is not None else str(cfg.get("mapping_mode", "auto")))
    )

    if args.print_coverage:
        cov = get_checkpoint_class_coverage(
            is_bdd10_weights=is_bdd10,
            mapping_mode=mapping_mode,
            infer_coco_rider=infer_rider,
        )
        print(json.dumps({"detector_weights": weights, **cov}, indent=2, ensure_ascii=False))
        return

    if args.convert_existing_pred:
        if not (args.coco_gt and args.out_cvat_coco):
            parser.error("--convert-existing-pred requires both --coco-gt and --out-cvat-coco.")
        cvat_doc = export_predictions_to_cvat_coco(
            coco_gt_path=args.coco_gt,
            predictions=args.convert_existing_pred,
            output_cvat_coco_json=args.out_cvat_coco,
            min_conf=args.cvat_min_conf,
        )
        print(
            f"Exported {len(cvat_doc['annotations'])} CVAT-ready COCO 1.0 boxes -> {args.out_cvat_coco}"
        )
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
        mapping_mode=mapping_mode,
        infer_coco_rider=infer_rider,
        imgsz=args.imgsz,
        device=args.device,
        output_meta_json=args.out_meta,
    )
    if args.out_cvat_coco:
        export_predictions_to_cvat_coco(
            coco_gt_path=args.coco_gt,
            predictions=preds,
            output_cvat_coco_json=args.out_cvat_coco,
            min_conf=args.cvat_min_conf,
        )
    print(f"Generated {len(preds)} pre-label predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
