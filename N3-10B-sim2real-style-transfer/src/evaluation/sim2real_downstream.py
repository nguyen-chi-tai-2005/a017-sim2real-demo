"""Luồng 2 Sim2Real Downstream & Real-Target BDD100K Verification Pipeline (Lead 1).

Closes Evaluation Loop 2 from `docs/01_research_report.md`:
  1. Normalizes Sim COCO GT (`0..9` BDD100K taxonomy) and optionally filters hallucinated/erased
     instances via `Consistency Gate` (`src.evaluation.consistency_gate`).
  2. Exports paired Ultralytics YOLO 10-class workspaces (`sim_raw` vs `sim_stylized`), both
     validated against the real `BDD100K` target validation set.
  3. Fine-tunes paired lightweight detectors under identical hyperparameters/seed, runs
     pre-labeling on real `BDD100K` val, and computes real-domain `ΔmAP` & `Retention Rate`
     under `protocol="luong2_real_target"`.
  4. Provides `audit-real-unlabeled` to inspect real-domain `BDD100K` pre-label distributions
     and CVAT readiness even when target real frames lack ground-truth boxes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from src.data.prepare_datasets import build_coco_categories
from src.data.taxonomy import UNIFIED_CLASSES
from src.evaluation.consistency_gate import filter_corrupted_gt_annotations
from src.evaluation.evaluate_prelabel import (
    _load_sidecar_meta,
    compare_before_after,
    extract_fid_summary,
    format_markdown_summary,
    verify_comparison_integrity,
)
from src.evaluation.gt_normalization import normalize_coco_gt
from src.prelabeling.run_prelabeler import (
    load_output_manifest,
    resolve_image_path,
    run_yolo_prelabeler,
)


def coco_bbox_to_yolo(
    bbox_xywh: list[float],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Clip COCO `[x, y, w, h]` to image bounds and convert to YOLO `(cx, cy, w, h)` in `[0, 1]`."""
    if img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = [float(v) for v in bbox_xywh]
    x1 = min(max(x, 0.0), float(img_w))
    y1 = min(max(y, 0.0), float(img_h))
    x2 = min(max(x + w, 0.0), float(img_w))
    y2 = min(max(y + h, 0.0), float(img_h))
    cw, ch = x2 - x1, y2 - y1
    if cw <= 0.0 or ch <= 0.0:
        return None
    cx = (x1 + 0.5 * cw) / float(img_w)
    cy = (y1 + 0.5 * ch) / float(img_h)
    nw = cw / float(img_w)
    nh = ch / float(img_h)
    return (round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6))


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def export_coco_to_yolo_split(
    coco_gt: dict[str, Any],
    image_dir: str | Path,
    out_split_dir: str | Path,
    copy_files: bool = False,
) -> dict[str, Any]:
    """Export canonical `0..9` COCO split to Ultralytics `images/` & `labels/` layout."""
    src_folder = Path(image_dir)
    manifest_map = load_output_manifest(src_folder)

    split_root = Path(out_split_dir)
    out_img_dir = split_root / "images"
    out_lbl_dir = split_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in coco_gt.get("annotations", []):
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    exported_images = 0
    exported_boxes = 0
    empty_gt_images = 0
    missing_files: list[str] = []

    for img_info in coco_gt.get("images", []):
        img_id = int(img_info["id"])
        fname = str(img_info["file_name"])
        src_img = resolve_image_path(src_folder, fname, manifest_map, img_id)
        if src_img is None:
            missing_files.append(fname)
            continue

        img_w = int(img_info.get("width") or 0)
        img_h = int(img_info.get("height") or 0)
        if img_w <= 0 or img_h <= 0:
            with Image.open(src_img) as pil_im:
                img_w, img_h = pil_im.size

        unique_stem = f"{img_id}_{Path(fname).stem}"
        dst_img = out_img_dir / f"{unique_stem}{src_img.suffix.lower()}"
        if copy_files:
            shutil.copy2(src_img, dst_img)
        else:
            _link_or_copy(src_img, dst_img)

        yolo_lines: list[str] = []
        for ann in anns_by_img.get(img_id, []):
            cid = int(ann["category_id"])
            if cid not in UNIFIED_CLASSES:
                continue
            yolo_box = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
            if yolo_box is None:
                continue
            cx, cy, nw, nh = yolo_box
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            exported_boxes += 1

        if not yolo_lines:
            empty_gt_images += 1
        (out_lbl_dir / f"{unique_stem}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
            encoding="utf-8",
        )
        exported_images += 1

    return {
        "split_dir": str(split_root),
        "num_images_exported": exported_images,
        "num_missing_images": len(missing_files),
        "missing_images": missing_files,
        "num_boxes_exported": exported_boxes,
        "num_empty_gt_images": empty_gt_images,
    }


def _write_yolo_dataset_yaml(
    yaml_path: Path,
    train_images_dir: Path,
    val_images_dir: Path,
) -> Path:
    payload = {
        "path": str(yaml_path.parent.resolve()),
        "train": str(train_images_dir.resolve()),
        "val": str(val_images_dir.resolve()),
        "nc": len(UNIFIED_CLASSES),
        "names": dict(UNIFIED_CLASSES),
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def prepare_luong2_yolo_workspace(
    sim_coco_gt_path: str | Path,
    sim_raw_dir: str | Path,
    sim_stylized_dir: str | Path,
    real_val_coco_gt_path: str | Path,
    real_val_dir: str | Path,
    workspace_dir: str | Path,
    stylized_verif_preds_path: str | Path | None = None,
    consistency_iou_thr: float = 0.50,
    consistency_same_class: bool = True,
    sim_train_split: str = "train",
    van_policy: str = "car",
    min_box_side_px: float = 4.0,
    copy_files: bool = False,
) -> dict[str, Any]:
    """Build paired YOLO datasets (`sim_raw` vs `sim_stylized`) targeting Real `BDD100K` Val."""
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)

    with open(sim_coco_gt_path, "r", encoding="utf-8") as f:
        raw_sim_coco = json.load(f)
    sim_gt, sim_norm_stats = normalize_coco_gt(
        raw_sim_coco,
        van_policy=van_policy,
        min_box_side_px=min_box_side_px,
        split=sim_train_split,
    )

    gate_stats: dict[str, Any] | None = None
    stylized_train_gt = sim_gt
    if stylized_verif_preds_path is not None:
        with open(stylized_verif_preds_path, "r", encoding="utf-8") as f:
            verif_preds = json.load(f)
        stylized_train_gt, gate_stats = filter_corrupted_gt_annotations(
            sim_gt,
            verif_preds,
            min_consistency_iou=consistency_iou_thr,
            require_same_class=consistency_same_class,
        )

    with open(real_val_coco_gt_path, "r", encoding="utf-8") as f:
        raw_real_coco = json.load(f)
    real_val_gt, real_norm_stats = normalize_coco_gt(
        raw_real_coco,
        van_policy=van_policy,
        min_box_side_px=min_box_side_px,
        split="all",
    )

    raw_train_stats = export_coco_to_yolo_split(
        sim_gt, sim_raw_dir, ws / "train_sim_raw", copy_files=copy_files
    )
    sty_train_stats = export_coco_to_yolo_split(
        stylized_train_gt, sim_stylized_dir, ws / "train_sim_stylized", copy_files=copy_files
    )
    real_val_stats = export_coco_to_yolo_split(
        real_val_gt, real_val_dir, ws / "val_real_bdd100k", copy_files=copy_files
    )

    raw_yaml = _write_yolo_dataset_yaml(
        ws / "sim_raw_to_bdd100k.yaml",
        ws / "train_sim_raw" / "images",
        ws / "val_real_bdd100k" / "images",
    )
    sty_yaml = _write_yolo_dataset_yaml(
        ws / "sim_stylized_to_bdd100k.yaml",
        ws / "train_sim_stylized" / "images",
        ws / "val_real_bdd100k" / "images",
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_dir": str(ws),
        "sim_raw_yaml": str(raw_yaml),
        "sim_stylized_yaml": str(sty_yaml),
        "sim_gt_normalization": sim_norm_stats,
        "real_val_gt_normalization": real_norm_stats,
        "consistency_gate": gate_stats,
        "exports": {
            "train_sim_raw": raw_train_stats,
            "train_sim_stylized": sty_train_stats,
            "val_real_bdd100k": real_val_stats,
        },
    }
    (ws / "luong2_workspace_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _default_yolo_trainer(
    data_yaml: str,
    run_name: str,
    project_dir: Path,
    base_weights: str,
    epochs: int,
    imgsz: int,
    batch: int,
    seed: int,
    device: str | None,
) -> str:
    from ultralytics import YOLO

    model = YOLO(base_weights)
    resolved_project = project_dir.resolve()
    train_kwargs: dict[str, Any] = {
        "data": data_yaml,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "seed": seed,
        "project": str(resolved_project),
        "name": run_name,
        "exist_ok": True,
        "verbose": False,
    }
    if device is not None:
        train_kwargs["device"] = device
    model.train(**train_kwargs)
    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", resolved_project / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    return str(best_pt if best_pt.exists() else last_pt)


def run_luong2_downstream_experiment(
    sim_coco_gt_path: str | Path,
    sim_raw_dir: str | Path,
    sim_stylized_dir: str | Path,
    real_val_coco_gt_path: str | Path,
    real_val_dir: str | Path,
    out_dir: str | Path,
    method_name: str = "Luồng 2 Sim2Real -> Real BDD100K Val",
    stylized_verif_preds_path: str | Path | None = None,
    consistency_iou_thr: float = 0.50,
    consistency_same_class: bool = True,
    sim_train_split: str = "train",
    base_weights: str = "yolov8n.pt",
    epochs: int = 25,
    imgsz: int = 640,
    batch: int = 16,
    seed: int = 42,
    conf: float = 0.25,
    nms_iou: float = 0.60,
    retention_conf_thr: float = 0.40,
    device: str | None = None,
    fid_json_path: str | Path | None = None,
    trainer_fn: Callable[..., str] | None = None,
    detector_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end Luồng 2 training on Sim Raw vs Stylized and evaluate on Real BDD100K."""
    root = Path(out_dir)
    ws_manifest = prepare_luong2_yolo_workspace(
        sim_coco_gt_path=sim_coco_gt_path,
        sim_raw_dir=sim_raw_dir,
        sim_stylized_dir=sim_stylized_dir,
        real_val_coco_gt_path=real_val_coco_gt_path,
        real_val_dir=real_val_dir,
        workspace_dir=root / "yolo_workspace",
        stylized_verif_preds_path=stylized_verif_preds_path,
        consistency_iou_thr=consistency_iou_thr,
        consistency_same_class=consistency_same_class,
        sim_train_split=sim_train_split,
    )

    train_runner = trainer_fn or _default_yolo_trainer
    runs_dir = root / "runs"
    ckpt_before = train_runner(
        data_yaml=ws_manifest["sim_raw_yaml"],
        run_name="detector_sim_raw",
        project_dir=runs_dir,
        base_weights=base_weights,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
    )
    ckpt_after = train_runner(
        data_yaml=ws_manifest["sim_stylized_yaml"],
        run_name="detector_sim_stylized",
        project_dir=runs_dir,
        base_weights=base_weights,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
    )

    pred_before_path = root / "prelabels" / "real_bdd100k_from_sim_raw.json"
    pred_after_path = root / "prelabels" / "real_bdd100k_from_sim_stylized.json"

    preds_before = run_yolo_prelabeler(
        image_dir=real_val_dir,
        coco_gt_path=real_val_coco_gt_path,
        output_pred_json=pred_before_path,
        weights=ckpt_before,
        conf=conf,
        nms_iou=nms_iou,
        is_bdd10_weights=True,
        mapping_mode="bdd10",
        imgsz=imgsz,
        device=device,
        detector=detector_factory(ckpt_before) if detector_factory else None,
    )
    preds_after = run_yolo_prelabeler(
        image_dir=real_val_dir,
        coco_gt_path=real_val_coco_gt_path,
        output_pred_json=pred_after_path,
        weights=ckpt_after,
        conf=conf,
        nms_iou=nms_iou,
        is_bdd10_weights=True,
        mapping_mode="bdd10",
        imgsz=imgsz,
        device=device,
        detector=detector_factory(ckpt_after) if detector_factory else None,
    )

    with open(real_val_coco_gt_path, "r", encoding="utf-8") as f:
        raw_real_gt = json.load(f)
    real_gt, real_norm_stats = normalize_coco_gt(raw_real_gt, van_policy="car", min_box_side_px=4.0)

    meta_before = _load_sidecar_meta(pred_before_path)
    meta_after = _load_sidecar_meta(pred_after_path)
    warnings = verify_comparison_integrity(
        meta_before, meta_after, protocol="luong2_real_target"
    )

    fid_summary = None
    if fid_json_path is not None and Path(fid_json_path).exists():
        with open(fid_json_path, "r", encoding="utf-8") as f:
            fid_summary = extract_fid_summary(json.load(f), after_method_hint=method_name)

    eval_meta = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "luong2_real_target",
        "method_name": method_name,
        "real_target_gt_path": str(real_val_coco_gt_path),
        "gt_normalization": real_norm_stats,
        "workspace_manifest": ws_manifest,
        "checkpoint_sim_raw": ckpt_before,
        "checkpoint_sim_stylized": ckpt_after,
        "prelabeler_before_meta": meta_before,
        "prelabeler_after_meta": meta_after,
        "integrity_warnings": warnings,
    }
    report = compare_before_after(
        real_gt,
        preds_before,
        preds_after,
        retention_conf_thr=retention_conf_thr,
        metadata=eval_meta,
        fid_summary=fid_summary,
    )

    metrics_dir = root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_json = metrics_dir / "luong2_real_bdd100k_eval.json"
    out_md = metrics_dir / "luong2_real_bdd100k_eval.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(
        format_markdown_summary(report, method_name=method_name) + "\n", encoding="utf-8"
    )
    return report


def build_unlabeled_coco_manifest(
    image_dir: str | Path,
    output_coco_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a 10-class BDD100K COCO image-only manifest for unlabeled real BDD100K frames."""
    folder = Path(image_dir)
    img_files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    images: list[dict[str, Any]] = []
    for idx, img_p in enumerate(img_files, start=1):
        with Image.open(img_p) as im:
            w, h = im.size
        images.append({"id": idx, "file_name": img_p.name, "width": w, "height": h})

    coco = {
        "info": {"description": f"Unlabeled real target manifest ({folder.name})"},
        "categories": build_coco_categories(),
        "images": images,
        "annotations": [],
    }
    if output_coco_path is not None:
        out_p = Path(output_coco_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")
    return coco


def audit_unlabeled_real_domain(
    real_image_dir: str | Path,
    out_dir: str | Path,
    weights: str = "yolov8m.pt",
    is_bdd10_weights: bool = False,
    mapping_mode: str = "auto",
    infer_coco_rider: bool = False,
    conf: float = 0.25,
    retention_conf_thr: float = 0.40,
    device: str | None = None,
    detector: Any | None = None,
) -> dict[str, Any]:
    """Run pre-labeler on unlabeled Real BDD100K frames and audit class/confidence distribution."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_coco_path = root / "real_bdd100k_unlabeled_coco.json"
    coco = build_unlabeled_coco_manifest(real_image_dir, manifest_coco_path)

    pred_path = root / "real_bdd100k_prelabels.json"
    preds = run_yolo_prelabeler(
        image_dir=real_image_dir,
        coco_gt_path=manifest_coco_path,
        output_pred_json=pred_path,
        weights=weights,
        conf=conf,
        is_bdd10_weights=is_bdd10_weights,
        mapping_mode=mapping_mode,
        infer_coco_rider=infer_coco_rider,
        device=device,
        detector=detector,
    )

    high_conf_preds = [p for p in preds if float(p.get("score", 0.0)) >= retention_conf_thr]
    all_counts = Counter(int(p["category_id"]) for p in preds)
    hi_counts = Counter(int(p["category_id"]) for p in high_conf_preds)
    imgs_with_hi = {int(p["image_id"]) for p in high_conf_preds}

    per_class: dict[str, dict[str, Any]] = {}
    for cid, cname in UNIFIED_CLASSES.items():
        cls_scores = [float(p["score"]) for p in preds if int(p["category_id"]) == cid]
        per_class[cname] = {
            "category_id": cid,
            "num_preds_total": all_counts.get(cid, 0),
            "num_preds_cvat_ready": hi_counts.get(cid, 0),
            "mean_confidence": round(sum(cls_scores) / len(cls_scores), 4) if cls_scores else None,
        }

    num_imgs = len(coco["images"])
    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_image_dir": str(real_image_dir),
        "detector_weights": weights,
        "mapping_mode": mapping_mode,
        "infer_coco_rider": infer_coco_rider,
        "num_real_images": num_imgs,
        "num_predictions_total": len(preds),
        "retention_conf_threshold": retention_conf_thr,
        "num_cvat_ready_prelabels": len(high_conf_preds),
        "avg_cvat_ready_boxes_per_image": round(len(high_conf_preds) / num_imgs, 2)
        if num_imgs > 0
        else 0.0,
        "images_with_cvat_ready_boxes": len(imgs_with_hi),
        "active_detected_classes": [
            cname for cid, cname in UNIFIED_CLASSES.items() if all_counts.get(cid, 0) > 0
        ],
        "per_class_10_bdd100k": per_class,
    }
    (root / "real_bdd100k_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Luồng 2 Sim2Real Downstream & Real-Target BDD100K Verification (Lead 1)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-yolo", help="Export Sim Raw & Stylized COCO GT to YOLO format.")
    p_prep.add_argument("--sim-gt", required=True)
    p_prep.add_argument("--sim-raw-dir", required=True)
    p_prep.add_argument("--sim-stylized-dir", required=True)
    p_prep.add_argument("--real-val-gt", required=True)
    p_prep.add_argument("--real-val-dir", required=True)
    p_prep.add_argument("--workspace-dir", default="runs/luong2_workspace")
    p_prep.add_argument("--stylized-verif-preds", default=None)
    p_prep.add_argument("--consistency-iou", type=float, default=0.50)
    p_prep.add_argument("--sim-split", default="train")

    p_run = sub.add_parser(
        "run-benchmark",
        help="Train paired YOLO detectors (Sim Raw vs Stylized) and evaluate on Real BDD100K Val.",
    )
    p_run.add_argument("--sim-gt", required=True)
    p_run.add_argument("--sim-raw-dir", required=True)
    p_run.add_argument("--sim-stylized-dir", required=True)
    p_run.add_argument("--real-val-gt", required=True)
    p_run.add_argument("--real-val-dir", required=True)
    p_run.add_argument("--out-dir", default="runs/luong2_benchmark")
    p_run.add_argument("--method-name", default="Luồng 2 Sim2Real -> Real BDD100K Val")
    p_run.add_argument("--stylized-verif-preds", default=None)
    p_run.add_argument("--base-weights", default="yolov8n.pt")
    p_run.add_argument("--epochs", type=int, default=25)
    p_run.add_argument("--imgsz", type=int, default=640)
    p_run.add_argument("--batch", type=int, default=16)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--fid-json", default=None)

    p_aud = sub.add_parser(
        "audit-real-unlabeled",
        help="Audit pre-label class coverage & CVAT readiness on unlabeled real BDD100K images.",
    )
    p_aud.add_argument("--real-dir", required=True)
    p_aud.add_argument("--out-dir", default="outputs/metrics/real_bdd100k_audit")
    p_aud.add_argument("--weights", default="weights/yolov8m.pt")
    p_aud.add_argument("--bdd10-weights", action="store_true")
    p_aud.add_argument("--yolo-world", action="store_true")
    p_aud.add_argument("--infer-coco-rider", action="store_true")
    p_aud.add_argument("--conf", type=float, default=0.25)
    p_aud.add_argument("--retention-conf", type=float, default=0.40)
    p_aud.add_argument("--device", default=None)

    args = parser.parse_args()
    if args.command == "prepare-yolo":
        manifest = prepare_luong2_yolo_workspace(
            sim_coco_gt_path=args.sim_gt,
            sim_raw_dir=args.sim_raw_dir,
            sim_stylized_dir=args.sim_stylized_dir,
            real_val_coco_gt_path=args.real_val_gt,
            real_val_dir=args.real_val_dir,
            workspace_dir=args.workspace_dir,
            stylized_verif_preds_path=args.stylized_verif_preds,
            consistency_iou_thr=args.consistency_iou,
            sim_train_split=args.sim_split,
        )
        print(json.dumps(manifest["exports"], indent=2, ensure_ascii=False))
    elif args.command == "run-benchmark":
        report = run_luong2_downstream_experiment(
            sim_coco_gt_path=args.sim_gt,
            sim_raw_dir=args.sim_raw_dir,
            sim_stylized_dir=args.sim_stylized_dir,
            real_val_coco_gt_path=args.real_val_gt,
            real_val_dir=args.real_val_dir,
            out_dir=args.out_dir,
            method_name=args.method_name,
            stylized_verif_preds_path=args.stylized_verif_preds,
            base_weights=args.base_weights,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            device=args.device,
            fid_json_path=args.fid_json,
        )
        print(format_markdown_summary(report, method_name=args.method_name))
    elif args.command == "audit-real-unlabeled":
        audit = audit_unlabeled_real_domain(
            real_image_dir=args.real_dir,
            out_dir=args.out_dir,
            weights=args.weights,
            is_bdd10_weights=args.bdd10_weights,
            mapping_mode="yolo_world" if args.yolo_world else "auto",
            infer_coco_rider=args.infer_coco_rider,
            conf=args.conf,
            retention_conf_thr=args.retention_conf,
            device=args.device,
        )
        print(
            f"Audited {audit['num_real_images']} real BDD100K images -> "
            f"{audit['num_cvat_ready_prelabels']} CVAT-ready boxes across "
            f"{len(audit['active_detected_classes'])} classes: {audit['active_detected_classes']}"
        )


if __name__ == "__main__":
    main()
