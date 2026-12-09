"""Evaluate fixed Lead 2 protection candidates with the team's existing evaluator.

All candidates share checkpoint, thresholds, image IDs and split. Selection is
computed from validation alone and written before any test metrics are computed.
Raw Sim is retained as a deployment fallback if validation is not improved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from src.evaluation.evaluate_prelabel import (
    compare_before_after,
    format_markdown_summary,
    verify_comparison_integrity,
)
from src.evaluation.gt_normalization import normalize_coco_gt
from src.prelabeling.run_prelabeler import run_yolo_prelabeler


def evaluate_ablation(
    run_root: str,
    sim_dir: str,
    coco_gt: str,
    weights: str,
    device: str,
    candidate_dirs: dict[str, Path] | None = None,
    evaluation_splits: tuple[str, ...] = ("val", "train", "all", "test"),
    selection_candidates: tuple[str, ...] | None = None,
) -> dict:
    from ultralytics import YOLO

    root = Path(run_root)
    metrics = root / "metrics"
    if metrics.exists() and any(metrics.iterdir()):
        raise ValueError("Use a fresh metrics directory; evaluation already exists")
    candidates = (
        candidate_dirs
        if candidate_dirs is not None
        else {
            f"s{strength}_{method}": root / f"ablation_s{strength}" / method
            for strength in ("0.30", "0.40")
            for method in ("off", "gaussian", "smoothstep")
        }
    )
    if not candidates or "raw" in candidates:
        raise ValueError("Specify candidates with names distinct from raw")
    eligible = set(selection_candidates) if selection_candidates is not None else set(candidates)
    if not eligible or not eligible <= set(candidates):
        raise ValueError("Selection candidates must be a nonempty subset of evaluated candidates")
    if any(not name.replace("_", "").replace(".", "").isalnum() for name in candidates):
        raise ValueError("Candidate names may only contain letters, digits, underscores and dots")
    if "val" not in evaluation_splits or not set(evaluation_splits) <= {
        "val",
        "train",
        "all",
        "test",
    }:
        raise ValueError("Require val and valid evaluation split names")
    rule = (
        "Highest val mAP_50_95; ties prefer candidate input order. Keep raw if no strict improvement."
        if candidate_dirs is not None
        else "Highest val mAP_50_95; ties prefer off, then Gaussian, then smoothstep; "
        "within method prefer strength 0.30. Keep raw if no strict improvement."
    )
    raw_gt = json.loads(Path(coco_gt).read_text(encoding="utf-8"))
    expected_ids = {int(im["id"]) for im in raw_gt["images"]}
    for name, folder in candidates.items():
        manifest = json.loads((folder / "output_manifest.json").read_text())
        if (
            len(manifest) != len(expected_ids)
            or {int(row["image_id"]) for row in manifest} != expected_ids
        ):
            raise ValueError(f"Incomplete or duplicate image manifest: {name}")
        if any(not (folder / row["file_name"]).is_file() for row in manifest):
            raise ValueError(f"Missing output image: {name}")
    # Save fixed candidate and eligibility rules before looking at results.
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidates": list(candidates),
        "selection": rule,
        "evaluation_splits": list(evaluation_splits),
        "selection_candidates": [name for name in candidates if name in eligible],
        "confidence": 0.25,
        "nms_iou": 0.60,
        "imgsz": 640,
        "retention_confidence": 0.40,
        "retention_iou": [0.50, 0.75],
        "weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
        "gt_sha256": hashlib.sha256(Path(coco_gt).read_bytes()).hexdigest(),
        "library_versions": {name: version(name) for name in ("ultralytics", "torch", "numpy")},
        "limits": "Exploratory demo40 only; car/truck GT. Val has only one small GT box. "
        "Original test baseline was already reported, so this is not a pristine holdout study.",
    }
    metrics.mkdir(parents=True)
    (metrics / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    model = YOLO(weights)
    predictions, metas = {}, {}
    for name, folder in {"raw": Path(sim_dir), **candidates}.items():
        dest = root / "prelabels" / f"{name}.json"
        predictions[name] = run_yolo_prelabeler(
            folder,
            coco_gt,
            dest,
            weights=weights,
            conf=0.25,
            nms_iou=0.60,
            imgsz=640,
            device=device,
            detector=model,
            mapping_mode="coco80",
            infer_coco_rider=False,
        )
        meta = json.loads(dest.with_suffix(".meta.json").read_text())
        if meta["num_processed_images"] != len(expected_ids) or meta["num_missing_images"]:
            raise ValueError(f"Incomplete detector run: {name}")
        if meta["detector_weights_sha256"] != protocol["weights_sha256"]:
            raise ValueError("Checkpoint hash changed")
        metas[name] = meta
        print(f"Prelabels {name}: {len(predictions[name])} boxes", flush=True)
    reports: dict[str, dict] = {}

    def score(split: str) -> None:
        gt, norm = normalize_coco_gt(raw_gt, van_policy="car", min_box_side_px=4.0, split=split)
        reports[split] = {}
        for name in ("raw", *candidates):
            warnings = verify_comparison_integrity(metas["raw"], metas[name])
            if warnings:
                raise ValueError(f"Integrity failure: {warnings}")
            metadata = {
                "method_name": name,
                "split": split,
                "gt_normalization": norm,
                "prelabeler_before_meta": metas["raw"],
                "prelabeler_after_meta": metas[name],
                "integrity_warnings": warnings,
            }
            report = compare_before_after(
                gt,
                predictions["raw"],
                predictions[name],
                metadata=metadata,
                retention_conf_thr=0.40,
                retention_iou_thrs=(0.50, 0.75),
            )
            reports[split][name] = report
            (metrics / f"{name}_{split}.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            (metrics / f"{name}_{split}.md").write_text(
                format_markdown_summary(report, f"{name} ({split})"),
                encoding="utf-8",
            )
        print(f"Scored split: {split}", flush=True)

    score("val")
    method_priority = {"off": 0, "gaussian": 1, "smoothstep": 2}
    ordered = (
        list(candidates)
        if candidate_dirs is not None
        else sorted(candidates, key=lambda name: (method_priority[name.split("_")[1]], name))
    )
    winner = max(
        (name for name in ordered if name in eligible),
        key=lambda name: reports["val"][name]["after"]["mAP_50_95"],
    )
    raw_val = reports["val"]["raw"]["after"]["mAP_50_95"]
    best_val = reports["val"][winner]["after"]["mAP_50_95"]
    selection = {
        "selected_stylized": winner,
        "val_mAP": best_val,
        "raw_val_mAP": raw_val,
        "deployment_choice": winner if best_val > raw_val else "raw",
        "rule": protocol["selection"],
        "selected_before_test_scoring": True,
    }
    (metrics / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    for split in evaluation_splits:
        if split != "val":
            score(split)
    lines = [
        f"# Lead 2: paired style-transfer ablation ({len(expected_ids)} images)",
        "",
        "Validation selection: `"
        + winner
        + "`. Deployment choice: `"
        + selection["deployment_choice"]
        + "` (raw is retained unless val improves).",
        "",
        (
            "Same YOLOv8m SHA256, conf=0.25, NMS IoU=0.60, imgsz=640. "
            + "Retention/recall at conf=0.40 and IoU=0.50."
        ),
        "",
        protocol["limits"],
        "",
    ]
    for split in ("val", *(s for s in evaluation_splits if s != "val")):
        lines += [
            f"## {split}",
            "",
            "| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, report in reports[split].items():
            a = report["after"]
            recall = a["retention"]["iou_50"]["retained_gt_recall_pct"]
            lines.append(
                f"| {name} | {a['mAP_50_95']} | "
                f"{report['delta']['delta_mAP_50_95']} | {a['AP_small']} | "
                f"{a['AP_medium']} | {recall} |"
            )
        lines.append("")
    (metrics / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"protocol": protocol, "selection": selection, "reports": reports}
    (metrics / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default="outputs/lead2_demo40")
    parser.add_argument("--sim-dir", default="data/raw/TV3_delivery/data/processed/demo40")
    parser.add_argument(
        "--coco-gt",
        default=("data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json"),
    )
    parser.add_argument("--weights", default="weights/yolov8m.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help="NAME=DIR in tie-break order; overrides default six candidates",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "train", "all", "test"],
        choices=["val", "train", "all", "test"],
    )
    parser.add_argument(
        "--select-from",
        nargs="+",
        default=None,
        help="Eligible candidates; exclude reconstruction diagnostics from selection",
    )
    args = parser.parse_args()
    custom = None
    if args.candidate:
        custom = {}
        for item in args.candidate:
            name, separator, path = item.partition("=")
            if not separator or not name or not path or name in custom:
                parser.error("Candidates require unique NAME=DIR entries")
            custom[name] = Path(path)
    evaluate_ablation(
        args.run_root,
        args.sim_dir,
        args.coco_gt,
        args.weights,
        args.device,
        custom,
        tuple(args.splits),
        tuple(args.select_from) if args.select_from is not None else None,
    )


if __name__ == "__main__":
    main()
