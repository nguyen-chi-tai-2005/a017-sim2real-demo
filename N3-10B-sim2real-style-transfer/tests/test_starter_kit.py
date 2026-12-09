"""Automated Smoke & Protocol Tests for Sim2Real 10-Class BDD100K Pipeline (Lead 1).

Verifies:
  1. 10-class BDD100K taxonomy & config synchronization (`experiment.yaml`, `taxonomy_bdd100k.yaml`)
  2. Evaluation edge cases required by mandatory checklist:
     - Perfect predictions (100% mAP & Retention)
     - Wrong class / low-IoU predictions (0% mAP & False Positives)
     - Empty / zero predictions (0.00% mAP, no crash, zero-division safe)
     - Classes & size buckets with 0 GT explicitly marked "N/A"
  3. Before/After ΔmAP calculation, Markdown summary table, and checkpoint mismatch warning
  4. Pre-labeler runner with mock YOLO detector (COCO-80 mapping, metadata sidecar logging)
  5. Consistency Gate preservation statistics per class
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.condition_matching import (
    match_sim_to_real_by_condition,
    merge_coco_datasets,
)
from src.data.prepare_datasets import build_coco_categories
from src.data.taxonomy import UNIFIED_CLASSES, load_taxonomy_config, map_raw_objects_to_bdd100k
from src.evaluation.consistency_gate import filter_corrupted_gt_annotations
from src.evaluation.evaluate_prelabel import (
    compare_before_after,
    evaluate_predictions,
    extract_fid_summary,
    format_markdown_summary,
    load_evaluation_config,
    verify_comparison_integrity,
)
from src.evaluation.gt_normalization import normalize_coco_gt
from src.evaluation.sim2real_downstream import (
    audit_unlabeled_real_domain,
    run_luong2_downstream_experiment,
)
from src.prelabeling.run_prelabeler import (
    disambiguate_coco_riders,
    export_predictions_to_cvat_coco,
    get_checkpoint_class_coverage,
    load_prelabel_config,
    resolve_model_class_map,
    run_yolo_prelabeler,
)
from src.qa.visualize_comparison import render_comparison_panels
from src.style_transfer.diffusion_controlnet import (
    build_spatial_condition_image,
    discover_sim_input_images,
)
from src.style_transfer.fda import run_fda_batch
from src.style_transfer.measure_fid import align_method_keys_to_original


def _sample_coco_gt() -> dict[str, Any]:
    """Build a synthetic 2-image COCO GT covering small (traffic sign) and large (car, truck) boxes."""
    return {
        "info": {"description": "Synthetic test GT"},
        "categories": build_coco_categories(),
        "images": [
            {"id": 1, "file_name": "rgb_00000.jpg", "width": 1242, "height": 375},
            {"id": 2, "file_name": "rgb_00001.jpg", "width": 1242, "height": 375},
        ],
        "annotations": [
            # Large car (120x100 = 12000 >= 96^2)
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [100.0, 120.0, 120.0, 100.0], "area": 12000.0, "iscrowd": 0},
            # Small traffic sign (20x20 = 400 < 32^2)
            {"id": 2, "image_id": 1, "category_id": 9, "bbox": [400.0, 80.0, 20.0, 20.0], "area": 400.0, "iscrowd": 0},
            # Medium truck (60x50 = 3000 in [32^2, 96^2))
            {"id": 3, "image_id": 2, "category_id": 3, "bbox": [300.0, 140.0, 60.0, 50.0], "area": 3000.0, "iscrowd": 0},
        ],
    }


def test_taxonomy_and_experiment_configs_load() -> None:
    tax = load_taxonomy_config("configs/taxonomy_bdd100k.yaml")
    assert len(tax["classes"]) == 10
    assert list(UNIFIED_CLASSES.values()) == [tax["classes"][i] for i in range(10)]

    mapped_vk = map_raw_objects_to_bdd100k(
        [{"category": "Car", "bbox": [10, 10, 50, 40]}, {"category": "Van", "bbox": [0, 0, 30, 30]}],
        dataset_name="vkitti2",
        taxonomy_cfg=tax,
    )
    assert [m["category_id"] for m in mapped_vk] == [2, 2]

    pre_cfg = load_prelabel_config("configs/experiment.yaml")
    eval_cfg = load_evaluation_config("configs/experiment.yaml")
    assert "detector_weights" in pre_cfg
    assert eval_cfg.get("retention_conf_threshold") == 0.40


def test_evaluate_perfect_predictions_and_na_classes() -> None:
    gt = _sample_coco_gt()
    preds = [
        {"image_id": 1, "category_id": 2, "bbox": [100.0, 120.0, 120.0, 100.0], "score": 0.95},
        {"image_id": 1, "category_id": 9, "bbox": [400.0, 80.0, 20.0, 20.0], "score": 0.88},
        {"image_id": 2, "category_id": 3, "bbox": [300.0, 140.0, 60.0, 50.0], "score": 0.91},
    ]
    res = evaluate_predictions(gt, preds, retention_conf_thr=0.40)

    assert res["mAP_50"] == 100.0
    assert res["mAP_50_95"] == 100.0
    assert res["AP_small"] == 100.0
    assert res["AP_medium"] == 100.0
    assert res["AP_large"] == 100.0
    assert res["retention"]["iou_50"]["retention_rate_pct"] == 100.0
    assert res["retention"]["iou_50"]["retained_gt_recall_pct"] == 100.0

    # Active vs 0-GT ("N/A") classes across all 10 BDD100K categories
    assert set(res["active_gt_classes"]) == {"car", "truck", "traffic sign"}
    assert len(res["per_class_10_bdd100k"]) == 10
    assert res["per_class_10_bdd100k"]["bus"]["AP50"] == "N/A"
    assert res["per_class_10_bdd100k"]["rider"]["AP50_95"] == "N/A"


def test_evaluate_wrong_and_empty_predictions() -> None:
    gt = _sample_coco_gt()

    # Case 1: Empty predictions (0 predictions)
    empty_res = evaluate_predictions(gt, [], retention_conf_thr=0.40)
    assert empty_res["mAP_50"] == 0.0
    assert empty_res["mAP_50_95"] == 0.0
    assert empty_res["retention"]["iou_50"]["retention_rate_pct"] == 0.0
    assert empty_res["retention"]["iou_50"]["retained_gt_recall_pct"] == 0.0
    assert empty_res["retention"]["iou_50"]["missed_gt_count"] == 3

    # Case 2: Wrong class (among annotated classes: car=2 predicted as truck=3)
    # non-overlapping box, plus an unannotated-class prediction (bus=4, 0 GT in subset)
    wrong_preds = [
        # Exact location of car (id=2), but predicted as truck (id=3, which is annotated) -> FP
        {"image_id": 1, "category_id": 3, "bbox": [100.0, 120.0, 120.0, 100.0], "score": 0.90},
        # Right class (car=2), but far away -> IoU = 0 -> FP
        {"image_id": 1, "category_id": 2, "bbox": [900.0, 10.0, 50.0, 50.0], "score": 0.85},
        # Unannotated class in this GT (bus=4) -> tracked separately, not counted as annotated FP
        {"image_id": 1, "category_id": 4, "bbox": [10.0, 10.0, 40.0, 40.0], "score": 0.80},
    ]
    wrong_res = evaluate_predictions(gt, wrong_preds, retention_conf_thr=0.40)
    assert wrong_res["mAP_50_95"] == 0.0
    assert wrong_res["retention"]["iou_50"]["retained_count"] == 0
    assert wrong_res["retention"]["iou_50"]["false_positive_above_conf"] == 2
    assert wrong_res["retention"]["iou_50"]["unannotated_class_preds_above_conf"] == 1


def test_compare_before_after_and_integrity_check() -> None:
    gt = _sample_coco_gt()
    preds_before = [
        {"image_id": 1, "category_id": 2, "bbox": [100.0, 120.0, 120.0, 100.0], "score": 0.92},
    ]
    preds_after = [
        {"image_id": 1, "category_id": 2, "bbox": [100.0, 120.0, 120.0, 100.0], "score": 0.94},
        {"image_id": 2, "category_id": 3, "bbox": [300.0, 140.0, 60.0, 50.0], "score": 0.86},
    ]
    report = compare_before_after(gt, preds_before, preds_after, retention_conf_thr=0.40)
    assert report["delta"]["delta_mAP_50_95"] > 0.0
    assert report["delta"]["per_class"]["bus"]["delta_AP50_95"] == "N/A"

    md = format_markdown_summary(report, method_name="FDA (beta=0.01)")
    assert "mAP@[50:95]" in md
    assert "`pedestrian`" in md
    assert "N/A" in md

    warnings = verify_comparison_integrity(
        {"detector_weights": "yolov8m.pt", "detector_weights_sha256": "aaa", "is_bdd10_weights": False, "confidence_threshold": 0.25, "nms_iou_threshold": 0.6},
        {"detector_weights": "yolov8s.pt", "detector_weights_sha256": "bbb", "is_bdd10_weights": False, "confidence_threshold": 0.25, "nms_iou_threshold": 0.6},
    )
    assert len(warnings) == 2
    assert any("detector_weights_sha256" in w for w in warnings)


def test_prelabeler_mock_runner_and_consistency_gate(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for fname in ("rgb_00000.jpg", "rgb_00001.jpg"):
        Image.fromarray(np.zeros((375, 1242, 3), dtype=np.uint8)).save(img_dir / fname)

    gt = _sample_coco_gt()
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    class _FakeTensor:
        def __init__(self, arr: list[Any]) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBoxes:
        xyxy = _FakeTensor([[100.0, 120.0, 220.0, 220.0], [10.0, 10.0, 30.0, 30.0]])
        conf = _FakeTensor([0.91, 0.75])
        # COCO class 2 -> BDD10 car (2); COCO class 16 (dog) -> ignored (None)
        cls = _FakeTensor([2, 16])

    class _FakeResult:
        boxes = _FakeBoxes()

    class _FakeYOLO:
        def predict(self, source: str, **kwargs: Any) -> list[_FakeResult]:
            return [_FakeResult()] if source.endswith("rgb_00000.jpg") else []

    out_pred = tmp_path / "preds" / "pred_before.json"
    preds = run_yolo_prelabeler(
        image_dir=img_dir,
        coco_gt_path=gt_path,
        output_pred_json=out_pred,
        weights="yolov8m.pt",
        detector=_FakeYOLO(),
    )
    assert len(preds) == 1
    assert preds[0]["category_id"] == 2
    assert preds[0]["bbox"] == [100.0, 120.0, 120.0, 100.0]

    meta_file = tmp_path / "preds" / "pred_before.meta.json"
    assert meta_file.exists()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["num_processed_images"] == 2
    assert "rider" in meta["class_coverage"]["missing_classes"]

    cov_bdd = get_checkpoint_class_coverage(is_bdd10_weights=True)
    assert cov_bdd["missing_classes"] == []

    _, gate_stats = filter_corrupted_gt_annotations(
        gt, preds, min_consistency_iou=0.50, require_same_class=True
    )
    assert gate_stats["kept_sim_gt"] == 1
    assert gate_stats["dropped_hallucinated_gt"] == 2
    assert gate_stats["per_class"]["car"]["preservation_rate_pct"] == 100.0
    assert gate_stats["per_class"]["bus"]["preservation_rate_pct"] == "N/A"


def test_tv3_gt_normalization_and_flat_manifest_resolution(tmp_path: Path) -> None:
    """Verify TV3 1..10 category alignment, Van policy, <4px filter, and Lead 2 flat output_manifest."""
    tv3_like_coco = {
        "info": {"description": "TV3 1-indexed sample"},
        "categories": [
            {"id": idx + 1, "name": cname, "supercategory": "object"}
            for idx, cname in UNIFIED_CLASSES.items()
        ],
        "images": [
            {"id": 100008, "file_name": "images/Scene01_rgb_00008.jpg", "width": 1242, "height": 375, "split": "train"},
            {"id": 400008, "file_name": "images/Scene18_rgb_00008.jpg", "width": 1242, "height": 375, "split": "val"},
        ],
        "annotations": [
            # TV3 category_id=3 ('car') -> canonical 2 ('car')
            {"id": 1, "image_id": 100008, "category_id": 3, "bbox": [100.0, 120.0, 80.0, 60.0], "area": 4800.0, "source_label": "Car"},
            # TV3 category_id=4 ('truck') with source_label='Van' -> canonical 2 ('car') under van_policy='car'
            {"id": 2, "image_id": 100008, "category_id": 4, "bbox": [300.0, 140.0, 70.0, 50.0], "area": 3500.0, "source_label": "Van"},
            # Tiny 3x3 artifact -> filtered when min_box_side_px=4.0
            {"id": 3, "image_id": 100008, "category_id": 3, "bbox": [520.0, 188.0, 3.0, 3.0], "area": 9.0, "source_label": "Car"},
        ],
    }

    norm_gt, stats = normalize_coco_gt(tv3_like_coco, van_policy="car", min_box_side_px=4.0, split="all")
    assert stats["detected_1_indexed_categories"] is True
    assert stats["remapped_van_annotations"] == 1
    assert stats["filtered_sub_min_side_annotations"] == 1
    assert stats["zero_gt_image_ids_kept"] == [400008]
    assert [a["category_id"] for a in norm_gt["annotations"]] == [2, 2]

    val_gt, val_stats = normalize_coco_gt(tv3_like_coco, van_policy="car", min_box_side_px=4.0, split="val")
    assert val_stats["num_images_kept"] == 1
    assert len(val_gt["annotations"]) == 0

    # Flat output dir with output_manifest.json (Lead 2 layout)
    flat_dir = tmp_path / "flat_stylized"
    flat_dir.mkdir()
    Image.fromarray(np.zeros((375, 1242, 3), dtype=np.uint8)).save(flat_dir / "Scene01_rgb_00008.jpg")
    Image.fromarray(np.zeros((375, 1242, 3), dtype=np.uint8)).save(flat_dir / "Scene18_rgb_00008.jpg")
    (flat_dir / "output_manifest.json").write_text(
        json.dumps([
            {"image_id": 100008, "file_name": "Scene01_rgb_00008.jpg", "source_file_name": "images/Scene01_rgb_00008.jpg"},
            {"image_id": 400008, "file_name": "Scene18_rgb_00008.jpg", "source_file_name": "images/Scene18_rgb_00008.jpg"},
        ]),
        encoding="utf-8",
    )
    gt_file = tmp_path / "tv3_gt.json"
    gt_file.write_text(json.dumps(tv3_like_coco), encoding="utf-8")

    class _EmptyYOLO:
        def predict(self, source: str, **kwargs: Any) -> list[Any]:
            return []

    out_pred = tmp_path / "flat_preds.json"
    run_yolo_prelabeler(
        image_dir=flat_dir,
        coco_gt_path=gt_file,
        output_pred_json=out_pred,
        detector=_EmptyYOLO(),
    )
    meta = json.loads((tmp_path / "flat_preds.meta.json").read_text(encoding="utf-8"))
    assert meta["num_processed_images"] == 2
    assert meta["num_missing_images"] == 0


def test_bdd10_named_mapping_yolo_world_and_rider_disambiguation() -> None:
    """Verify arbitrary-order BDD100K checkpoints, YOLO-World 10-class mode, and COCO rider rule."""
    alphabetical_bdd_names = {
        0: "bike",
        1: "bus",
        2: "car",
        3: "motor",
        4: "person",
        5: "rider",
        6: "traffic_light",
        7: "traffic_sign",
        8: "train",
        9: "truck",
    }
    mode, cmap = resolve_model_class_map(alphabetical_bdd_names, is_bdd10_weights=False, mapping_mode="auto")
    assert mode == "bdd100k_10class_named"
    assert cmap[0] == 7  # bike -> bicycle
    assert cmap[2] == 2  # car -> car
    assert cmap[5] == 1  # rider -> rider
    assert cmap[7] == 9  # traffic_sign -> traffic sign
    assert cmap[9] == 3  # truck -> truck

    yw_cov = get_checkpoint_class_coverage(mapping_mode="yolo_world")
    assert yw_cov["missing_classes"] == []
    assert yw_cov["partial_classes"] == []
    assert len(yw_cov["supported_classes"]) == 10

    raw_coco_preds = [
        # Person mounted on bicycle -> should become rider (ID 1)
        {"image_id": 1, "category_id": 0, "bbox": [105.0, 100.0, 30.0, 60.0], "score": 0.88},
        {"image_id": 1, "category_id": 7, "bbox": [100.0, 130.0, 40.0, 40.0], "score": 0.84},
        # Standalone pedestrian far away -> stays pedestrian (ID 0)
        {"image_id": 1, "category_id": 0, "bbox": [500.0, 110.0, 25.0, 65.0], "score": 0.90},
    ]
    disamb = disambiguate_coco_riders(raw_coco_preds)
    assert [p["category_id"] for p in disamb] == [1, 7, 0]


def test_sim_depth_and_seg_gbuffer_conditioning(tmp_path: Path) -> None:
    """Verify VKITTI2 16-bit metric depth (with 65535 sky) & segmentation G-buffer loading."""
    rgb_dir = tmp_path / "rgb"
    depth_dir = tmp_path / "depth"
    seg_dir = tmp_path / "seg"
    for d in (rgb_dir, depth_dir, seg_dir):
        d.mkdir()

    rgb_path = rgb_dir / "Scene01_clone_Camera_0_rgb_00008.jpg"
    orig_np = np.zeros((64, 128, 3), dtype=np.uint8)
    orig_pil = Image.fromarray(orig_np)
    orig_pil.save(rgb_path)

    # Metric depth in cm: upper half sky (65535), lower half near road/car (500..2000 cm)
    depth_u16 = np.full((64, 128), 65535, dtype=np.uint16)
    depth_u16[32:, :64] = 500
    depth_u16[32:, 64:] = 2000
    Image.fromarray(depth_u16).save(depth_dir / "Scene01_clone_Camera_0_depth_00008.png")

    seg_rgb = np.full((64, 128, 3), 120, dtype=np.uint8)
    Image.fromarray(seg_rgb).save(seg_dir / "Scene01_clone_Camera_0_classgt_00008.png")

    depth_cond = build_spatial_condition_image(
        orig_pil, orig_np, rgb_path, condition_type="depth", condition_dir=depth_dir
    )
    depth_cond_np = np.asarray(depth_cond)
    assert depth_cond.size == (128, 64)
    assert depth_cond_np.shape == (64, 128, 3)
    # Sky must be 0, near object (500cm) brighter than far object (2000cm)
    assert int(depth_cond_np[10, 10, 0]) == 0
    assert int(depth_cond_np[48, 20, 0]) > int(depth_cond_np[48, 100, 0])

    seg_cond = build_spatial_condition_image(
        orig_pil, orig_np, rgb_path, condition_type="seg", condition_dir=seg_dir
    )
    assert np.asarray(seg_cond).shape == (64, 128, 3)


def test_luong2_downstream_real_target_and_qa_visualizer(tmp_path: Path) -> None:
    """Verify closed-loop Luồng 2 Real-BDD100K benchmark, FID merge, and fixed QA 3-col tool."""
    sim_raw_dir = tmp_path / "sim_raw"
    sim_sty_dir = tmp_path / "sim_sty_flat"
    real_val_dir = tmp_path / "real_bdd_val"
    for d in (sim_raw_dir / "images", sim_sty_dir, real_val_dir):
        d.mkdir(parents=True)

    # Save 1 nested Sim image, 1 flat Stylized image + output_manifest, and 1 Real BDD100K val image
    Image.fromarray(np.zeros((375, 1242, 3), dtype=np.uint8)).save(
        sim_raw_dir / "images" / "Scene01_rgb_00008.jpg"
    )
    Image.fromarray(np.full((375, 1242, 3), 40, dtype=np.uint8)).save(
        sim_sty_dir / "Scene01_rgb_00008.jpg"
    )
    (sim_sty_dir / "output_manifest.json").write_text(
        json.dumps([{"image_id": 101, "file_name": "Scene01_rgb_00008.jpg"}]),
        encoding="utf-8",
    )
    Image.fromarray(np.full((720, 1280, 3), 80, dtype=np.uint8)).save(
        real_val_dir / "bdd_real_0001.jpg"
    )

    # TV3-style 1-indexed Sim GT (category_id=3 -> canonical 2 'car')
    sim_gt = {
        "categories": [
            {"id": idx + 1, "name": cname, "supercategory": "driving"}
            for idx, cname in UNIFIED_CLASSES.items()
        ],
        "images": [
            {
                "id": 101,
                "file_name": "images/Scene01_rgb_00008.jpg",
                "width": 1242,
                "height": 375,
                "split": "train",
            }
        ],
        "annotations": [
            {"id": 1, "image_id": 101, "category_id": 3, "bbox": [100.0, 120.0, 80.0, 60.0], "area": 4800.0},
            {"id": 2, "image_id": 101, "category_id": 3, "bbox": [400.0, 150.0, 50.0, 40.0], "area": 2000.0},
        ],
    }
    sim_gt_path = tmp_path / "sim_gt.json"
    sim_gt_path.write_text(json.dumps(sim_gt), encoding="utf-8")

    # Consistency verification predictions keep box #1 and drop hallucinated box #2
    verif_preds = [{"image_id": 101, "category_id": 2, "bbox": [100.0, 120.0, 80.0, 60.0], "score": 0.9}]
    verif_path = tmp_path / "verif_preds.json"
    verif_path.write_text(json.dumps(verif_preds), encoding="utf-8")

    # Test fixed QA visualizer on 1-indexed nested Sim + flat Stylized directory
    qa_out = tmp_path / "qa_panels"
    n_panels = render_comparison_panels(
        sim_dir=sim_raw_dir,
        stylized_dir=sim_sty_dir,
        coco_gt_path=sim_gt_path,
        pred_before_path=verif_path,
        pred_after_path=verif_path,
        out_dir=qa_out,
    )
    assert n_panels == 1
    assert (qa_out / "compare_Scene01_rgb_00008.jpg").exists()
    assert (qa_out / "cvat_audit_sheet.csv").exists()

    cvat_json = tmp_path / "cvat_import.json"
    cvat_doc = export_predictions_to_cvat_coco(sim_gt_path, verif_preds, cvat_json, min_conf=0.40)
    assert cvat_json.exists()
    assert len(cvat_doc["categories"]) == 10
    assert cvat_doc["images"][0]["file_name"] == "Scene01_rgb_00008.jpg"
    assert len(cvat_doc["annotations"]) == 1

    # Real BDD100K validation GT (canonical 0..9: car=2, rider=1)
    real_gt = {
        "categories": build_coco_categories(),
        "images": [{"id": 1, "file_name": "bdd_real_0001.jpg", "width": 1280, "height": 720}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [200.0, 300.0, 150.0, 100.0], "area": 15000.0},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [500.0, 320.0, 50.0, 90.0], "area": 4500.0},
        ],
    }
    real_gt_path = tmp_path / "real_bdd_val_gt.json"
    real_gt_path.write_text(json.dumps(real_gt), encoding="utf-8")

    fid_payload = {
        "exploratory": True,
        "image_counts": {"sim": 40, "real": 10},
        "results": [
            {"Method": "Original Synthetic", "FID": 395.91},
            {"Method": "FDA 0.005", "FID": 376.37},
        ],
    }
    fid_path = tmp_path / "fid.json"
    fid_path.write_text(json.dumps(fid_payload), encoding="utf-8")
    assert extract_fid_summary(fid_payload)["delta_fid"] == -19.54

    def _fake_trainer(run_name: str, project_dir: Path, **kwargs: Any) -> str:
        ckpt = project_dir / run_name / "best.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(run_name.encode("utf-8"))
        return str(ckpt)

    class _FakeTensor:
        def __init__(self, arr: list[Any]) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _DownstreamDetector:
        names = UNIFIED_CLASSES

        def __init__(self, ckpt_path: str) -> None:
            self.is_stylized = "stylized" in ckpt_path

        def predict(self, source: str, **kwargs: Any) -> list[Any]:
            class _Boxes:
                xyxy = (
                    _FakeTensor([[200.0, 300.0, 350.0, 400.0], [500.0, 320.0, 550.0, 410.0]])
                    if self.is_stylized
                    else _FakeTensor([[200.0, 300.0, 350.0, 400.0]])
                )
                conf = _FakeTensor([0.92, 0.85]) if self.is_stylized else _FakeTensor([0.88])
                cls = _FakeTensor([2, 1]) if self.is_stylized else _FakeTensor([2])

            class _Res:
                boxes = _Boxes()

            return [_Res()]

    report = run_luong2_downstream_experiment(
        sim_coco_gt_path=sim_gt_path,
        sim_raw_dir=sim_raw_dir,
        sim_stylized_dir=sim_sty_dir,
        real_val_coco_gt_path=real_gt_path,
        real_val_dir=real_val_dir,
        out_dir=tmp_path / "luong2_out",
        method_name="Luồng 2 · FDA 0.005 -> Real BDD100K",
        stylized_verif_preds_path=verif_path,
        fid_json_path=fid_path,
        trainer_fn=_fake_trainer,
        detector_factory=_DownstreamDetector,
    )
    assert report["metadata"]["protocol"] == "luong2_real_target"
    assert report["metadata"]["integrity_warnings"] == []
    assert report["before"]["mAP_50_95"] == 50.0
    assert report["after"]["mAP_50_95"] == 100.0
    assert report["delta"]["delta_mAP_50_95"] == 50.0
    assert report["domain_gap_fid"]["delta_fid"] == -19.54
    ws_exports = report["metadata"]["workspace_manifest"]["exports"]
    assert ws_exports["train_sim_raw"]["num_boxes_exported"] == 2
    assert ws_exports["train_sim_stylized"]["num_boxes_exported"] == 1

    audit = audit_unlabeled_real_domain(
        real_image_dir=real_val_dir,
        out_dir=tmp_path / "real_audit",
        is_bdd10_weights=True,
        detector=_DownstreamDetector("stylized"),
    )
    assert audit["num_real_images"] == 1
    assert audit["num_cvat_ready_prelabels"] == 2
    assert set(audit["active_detected_classes"]) == {"rider", "car"}


def test_condition_matched_retrieval_fda_pairing_and_multi_source_merge(tmp_path: Path) -> None:
    """Verify Week 2 Condition-Matched Sim->Real search, leakage exclusion, FDA pairing, and VKITTI2+SHIFT merge."""
    sim_dir = tmp_path / "sim_multi" / "images"
    real_ref_dir = tmp_path / "real_ref"
    real_eval_dir = tmp_path / "real_eval_val"
    for d in (sim_dir, real_ref_dir, real_eval_dir):
        d.mkdir(parents=True)

    # 1 bright daytime clone Sim frame (~180 luma) and 1 darker sunset Sim frame (~65 luma)
    Image.fromarray(np.full((32, 48, 3), 180, dtype=np.uint8)).save(
        sim_dir / "Scene01_clone_Camera_0_rgb_00008.jpg"
    )
    Image.fromarray(np.full((32, 48, 3), 65, dtype=np.uint8)).save(
        sim_dir / "Scene01_sunset_Camera_0_rgb_00013.jpg"
    )

    # Real candidates:
    # - video b1111111-11111111: bright daytime (~175 luma)
    # - video b2222222-22222222: twilight/dawn_dusk (~68 luma)
    # - video b9999999-99999999: also in real_eval_dir -> MUST be excluded for video leakage!
    Image.fromarray(np.full((36, 64, 3), 175, dtype=np.uint8)).save(
        real_ref_dir / "b1111111-11111111-0000001.jpg"
    )
    Image.fromarray(np.full((36, 64, 3), 68, dtype=np.uint8)).save(
        real_ref_dir / "b2222222-22222222-0000001.jpg"
    )
    Image.fromarray(np.full((36, 64, 3), 179, dtype=np.uint8)).save(
        real_ref_dir / "b9999999-99999999-0000001.jpg"
    )
    # Different frame from same video b9999999-99999999 in held-out Real eval set
    Image.fromarray(np.full((36, 64, 3), 150, dtype=np.uint8)).save(
        real_eval_dir / "b9999999-99999999-0000009.jpg"
    )

    manifest = match_sim_to_real_by_condition(
        sim_dir=tmp_path / "sim_multi",
        real_ref_dir=real_ref_dir,
        exclude_real_dir=real_eval_dir,
    )
    assert manifest["summary"]["num_real_filtered_for_leakage"] == 1
    assert manifest["summary"]["num_real_eligible"] == 2
    pairs = manifest["pairs"]
    assert pairs["images/Scene01_clone_Camera_0_rgb_00008.jpg"] == "b1111111-11111111-0000001.jpg"
    assert pairs["images/Scene01_sunset_Camera_0_rgb_00013.jpg"] == "b2222222-22222222-0000001.jpg"

    pairs_json = tmp_path / "condition_pairs.json"
    pairs_json.write_text(json.dumps(manifest), encoding="utf-8")

    # Feed condition_pairs.json directly into FDA batch runner
    fda_out = tmp_path / "fda_cond_b001"
    fda_report = run_fda_batch(
        sim_dir=tmp_path / "sim_multi",
        real_dir=real_ref_dir,
        outputs={0.01: fda_out},
        pairs_manifest=pairs_json,
    )
    assert fda_report["pairing_mode"] == "condition_matched"
    recorded = {
        row["file_name"]: row["reference"] for row in fda_report["methods"]["fda_0.01"]["images"]
    }
    assert recorded == pairs

    # Verify nested FDA output discovery for Hybrid FDA -> ControlNet and flat/nested Clean-FID key alignment
    _, discovered = discover_sim_input_images(fda_out)
    assert [rel for rel, _ in discovered] == sorted(pairs.keys())

    nested_orig = {k: Path(k) for k in pairs}
    flat_controlnet = {Path(k).name: Path(Path(k).name) for k in pairs}
    aligned = align_method_keys_to_original(nested_orig, flat_controlnet, "ControlNet")
    assert aligned.keys() == nested_orig.keys()

    # Verify multi-source VKITTI2 (1-indexed) + SHIFT (0-indexed) COCO merger covers >= 7 classes cleanly
    vk_coco = {
        "categories": [
            {"id": i + 1, "name": n} for i, n in UNIFIED_CLASSES.items()
        ],
        "images": [
            {"id": 100008, "file_name": "images/Scene01_clone_Camera_0_rgb_00008.jpg", "width": 1242, "height": 375, "split": "train"}
        ],
        "annotations": [
            {"id": 1, "image_id": 100008, "category_id": 3, "bbox": [10, 10, 80, 50], "area": 4000, "source_label": "Car"},
            {"id": 2, "image_id": 100008, "category_id": 4, "bbox": [120, 10, 90, 60], "area": 5400, "source_label": "Truck"},
        ],
    }
    shift_coco = {
        "categories": build_coco_categories(),
        "images": [
            {"id": 1, "file_name": "images/shift_clear_0001.jpg", "width": 1280, "height": 720, "split": "train"}
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": cid, "bbox": [10 * (cid + 1), 20, 24, 24], "area": 576}
            for cid in (0, 1, 6, 7, 8, 9)
        ],
    }
    vk_path = tmp_path / "vk.json"
    sh_path = tmp_path / "sh.json"
    vk_path.write_text(json.dumps(vk_coco), encoding="utf-8")
    sh_path.write_text(json.dumps(shift_coco), encoding="utf-8")

    merged = merge_coco_datasets([("vkitti2", vk_path), ("shift", sh_path)], tmp_path / "merged.json")
    assert merged["info"]["num_images"] == 2
    assert merged["info"]["num_annotations"] == 8
    assert merged["info"]["num_active_classes"] == 8
    assert len({im["id"] for im in merged["images"]}) == 2
    assert len({an["id"] for an in merged["annotations"]}) == 8



