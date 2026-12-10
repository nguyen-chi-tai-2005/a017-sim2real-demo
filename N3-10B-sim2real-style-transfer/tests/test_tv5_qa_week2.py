"""Unit tests for TV5 Week 2 Multi-Method Small-Object QA, CVAT Audit & Demo Loaders."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from app.demo_data import luong2_gallery, tv5_qa_summary, week2_summary
from src.qa.cvat_audit_analytics import (
    analyze_methods_and_build_cvat_sheet,
    compute_human_cvat_summary,
)


def test_analyze_methods_and_build_cvat_sheet(tmp_path: Path):
    gt = {
        "categories": [{"id": 2, "name": "car"}],
        "images": [
            {"id": 1, "file_name": "images/img1.jpg", "width": 640, "height": 480, "split": "train"},
        ],
        "annotations": [
            # Small box (20x20 = 400 < 1024)
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
            # Large box
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [100, 100, 120, 120], "area": 14400, "iscrowd": 0},
        ],
    }
    gt_p = tmp_path / "gt.json"
    gt_p.write_text(json.dumps(gt), encoding="utf-8")

    # Raw misses the small box; FDA rescues it!
    pred_raw = [{"image_id": 1, "category_id": 2, "bbox": [100, 100, 120, 120], "score": 0.9}]
    pred_fda = [
        {"image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20], "score": 0.8},
        {"image_id": 1, "category_id": 2, "bbox": [100, 100, 120, 120], "score": 0.9},
    ]
    raw_p = tmp_path / "raw.json"
    fda_p = tmp_path / "fda.json"
    raw_p.write_text(json.dumps(pred_raw), encoding="utf-8")
    fda_p.write_text(json.dumps(pred_fda), encoding="utf-8")

    out_csv = tmp_path / "audit.csv"
    out_json = tmp_path / "summary.json"
    summary = analyze_methods_and_build_cvat_sheet(
        gt_path=gt_p,
        pred_raw_path=raw_p,
        method_preds={"fda_001": fda_p},
        out_csv=out_csv,
        out_summary_json=out_json,
    )
    assert summary["gt_small_total"] == 1
    assert summary["methods"]["raw"]["fn_small"] == 1
    assert summary["methods"]["fda_001"]["fn_small"] == 0
    assert summary["methods"]["fda_001"]["rescue_imgs"] == 1
    assert summary["priority_counts"]["P1_high"] == 1
    assert out_csv.is_file() and out_json.is_file()


def test_compute_human_cvat_summary(tmp_path: Path):
    csv_p = tmp_path / "cvat.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["file_name", "human_keep_boxes", "human_adjust_boxes", "human_delete_boxes", "human_add_boxes"],
        )
        w.writeheader()
        w.writerow({"file_name": "a.jpg", "human_keep_boxes": 8, "human_adjust_boxes": 1, "human_delete_boxes": 1, "human_add_boxes": 2})
        w.writerow({"file_name": "b.jpg", "human_keep_boxes": "", "human_adjust_boxes": "", "human_delete_boxes": "", "human_add_boxes": ""})

    res = compute_human_cvat_summary(csv_p)
    assert res["reviewed_images"] == 1
    assert res["human_strict_retention_pct"] == 80.0
    assert res["human_usable_retention_pct"] == 90.0


def test_demo_week2_loaders_on_real_repo():
    root = Path(__file__).resolve().parents[1]
    assert week2_summary(root).get("tv3_week2_audit", {}).get("available") is True
    assert tv5_qa_summary(root).get("gt_small_total") == 242
    assert len(luong2_gallery(root)) == 4
