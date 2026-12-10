"""Unit tests for Lead 1 Week 2 Integrity Audit & Cross-Member Consolidation."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.week2_consolidate import (
    LOCKED_YOLOV8M_SHA256,
    audit_lead2_week2,
    audit_tv3_week2,
    build_consolidated_summary,
    format_consolidated_markdown,
)


def test_audit_tv3_week2_flags_train_class_caveat(tmp_path: Path):
    sim_dir = tmp_path / "data/processed/sim_week2_merged"
    sim_dir.mkdir(parents=True)
    sim_coco = {
        "categories": [
            {"id": 0, "name": "pedestrian"},
            {"id": 2, "name": "car"},
        ],
        "images": [
            {"id": 1, "file_name": "images/a.jpg", "width": 640, "height": 480, "split": "train", "source_dataset": "vkitti2"},
            {"id": 2, "file_name": "images/b.jpg", "width": 640, "height": 480, "split": "val", "source_dataset": "shift"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 50, 50], "area": 2500, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 0, "bbox": [20, 20, 30, 60], "area": 1800, "iscrowd": 0},
        ],
    }
    (sim_dir / "sim_week2_bdd10.json").write_text(json.dumps(sim_coco), encoding="utf-8")

    audit = audit_tv3_week2(tmp_path)
    assert audit["available"] is True
    assert audit["sim_week2"]["splits"]["all"]["num_images"] == 2
    assert audit["sim_week2"]["splits"]["all"]["active_classes"] == 2
    assert audit["sim_week2"]["splits"]["train"]["active_classes"] == 1
    assert any("train split covers 1/10" in c for c in audit["caveats"])


def test_audit_lead2_week2_checks_locked_sha256(tmp_path: Path):
    stage_dir = tmp_path / "outputs/metrics/lead2_week2/background"
    stage_dir.mkdir(parents=True)
    summary = {
        "protocol": {"detector_weights_sha256": LOCKED_YOLOV8M_SHA256},
        "selection": {"selected_candidate": "fda"},
        "reports": {
            "val": {
                "fda": {
                    "metadata": {"integrity_warnings": []},
                    "after": {
                        "num_images": 8,
                        "mAP_50_95": 51.58,
                        "mAP_50": 68.0,
                        "AP_small": 0.0,
                        "AP_medium": 60.06,
                        "AP_large": 55.0,
                        "retention": {"iou_50": {"retention_rate_pct": 94.12, "recall_pct": 91.43}},
                    },
                    "delta": {"mAP_50_95": -0.39},
                }
            }
        },
    }
    (stage_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    res = audit_lead2_week2(tmp_path)
    assert res["all_sha256_verified"] is True
    assert res["stages"]["background"]["sha256_matches_locked"] is True
    assert res["stages"]["background"]["reports"]["val"]["fda"]["mAP_50_95"] == 51.58

    # Wrong SHA should fail verification
    res_bad = audit_lead2_week2(tmp_path, expected_sha256="deadbeef")
    assert res_bad["all_sha256_verified"] is False


def test_build_consolidated_summary_on_real_repo():
    repo_root = Path(__file__).resolve().parents[1]
    summary = build_consolidated_summary(repo_root)
    assert summary["lead2_week2_audit"]["all_sha256_verified"] is True
    assert summary["tv3_week2_audit"]["available"] is True
    assert summary["tv3_week2_audit"]["sim_week2"]["splits"]["all"]["active_classes"] == 10
    assert summary["tv3_week2_audit"]["real_bdd100k_val"]["active_classes"] == 10
    assert len(summary["demo40_leaderboard_all"]) >= 5
    md = format_consolidated_markdown(summary)
    assert "Week 2 Consolidated Metrics & Integrity Audit (Lead 1)" in md
    assert "TV3 Week 2 10-Class Dataset Audit" in md
