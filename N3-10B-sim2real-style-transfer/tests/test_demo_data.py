"""Protect pairing, metric scope, and offline QA semantics."""

import json
from zipfile import ZipFile

from PIL import Image

from app.demo_data import catalog, find_asset, metric_rows, qa_panel
from src.qa.matching import match_tp_fp_fn


def test_archive_read_and_active_file_priority(tmp_path):
    folder = tmp_path / "outputs/archives"
    folder.mkdir(parents=True)
    member = "lead2_hybrid_fda_s020/input_fda_trainval/sample.jpg"
    with ZipFile(folder / "lead2_hybrid_fda_s020.zip", "w") as zf:
        zf.writestr(member, b"archived")
    assert find_asset(tmp_path, member).read() == b"archived"
    active = tmp_path / "outputs" / member
    active.parent.mkdir(parents=True)
    active.write_bytes(b"active")
    assert find_asset(tmp_path, member).read() == b"active"
    assert find_asset(tmp_path, member.replace("sample", "missing")) is None
    # Reading an archive must not extract any neighboring files.
    assert list(active.parent.iterdir()) == [active]


def test_pairing_does_not_substitute_similar_run_or_include_test(tmp_path):
    split_dir = tmp_path / "data/splits"
    split_dir.mkdir(parents=True)
    rows = [
        {"id": i, "file_name": f"images/frame{i}.jpg", "split": split}
        for i, split in enumerate(("train", "val", "test"))
    ]
    (split_dir / "manifest.json").write_text(json.dumps({"images": rows}))
    wrong = tmp_path / "outputs/fda_tv3_demo40_b001"
    wrong.mkdir(parents=True)
    (wrong / "frame0.jpg").write_bytes(b"different FDA experiment")
    records = catalog(tmp_path, "background")
    assert [r["id"] for r in records] == [0, 1]
    assert records[0]["assets"]["fda"] is None
    assert catalog(tmp_path / "absent", "background") == []


def test_metrics_keep_split_and_missing_results_separate():
    def score(value):
        return {"after": {"num_images": 8, "mAP_50_95": value}}

    summary = {
        "reports": {
            "val": {"raw": score(51.97), "fda": score(51.58)},
            "train": {"raw": score(15.64)},
        }
    }
    rows = metric_rows(summary, "val", ("raw", "fda", "hybrid_background"))
    assert len(rows) == 2
    assert rows[1]["Δ mAP vs Sim (điểm %)"] == -0.39
    assert rows[1]["Recall (%)"] is None
    assert metric_rows(summary, "test", ("raw", "fda")) == []


def test_qa_matches_by_score_class_and_one_to_one():
    gt = [{"category_id": 2, "bbox": [0, 0, 10, 10]}]
    preds = [
        {"category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.8},
        {"category_id": 3, "bbox": [0, 0, 10, 10], "score": 0.95},
        {"category_id": 2, "bbox": [20, 20, 5, 5], "score": 0.39},
    ]
    panel, counts = qa_panel(Image.new("RGB", (40, 40)), gt, preds, {2: "car"})
    assert counts == {"TP": 1, "FP": 1, "FN": 0, "Ngoài lớp GT": 1}
    assert panel.size == (40, 40)
    tp, fp, fn = match_tp_fp_fn(gt, preds[:2])
    assert tp == [preds[0]] and fp == [preds[1]] and not fn
    assert match_tp_fp_fn(gt, [preds[2]]) == ([], [preds[2]], gt)


def test_empty_gt_is_not_a_missing_annotation_file():
    _, counts = qa_panel(Image.new("RGB", (20, 20)), [], [], {2: "car"})
    assert counts == {"TP": 0, "FP": 0, "FN": 0, "Ngoài lớp GT": 0}
