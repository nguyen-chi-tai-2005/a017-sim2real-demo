import hashlib
from pathlib import Path

import pytest
from PIL import Image

from src.style_transfer.fda_handoff import build_handoff_manifest


@pytest.fixture
def batch(tmp_path: Path):
    roots = (tmp_path / "sim", tmp_path / "fda")
    name = "images/Scene20/frame.png"
    for root, color in zip(roots, ("black", "gray")):
        (root / name).parent.mkdir(parents=True)
        Image.new("RGB", (16, 12), color).save(root / name)
    source_sha = hashlib.sha256((roots[0] / name).read_bytes()).hexdigest()
    coco = {"images": [{
        "id": 9, "file_name": name, "width": 16, "height": 12, "sha256": source_sha,
        "source_dataset": "vkitti2", "split": "test",
    }]}
    pairs = {name: "images/reference.jpg"}
    report = {"pairing_mode": "condition_matched", "methods": {"fda_0.01": {
        "images": [{"file_name": name, "reference": pairs[name], "status": "ok"}],
    }}}
    return name, roots, coco, pairs, report


def test_fda_handoff_preserves_coco_id_paths_and_digests(batch):
    name, roots, coco, pairs, report = batch
    [row] = build_handoff_manifest(coco, pairs, report, *roots)
    assert row["image_id"] == 9 and row["split"] == "test"
    assert row["file_name"] == row["source_file_name"] == name
    assert row["input_sha256"] == coco["images"][0]["sha256"]
    assert row["output_sha256"] == hashlib.sha256((roots[1] / name).read_bytes()).hexdigest()


@pytest.mark.parametrize(("drift", "message"), [
    ("missing", "FDA file set mismatch"),
    ("size", "COCO raster size mismatch"),
    ("hash", "Source SHA-256 mismatch"),
    ("pair", "one successful matching reference"),
])
def test_fda_handoff_rejects_inconsistent_inputs(batch, drift, message):
    name, roots, coco, pairs, report = batch
    if drift == "missing":
        (roots[1] / name).unlink()
    elif drift == "size":
        Image.new("RGB", (8, 8)).save(roots[1] / name)
    elif drift == "hash":
        coco["images"][0]["sha256"] = "0" * 64
    else:
        report["methods"]["fda_0.01"]["images"][0]["reference"] = "another.jpg"
    with pytest.raises(ValueError, match=message):
        build_handoff_manifest(coco, pairs, report, *roots)
