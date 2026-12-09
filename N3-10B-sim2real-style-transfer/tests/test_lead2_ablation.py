"""Exercise the evaluation driver without loading a GPU or real detector."""

import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.evaluation import lead2_ablation


def test_complete_manifests_selection_precedes_test_and_reports_do_not_collide(
    tmp_path, monkeypatch
):
    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Detector:
        def __init__(self):
            self.names = {2: "car"}

        def predict(self, **kwargs):
            boxes = SimpleNamespace(
                xyxy=Tensor([[5, 5, 15, 15]]), conf=Tensor([0.9]), cls=Tensor([2])
            )
            return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: Detector()))
    root, sim = tmp_path / "run", tmp_path / "sim"
    sim.mkdir()
    images, annotations, manifest = [], [], []
    for iid, split in enumerate(("train", "val", "test")):
        name = f"i{iid}.png"
        Image.new("RGB", (20, 20)).save(sim / name)
        images.append(
            {"id": iid, "file_name": f"images/{name}", "width": 20, "height": 20, "split": split}
        )
        annotations.append(
            {
                "id": iid,
                "image_id": iid,
                "category_id": 3,
                "bbox": [5, 5, 10, 10],
                "area": 100,
                "iscrowd": 0,
            }
        )
        manifest.append({"image_id": iid, "file_name": name})
    for strength in ("0.30", "0.40"):
        for method in ("off", "gaussian", "smoothstep"):
            folder = root / f"ablation_s{strength}" / method
            folder.mkdir(parents=True)
            for entry in manifest:
                Image.new("RGB", (20, 20)).save(folder / entry["file_name"])
            (folder / "output_manifest.json").write_text(json.dumps(manifest))
    gt = tmp_path / "gt.json"
    gt.write_text(
        json.dumps(
            {"images": images, "annotations": annotations, "categories": [{"id": 3, "name": "car"}]}
        )
    )
    weights = tmp_path / "dummy.pt"
    weights.write_bytes(b"fake checkpoint for driver test")
    original = lead2_ablation.compare_before_after

    def compare(*args, **kwargs):
        if kwargs["metadata"]["split"] == "test":
            assert (root / "metrics/selection.json").is_file()
        return original(*args, **kwargs)

    monkeypatch.setattr(lead2_ablation, "compare_before_after", compare)
    result = lead2_ablation.evaluate_ablation(str(root), str(sim), str(gt), str(weights), "cpu")
    assert result["selection"]["selected_stylized"] == "s0.30_off"
    assert result["selection"]["deployment_choice"] == "raw"
    assert len(list((root / "metrics").glob("*_val.json"))) == 7
    assert (root / "metrics/s0.30_smoothstep_test.json").is_file()
    assert (root / "metrics/s0.40_smoothstep_test.json").is_file()
    assert result["reports"]["test"]["s0.40_smoothstep"]["after"]["mAP_50_95"] == 100

    # A Hybrid pilot can evaluate custom candidates on train/val without touching test.
    hybrid_root = tmp_path / "hybrid"
    custom = {
        "diagnostic": root / "ablation_s0.30/off",
        "fda": root / "ablation_s0.30/off",
        "hybrid_smoothstep": root / "ablation_s0.30/smoothstep",
    }
    hybrid = lead2_ablation.evaluate_ablation(
        str(hybrid_root),
        str(sim),
        str(gt),
        str(weights),
        "cpu",
        custom,
        ("val", "train"),
        ("fda", "hybrid_smoothstep"),
    )
    assert set(hybrid["reports"]) == {"val", "train"}
    assert hybrid["selection"]["selected_stylized"] == "fda"
    assert not list((hybrid_root / "metrics").glob("*_test.json"))
