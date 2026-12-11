"""Cheap best-of-N seed policy for Klein Harmonized.

Generate with the primary seed first; only if the Klein-colour (vivid) composition fails the check is the
next seed tried. The check needs no ground truth:

* ``lost``     - YOLOv8m vehicle boxes on the SIM frame (conf >= 0.4) not found again (IoU < 0.5),
* ``extra``    - new boxes on the composed output that the SIM frame does not have (likely hallucinations),
* ``rollback`` - share of Klein pixels Klein-First rollback had to undo.

Chosen on 16 TEST/VAL frames: seed 31337 first, 2024 / 7 as fallbacks; ~1.7 generations per frame instead of 5.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

SEED_ORDER = (31337, 2024, 7)
MAX_ROLLBACK = 0.05


def passes(score: dict, max_rollback: float = MAX_ROLLBACK) -> bool:
    return score["lost_sim_boxes"] == 0 and score["extra_boxes"] == 0 and score["rollback_fraction"] <= max_rollback


def rank_key(score: dict) -> tuple:
    """Fallback order when no seed passes: never lose a box, then fewest new boxes, then least rollback."""
    return score["lost_sim_boxes"], score["extra_boxes"], score["rollback_fraction"]


def pick(scores: dict) -> int:
    return min(scores, key=lambda seed: rank_key(scores[seed]))


class SeedChecker:
    """SegFormer-b0 + YOLOv8m, both small enough to stay resident next to the Klein pipeline."""

    def __init__(self, root: Path):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        from src.style_transfer.klein_protection import checker_provenance

        torch.set_num_threads(4)
        checker_provenance(root)
        folder = root / "weights/segformer_b0_cityscapes"
        self.processor = SegformerImageProcessor.from_pretrained(folder, local_files_only=True)
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(folder, local_files_only=True).eval()
        os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "outputs/demo_uploads/val8_harmonized/yolo_settings"))
        from ultralytics import YOLO

        weight = root / "weights/yolov8m.pt"
        expected = json.loads((root / "outputs/klein_realism_pilot/validation_smoke.json").read_text())["checkpoint_sha256"]
        with weight.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError("YOLO checkpoint mismatch")
        self.yolo = YOLO(weight)
        self._source = None

    def _labels(self, picture: Image.Image):
        import torch

        scale = 1024 / max(picture.size)
        size = {"height": max(32, round(picture.height * scale / 32) * 32),
                "width": max(32, round(picture.width * scale / 32) * 32)}
        with torch.inference_mode():
            out = self.segformer(**self.processor(images=picture, size=size, return_tensors="pt"))
        return self.processor.post_process_semantic_segmentation(
            out, target_sizes=[(picture.height, picture.width)])[0].numpy()

    def _boxes(self, picture: Image.Image):
        from src.prelabeling.run_prelabeler import COCO80_TO_BDD10

        result = self.yolo.predict(np.asarray(picture)[:, :, ::-1], imgsz=640, conf=.4, iou=.7, verbose=False)[0]
        boxes = []
        for box in result.boxes:
            category = COCO80_TO_BDD10.get(int(box.cls.item()))
            if category is not None:
                x0, y0, x1, y1 = box.xyxy[0].cpu().tolist()
                boxes.append({"category_id": category, "bbox": [x0, y0, x1 - x0, y1 - y0],
                              "score": float(box.conf.item())})
        return boxes

    def score(self, original: Image.Image, candidate: Image.Image) -> dict:
        from src.qa.matching import match_tp_fp_fn
        from src.style_transfer.klein_protection import VIVID_KWARGS, compose_harmonized_hybrid

        if self._source is None or self._source[0] is not original:
            self._source = (original, self._labels(original), self._boxes(original))
        _, src_labels, reference = self._source
        vivid, _, audit = compose_harmonized_hybrid(np.asarray(original), np.asarray(candidate), src_labels,
                                                    self._labels(candidate), self.segformer.config.id2label,
                                                    **VIVID_KWARGS)
        _, extra, lost = match_tp_fp_fn(reference, self._boxes(Image.fromarray(vivid)), .5)
        return {"lost_sim_boxes": len(lost), "extra_boxes": len(extra),
                "rollback_fraction": float(audit["rollback_fraction"])}
