"""Local inference for unseen uploads: estimated masks and colour-only transfer."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from src.style_transfer.structure_preserving import colour_transfer, GROUPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    started = time.perf_counter()
    torch.set_num_threads(4)
    model_path = root / "weights/segformer_b0_cityscapes"
    provenance = json.loads((model_path / "download_provenance.json").read_text())
    for filename, expected in provenance["sha256"].items():
        if hashlib.sha256((model_path / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Checker checksum mismatch")
    processor = SegformerImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True).eval()
    source = Image.open(args.folder / "original.png").convert("RGB")
    if source.width * source.height > 2_000_000 or min(source.size) < 32:
        raise ValueError("Unsupported image dimensions")
    scale = 1024 / max(source.size)
    size = {"height": max(32, round(source.height * scale / 32) * 32),
            "width": max(32, round(source.width * scale / 32) * 32)}
    with torch.inference_mode():
        outputs = model(**processor(images=source, size=size, return_tensors="pt"))
        source_labels = processor.post_process_semantic_segmentation(outputs, target_sizes=[(source.height, source.width)])[0].numpy()
    # These are estimated masks on an unseen SIM image, not simulator ground truth.
    semantic = np.zeros((source.height, source.width, 3), np.uint8)
    for colors, names in GROUPS.values():
        ids = [int(key) for key, value in model.config.id2label.items() if value in names]
        semantic[np.isin(source_labels, ids)] = colors[0]
    stem = "Scene18_clone_Camera_0_rgb_00331"
    reference_path = root / f"outputs/klein_structure_pilot/guided/{stem}.png"
    label_path = root / f"outputs/klein_structure_pilot/guided_guarded/{stem}_checker_labels.png"
    evidence = json.loads((root / "outputs/structure_math_pilot/protocol.json").read_text())
    locked = next(row for row in evidence["runs"] if row["image_id"] == 400331)
    for path, expected in ((reference_path, locked["reference_sha256"]),
                           (label_path, locked["checker_labels_sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Upload colour reference checksum mismatch")
    reference = np.asarray(Image.open(reference_path).convert("RGB"))
    labels = np.asarray(Image.open(label_path))
    # Resizing only the colour reference, never source pixels/camera coordinates.
    reference = cv2.resize(reference, source.size, interpolation=cv2.INTER_AREA)
    labels = cv2.resize(labels, source.size, interpolation=cv2.INTER_NEAREST)
    source_pixels = np.asarray(source)
    result, audit = colour_transfer(source_pixels, reference, semantic, labels, model.config.id2label, strength=.55)
    # Estimated class boundaries are less reliable than simulator GT. Smooth only
    # the colour correction field to avoid abrupt mask-shaped colour patches.
    source_lab = cv2.cvtColor(source_pixels, cv2.COLOR_RGB2LAB).astype(np.float32)
    delta = cv2.cvtColor(result, cv2.COLOR_RGB2LAB).astype(np.float32) - source_lab
    delta = cv2.GaussianBlur(delta, (0, 0), 5)
    delta[..., 1:] *= np.clip(source_lab[..., :1] / 60, 0, 1)
    result = cv2.cvtColor(np.clip(np.rint(source_lab + delta), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    audit.update({"correction_smoothing_sigma_px": 5, "shadow_chroma_damping": True})
    Image.fromarray(result).save(args.folder / "colour_only.png")
    Image.fromarray(source_labels.astype(np.uint8)).save(args.folder / "estimated_labels.png")
    metadata = {"training": False, "split": "user_upload", "method": "colour_only",
                "mask_kind": "estimated by pretrained SegFormer; not simulator GT", "checker": provenance,
                "reference_kind": "AI-generated palette reference, not a real ground-truth photo",
                "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                "source_size": source.size, "seconds": round(time.perf_counter() - started, 2), "audit": audit}
    (args.folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
