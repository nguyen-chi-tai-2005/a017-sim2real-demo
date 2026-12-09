"""CPU-only FDA object preservation with a cached Hybrid diffusion background."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.style_transfer.diffusion_controlnet import (
    discover_sim_input_images,
    load_protection_annotations,
)
from src.style_transfer.fda import comparison_grid
from src.style_transfer.instance_protect import blend_background_only, build_protection_mask


def run_background_hybrid(fda_dir: str, hybrid_dir: str, coco_gt: str, out_dir: str) -> dict:
    root, fda_root, hybrid_root = Path(out_dir), Path(fda_dir), Path(hybrid_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a fresh background-Hybrid output directory")
    for source in (fda_root.resolve(), hybrid_root.resolve()):
        if root.resolve() == source or source in root.resolve().parents:
            raise ValueError("Outputs must be outside input trees")
    _, entries = discover_sim_input_images(fda_root)
    anns, ids, norm = load_protection_annotations(coco_gt, entries)
    if len(entries) != norm["num_images_kept"]:
        raise ValueError("FDA inputs must cover every image in the supplied GT")
    manifest = json.loads((hybrid_root / "output_manifest.json").read_text())
    generated_by_id = {int(row["image_id"]): row["file_name"] for row in manifest}
    if len(generated_by_id) != len(manifest) or set(generated_by_id) != set(ids.values()):
        raise ValueError("Generated manifest must match source IDs exactly once")
    # Record fixed scope before producing/evaluating outputs. No parameter sweep.
    protocol = {
        "fda_dir": str(fda_root),
        "hybrid_dir": str(hybrid_root),
        "coco_gt": coco_gt,
        "reference": "FDA pixels, not raw Sim",
        "scope": "all normalized GT bboxes",
        "reference_weight_in_box_core": 1.0,
        "feather_px_max": 5,
        "feather": "outward smoothstep; overlaps use maximum",
        "eligibility": "Keep if val mAP >= FDA and val recall >= FDA; visual review still required.",
        "limitations": "GT-assisted background-only stylization. Bboxes include background. "
        "Unlabeled objects and scene context are not protected. No test used.",
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (root / "images").mkdir()
    (root / "comparisons").mkdir()
    rows = []
    for rel, fda_path in entries:
        hybrid_path = hybrid_root / generated_by_id[ids[rel]]
        fda = np.asarray(Image.open(fda_path).convert("RGB"))
        generated = np.asarray(Image.open(hybrid_path).convert("RGB"))
        audit = {}
        start = time.perf_counter()
        output = blend_background_only(fda, generated, anns[rel], stats=audit)
        seconds = time.perf_counter() - start
        mask, _ = build_protection_mask(
            fda.shape, anns[rel], small_instance_alpha=0.0, protect_all=True
        )
        core = mask == 1
        outside = mask == 0
        core_error = int(np.abs(output[core].astype(int) - fda[core]).max()) if core.any() else 0
        outside_error = (
            int(np.abs(output[outside].astype(int) - generated[outside]).max())
            if outside.any()
            else 0
        )
        if core_error or outside_error:
            raise AssertionError("Background-Hybrid pixel contract failed")
        filename = Path(rel).with_suffix(".png").as_posix()
        dest = root / "images" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(output).save(dest)
        rows.append(
            {
                "image_id": ids[rel],
                "file_name": filename,
                "source_file_name": rel,
                "fda_sha256": hashlib.sha256(fda_path.read_bytes()).hexdigest(),
                "hybrid_sha256": hashlib.sha256(hybrid_path.read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "blend_seconds": seconds,
                "protection": audit,
                "bbox_core_max_error": core_error,
                "outside_mask_max_error": outside_error,
            }
        )
        panels = [
            ("FDA reference", Image.fromarray(fda)),
            ("Hybrid pad / off", Image.fromarray(generated)),
            ("FDA objects + diffusion background", Image.fromarray(output)),
        ]
        comparison_grid(panels, width=600).save(root / "comparisons" / f"{Path(rel).stem}.png")
    (root / "images/output_manifest.json").write_text(json.dumps(rows, indent=2))
    report = {
        "protocol": protocol,
        "gt_normalization": norm,
        "images": rows,
        "num_images": len(rows),
        "total_protected_boxes": sum(r["protection"]["protected_boxes"] for r in rows),
    }
    (root / "run_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"images": len(rows), "protected_boxes": report["total_protected_boxes"]}))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fda-dir", required=True)
    parser.add_argument("--hybrid-dir", required=True)
    parser.add_argument("--coco-gt", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    run_background_hybrid(args.fda_dir, args.hybrid_dir, args.coco_gt, args.out_dir)


if __name__ == "__main__":
    main()
