"""CPU-only paired protection variants from a lossless ControlNet inference cache.

Run diffusion_controlnet with --save-unprotected-dir first. Source metadata and
image SHA256 values are retained; each output variant is PNG with an ID manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.style_transfer.diffusion_controlnet import (
    discover_sim_input_images,
    load_protection_annotations,
)
from src.style_transfer.instance_protect import blend_small_instances


def run_ablation(sim_dir: str, coco_gt: str, run_metadata: str, out_dir: str) -> dict:
    meta_path = Path(run_metadata)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    _, entries = discover_sim_input_images(sim_dir)
    source = dict(entries)
    selected = [(r["file_name"], source[r["file_name"]]) for r in metadata["images"]]
    anns, ids, norm = load_protection_annotations(coco_gt, selected)
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an empty output directory for a new ablation")
    report = {
        "source_run_metadata": metadata,
        "gt_normalization": norm,
        "gt_sha256": hashlib.sha256(Path(coco_gt).read_bytes()).hexdigest(),
        "notes": "Paired GT-assisted ablation; choose parameters on validation, not test.",
        "variants": {m: [] for m in ("off", "gaussian", "smoothstep")},
    }
    manifests = {m: [] for m in report["variants"]}
    for row in metadata["images"]:
        name = row["file_name"]
        raw_path = source[name]
        cache = Path(row["unprotected_png"])
        raw = np.asarray(Image.open(raw_path).convert("RGB"))
        gen = np.asarray(Image.open(cache).convert("RGB"))
        tiles = [Image.fromarray(raw)]
        for method in report["variants"]:
            audit = {}
            start = time.perf_counter()
            result = (
                gen.copy()
                if method == "off"
                else blend_small_instances(
                    raw,
                    gen,
                    anns[name],
                    method=method,
                    stats=audit,
                )
            )
            elapsed = time.perf_counter() - start
            dest_name = Path(name).with_suffix(".png").as_posix()
            dest = root / method / dest_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(dest)
            report["variants"][method].append(
                {
                    "file_name": dest_name,
                    "source_file_name": name,
                    "image_id": ids[name],
                    "blend_seconds": elapsed,
                    "protection": audit,
                    "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    "generated_png_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
                    "output_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                }
            )
            manifests[method].append(
                {"image_id": ids[name], "file_name": dest_name, "source_file_name": name}
            )
            tiles.append(Image.fromarray(result))
        w, h = tiles[0].size
        gallery = Image.new("RGB", (w * 4, h + 28), "white")
        draw = ImageDraw.Draw(gallery)
        for i, (label, tile) in enumerate(zip(("Raw Sim", "Off", "Gaussian", "Smoothstep"), tiles)):
            gallery.paste(tile, (i * w, 28))
            draw.text((i * w + 8, 8), label, fill="black")
        gallery.thumbnail((2000, 1000))
        gallery.save(root / (Path(name).stem + "_comparison.png"))
    for method, manifest in manifests.items():
        (root / method / "output_manifest.json").write_text(json.dumps(manifest, indent=2))
        (root / method / "run_metadata.json").write_text(
            json.dumps(
                {
                    "source_run_metadata": str(meta_path),
                    "protection_method": method,
                    "images": report["variants"][method],
                },
                indent=2,
            )
        )
    (root / "ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--coco-gt", required=True)
    parser.add_argument("--run-metadata", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    report = run_ablation(args.sim_dir, args.coco_gt, args.run_metadata, args.out_dir)
    print(json.dumps({m: len(rows) for m, rows in report["variants"].items()}))


if __name__ == "__main__":
    main()
