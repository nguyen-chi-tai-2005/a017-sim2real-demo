"""Validate a condition-matched FDA batch and export the manifest for Lead 2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.style_transfer.fda import beta_folder, validate_beta
from src.style_transfer.images import check_output, image_paths, read_rgb, write_json


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_handoff_manifest(
    coco: dict, pairs: dict[str, str], report: dict, sim_dir: Path, fda_dir: Path,
    *, beta: float = 0.01,
) -> list[dict]:
    """Join a complete FDA batch to its original COCO IDs and verify its raster sizes."""
    validate_beta(beta)
    images = coco["images"]
    names = {row["file_name"] for row in images}
    ids = {row["id"] for row in images}
    if not images or len(names) != len(images) or len(ids) != len(images):
        raise ValueError("COCO images must have unique names and IDs")

    sim, styled = image_paths(sim_dir), image_paths(fda_dir)
    for label, inventory in (("Sim", sim), ("FDA", styled), ("Pair manifest", pairs)):
        if inventory.keys() != names:
            missing = sorted(names - inventory.keys())[:5]
            extra = sorted(inventory.keys() - names)[:5]
            raise ValueError(f"{label} file set mismatch: missing={missing}, extra={extra}")

    method = report.get("methods", {}).get(beta_folder(beta))
    if report.get("pairing_mode") != "condition_matched" or method is None:
        raise ValueError(f"Expected a condition-matched FDA report for beta={beta:g}")
    records = method["images"]
    actual_pairs = {row["file_name"]: row["reference"] for row in records if row["status"] == "ok"}
    if len(records) != len(images) or actual_pairs != pairs:
        raise ValueError("FDA report must contain one successful matching reference per image")

    output = []
    for row in images:
        name = row["file_name"]
        source_hash = _sha256(sim[name])
        if source_hash != row.get("sha256", "").lower():
            raise ValueError(f"Source SHA-256 mismatch: {name}")
        size = (row["width"], row["height"])
        if read_rgb(sim[name]).size != size or read_rgb(styled[name]).size != size:
            raise ValueError(f"COCO raster size mismatch: {name}")
        output.append({
            "image_id": row["id"],
            "file_name": name,
            "source_file_name": name,
            "reference_file_name": pairs[name],
            "source_dataset": row["source_dataset"],
            "split": row["split"],
            "width": row["width"],
            "height": row["height"],
            "input_sha256": source_hash,
            "output_sha256": _sha256(styled[name]),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-gt", type=Path, required=True)
    parser.add_argument("--pairs-manifest", type=Path, required=True)
    parser.add_argument("--fda-report", type=Path, required=True)
    parser.add_argument("--sim-dir", type=Path, required=True)
    parser.add_argument("--fda-dir", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=0.01)
    args = parser.parse_args()
    metadata = (args.coco_gt, args.pairs_manifest, args.fda_report)
    try:
        check_output(args.out_manifest, args.sim_dir, args.fda_dir, *metadata)
        coco, pairs, report = (json.loads(path.read_text(encoding="utf-8")) for path in metadata)
        rows = build_handoff_manifest(
            coco, pairs["pairs"], report, args.sim_dir, args.fda_dir, beta=args.beta,
        )
        write_json(args.out_manifest, rows)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Verified FDA handoff: {len(rows)} images -> {args.out_manifest}")


if __name__ == "__main__":
    main()
