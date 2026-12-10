"""Exploratory Clean-FID Inception KID against group-held-out real images.

Uses identical seeded subset draws across methods; no clipping of unbiased KID.
Small correlated image sets cannot establish realism/generalization on their own.
"""

from __future__ import annotations

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np


def unique_image_files(folder: Path) -> list[str]:
    """Avoid Clean-FID extension-glob duplication on case-insensitive Windows."""
    files = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            files[str(path.resolve()).casefold()] = str(path.resolve())
    return [files[key] for key in sorted(files)]


def evaluate_realism(run_root: str, real_manifest: str, folders: dict[str, Path]) -> dict:
    import torch
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor

    root = Path(run_root)
    output = root / "realism"
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh realism output directory")
    output.mkdir(parents=True, exist_ok=True)
    real_manifest = Path(real_manifest)
    dataset = json.loads(real_manifest.read_text())
    reference = output / "real_reference"
    reference.mkdir()
    real_rows = [r for r in dataset["images"] if r["split"] == "validation"]
    for row in real_rows:
        shutil.copyfile(
            real_manifest.parent / row["file_name"], reference / Path(row["file_name"]).name
        )
    if len(real_rows) < 16:
        raise ValueError("At least 16 real validation references required")
    model = build_feature_extractor("clean", device=torch.device("cuda"), use_dataparallel=False)

    def features(folder, label):
        files = unique_image_files(folder)
        result = fid.get_files_features(
            files,
            model=model,
            num_workers=0,
            batch_size=4,
            device=torch.device("cuda"),
            mode="clean",
            verbose=False,
            description=label,
        )
        if len(result) != len(files):
            raise ValueError("Feature count differs from unique input file count")
        np.save(output / f"{label}_features.npy", result)
        return result.astype(np.float64)

    ref_features = features(reference, "real_reference")
    rows = {}
    for name, folder in folders.items():
        feat = features(folder, name)
        np.random.seed(42)
        kid = fid.kernel_distance(feat, ref_features, num_subsets=100, max_subset_size=16)
        rows[name] = {"KID": float(kid), "KID_x1000": float(kid * 1000), "images": len(feat)}
        print(f"KID {name}: {kid}", flush=True)
    report = {
        "metric": "Clean-FID Inception KID, polynomial kernel degree 3",
        "cleanfid_version": version("clean-fid"),
        "mode": "clean",
        "seed": 42,
        "num_subsets": 100,
        "subset_size": 16,
        "case_insensitive_paths_deduplicated": True,
        "real_reference_images": len(real_rows),
        "real_reference_group_count": len({r["group"] for r in real_rows}),
        "note": "Exploratory small-sample comparison; subset draws are not independent confidence intervals. "
        "Real validation was used for adapter selection by denoising loss, so it is not a final test. "
        "Camera/layout/aspect-ratio differences also affect features. KID is not bbox validity.",
        "methods": rows,
        "real_reference_manifest": real_rows,
    }
    (output / "kid_summary.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", required=True)
    p.add_argument("--real-manifest", required=True)
    p.add_argument("--method", action="append", required=True)
    a = p.parse_args()
    folders = {}
    for arg in a.method:
        name, sep, path = arg.partition("=")
        if not sep or name in folders or not name.replace("_", "").isalnum():
            p.error("Use unique NAME=DIR methods")
        folders[name] = Path(path)
    evaluate_realism(a.run_root, a.real_manifest, folders)


if __name__ == "__main__":
    main()
