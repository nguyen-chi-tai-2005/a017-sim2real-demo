"""Batch runner for Klein Harmonized ★ (vivid) & dashcam on Week 2 COCO splits.

Designed for Lead 2's CUDA GPU machine (or Colab/Kaggle T4) with zero overlap with
existing files. Automatically generates `sim_week2_balanced_core_bdd10.json` from
`sim_week2_bdd10.json` if missing, delegates inference + cheap label-free seed policy
(`31337 -> 2024 -> 7`) to `src.style_transfer.upload_klein`, and saves both:
  1. `<out-dir>/`           -> `klein_harmonized_vivid.png` (Klein Harmonized ★ default)
  2. `<out-dir>_dashcam/`   -> `klein_harmonized.png`       (Harmonized · màu dashcam)
with `output_manifest.json` ready for `run_prelabeler.py` and `sim2real_downstream.py`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image


def _ensure_coco_gt(coco_gt: Path) -> Path:
    if coco_gt.is_file():
        return coco_gt
    fallback_src = coco_gt.parent / "sim_week2_bdd10.json"
    if coco_gt.name == "sim_week2_balanced_core_bdd10.json" and fallback_src.is_file():
        from src.data.rebalance_week2_splits import build_balanced_core_coco

        print(f"Auto-generating balanced split {coco_gt} from {fallback_src}...")
        build_balanced_core_coco(fallback_src, coco_gt)
        return coco_gt
    raise FileNotFoundError(f"COCO GT file not found: {coco_gt}")


def run_batch(
    *,
    sim_dir: Path,
    coco_gt: Path,
    out_dir: Path,
    split: str = "test",
    protect_mode: str = "harmonized",
    chunk_size: int = 26,
    reuse_candidate: bool = False,
) -> None:
    coco_gt = _ensure_coco_gt(coco_gt)
    data = json.loads(coco_gt.read_text(encoding="utf-8"))
    images = [
        im for im in data.get("images", [])
        if split == "all" or im.get("split") == split
    ]
    if not images:
        raise ValueError(f"No images found for split='{split}' in {coco_gt}")

    work_root = out_dir / "_klein_work"
    work_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    dashcam_dir = out_dir.parent / f"{out_dir.name}_dashcam" if protect_mode == "harmonized" else None
    if dashcam_dir is not None:
        dashcam_dir.mkdir(parents=True, exist_ok=True)

    primary_name = "klein_harmonized_vivid.png" if protect_mode == "harmonized" else "klein_guarded.png"
    manifest_records: list[dict] = []
    dashcam_records: list[dict] = []

    print(f"Running Klein ({protect_mode}) on {len(images)} images (split={split}, chunk={chunk_size})...")
    for start in range(0, len(images), chunk_size):
        chunk = images[start : start + chunk_size]
        folders: list[Path] = []
        chunk_meta: list[tuple[dict, Path, Path, Path | None]] = []

        for im in chunk:
            rel_name = im["file_name"]
            src_path = sim_dir / rel_name
            if not src_path.is_file():
                src_path = sim_dir / "images" / Path(rel_name).name
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing source image for id={im['id']}: {rel_name}")

            rel_path = Path(rel_name)
            dest_rel = rel_path.with_suffix(".png")
            dest_path = out_dir / dest_rel
            dash_dest = (dashcam_dir / dest_rel) if dashcam_dir is not None else None

            if dest_path.is_file() and (dash_dest is None or dash_dest.is_file()) and not reuse_candidate:
                rec = {
                    "image_id": im["id"],
                    "file_name": rel_name,
                    "output_file": dest_rel.as_posix(),
                    "split": im.get("split"),
                    "skipped_existing": True,
                }
                manifest_records.append(rec)
                if dash_dest is not None:
                    dashcam_records.append(dict(rec))
                continue

            img_work = work_root / f"id_{im['id']}"
            img_work.mkdir(parents=True, exist_ok=True)
            orig_png = img_work / "original.png"
            if not orig_png.is_file():
                with Image.open(src_path) as pic:
                    pic.convert("RGB").save(orig_png)

            folders.append(img_work)
            chunk_meta.append((im, img_work, dest_path, dash_dest))

        if not folders:
            continue

        cmd = [
            sys.executable, "-m", "src.style_transfer.upload_klein",
            "--protect-mode", protect_mode,
            "--folder", *[str(f) for f in folders],
        ]
        if reuse_candidate:
            cmd.append("--reuse-candidate")

        print(f"  Batch {start + 1}..{start + len(chunk)} / {len(images)} ({len(folders)} to run)...", flush=True)
        subprocess.run(cmd, check=True)

        for im, img_work, dest_path, dash_dest in chunk_meta:
            produced = img_work / primary_name
            if not produced.is_file():
                raise FileNotFoundError(f"Expected output not found: {produced}")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(produced, dest_path)
            dest_rel = dest_path.relative_to(out_dir).as_posix()
            manifest_records.append({
                "image_id": im["id"],
                "file_name": im["file_name"],
                "output_file": dest_rel,
                "split": im.get("split"),
            })
            if dash_dest is not None and (img_work / "klein_harmonized.png").is_file():
                dash_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_work / "klein_harmonized.png", dash_dest)
                dashcam_records.append({
                    "image_id": im["id"],
                    "file_name": im["file_name"],
                    "output_file": dash_dest.relative_to(dashcam_dir).as_posix(),
                    "split": im.get("split"),
                })

    # output_manifest.json must be the list format read by run_prelabeler.load_output_manifest
    # (and sim2real_downstream): `file_name` is the output path relative to the folder.
    def _write_manifest(folder: Path, records: list[dict], method: str) -> None:
        rows = [{"image_id": r["image_id"], "file_name": r["output_file"], "source_file": r["file_name"],
                 "split": r.get("split")} for r in records]
        (folder / "output_manifest.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        (folder / "run_summary.json").write_text(
            json.dumps({"method": method, "coco_gt": str(coco_gt), "split": split, "num_images": len(rows)},
                       indent=2, ensure_ascii=False), encoding="utf-8")

    _write_manifest(out_dir, manifest_records,
                    f"klein_{protect_mode}_vivid" if protect_mode == "harmonized" else f"klein_{protect_mode}")
    if dashcam_dir is not None and dashcam_records:
        _write_manifest(dashcam_dir, dashcam_records, "klein_harmonized_dashcam")
    print(f"Done! Saved {len(manifest_records)} vivid (★) images to {out_dir}")
    if dashcam_dir is not None:
        print(f"Also saved {len(dashcam_records)} dashcam-calibrated images to {dashcam_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch Klein Harmonized ★ runner for COCO splits.")
    parser.add_argument("--sim-dir", type=Path, default=Path("data/processed/sim_week2_merged"))
    parser.add_argument(
        "--coco-gt",
        type=Path,
        default=Path("data/processed/sim_week2_merged/sim_week2_balanced_core_bdd10.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/stylized/w2_balanced_klein_harmonized"))
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--protect-mode", choices=("harmonized", "conservative"), default="harmonized")
    parser.add_argument("--chunk-size", type=int, default=26)
    parser.add_argument("--reuse-candidate", action="store_true")
    args = parser.parse_args()

    run_batch(
        sim_dir=args.sim_dir,
        coco_gt=args.coco_gt,
        out_dir=args.out_dir,
        split=args.split,
        protect_mode=args.protect_mode,
        chunk_size=args.chunk_size,
        reuse_candidate=args.reuse_candidate,
    )


if __name__ == "__main__":
    main()
