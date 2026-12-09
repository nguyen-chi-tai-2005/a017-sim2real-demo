"""1-command Week 2 Full 10-Class Luồng 1 + Real BDD100K Val Luồng 2 Runner (Lead 1).

Verifies local presence of TV3's Week 2 image folders (synced from team Google Drive)
and executes Condition-Matched FDA -> Luồng 1 (329 imgs, 10/10 classes) -> Consistency Gate
-> Luồng 2 (YOLOv8n paired training evaluated on 150 Real BDD100K Val images) -> Consolidation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TV3_DRIVE_URL = "https://drive.google.com/drive/folders/1zd_v-n1IosEtcr-8tXcWm3Lv1bu4_WMV"


def _count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(
        1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def check_local_readiness(root: Path) -> dict[str, int]:
    return {
        "sim_week2_images": _count_images(root / "data/processed/sim_week2_merged/images"),
        "bdd100k_real_val_images": _count_images(root / "data/raw/bdd100k_real_val/images"),
        "bdd100k_style_ref_images": _count_images(root / "data/raw/bdd100k_style_ref/images"),
    }


def _run(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print("$", " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full Week 2 10-class Luồng 1 + Real BDD100K Val Luồng 2 pipeline."
    )
    parser.add_argument("--root", default=".", help="Path to N3-10B-sim2real-style-transfer.")
    parser.add_argument("--device", default="mps", help="Torch device (mps, cuda, cpu).")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    py = sys.executable
    counts = check_local_readiness(root)
    print("Local Week 2 image readiness:", counts)

    missing = [k for k, v in counts.items() if v == 0]
    if missing and not args.dry_run:
        print(
            f"\n[BLOCKED] Missing local image folders: {missing}.\n"
            f"Download TV3 Week 2 `data/` images from team Drive first:\n  {TV3_DRIVE_URL}\n"
            "Then re-run: python -m src.evaluation.week2_full_runner"
        )
        raise SystemExit(2)

    cmds = [
        # 1. Condition-Matched FDA (beta=0.01) on 329 Sim Week 2 images
        [
            py, "-m", "src.style_transfer.fda",
            "--sim-dir", "data/processed/sim_week2_merged",
            "--real-dir", "data/raw/bdd100k_style_ref",
            "--pairs-manifest", "data/splits/week2_condition_pairs.json",
            "--out-dir", "data/stylized/fda_cond_matched",
            "--beta", "0.01",
            "--report", "outputs/metrics/week2_fda_cond.json",
        ],
        # 2. Luồng 1 Pre-labeler Before & After (locked yolov8m.pt + --infer-coco-rider)
        [
            py, "-m", "src.prelabeling.run_prelabeler",
            "--config", "configs/experiment.yaml",
            "--weights", "weights/yolov8m.pt",
            "--infer-coco-rider",
            "--device", args.device,
            "--image-dir", "data/processed/sim_week2_merged",
            "--coco-gt", "data/processed/sim_week2_merged/sim_week2_bdd10.json",
            "--out-pred", "outputs/prelabels/week2_sim329_before_yolov8m.json",
        ],
        [
            py, "-m", "src.prelabeling.run_prelabeler",
            "--config", "configs/experiment.yaml",
            "--weights", "weights/yolov8m.pt",
            "--infer-coco-rider",
            "--device", args.device,
            "--image-dir", "data/stylized/fda_cond_matched/fda_0.01",
            "--coco-gt", "data/processed/sim_week2_merged/sim_week2_bdd10.json",
            "--out-pred", "outputs/prelabels/week2_sim329_fda001_yolov8m.json",
        ],
        # 3. Luồng 1 10-Class Evaluation (all & val) + Consistency Gate
        [
            py, "-m", "src.evaluation.evaluate_prelabel",
            "--config", "configs/experiment.yaml",
            "--gt", "data/processed/sim_week2_merged/sim_week2_bdd10.json",
            "--pred-before", "outputs/prelabels/week2_sim329_before_yolov8m.json",
            "--pred-after", "outputs/prelabels/week2_sim329_fda001_yolov8m.json",
            "--split", "all",
            "--method-name", "Week 2 Sim-329 (10/10 classes) · Condition-Matched FDA (beta=0.01)",
            "--out-json", "outputs/metrics/week2_sim329_fda001_all.json",
            "--out-md", "outputs/metrics/week2_sim329_fda001_all.md",
        ],
        [
            py, "-m", "src.evaluation.consistency_gate",
            "--gt", "data/processed/sim_week2_merged/sim_week2_bdd10.json",
            "--pred-after", "outputs/prelabels/week2_sim329_fda001_yolov8m.json",
            "--iou-thr", "0.50", "--same-class",
            "--out-stats", "outputs/metrics/consistency_week2_sim329_fda001.json",
        ],
        # 4. Luồng 2 Downstream Benchmark on Real BDD100K Val (150 real images, 10/10 classes)
        [
            py, "-m", "src.evaluation.sim2real_downstream", "run-benchmark",
            "--sim-gt", "data/processed/sim_week2_merged/sim_week2_bdd10.json",
            "--sim-raw-dir", "data/processed/sim_week2_merged",
            "--sim-stylized-dir", "data/stylized/fda_cond_matched/fda_0.01",
            "--stylized-verif-preds", "outputs/prelabels/week2_sim329_fda001_yolov8m.json",
            "--real-val-gt", "data/raw/bdd100k_real_val/annotations.json",
            "--real-val-dir", "data/raw/bdd100k_real_val",
            "--out-dir", "runs/luong2_week2_final",
            "--method-name", "Luồng 2 Week 2 (YOLOv8n): Sim Raw vs Condition-Matched FDA+Gate -> Real BDD100K Val (150 imgs)",
            "--epochs", str(args.epochs),
            "--batch", str(args.batch),
            "--device", args.device,
        ],
        # 5. Consolidate all metrics
        [py, "-m", "src.evaluation.week2_consolidate"],
    ]

    for cmd in cmds:
        _run(cmd, cwd=root, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
