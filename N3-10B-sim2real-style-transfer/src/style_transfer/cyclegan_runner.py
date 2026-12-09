"""Prepare verified unpaired splits and run the official CycleGAN implementation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.style_transfer.images import check_output, image_paths, read_rgb, save_image, write_json

UPSTREAM_COMMIT = "2a7afba2895d52556dd5dfe07e8555ef657ced6f"
LOG = logging.getLogger(__name__)
FOLDS = ("trainA", "trainB", "testA", "testB")
TRAIN_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TRAIN_SUFFIXES |= {suffix.upper() for suffix in TRAIN_SUFFIXES}


def pixel_digest(path: Path) -> str:
    image = read_rgb(path)
    digest = hashlib.sha256(f"{image.size}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def prepare_unpaired_folder(
    sim_train_dir: str | Path, real_train_dir: str | Path, sim_test_dir: str | Path,
    output_root: str | Path, real_test_dir: str | Path | None = None,
    groups_csv: Path | None = None, independent_images: bool = False,
) -> Path:
    """Copy existing team splits and reject shared images or sequence IDs across a domain."""
    root = Path(output_root)
    sources = dict(zip(FOLDS, map(Path, (sim_train_dir, real_train_dir, sim_test_dir))))
    if real_test_dir is not None:
        sources["testB"] = Path(real_test_dir)
    check_output(root, *sources.values())
    for train, test in (("trainA", "testA"), ("trainB", "testB")):
        if test in sources:
            check_output(sources[train], sources[test])
    if root.exists():
        raise FileExistsError(f"Use a new dataroot: {root}")

    paths = {split: image_paths(source) for split, source in sources.items()}
    if any(not images for images in paths.values()):
        raise ValueError("Every supplied split must include at least one image")
    for split in ("trainA", "trainB"):
        unsupported = [name for name, path in paths[split].items() if path.suffix not in TRAIN_SUFFIXES]
        if unsupported:
            raise ValueError(f"{split} contains images unsupported by upstream: {unsupported[:5]}")
    groups = {}
    if groups_csv:
        with groups_csv.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["split"], row["file_name"])
                group = row["group"].strip()
                if key in groups or not group:
                    raise ValueError(f"Duplicate file or empty sequence group: {key}")
                groups[key] = group
        if groups.keys() != {(split, name) for split, images in paths.items() for name in images}:
            raise ValueError("Group CSV must cover exactly the images in all supplied splits")

    records = {}
    for split, images in paths.items():
        rows = []
        for name, image in images.items():
            rows.append({"file_name": name, "pixel_sha256": pixel_digest(image),
                         "group": groups.get((split, name))})
        records[split] = rows

    for train, test in (("trainA", "testA"), ("trainB", "testB")):
        for field in ("pixel_sha256", "group"):
            common = ({row[field] for row in records[train]}
                      & {row[field] for row in records.get(test, [])}) - {None}
            if common:
                raise ValueError(f"Split leakage between {train}/{test}: {field} ({len(common)})")

    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".unpaired-", dir=root.parent) as temp:
        staged = Path(temp) / "dataset"
        for split, images in paths.items():
            for name, image in images.items():
                destination = staged / split / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, destination)
        write_json(staged / "split_manifest.json", {
            "split_verification": "sequence" if groups else "independent_images" if independent_images else "image_only",
            "splits": records,
        })
        staged.rename(root)
    return root


def require_verified_split(root: Path) -> dict:
    """Require the four recorded folds and confirm that staged pixels have not changed."""
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest["split_verification"] not in {"sequence", "independent_images"}:
        raise ValueError("Use --groups-csv for video, or attest independent stills with --independent-images")
    if manifest["splits"].keys() != set(FOLDS):
        raise ValueError("CycleGAN requires trainA, trainB, testA and testB")
    for split, rows in manifest["splits"].items():
        paths = image_paths(root / split)
        if paths.keys() != {row["file_name"] for row in rows}:
            raise ValueError(f"Prepared split changed: {split}")
        for row in rows:
            if pixel_digest(paths[row["file_name"]]) != row["pixel_sha256"]:
                raise ValueError(f"Prepared pixels changed: {split}/{row['file_name']}")
    return manifest


def verify_upstream(root: Path) -> None:
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != UPSTREAM_COMMIT or not (root / "train.py").is_file():
        raise ValueError(f"Expected official CycleGAN commit {UPSTREAM_COMMIT}")


def device_for(choice: str):
    import torch

    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    return torch.device("cuda:0" if choice == "cuda" else "cpu")


def seeded_training(upstream: Path, seed: int, device: str, arguments: list[str]) -> None:
    """Start upstream train.py in its own Python process and record allocator peaks."""
    import random

    import numpy as np
    import torch

    selected = device_for(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    if selected.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    upstream = upstream.resolve()
    script = str(upstream / "train.py")
    original_directory = Path.cwd()
    original_path = sys.path.copy()
    original_argv = sys.argv
    tick = perf_counter()
    try:
        os.chdir(upstream)
        sys.path.insert(0, str(upstream))
        sys.argv = [script, *arguments]
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = original_argv
        sys.path[:] = original_path
        os.chdir(original_directory)
    print(f"TV4 train seconds: {perf_counter() - tick:.3f}", flush=True)
    if selected.type == "cuda":
        print(f"TV4 peak allocated MiB: {torch.cuda.max_memory_allocated() / 2**20:.1f}", flush=True)
        print(f"TV4 peak reserved MiB: {torch.cuda.max_memory_reserved() / 2**20:.1f}", flush=True)


def validate_name(name: str) -> None:
    if not name or any(not (char.isalnum() or char in "_-") for char in name):
        raise ValueError(f"Expected a name containing only letters, digits, _ or -: {name!r}")


def train(args: argparse.Namespace) -> None:
    """Run a bounded training job and persist exact settings and stdout."""
    validate_name(args.name)
    verify_upstream(args.upstream)
    require_verified_split(args.dataroot)
    if (args.epochs < 1 or args.decay_epochs < 0 or args.batch_size < 1
            or not args.load_size >= args.crop_size >= 32 or args.crop_size % 4
            or not 0 <= args.lambda_identity
            or (args.max_images is not None and args.max_images < 1)):
        raise ValueError("Invalid training sizes, epochs, batch size, image cap or identity weight")
    if args.preprocess == "scale_width_and_crop":
        for split in ("trainA", "trainB"):
            for path in image_paths(args.dataroot / split).values():
                image = read_rgb(path)
                if args.load_size * image.height // image.width < args.crop_size:
                    raise ValueError(f"Scaled training image is shorter than crop_size: {path}")
    run_dir = args.checkpoints / args.name
    check_output(run_dir, args.dataroot, args.upstream)
    run_dir.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, "-m", "src.style_transfer.cyclegan_runner", "_train", str(args.upstream),
        str(args.seed), args.device,
        "--dataroot", str(args.dataroot), "--name", args.name, "--model", "cycle_gan",
        "--checkpoints_dir", str(args.checkpoints), "--n_epochs", str(args.epochs),
        "--n_epochs_decay", str(args.decay_epochs), "--batch_size", str(args.batch_size),
        "--num_threads", "0", "--preprocess", args.preprocess, "--load_size", str(args.load_size),
        "--crop_size", str(args.crop_size), "--lambda_identity", str(args.lambda_identity),
        "--print_freq", str(args.batch_size), "--save_epoch_freq", "1", "--no_html",
    ]
    if args.max_images is not None:
        command.extend(("--max_dataset_size", str(args.max_images)))
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    write_json(run_dir / "tv4_command.json", {"command": command, "upstream_commit": UPSTREAM_COMMIT})
    with (run_dir / "train.log").open("w", encoding="utf-8") as log:
        print(f"CycleGAN training log: {run_dir / 'train.log'}", flush=True)
        subprocess.run(command, cwd=Path(__file__).resolve().parents[2], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"CycleGAN checkpoints and logs: {run_dir}")


def infer(args: argparse.Namespace) -> dict:
    """Translate held-out testA with G_A using pad/crop, preserving filenames and raster size."""
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn import functional as F

    validate_name(args.name)
    validate_name(args.epoch)
    verify_upstream(args.upstream)
    require_verified_split(args.dataroot)
    check_output(args.out_dir, args.dataroot, args.checkpoints, args.upstream)
    check_output(args.report, args.out_dir, args.dataroot, args.checkpoints, args.upstream)

    # The upstream generator is RGB, uses instance normalization and has stride four.
    sys.path.insert(0, str(args.upstream))
    try:
        from models.networks import define_G
    finally:
        sys.path.pop(0)
    device = device_for(args.device)
    generator = define_G(3, 3, 64, "resnet_9blocks", norm="instance")
    checkpoint = args.checkpoints / args.name / f"{args.epoch}_net_G_A.pth"
    generator.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    generator.to(device).eval()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = []
    started = perf_counter()
    with torch.inference_mode():
        for name, path in image_paths(args.dataroot / "testA").items():
            tick = perf_counter()
            row = {"file_name": name, "status": "failed"}
            try:
                original = read_rgb(path)
                width, height = original.size
                tensor = torch.from_numpy(np.array(original)).permute(2, 0, 1)[None]
                tensor = tensor.to(device=device, dtype=torch.float32) / 127.5 - 1
                padded_w, padded_h = max(16, (width + 3) // 4 * 4), max(16, (height + 3) // 4 * 4)
                tensor = F.pad(tensor, (0, padded_w - width, 0, padded_h - height), mode="replicate")
                generated = generator(tensor)[0, :, :height, :width]
                if not torch.isfinite(generated).all().item():
                    raise ValueError("Generator returned non-finite pixels")
                pixels = ((generated + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0)
                save_image(Image.fromarray(pixels.cpu().numpy()), args.out_dir / name)
                row.update(status="ok", width=width, height=height)
            except (OSError, ValueError, RuntimeError) as exc:
                row["error"] = str(exc)
                LOG.warning("CycleGAN %s: %s", name, exc)
            row["seconds"] = perf_counter() - tick
            rows.append(row)
    good = [row["seconds"] for row in rows if row["status"] == "ok"]
    report = {
        "seconds": perf_counter() - started, "images": rows,
        "success": len(good), "failed": len(rows) - len(good),
        "seconds_per_image": sum(good) / len(good) if good else None,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if device.type == "cuda" else None,
        "device": str(device), "checkpoint": str(checkpoint), "image_dir": str(args.out_dir.resolve()),
        "upstream_commit": UPSTREAM_COMMIT,
    }
    write_json(args.report, report)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) > 1 and sys.argv[1] == "_train":
        upstream, seed, device = sys.argv[2:5]
        seeded_training(Path(upstream), int(seed), device, sys.argv[5:])
        return
    # Preserve the original preparation CLI without a subcommand.
    argv = sys.argv[1:]
    if argv and argv[0].startswith("--") and argv[0] != "--help":
        argv = ["prepare", *argv]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for split in ("sim-train", "real-train", "sim-test", "real-test"):
        prep.add_argument(f"--{split}", required=split != "real-test", type=Path)
    prep.add_argument("--dataroot", type=Path, default=Path("data/processed/cyclegan_sim2bdd"))
    verification = prep.add_mutually_exclusive_group()
    verification.add_argument("--groups-csv", type=Path)
    verification.add_argument("--independent-images", action="store_true")
    training = commands.add_parser("train")
    inference = commands.add_parser("infer")
    for command in (training, inference):
        for path in ("upstream", "dataroot", "checkpoints"):
            command.add_argument(f"--{path}", required=True, type=lambda value: Path(value).resolve())
        command.add_argument("--name", required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    training.add_argument("--epochs", type=int, default=1)
    training.add_argument("--decay-epochs", type=int, default=0)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--load-size", type=int, default=256)
    training.add_argument("--crop-size", type=int, default=256)
    training.add_argument("--max-images", type=int)
    training.add_argument("--lambda-identity", type=float, default=0.5)
    training.add_argument("--preprocess", choices=("resize_and_crop", "scale_width_and_crop"),
                          default="resize_and_crop")
    training.add_argument("--seed", type=int, default=42)
    inference.add_argument("--epoch", default="latest")
    inference.add_argument("--out-dir", required=True, type=Path)
    inference.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        root = prepare_unpaired_folder(args.sim_train, args.real_train, args.sim_test,
                                      args.dataroot, args.real_test, args.groups_csv,
                                      args.independent_images)
        print(f"Prepared CycleGAN data: {root}")
    elif args.command == "train":
        train(args)
    elif infer(args)["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
