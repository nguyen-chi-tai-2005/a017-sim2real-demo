"""Evaluate matched Sim variants against a shared Real reference with Clean-FID."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from importlib.metadata import version
from pathlib import Path

from src.style_transfer.fda import BETAS, beta_folder
from src.style_transfer.images import check_output, image_paths, read_rgb, write_csv, write_json

FIELDS = ["Method", "Beta", "Number of Images", "FID", "Processing Time/Image",
          "Failed Images", "Notes"]
WEIGHTS_NAME = "inception-2015-12-05.pt"


def list_fid_images(root: Path, extensions: set[str]) -> dict[str, Path]:
    """Return images Clean-FID supports, raising on an incompatible input inventory."""
    paths = image_paths(root)
    unsupported = [name for name, path in paths.items() if path.suffix.lower() not in extensions]
    if unsupported:
        raise ValueError(f"Unsupported Clean-FID images in {root}: {unsupported[:5]}")
    if len(paths) < 2:
        raise ValueError(f"Need at least two images in {root}")
    return paths


def align_method_keys_to_original(
    original: dict[str, Path], candidate: dict[str, Path], label: str,
) -> dict[str, Path]:
    """Align flat (`Scene01...jpg`) and nested (`images/Scene01...jpg`) method folders safely by basename."""
    if candidate.keys() == original.keys():
        return candidate
    orig_by_base = {Path(k).name: k for k in original}
    cand_by_base = {Path(k).name: v for k, v in candidate.items()}
    if (
        len(orig_by_base) == len(original)
        and len(cand_by_base) == len(candidate)
        and orig_by_base.keys() == cand_by_base.keys()
    ):
        return {orig_by_base[bname]: path for bname, path in cand_by_base.items()}
    return candidate


def validate_matched(
    original: dict[str, Path], methods: dict[str, dict[str, Path]],
) -> None:
    """Reject partial or renamed output before any comparison."""
    for label, paths in methods.items():
        missing, extra = original.keys() - paths.keys(), paths.keys() - original.keys()
        if missing or extra:
            raise ValueError(f"{label} file set mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")


def evaluate(
    args: argparse.Namespace, folders: dict[str, Path], expected: dict[str, float | None],
) -> dict:
    """Evaluate all selected methods with one extractor and one set of Real features."""
    import torch
    from cleanfid import fid

    if args.batch_size < 1 or (args.max_sim is not None and args.max_sim < 2) or (
        args.max_real is not None and args.max_real < 2
    ):
        raise ValueError("Expected positive batch size and sample caps of at least two")
    extensions = {f".{extension.lower()}" for extension in fid.EXTENSIONS}
    paths = {key: list_fid_images(root, extensions) for key, root in folders.items()}
    real = list_fid_images(args.real_dir, extensions)
    original = paths["Original Synthetic"]
    paths = {
        key: (val if key == "Original Synthetic" else align_method_keys_to_original(original, val, key))
        for key, val in paths.items()
    }
    validate_matched(original, paths)
    rng = random.Random(args.seed)

    def select(images: dict[str, Path], cap: int | None) -> list[str]:
        names = list(images)
        return sorted(rng.sample(names, cap)) if cap is not None and cap < len(names) else names

    sim_names, real_names = select(original, args.max_sim), select(real, args.max_real)
    fda_report = json.loads(args.fda_report.read_text(encoding="utf-8")) if args.fda_report else None
    cycle_report = json.loads(args.cycle_report.read_text(encoding="utf-8")) if args.cycle_report else None
    if fda_report:
        reference_root = Path(fda_report["real_reference_dir"])
        references = image_paths(reference_root)
        evaluation_hashes = {hashlib.sha256(path.read_bytes()).digest() for path in real.values()}
        if any(hashlib.sha256(path.read_bytes()).digest() in evaluation_hashes for path in references.values()):
            raise ValueError("Real evaluation contains an exact duplicate of an FDA reference image")
    sizes = {name: read_rgb(original[name]).size for name in sim_names}
    for label, images in paths.items():
        if label == "Original Synthetic":
            continue
        for name in sim_names:
            if read_rgb(images[name]).size != sizes[name]:
                raise ValueError(f"{label} resolution mismatch at {name}")
    for name in real_names:
        read_rgb(real[name])

    choice = args.device
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device(choice)
    weights_sha256 = None
    if args.weights_dir:
        from cleanfid.inception_torchscript import InceptionV3W

        weights = args.weights_dir / WEIGHTS_NAME
        digest = hashlib.sha256()
        with weights.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        weights_sha256 = digest.hexdigest()
        model = InceptionV3W(str(args.weights_dir), download=False, resize_inside=False).to(device).eval()
    else:
        model = fid.build_feature_extractor("clean", device, use_dataparallel=False)

    def features(images: dict[str, Path], names: list[str], label: str):
        return fid.get_files_features(
            [str(images[name].resolve()) for name in names], model, device=device,
            mode="clean", num_workers=0, batch_size=args.batch_size, description=label,
        )

    real_features = features(real, real_names, "Real")
    rows = []
    exploratory = min(len(sim_names), len(real_names)) <= 50
    for label, beta in expected.items():
        stats = None
        if beta is not None and fda_report:
            stats = fda_report["methods"].get(beta_folder(beta))
        elif label == "CycleGAN":
            stats = cycle_report
        if stats and label in folders:
            recorded = {row["file_name"] for row in stats["images"] if row["status"] == "ok"}
            report_dir = Path(stats.get("image_dir", folders[label])).resolve()
            if recorded != paths[label].keys() or report_dir != folders[label].resolve():
                raise ValueError(f"Processing report does not match the images for {label}")
        row = {
            "Method": label, "Beta": beta, "Number of Images": None, "FID": None,
            "Processing Time/Image": stats["seconds_per_image"] if stats else None,
            "Failed Images": stats["failed"] if stats else None,
            "Notes": "Not Run",
        }
        if label in paths:
            score = float(fid.fid_from_feats(features(paths[label], sim_names, label), real_features))
            if not math.isfinite(score):
                raise ValueError(f"Non-finite Clean-FID for {label}")
            row.update({"Number of Images": len(sim_names), "FID": score,
                        "Notes": "Exploratory (small sample)" if exploratory else "Computed"})
            print(f"{label}: {score:.6f}", flush=True)
        rows.append(row)

    result = {
        "mode": "clean", "feature_extractor": "torchscript_inception_v3",
        "device": choice, "batch_size": args.batch_size, "seed": args.seed,
        "sample_caps": {"sim": args.max_sim, "real": args.max_real},
        "image_counts": {"sim": len(sim_names), "real": len(real_names)},
        "exploratory": exploratory, "sim_dir": str(folders["Original Synthetic"].resolve()),
        "real_dir": str(args.real_dir.resolve()), "method_dirs": {k: str(v.resolve()) for k, v in folders.items()},
        "real_file_names": real_names, "sim_file_names": sim_names, "weights_sha256": weights_sha256,
        "versions": {package: version(package) for package in
                     ("clean-fid", "torch", "torchvision", "numpy", "scipy", "Pillow")},
        "results": rows,
    }
    result["fid"] = rows[0]["FID"]  # Preserve the original single-comparison JSON field.
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", required=True, type=Path)
    parser.add_argument("--real-dir", required=True, type=Path)
    parser.add_argument("--fda-root", type=Path, help="Root from the FDA --sweep command")
    parser.add_argument("--cycle-dir", type=Path)
    parser.add_argument(
        "--extra-method",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="Additional method directory to evaluate (e.g. --extra-method 'ControlNet=outputs/local_tv3_demo40').",
    )
    parser.add_argument("--fda-report", type=Path)
    parser.add_argument("--cycle-report", type=Path)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-csv", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--max-sim", type=int)
    parser.add_argument("--max-real", type=int)
    args = parser.parse_args()
    folders = {"Original Synthetic": args.sim_dir}
    expected = {"Original Synthetic": None, **{f"FDA {beta:g}": beta for beta in BETAS}, "CycleGAN": None}
    if args.fda_root:
        folders.update({f"FDA {beta:g}": args.fda_root / beta_folder(beta) / "images" for beta in BETAS})
    if args.cycle_dir:
        folders["CycleGAN"] = args.cycle_dir
    for spec in args.extra_method:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=DIR for --extra-method, got: {spec!r}")
        label, dir_str = spec.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"Empty method label in --extra-method: {spec!r}")
        folders[label] = Path(dir_str.strip())
        expected[label] = None
    csv_path = args.out_csv or args.out_json.with_suffix(".csv")
    sources = [*folders.values(), args.real_dir]
    sources.extend(path for path in (args.fda_report, args.cycle_report) if path)
    if args.weights_dir:
        sources.append(args.weights_dir / WEIGHTS_NAME)
    check_output(csv_path, args.out_json, *sources)
    check_output(args.out_json, *sources)
    result = evaluate(args, folders, expected)
    write_json(args.out_json, result)
    write_csv(csv_path, FIELDS, [
        {key: "N/A" if value is None else value for key, value in row.items()}
        for row in result["results"]
    ])


if __name__ == "__main__":
    main()
