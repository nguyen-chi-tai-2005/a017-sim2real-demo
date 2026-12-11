"""Fourier Domain Adaptation with fixed Sim/Real pairs and original raster geometry."""

from __future__ import annotations

import argparse
import logging
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy import fft

from src.data.condition_matching import load_pairs_mapping
from src.style_transfer.dashcam_isp import apply_dashcam_isp, soft_fda_np
from src.style_transfer.images import check_output, image_paths, read_rgb, save_image, write_json

BETAS = (0.005, 0.01, 0.03)
LOG = logging.getLogger(__name__)


def validate_beta(beta: float) -> None:
    if not math.isfinite(beta) or not 0 <= beta <= 0.5:
        raise ValueError("beta must be finite and in [0, 0.5]")


def _reference_pixels(reference: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Read reference pixels at the source raster size."""
    if reference.size != size:
        reference = reference.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(reference)


def fda_source_to_target_np(
    src_img: np.ndarray, trg_img: np.ndarray, beta: float = 0.01,
) -> np.ndarray:
    """Swap low-frequency amplitude, keeping source phase until clipping and rounding.

    Inputs are nonempty H×W×3 RGB uint8 arrays. Only the reference may be resized.
    Beta zero bypasses the transform. A positive beta with radius zero swaps DC only.
    """
    validate_beta(beta)
    for image in (src_img, trg_img):
        if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
            raise ValueError("FDA expects nonempty HxWx3 RGB uint8 arrays")
    if beta == 0:
        return src_img.copy()

    height, width = src_img.shape[:2]
    if trg_img.shape != src_img.shape:
        trg_img = _reference_pixels(Image.fromarray(trg_img), (width, height))

    axes = (0, 1)
    source = fft.fftshift(fft.fft2(src_img.astype(np.float32), axes=axes), axes=axes)
    target_amplitude = fft.fftshift(
        np.abs(fft.fft2(trg_img.astype(np.float32), axes=axes)), axes=axes
    )
    radius = math.floor(min(height, width) * beta)
    cy, cx = height // 2, width // 2
    region = np.s_[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1]
    source[region] = target_amplitude[region] * np.exp(1j * np.angle(source[region]))
    pixels = fft.ifft2(fft.ifftshift(source, axes=axes), axes=axes).real
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def beta_folder(beta: float) -> str:
    return f"fda_{beta:g}"


def comparison_grid(panels: list[tuple[str, Image.Image]], width: int = 320) -> Image.Image:
    """Fit previews to identical columns without distorting their aspect ratios."""
    previews = []
    for _, panel in panels:
        preview = panel.copy()
        preview.thumbnail((width, width), Image.Resampling.LANCZOS)
        previews.append(preview)
    height = max(image.height for image in previews)
    canvas = Image.new("RGB", (width * len(panels), height + 26), "#20252b")
    draw = ImageDraw.Draw(canvas)
    for index, ((title, _), preview) in enumerate(zip(panels, previews)):
        x = width * index
        draw.text((x + 8, 7), title, fill="white")
        canvas.paste(preview, (x + (width - preview.width) // 2, 26))
    return canvas


def _resolve_paired_reference(
    sim_name: str,
    explicit_pairs: dict[str, str],
    real_by_rel: dict[str, Path],
    real_by_base: dict[str, str],
) -> str:
    """Resolve explicit Sim->Real pair by exact relative path or unambiguous basename."""
    target_key = explicit_pairs.get(sim_name)
    if target_key is None:
        target_key = explicit_pairs.get(Path(sim_name).name)
    if target_key is None:
        raise ValueError(f"Missing Sim frame in pairs manifest: {sim_name}")
    norm_target = target_key.replace("\\", "/")
    if norm_target in real_by_rel:
        return norm_target
    base_match = real_by_base.get(Path(norm_target).name)
    if base_match is not None:
        return base_match
    raise ValueError(f"Paired Real reference image not found in real_dir: {target_key}")


def run_fda_batch(
    sim_dir: Path, real_dir: Path, outputs: dict[float, Path], seed: int = 42,
    gallery: Path | None = None, samples: int = 12,
    pairs_manifest: Path | None = None,
    soft_window: str | None = None,
    dashcam_isp: bool = False,
    luma_weight: float = 0.65,
    chroma_weight: float = 1.0,
) -> dict:
    """Process one stable pairing per source and record per-method successes and failures."""
    if not outputs or samples < 0:
        raise ValueError("Specify output methods and a nonnegative sample count")
    destinations = [*outputs.values(), *([gallery] if gallery is not None else [])]
    for index, folder in enumerate(destinations):
        check_output(folder, sim_dir, real_dir, *destinations[:index])
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise ValueError(f"Use an empty output directory: {folder}")
    for beta in outputs:
        validate_beta(beta)
    sim, real = image_paths(sim_dir), image_paths(real_dir)
    if not sim or not real:
        raise ValueError("Both domains must contain images")

    explicit_pairs = load_pairs_mapping(pairs_manifest) if pairs_manifest is not None else None
    real_by_base: dict[str, str] = {}
    ambiguous_bases: set[str] = set()
    for r_rel in real:
        bname = Path(r_rel).name
        if bname in real_by_base:
            ambiguous_bases.add(bname)
        else:
            real_by_base[bname] = r_rel
    for bname in ambiguous_bases:
        real_by_base.pop(bname, None)

    rng = random.Random(seed)
    references = list(real)
    rows: dict[float, list[dict]] = {beta: [] for beta in outputs}
    comparisons = 0
    swap_amplitude = any(beta > 0 for beta in outputs)
    start = perf_counter()
    for name, path in sim.items():
        if explicit_pairs is not None:
            reference = _resolve_paired_reference(name, explicit_pairs, real, real_by_base)
        else:
            reference = rng.choice(references)
        panels = []
        common_error = None
        try:
            original, target = read_rgb(path), read_rgb(real[reference])
            src = np.asarray(original)
            trg = _reference_pixels(target, original.size if swap_amplitude else target.size)
            panels = [("Original Sim", original), ("Reference Real", target)]
        except (OSError, ValueError) as exc:
            common_error = str(exc)

        for beta, folder in outputs.items():
            row = {"file_name": name, "reference": reference, "status": "failed"}
            tick = perf_counter()
            try:
                if common_error is not None:
                    raise ValueError(common_error)
                if soft_window is not None:
                    stylized_np = soft_fda_np(
                        src, trg, beta, window=soft_window, lab_mode=True,
                        luma_weight=luma_weight, chroma_weight=chroma_weight,
                    )
                else:
                    stylized_np = fda_source_to_target_np(src, trg, beta)
                if dashcam_isp:
                    stylized_np = apply_dashcam_isp(stylized_np, seed=seed)
                stylized = Image.fromarray(stylized_np)
                output = folder / name
                save_image(stylized, output)
                row.update(status="ok", width=stylized.width, height=stylized.height)
                if gallery is not None and comparisons < samples:
                    panels.append((f"FDA {beta:g}", read_rgb(output)))
            except (OSError, ValueError) as exc:
                row.update(status="failed", error=str(exc))
                LOG.warning("FDA beta=%s %s: %s", beta, name, exc)
            row["seconds"] = perf_counter() - tick
            rows[beta].append(row)

        if gallery is not None and comparisons < samples and len(panels) == len(outputs) + 2:
            save_image(comparison_grid(panels), gallery / f"{name}.png")
            comparisons += 1

    methods = {}
    for beta, items in rows.items():
        successful = [row for row in items if row["status"] == "ok"]
        methods[beta_folder(beta)] = {
            "beta": beta, "image_dir": str(outputs[beta].resolve()),
            "success": len(successful), "failed": len(items) - len(successful),
            "resolutions": sorted({(row["width"], row["height"]) for row in successful}),
            "seconds": sum(row["seconds"] for row in items),
            "seconds_per_image": (
                sum(row["seconds"] for row in successful) / len(successful) if successful else None
            ),
            "images": items,
        }
    return {
        "seed": seed,
        "pairing_mode": "condition_matched" if pairs_manifest is not None else "random_seed",
        "pairs_manifest": str(pairs_manifest.resolve()) if pairs_manifest is not None else None,
        "sim_dir": str(sim_dir.resolve()),
        "real_reference_dir": str(real_dir.resolve()),
        "total_seconds": perf_counter() - start,
        "comparisons": comparisons,
        "methods": methods,
    }


def run_fda_folder(
    sim_dir: str | Path, real_dir: str | Path, out_dir: str | Path,
    beta: float = 0.01, seed: int = 42, pairs_manifest: str | Path | None = None,
) -> int:
    """Compatibility entry point for a single beta."""
    pm = Path(pairs_manifest) if pairs_manifest is not None else None
    result = run_fda_batch(Path(sim_dir), Path(real_dir), {beta: Path(out_dir)}, seed, pairs_manifest=pm)
    return result["methods"][beta_folder(beta)]["success"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", required=True, type=Path)
    parser.add_argument("--real-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--beta", type=float, default=0.01)
    modes.add_argument("--sweep", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pairs-manifest",
        type=Path,
        default=None,
        help="Optional Condition-Matched Sim->Real pairs JSON from src.data.condition_matching.",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--gallery-dir", type=Path)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument(
        "--soft-window",
        choices=("gaussian", "cosine"),
        default=None,
        help="Optional ringing-free Soft-Window Lab FDA instead of hard square mask.",
    )
    parser.add_argument(
        "--dashcam-isp",
        action="store_true",
        help="Apply lightweight geometry-preserving dashcam ISP after FDA.",
    )
    parser.add_argument("--luma-weight", type=float, default=0.65)
    parser.add_argument("--chroma-weight", type=float, default=1.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.report:
        check_output(args.report, args.sim_dir, args.real_dir, args.out_dir,
                     *([args.gallery_dir] if args.gallery_dir else []))
    outputs = (
        {beta: args.out_dir / beta_folder(beta) / "images" for beta in BETAS}
        if args.sweep else {args.beta: args.out_dir}
    )
    report = run_fda_batch(
        args.sim_dir,
        args.real_dir,
        outputs,
        args.seed,
        args.gallery_dir,
        args.samples,
        pairs_manifest=args.pairs_manifest,
        soft_window=args.soft_window,
        dashcam_isp=args.dashcam_isp,
        luma_weight=args.luma_weight,
        chroma_weight=args.chroma_weight,
    )
    if args.report:
        write_json(args.report, report)
    for key, method in report["methods"].items():
        LOG.info("%s: %s succeeded, %s failed", key, method["success"], method["failed"])
    if any(method["failed"] for method in report["methods"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
