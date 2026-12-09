"""FDA reconstruction controls: geometry alone and VAE round-trip, without denoising.

Posterior mode is deterministic; sample uses the pipeline's CPU-generator convention.
Both apply the pipeline latent scaling/unscaling, image processor and dtype. These
are diagnostics, not style-transfer candidates or evidence of domain adaptation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from src.style_transfer.diffusion_controlnet import (
    discover_sim_input_images,
    load_protection_annotations,
    prepare_diffusion_geometry,
    restore_diffusion_geometry,
)


def run_vae_diagnostics(
    input_dir: str,
    coco_gt: str,
    output_dir: str,
    seed: int = 42,
    model_id: str = "runwayml/stable-diffusion-v1-5",
) -> None:
    import torch
    from diffusers import AutoencoderKL
    from diffusers.image_processor import VaeImageProcessor

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a fresh output directory")
    _, entries = discover_sim_input_images(input_dir)
    if not entries:
        raise ValueError("No input images")
    source_root, output_root = Path(input_dir).resolve(), root.resolve()
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError("Diagnostic outputs must be outside the input image tree")
    png_names = [Path(rel).with_suffix(".png").as_posix() for rel, _ in entries]
    if len(set(png_names)) != len(png_names):
        raise ValueError("Input filenames collide after PNG conversion")
    _, ids, norm = load_protection_annotations(coco_gt, entries)
    root.mkdir(parents=True, exist_ok=True)
    vae = (
        AutoencoderKL.from_pretrained(
            model_id,
            subfolder="vae",
            variant="fp16",
            torch_dtype=torch.float16,
        )
        .to("cuda")
        .eval()
    )
    vae.enable_slicing()
    scale = 2 ** (len(vae.config.block_out_channels) - 1)
    if scale != 8:
        raise ValueError("Geometry controls currently require an 8x VAE")
    processor = VaeImageProcessor(vae_scale_factor=scale)
    names = ["geometry_resize_only"] + [
        f"vae_{geometry}_{posterior}"
        for geometry in ("resize", "pad")
        for posterior in ("mode", "sample")
    ]
    rows = {name: [] for name in names}

    def save(name, rel, source, output, **record):
        filename = Path(rel).with_suffix(".png").as_posix()
        dest = root / name / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        output.save(dest)
        rows[name].append(
            {
                "image_id": ids[rel],
                "file_name": filename,
                "source_file_name": rel,
                "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                **record,
            }
        )

    with torch.inference_mode():
        for rel, path in entries:
            image = Image.open(path).convert("RGB")
            w, h = image.size
            resized = image.resize((w - w % scale, h - h % scale), Image.Resampling.LANCZOS)
            save(
                "geometry_resize_only",
                rel,
                path,
                restore_diffusion_geometry(resized, image.size, "resize"),
            )
            for geometry in ("resize", "pad"):
                prepared, _ = prepare_diffusion_geometry(image, image, geometry)
                tensor = processor.preprocess(prepared).to(device="cuda", dtype=vae.dtype)
                torch.cuda.synchronize()
                started = time.perf_counter()
                posterior = vae.encode(tensor).latent_dist
                torch.cuda.synchronize()
                encode_seconds = time.perf_counter() - started
                for kind in ("mode", "sample"):
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    latent = (
                        posterior.mode()
                        if kind == "mode"
                        else posterior.sample(
                            generator=torch.Generator(device="cpu").manual_seed(seed)
                        )
                    ) * vae.config.scaling_factor
                    decoded = vae.decode(latent / vae.config.scaling_factor).sample
                    result = processor.postprocess(decoded, output_type="pil")[0]
                    output = restore_diffusion_geometry(result, image.size, geometry)
                    torch.cuda.synchronize()
                    save(
                        f"vae_{geometry}_{kind}",
                        rel,
                        path,
                        output,
                        geometry=geometry,
                        posterior=kind,
                        seed=seed,
                        encode_seconds=encode_seconds,
                        decode_and_postprocess_seconds=time.perf_counter() - started,
                        prepared_image_size=list(prepared.size),
                        encoded_image_size=[tensor.shape[-1], tensor.shape[-2]],
                        decoded_image_size=list(result.size),
                    )
                    del decoded, latent
                del tensor, posterior
            print(f"VAE diagnostics: {rel}", flush=True)
    for name in names:
        (root / name / "output_manifest.json").write_text(json.dumps(rows[name], indent=2))
    metadata = {
        "sd_model_id": model_id,
        "vae_subfolder": "vae",
        "dtype": "float16",
        "torch_version": torch.__version__,
        "seed": seed,
        "gt_normalization": norm,
        "note": "No denoising, UNet or ControlNet. Geometry changes latent grid/noise layout.",
        "variants": rows,
    }
    (root / "diagnostics.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--coco-gt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_vae_diagnostics(args.input_dir, args.coco_gt, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
