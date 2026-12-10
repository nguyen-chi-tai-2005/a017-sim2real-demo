"""Inference-only SDXL + Canny with an optional pretrained IP-Adapter style reference.

Text and reference encoders are released before loading the denoising network.
Sequential CPU offload bounds GPU use; no optimizer or training is involved.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

PROMPT = (
    "unedited dashboard camera photograph, natural daylight, neutral white balance, "
    "realistic asphalt and foliage, natural materials, authentic camera exposure, documentary photography"
)
NEGATIVE = "CGI, video game, cartoon, illustration, plastic texture, oversaturated, blurry, distorted vehicles"


def prepare_canvas(image: Image.Image, long_side: int = 1536):
    """Resize uniformly then pad right/bottom; record the crop for exact restoration."""
    if long_side < 512 or long_side > 2048:
        raise ValueError("long_side must be between 512 and 2048")
    width, height = image.size
    scale = long_side / max(width, height)
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    picture = image.convert("RGB").resize(resized, Image.Resampling.LANCZOS)
    canvas_size = tuple(max(512, ((side + 63) // 64) * 64) for side in resized)
    canvas = np.pad(
        np.asarray(picture),
        ((0, canvas_size[1] - resized[1]), (0, canvas_size[0] - resized[0]), (0, 0)),
        mode="edge",
    )
    return Image.fromarray(canvas), resized


def restore_canvas(image: Image.Image, resized: tuple[int, int], original: tuple[int, int]):
    if image.width < resized[0] or image.height < resized[1]:
        raise ValueError("Generated canvas is smaller than the recorded content")
    return image.crop((0, 0, *resized)).resize(original, Image.Resampling.LANCZOS)


def canny_condition(image: Image.Image, boxes: list, coarse_background: bool = False):
    """Relax fine background edges while retaining original Canny inside Sim GT boxes."""
    import cv2

    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    full = cv2.Canny(gray, 80, 180)
    if not coarse_background:
        return Image.fromarray(full).convert("RGB")
    coarse = cv2.Canny(cv2.GaussianBlur(gray, (7, 7), 1.5), 80, 180)
    width, height = image.size
    for bbox in boxes:
        if len(bbox) != 4 or not np.isfinite(bbox).all() or bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError("Invalid source bbox for edge protection")
        x, y, bw, bh = bbox
        x0, y0 = max(0, int(np.floor(x)) - 4), max(0, int(np.floor(y)) - 4)
        x1, y1 = min(width, int(np.ceil(x + bw)) + 4), min(height, int(np.ceil(y + bh)) + 4)
        if x0 < x1 and y0 < y1:
            coarse[y0:y1, x0:x1] = full[y0:y1, x0:x1]
    return Image.fromarray(coarse).convert("RGB")


def selected_sources(manifest_path: Path, inputs: list[Path], split: str = "val"):
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown source split")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lookup = {Path(row["file_name"]).name: row for row in manifest["images"]}
    result = []
    if len({path.name for path in inputs}) != len(inputs):
        raise ValueError("Input names must be unique")
    for path in inputs:
        row = lookup.get(path.name)
        if row is None or row.get("split") != split:
            label = "validation" if split == "val" else split
            raise ValueError(f"Pilot requires a frozen {label} image: {path.name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"Source SHA256 mismatch: {path.name}")
        result.append({**row, "local_path": str(path)})
    return result


def run(args):
    import torch
    from diffusers import (
        AutoencoderKL, ControlNetModel, DPMSolverMultistepScheduler,
        StableDiffusionXLPipeline, StableDiffusionXLControlNetImg2ImgPipeline,
    )
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this bounded SDXL pilot")
    if not all(np.isfinite(value) for value in (
        args.strength, args.controlnet_scale, args.guidance_scale, args.ip_scale
    )):
        raise ValueError("Inference parameters must be finite")
    if not 0 < args.strength <= 1 or int(args.steps * args.strength) < 1:
        raise ValueError("Invalid strength / steps")
    if min(args.controlnet_scale, args.guidance_scale, args.ip_scale) < 0:
        raise ValueError("Guidance scales must be nonnegative")
    if not 512 <= args.long_side <= 2048:
        raise ValueError("long_side must be between 512 and 2048")
    sources = selected_sources(args.manifest, args.input)
    boxes_by_id = {source["id"]: [] for source in sources}
    if args.coarse_background:
        if args.coco_gt is None:
            raise ValueError("Coarse background edges require Sim --coco-gt")
        ground_truth = json.loads(args.coco_gt.read_text(encoding="utf-8"))
        gt_images = {row["id"]: row for row in ground_truth["images"]}
        for source in sources:
            gt_image = gt_images.get(source["id"])
            if gt_image is None or (gt_image["width"], gt_image["height"]) != (source["width"], source["height"]):
                raise ValueError("Source GT image alignment mismatch")
        for annotation in ground_truth["annotations"]:
            if annotation["image_id"] in boxes_by_id:
                boxes_by_id[annotation["image_id"]].append(annotation["bbox"])
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Use an empty output folder")
    references = [] if args.without_reference else args.reference
    if not references and not args.without_reference:
        raise ValueError("Provide training reference photos or --without-reference")
    if args.reference_only and not references:
        raise ValueError("--reference-only requires reference photos")
    for reference in references:
        if "train" not in reference.parts:
            raise ValueError("Reference photos must be explicitly from the training pool")
        if not reference.is_file():
            raise FileNotFoundError(reference)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16
    model = args.weights / "realvisxl_v50"
    adapter = args.weights / "ip_adapter_sdxl"
    print("STAGE text embeddings", flush=True)
    if args.text_embeds:
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(args.text_embeds, framework="pt") as cache:
            cache_metadata = cache.metadata()
        provenance = json.loads((model / "download_provenance.json").read_text(encoding="utf-8"))
        if (cache_metadata.get("prompt") != PROMPT or cache_metadata.get("negative_prompt") != NEGATIVE
                or cache_metadata.get("model_revision") != provenance["revision"]):
            raise ValueError("Cached text embeddings do not match the model and prompts")
        cache_values = load_file(args.text_embeds)
        text = [cache_values[key] for key in ("prompt", "negative", "pooled", "negative_pooled")]
    else:
        text_pipe = StableDiffusionXLPipeline.from_pretrained(
            model, unet=None, vae=None, torch_dtype=dtype, variant="fp16", local_files_only=True,
        ).to("cuda")
        with torch.inference_mode():
            encoded = text_pipe.encode_prompt(PROMPT, negative_prompt=NEGATIVE, device="cuda")
            text = [embedding.detach().cpu() for embedding in encoded]
        del encoded, text_pipe
    gc.collect()
    torch.cuda.empty_cache()

    reference_embeds = None
    if references:
        print("STAGE reference embeddings", flush=True)
        encoder = CLIPVisionModelWithProjection.from_pretrained(
            adapter / "models/image_encoder", torch_dtype=dtype, local_files_only=True,
        ).to("cuda")
        processor = CLIPImageProcessor(size=encoder.config.image_size, crop_size=encoder.config.image_size)
        vectors = []
        with torch.inference_mode():
            for reference in references:
                with Image.open(reference) as picture:
                    pixels = processor(images=picture.convert("RGB"), return_tensors="pt").pixel_values
                vectors.append(encoder(pixels.to("cuda", dtype=dtype)).image_embeds.cpu())
        # Average reference embeddings, keeping style strength independent of reference count.
        positive = torch.stack(vectors).mean(dim=0)[None]
        reference_embeds = torch.cat([torch.zeros_like(positive), positive], dim=0)
        del encoder, pixels, vectors
        gc.collect()
        torch.cuda.empty_cache()

    print("STAGE denoiser", flush=True)
    controlnet = ControlNetModel.from_pretrained(
        args.weights / "controlnet_canny_sdxl_small", torch_dtype=dtype,
        variant="fp16", local_files_only=True,
    )
    vae = AutoencoderKL.from_pretrained(
        args.weights / "sdxl_vae_fp16_fix", torch_dtype=dtype, local_files_only=True,
    )
    pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
        model, controlnet=controlnet, vae=vae, text_encoder=None, text_encoder_2=None,
        tokenizer=None, tokenizer_2=None, torch_dtype=dtype, variant="fp16", local_files_only=True,
        add_watermarker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True,
    )
    if references:
        pipe.load_ip_adapter(
            adapter, subfolder="sdxl_models", weight_name="ip-adapter_sdxl_vit-h.safetensors",
            image_encoder_folder=None, local_files_only=True,
        )
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    protocol = {
        "training": False, "split": "val", "sources": sources,
        "references": [{"path": str(p), "split": "train", "selection": "manual daytime road photo",
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in references],
        "prompt": PROMPT, "negative_prompt": NEGATIVE, "steps": args.steps,
        "strength": args.strength, "controlnet_scale": args.controlnet_scale,
        "guidance_scale": args.guidance_scale, "seed": args.seed, "long_side": args.long_side,
        "models": [json.loads((args.weights / name / "download_provenance.json").read_text(encoding="utf-8"))
                   for name in (["realvisxl_v50", "controlnet_canny_sdxl_small", "sdxl_vae_fp16_fix"]
                                + (["ip_adapter_sdxl"] if references else []))],
        "ip_style_scale": args.ip_scale, "runs": [],
        "reference_only": args.reference_only,
        "coarse_background": args.coarse_background,
        "coco_gt_sha256": hashlib.sha256(args.coco_gt.read_bytes()).hexdigest() if args.coarse_background else None,
        "runtime": {"torch": torch.__version__, "diffusers": version("diffusers"),
                    "transformers": version("transformers"), "gpu": torch.cuda.get_device_name(),
                    "offload": "sequential CPU", "dtype": str(dtype)},
        "timing_scope": "Per image: inference, offload, restore and save; excludes loading and embedding encoders",
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    methods = ("sdxl_control", "sdxl_reference") if references else ("sdxl_control",)
    if args.reference_only:
        methods = ("sdxl_reference",)
    for method in methods:
        # Only the style-associated up-block is enabled for the reference branch.
        if references:
            pipe.set_ip_adapter_scale(0.0 if method == "sdxl_control" else {"up": {"block_0": [0.0, args.ip_scale, 0.0]}})
        destination = args.out_dir / method
        destination.mkdir()
        for source in sources:
            path = Path(source["local_path"])
            with Image.open(path) as picture:
                original = picture.convert("RGB")
            canvas, resized = prepare_canvas(original, args.long_side)
            # Canny on original RGB, then the exact same spatial transform as the image.
            edge = canny_condition(original, boxes_by_id[source["id"]], args.coarse_background)
            control, control_size = prepare_canvas(edge, args.long_side)
            assert control_size == resized
            conditions = args.out_dir / "conditions"
            conditions.mkdir(exist_ok=True)
            control.save(conditions / f"{path.stem}.png")
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                result = pipe(
                    image=canvas, control_image=control, width=canvas.width, height=canvas.height,
                    strength=args.strength, num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale, controlnet_conditioning_scale=args.controlnet_scale,
                    prompt_embeds=text[0], negative_prompt_embeds=text[1],
                    pooled_prompt_embeds=text[2], negative_pooled_prompt_embeds=text[3],
                    generator=torch.Generator(device="cpu").manual_seed(args.seed),
                    **({"ip_adapter_image_embeds": [reference_embeds]} if references else {}),
                ).images[0]
            torch.cuda.synchronize()
            if result.size != canvas.size:
                raise ValueError("Pipeline unexpectedly changed canvas dimensions")
            restored = restore_canvas(result, resized, original.size)
            output = destination / f"{path.stem}.png"
            restored.save(output)
            record = {"method": method, "image_id": source["id"], "source": path.name,
                      "output": str(output), "original_size": original.size, "canvas_size": canvas.size,
                      "seconds": round(time.perf_counter() - started, 3),
                      "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                      "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
            protocol["runs"].append(record)
            (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
            print(json.dumps(record), flush=True)
    print("COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--reference", nargs="+", type=Path, default=[])
    parser.add_argument("--without-reference", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--text-embeds", type=Path, default=None)
    parser.add_argument("--coarse-background", action="store_true")
    parser.add_argument("--coco-gt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.json"))
    parser.add_argument("--strength", type=float, default=0.4)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--controlnet-scale", type=float, default=0.9)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--ip-scale", type=float, default=0.5)
    parser.add_argument("--long-side", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
