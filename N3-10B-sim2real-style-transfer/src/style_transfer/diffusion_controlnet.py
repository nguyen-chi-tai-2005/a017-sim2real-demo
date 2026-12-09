"""Structure-Guided Diffusion img2img + ControlNet Sim2Real Pipeline (Lead 2).

Supports Stable Diffusion img2img + Depth/Canny ControlNet conditioning (plus optional LoRA
trained on BDD100K) and integrates Instance-Protected Blending for small objects.
"""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.evaluation.gt_normalization import normalize_coco_gt
from src.style_transfer.instance_protect import blend_small_instances

DEFAULT_PROMPT = (
    "dashcam photograph of urban street driving scene, realistic asphalt texture, "
    "natural daylight, automotive camera sensor, sharp vehicles and traffic signs, BDD100K style"
)
DEFAULT_NEG_PROMPT = (
    "cartoon, CGI, video game, 3d render, blurry, deformed cars, distorted traffic signs, artifacts"
)
DEFAULT_CONTROLNET_BY_TYPE: dict[str, str] = {
    "canny": "lllyasviel/sd-controlnet-canny",
    "depth": "lllyasviel/sd-controlnet-depth",
    "seg": "lllyasviel/sd-controlnet-seg",
}


def extract_canny_condition(rgb_np: np.ndarray, low: int = 80, high: int = 180) -> Image.Image:
    edges = cv2.Canny(rgb_np, low, high)
    edges_3ch = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_3ch)


def convert_depth_array_to_control_image(
    depth_arr: np.ndarray,
    target_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Convert Simulator G-buffer metric depth (e.g. VKITTI2 uint16 cm) or disparity to 8-bit RGB."""
    arr = np.asarray(depth_arr)
    if arr.ndim == 3:
        arr = arr[..., 0]

    if arr.dtype == np.uint16 or float(np.max(arr)) > 255.0:
        # Metric depth (VKITTI2 uses uint16 centimeters; 65535 = sky/infinity) -> inverse depth
        depth_f = arr.astype(np.float32)
        valid_mask = (depth_f > 0.0) & (depth_f < 65535.0)
        inv = np.zeros_like(depth_f, dtype=np.float32)
        if np.any(valid_mask):
            inv[valid_mask] = 1.0 / np.maximum(depth_f[valid_mask], 1.0)
            lo = float(np.percentile(inv[valid_mask], 2.0))
            hi = float(np.percentile(inv[valid_mask], 98.0))
            denom = max(hi - lo, 1e-6)
            norm = np.clip((inv - lo) / denom, 0.0, 1.0)
            norm[~valid_mask] = 0.0
        else:
            norm = inv
        u8 = np.round(norm * 255.0).astype(np.uint8)
    else:
        arr_f = arr.astype(np.float32)
        lo, hi = float(np.min(arr_f)), float(np.max(arr_f))
        if hi > lo:
            u8 = np.round((arr_f - lo) / (hi - lo) * 255.0).astype(np.uint8)
        else:
            u8 = arr_f.astype(np.uint8)

    rgb_3ch = np.stack([u8, u8, u8], axis=-1)
    pil_img = Image.fromarray(rgb_3ch)
    if target_size is not None and pil_img.size != target_size:
        pil_img = pil_img.resize(target_size, Image.Resampling.NEAREST)
    return pil_img


def resolve_gbuffer_condition_file(
    condition_dir: str | Path,
    rgb_path: str | Path,
    condition_type: str,
) -> Path | None:
    """Locate matching simulator Depth or Segmentation G-buffer file for a given RGB frame."""
    cdir = Path(condition_dir)
    rgb_p = Path(rgb_path)
    stem = rgb_p.stem

    token_variants = [stem]
    if condition_type == "depth":
        token_variants.extend([stem.replace("_rgb_", "_depth_"), stem.replace("rgb_", "depth_")])
    elif condition_type == "seg":
        token_variants.extend(
            [
                stem.replace("_rgb_", "_classgt_"),
                stem.replace("_rgb_", "_seg_"),
                stem.replace("rgb_", "classgt_"),
                stem.replace("rgb_", "seg_"),
            ]
        )

    for cand_stem in dict.fromkeys(token_variants):
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            cand = cdir / f"{cand_stem}{ext}"
            if cand.exists():
                return cand
    return None


def build_spatial_condition_image(
    orig_pil: Image.Image,
    orig_np: np.ndarray,
    img_path: Path,
    condition_type: str = "canny",
    condition_dir: str | Path | None = None,
    depth_estimator: Any | None = None,
) -> Image.Image:
    """Build spatial ControlNet conditioning map (`canny`, `depth`, or `seg`)."""
    ctype = condition_type.strip().lower()
    if ctype == "canny":
        return extract_canny_condition(orig_np)

    if ctype == "depth":
        if condition_dir is not None:
            gbuf = resolve_gbuffer_condition_file(condition_dir, img_path, "depth")
            if gbuf is None:
                raise FileNotFoundError(
                    f"Missing depth G-buffer for {img_path.name} inside {condition_dir}"
                )
            raw_depth = np.asarray(Image.open(gbuf))
            return convert_depth_array_to_control_image(raw_depth, target_size=orig_pil.size)
        if depth_estimator is not None:
            pred_depth = depth_estimator(orig_pil)["depth"]
            return convert_depth_array_to_control_image(
                np.asarray(pred_depth), target_size=orig_pil.size
            )
        raise ValueError("condition_type='depth' requires --condition-dir or monocular depth model")

    if ctype == "seg":
        if condition_dir is None:
            raise ValueError("condition_type='seg' requires --condition-dir with Sim seg masks")
        gbuf = resolve_gbuffer_condition_file(condition_dir, img_path, "seg")
        if gbuf is None:
            raise FileNotFoundError(
                f"Missing segmentation G-buffer for {img_path.name} inside {condition_dir}"
            )
        seg_pil = Image.open(gbuf).convert("RGB")
        if seg_pil.size != orig_pil.size:
            seg_pil = seg_pil.resize(orig_pil.size, Image.Resampling.NEAREST)
        return seg_pil

    raise ValueError(f"Unsupported condition_type: {condition_type!r}")


def discover_sim_input_images(sim_dir: str | Path) -> tuple[Path, list[tuple[str, Path]]]:
    """Discover input images in flat or nested (`images/...`) folders while preserving relative paths."""
    root = Path(sim_dir)
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    valid_exts = {".jpg", ".jpeg", ".png"}
    entries = [
        (p.relative_to(root).as_posix(), p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in valid_exts
    ]
    return root, entries


def run_controlnet_img2img_batch(
    sim_dir: str | Path,
    out_dir: str | Path,
    coco_gt_path: str | Path | None = None,
    raw_sim_dir: str | Path | None = None,
    sd_model_id: str = "runwayml/stable-diffusion-v1-5",
    controlnet_id: str | None = None,
    condition_type: str = "canny",
    condition_dir: str | Path | None = None,
    lora_weights: str | None = None,
    strength: float = 0.40,
    controlnet_scale: float = 0.85,
    steps: int = 20,
    protect_small: bool = False,
    device: str = "cuda",
    seed: int = 42,
    low_vram: bool = False,
    max_images: int | None = None,
    prompt: str = DEFAULT_PROMPT,
    negative_prompt: str = DEFAULT_NEG_PROMPT,
    sd_variant: str | None = "fp16",
    vae_model_id: str | None = None,
    sd_revision: str | None = None,
    vae_revision: str | None = None,
) -> None:
    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        StableDiffusionControlNetImg2ImgPipeline,
        UniPCMultistepScheduler,
    )

    ctype = condition_type.strip().lower()
    if ctype not in DEFAULT_CONTROLNET_BY_TYPE:
        raise ValueError(f"condition_type must be one of {tuple(DEFAULT_CONTROLNET_BY_TYPE)}")
    resolved_controlnet_id = controlnet_id or DEFAULT_CONTROLNET_BY_TYPE[ctype]

    _, sim_entries = discover_sim_input_images(sim_dir)
    if max_images is not None:
        if max_images < 1:
            raise ValueError("max_images must be positive")
        sim_entries = sim_entries[:max_images]
    if not sim_entries:
        raise ValueError(f"No input images in {sim_dir}")
    raw_lookup: dict[str, Path] = {}
    if raw_sim_dir is not None:
        _, raw_entries = discover_sim_input_images(raw_sim_dir)
        for rel_n, raw_p in raw_entries:
            raw_lookup[rel_n] = raw_p
            raw_lookup.setdefault(Path(rel_n).name, raw_p)
    if protect_small and not coco_gt_path:
        raise ValueError("--protect-small requires --coco-gt")
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    dtype = torch.float16 if is_cuda else torch.float32
    controlnet = ControlNetModel.from_pretrained(resolved_controlnet_id, torch_dtype=dtype)
    depth_estimator = None
    if ctype == "depth" and condition_dir is None:
        from transformers import pipeline as hf_pipeline

        depth_estimator = hf_pipeline("depth-estimation", model="Intel/dpt-hybrid-midas")
    extra_components = {}
    if vae_model_id:
        extra_components["vae"] = AutoencoderKL.from_pretrained(
            vae_model_id, revision=vae_revision, torch_dtype=dtype, use_safetensors=True
        )
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        sd_model_id,
        revision=sd_revision,
        controlnet=controlnet,
        torch_dtype=dtype,
        variant=sd_variant if is_cuda else None,
        safety_checker=None,
        **extra_components,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if lora_weights:
        pipe.load_lora_weights(lora_weights)
    if low_vram and is_cuda:
        pipe.enable_model_cpu_offload(device=device)
        pipe.vae.enable_slicing()
    else:
        pipe.to(device)

    anns_by_filename: dict[str, list[dict[str, Any]]] = {}
    img_id_by_filename: dict[str, int] = {}
    if coco_gt_path:
        with open(coco_gt_path, "r", encoding="utf-8") as f:
            raw_coco = json.load(f)
        coco, _ = normalize_coco_gt(raw_coco, van_policy="car", min_box_side_px=4.0)
        id_to_name = {img["id"]: img["file_name"] for img in coco["images"]}
        for iid, fname in id_to_name.items():
            img_id_by_filename[fname] = int(iid)
            img_id_by_filename.setdefault(Path(fname).name, int(iid))
        for ann in coco["annotations"]:
            fname = id_to_name.get(ann["image_id"])
            if fname:
                anns_by_filename.setdefault(fname, []).append(ann)
                bname = Path(fname).name
                if bname != fname:
                    anns_by_filename.setdefault(bname, []).append(ann)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    output_manifest_rows: list[dict[str, Any]] = []
    metadata = {
        "sd_model_id": sd_model_id,
        "controlnet_id": resolved_controlnet_id,
        "condition_type": ctype,
        "condition_dir": str(condition_dir) if condition_dir is not None else None,
        "raw_sim_dir": str(raw_sim_dir) if raw_sim_dir is not None else None,
        "lora_weights": lora_weights,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "strength": strength,
        "controlnet_scale": controlnet_scale,
        "steps": steps,
        "protect_small": protect_small,
        "low_vram": low_vram,
        "torch_version": torch.__version__,
        "device": device,
        "library_versions": {
            name: version(name) for name in ("diffusers", "transformers", "accelerate", "Pillow")
        },
        "sd_variant": sd_variant if is_cuda else None,
        "sd_revision": sd_revision,
        "vae_model_id": vae_model_id,
        "vae_revision": vae_revision,
        "gpu": torch.cuda.get_device_name(device) if is_cuda else None,
        "gpu_total_vram_mib": round(
            torch.cuda.get_device_properties(device).total_memory / 2**20, 1
        )
        if is_cuda
        else None,
        "images": [],
    }
    for rel_name, img_path in sim_entries:
        orig_pil = Image.open(img_path).convert("RGB")
        orig_np = np.asarray(orig_pil)
        blend_source_np = orig_np
        if raw_lookup:
            raw_match = raw_lookup.get(rel_name) or raw_lookup.get(img_path.name)
            if raw_match is not None:
                raw_pil = Image.open(raw_match).convert("RGB")
                if raw_pil.size == orig_pil.size:
                    blend_source_np = np.asarray(raw_pil)
        cond_pil = build_spatial_condition_image(
            orig_pil=orig_pil,
            orig_np=orig_np,
            img_path=img_path,
            condition_type=ctype,
            condition_dir=condition_dir,
            depth_estimator=depth_estimator,
        )
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result_pil = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=orig_pil,
            control_image=cond_pil,
            strength=strength,
            controlnet_conditioning_scale=controlnet_scale,
            num_inference_steps=steps,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]

        stylized_np = np.asarray(result_pil.resize(orig_pil.size, Image.Resampling.LANCZOS))
        anns_for_img = anns_by_filename.get(rel_name) or anns_by_filename.get(img_path.name)
        if protect_small and anns_for_img:
            stylized_np = blend_small_instances(blend_source_np, stylized_np, anns_for_img)
        dest_file = out_path / rel_name
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(stylized_np).save(dest_file)
        if is_cuda:
            torch.cuda.synchronize(device)
        record = {
            "file_name": rel_name,
            "size": list(orig_pil.size),
            "seed": seed,
            "seconds": round(time.perf_counter() - started, 3),
            "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
            if is_cuda
            else None,
        }
        metadata["images"].append(record)
        manifest_entry: dict[str, Any] = {
            "file_name": rel_name,
            "source_file_name": rel_name,
        }
        matched_iid = img_id_by_filename.get(rel_name) or img_id_by_filename.get(img_path.name)
        if matched_iid is not None:
            manifest_entry["image_id"] = matched_iid
        output_manifest_rows.append(manifest_entry)
        (out_path / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_path / "output_manifest.json").write_text(
            json.dumps(output_manifest_rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ControlNet + SD img2img Sim2Real translation."
    )
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--coco-gt", default=None, help="Optional Sim COCO GT JSON to protect small objects."
    )
    parser.add_argument(
        "--raw-sim-dir",
        default=None,
        help="Optional original raw Sim folder so Hybrid FDA->ControlNet --protect-small blends sharp raw pixels.",
    )
    parser.add_argument(
        "--strength", type=float, default=0.40, help="Denoising strength t0 in (0, 1)."
    )
    parser.add_argument("--lora-weights", default=None, help="Optional BDD100K LoRA checkpoint.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEG_PROMPT)
    parser.add_argument("--controlnet-scale", type=float, default=0.85)
    parser.add_argument(
        "--condition-type",
        choices=["canny", "depth", "seg"],
        default="canny",
        help="Spatial conditioning mode: RGB Canny (default) or Sim Depth/Segmentation G-buffers.",
    )
    parser.add_argument(
        "--condition-dir",
        default=None,
        help="Directory of Sim Depth (uint16/uint8) or Segmentation G-buffer frames.",
    )
    parser.add_argument(
        "--controlnet-id",
        default=None,
        help="Optional explicit ControlNet model ID (auto-selected by --condition-type if omitted).",
    )
    parser.add_argument("--sd-model-id", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--sd-variant", default="fp16", help="Weight variant, or 'none'.")
    parser.add_argument("--vae-model-id", default=None)
    parser.add_argument("--sd-revision", default=None)
    parser.add_argument("--vae-revision", default=None)
    parser.add_argument("--low-vram", action="store_true", help="Offload model components to CPU.")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--protect-small", action="store_true", help="Enable optional BBox blending."
    )
    args = parser.parse_args()

    run_controlnet_img2img_batch(
        sim_dir=args.sim_dir,
        out_dir=args.out_dir,
        coco_gt_path=args.coco_gt,
        raw_sim_dir=args.raw_sim_dir,
        lora_weights=args.lora_weights,
        strength=args.strength,
        device=args.device,
        seed=args.seed,
        steps=args.steps,
        low_vram=args.low_vram,
        max_images=args.max_images,
        protect_small=args.protect_small,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        controlnet_scale=args.controlnet_scale,
        controlnet_id=args.controlnet_id,
        condition_type=args.condition_type,
        condition_dir=args.condition_dir,
        sd_model_id=args.sd_model_id,
        sd_variant=None if args.sd_variant.lower() == "none" else args.sd_variant,
        vae_model_id=args.vae_model_id,
        sd_revision=args.sd_revision,
        vae_revision=args.vae_revision,
    )


if __name__ == "__main__":
    main()
