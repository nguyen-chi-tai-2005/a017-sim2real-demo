"""Single-GPU SD1.5 UNet LoRA pilot with frozen-base audit and resumable optimizer.

Caches frozen VAE posterior modes/text embeddings, trains epsilon/v prediction
with FP32 MSE and FP16 autocast, and selects adapters by fixed-noise held-out
denoising loss. That loss does NOT establish realism, bbox preservation or mAP.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageOps

BASE_MODEL = "runwayml/stable-diffusion-v1-5"


def validate_rows(rows: list[dict]) -> None:
    groups = {"train": set(), "validation": set()}
    hashes = set()
    for row in rows:
        if row["source_split"] != "train" or row["split"] not in groups:
            raise ValueError(
                "Only source BDD100K train is allowed for training/internal validation"
            )
        if row["sha256"] in hashes:
            raise ValueError("Duplicate image SHA256")
        hashes.add(row["sha256"])
        groups[row["split"]].add(row["group"])
    if not all(groups.values()) or groups["train"] & groups["validation"]:
        raise ValueError("Require nonempty, disjoint train/validation groups")


def manifest_inputs(manifest_path: str) -> tuple[dict, str]:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("complete") is False:
        raise ValueError("Incomplete source dataset manifest")
    validate_rows(manifest["images"])
    counts = {
        split: sum(r["split"] == split for r in manifest["images"])
        for split in ("train", "validation")
    }
    if counts["train"] < 64 or counts["validation"] < 16:
        raise ValueError("Pilot requires at least 64 train / 16 validation images")
    for row in manifest["images"]:
        image_path = (path.parent / row["file_name"]).resolve()
        if not image_path.is_relative_to(path.parent.resolve()):
            raise ValueError("Image path escapes dataset directory")
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Source hash mismatch: {row['file_name']}")
    return manifest, hashlib.sha256(path.read_bytes()).hexdigest()


def cache_inputs(manifest_path: str, cache_path: Path, width: int, height: int, snapshot: Path):
    import torch
    from diffusers import AutoencoderKL
    from diffusers.image_processor import VaeImageProcessor
    from transformers import CLIPTextModel, CLIPTokenizer

    manifest, digest = manifest_inputs(manifest_path)
    identity = {
        "dataset_sha256": digest,
        "width": width,
        "height": height,
        "base_revision": snapshot.name,
        "vae_posterior": "mode",
    }
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached["identity"] != identity:
            raise ValueError("Cache identity mismatch")
        return cached
    vae = (
        AutoencoderKL.from_pretrained(snapshot / "vae", variant="fp16", torch_dtype=torch.float16)
        .to("cuda")
        .eval()
    )
    vae.requires_grad_(False)
    processor = VaeImageProcessor(vae_scale_factor=8)
    latents = []
    with torch.inference_mode():
        for i, row in enumerate(manifest["images"]):
            image = Image.open(Path(manifest_path).parent / row["file_name"]).convert("RGB")
            image = ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS)
            x = processor.preprocess(image).to(device="cuda", dtype=torch.float16)
            z = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
            latents.append(z[0].cpu())
            if (i + 1) % 32 == 0:
                print(f"VAE cache {i + 1}/{len(manifest['images'])}", flush=True)
    del vae, x, z
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer = CLIPTokenizer.from_pretrained(snapshot / "tokenizer")
    encoder = (
        CLIPTextModel.from_pretrained(
            snapshot / "text_encoder", variant="fp16", torch_dtype=torch.float16
        )
        .to("cuda")
        .eval()
    )
    encoder.requires_grad_(False)
    tokens = tokenizer(
        manifest["prompt"],
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids
    with torch.inference_mode():
        embedding = encoder(tokens.to("cuda"))[0].cpu()
    del encoder, tokens
    gc.collect()
    torch.cuda.empty_cache()
    cached = {
        "identity": identity,
        "latents": torch.stack(latents),
        "embedding": embedding,
        "rows": manifest["images"],
        "prompt": manifest["prompt"],
    }
    torch.save(cached, cache_path)
    return cached


def parameters_digest(model, trainable: bool) -> str:
    import torch

    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad == trainable:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def train(
    manifest_path: str,
    output_dir: str,
    max_steps: int = 64,
    rank: int = 4,
    accumulation: int = 2,
    width: int = 512,
    height: int = 288,
    checkpoint_every: int = 16,
    resume: str | None = None,
    seed: int = 42,
) -> dict:
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

    if min(max_steps, rank, accumulation, checkpoint_every) < 1:
        raise ValueError("Steps/rank/accumulation/checkpoint interval must be positive")
    if min(width, height) < 64 or width % 8 or height % 8:
        raise ValueError("Training sizes must be multiples of 8 and at least 64")
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires CUDA")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()) and resume is None:
        raise ValueError("Use a new run directory, or explicitly resume a checkpoint")
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    snapshot = Path(snapshot_download(BASE_MODEL, local_files_only=True))
    cached = cache_inputs(manifest_path, root / "cache.pt", width, height, snapshot)
    scheduler = DDPMScheduler.from_pretrained(snapshot / "scheduler")
    unet = UNet2DConditionModel.from_pretrained(
        snapshot / "unet", variant="fp16", torch_dtype=torch.float16
    ).to("cuda")
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    train_indices = [i for i, r in enumerate(cached["rows"]) if r["split"] == "train"]
    val_indices = [i for i, r in enumerate(cached["rows"]) if r["split"] == "validation"]
    embedding = cached["embedding"].to("cuda")
    # clone converts cached inference tensors to ordinary tensors usable in backward.
    latent_cache = cached["latents"].clone()
    train_identity = {
        **cached["identity"],
        "rank": rank,
        "accumulation": accumulation,
        "seed": seed,
        "lr": 1e-4,
    }
    config = {
        "identity": train_identity,
        "base_model": BASE_MODEL,
        "max_steps": max_steps,
        "source_manifest": manifest_path,
        "prompt": cached["prompt"],
        "train_images": len(train_indices),
        "validation_images": len(val_indices),
        "trainable_parameters": sum(p.numel() for p in params),
        "optimizer": "AdamW, constant learning rate",
        "mixed_precision": "FP16 autocast, FP32 LoRA parameters/loss",
        "checkpoint_every": checkpoint_every,
        "gradient_checkpointing": True,
        "versions": {k: version(k) for k in ("torch", "diffusers", "peft", "transformers")},
        "selection": "Fixed-noise BDD internal validation denoising MSE; not realism/mAP proof.",
    }
    step, micro_index = 0, 0
    noise_rng = torch.Generator(device="cpu").manual_seed(seed)
    if resume is not None:
        state = torch.load(
            Path(resume) / "training_state.pt", map_location="cpu", weights_only=True
        )
        if state["identity"] != train_identity:
            raise ValueError("Resume identity mismatch")
        set_peft_model_state_dict(unet, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, micro_index = state["step"], state["micro_index"]
        noise_rng.set_state(state["noise_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        if max_steps <= step:
            raise ValueError("Resume target must exceed saved optimizer step")
    (root / "config.json").write_text(json.dumps(config, indent=2))
    frozen_before = parameters_digest(unet, False)
    initial_trainable = {
        n: p.detach().cpu().clone() for n, p in unet.named_parameters() if p.requires_grad
    }
    initial_adapter_sha = parameters_digest(unet, True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def predict_loss(index, generator):
        latent = latent_cache[index : index + 1].to("cuda")
        noise = torch.randn(latent.shape, generator=generator).to(device="cuda", dtype=latent.dtype)
        timestep = torch.randint(
            scheduler.config.num_train_timesteps, (1,), generator=generator
        ).to("cuda")
        noisy = scheduler.add_noise(latent, noise, timestep)
        kind = scheduler.config.prediction_type
        target = noise if kind == "epsilon" else scheduler.get_velocity(latent, noise, timestep)
        if kind not in ("epsilon", "v_prediction"):
            raise ValueError("Unsupported prediction target")
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = unet(noisy, timestep, encoder_hidden_states=embedding).sample
        return F.mse_loss(prediction.float(), target.float(), reduction="mean")

    def validation():
        unet.eval()
        values = []
        with torch.no_grad():
            for index in val_indices:
                generator = torch.Generator(device="cpu").manual_seed(seed + 100000 + index)
                values.append(float(predict_loss(index, generator)))
        unet.train()
        return sum(values) / len(values)

    def checkpoint(val_loss):
        folder = root / "checkpoints" / f"step_{step:06d}"
        folder.mkdir(parents=True, exist_ok=False)
        adapter = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(unet).items()}
        StableDiffusionPipeline.save_lora_weights(
            folder,
            unet_lora_layers=convert_state_dict_to_diffusers(adapter),
            safe_serialization=True,
        )
        state = {
            "identity": train_identity,
            "step": step,
            "micro_index": micro_index,
            "adapter": adapter,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "noise_rng": noise_rng.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "validation_loss": val_loss,
        }
        torch.save(state, folder / "training_state.pt")
        (folder / "checkpoint.json").write_text(
            json.dumps({"step": step, "validation_loss": val_loss}, indent=2)
        )
        return folder

    baseline = validation()
    if resume is None:
        (root / "base_validation.json").write_text(
            json.dumps({"optimizer_step": 0, "validation_loss": baseline}, indent=2)
        )
    with (root / "validation_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"optimizer_step": step, "validation_loss": baseline, "kind": "segment_start"}
            )
            + "\n"
        )
    print(
        json.dumps(
            {
                "start_step": step,
                "validation_loss": baseline,
                "trainable_parameters": config["trainable_parameters"],
            }
        ),
        flush=True,
    )
    history = []
    skips = 0
    unet.train()
    while step < max_steps:
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accumulation):
            epoch, position = divmod(micro_index, len(train_indices))
            order = torch.randperm(
                len(train_indices), generator=torch.Generator().manual_seed(seed + epoch)
            )
            index = train_indices[int(order[position])]
            micro_index += 1
            loss = predict_loss(index, noise_rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            losses.append(float(loss.detach()))
            scaler.scale(loss / accumulation).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skips += 1
            if skips > 10:
                raise FloatingPointError("Too many skipped AMP optimizer steps")
            continue
        step += 1
        row = {
            "optimizer_step": step,
            "micro_index": micro_index,
            "train_loss": sum(losses) / len(losses),
            "grad_norm_before_clip": float(grad_norm),
            "amp_scale": scaler.get_scale(),
            "seconds_since_start": round(time.perf_counter() - started, 3),
            "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
        if step % checkpoint_every == 0 or step == max_steps:
            row["validation_loss"] = validation()
            row["checkpoint"] = str(checkpoint(row["validation_loss"]))
        with (root / "train_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        history.append(row)
    frozen_after = parameters_digest(unet, False)
    if frozen_after != frozen_before:
        raise AssertionError("Frozen base parameters changed")
    update_norm = math.sqrt(
        sum(
            float(((p.detach().cpu() - initial_trainable[n]) ** 2).sum())
            for n, p in unet.named_parameters()
            if p.requires_grad
        )
    )
    adapter_sha = parameters_digest(unet, True)
    if adapter_sha == initial_adapter_sha or update_norm == 0:
        raise AssertionError("No actual LoRA weight updates occurred")
    all_checkpoints = [
        json.loads(p.read_text()) | {"path": str(p.parent)}
        for p in (root / "checkpoints").glob("*/checkpoint.json")
    ]
    best = min(all_checkpoints, key=lambda r: (r["validation_loss"], r["step"]))
    best_dir = root / "best_adapter"
    best_dir.mkdir(exist_ok=True)
    shutil.copyfile(
        Path(best["path"]) / "pytorch_lora_weights.safetensors",
        best_dir / "pytorch_lora_weights.safetensors",
    )
    summary = {
        "complete": True,
        "optimizer_steps_total": step,
        "optimizer_steps_this_segment": len(history),
        "resume_from": resume,
        "segment_initial_validation_loss": baseline,
        "base_validation_loss": json.loads((root / "base_validation.json").read_text())[
            "validation_loss"
        ],
        "best_trained_checkpoint_improves_base": best["validation_loss"]
        < json.loads((root / "base_validation.json").read_text())["validation_loss"],
        "best_validation_checkpoint": best,
        "last_validation_loss": history[-1]["validation_loss"],
        "frozen_base_sha256_before": frozen_before,
        "frozen_base_sha256_after": frozen_after,
        "adapter_sha256_before": initial_adapter_sha,
        "adapter_sha256_after": adapter_sha,
        "adapter_update_l2_this_segment": update_norm,
        "amp_skipped_steps": skips,
        "runtime_seconds_this_segment": time.perf_counter() - started,
        "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "note": "Actual LoRA optimization completed. Denoising loss is not evidence of Sim2Real improvement.",
    }
    (root / "training_summary.json").write_text(json.dumps(summary, indent=2))
    (best_dir / "adapter_metadata.json").write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                "base_revision": snapshot.name,
                "dataset_sha256": cached["identity"]["dataset_sha256"],
                "prompt": cached["prompt"],
                "rank": rank,
                "checkpoint": best,
                "adapter_file_sha256": hashlib.sha256(
                    (best_dir / "pytorch_lora_weights.safetensors").read_bytes()
                ).hexdigest(),
                "selection_note": config["selection"],
            },
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-steps", type=int, default=64)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=288)
    p.add_argument("--checkpoint-every", type=int, default=16)
    p.add_argument("--resume", default=None)
    a = p.parse_args()
    train(
        a.manifest,
        a.output_dir,
        a.max_steps,
        a.rank,
        a.accumulation,
        a.width,
        a.height,
        a.checkpoint_every,
        a.resume,
    )


if __name__ == "__main__":
    main()
