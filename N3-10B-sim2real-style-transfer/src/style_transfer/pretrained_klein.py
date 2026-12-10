"""Pretrained image editing for Sim-to-photo, without project fine-tuning."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from src.style_transfer.pretrained_sdxl import selected_sources

EDIT_PROMPT = (
    "Convert this exact simulated driving frame into a realistic, unedited dashcam photograph. "
    "Preserve the camera viewpoint, road layout, every vehicle's position, orientation, size and silhouette, "
    "the road markings and traffic signs. Replace CGI materials and foliage with natural photographic "
    "textures, realistic daylight, physically plausible reflections, neutral white balance and camera exposure. "
    "Do not add, remove, move or rotate vehicles or objects. Keep the original composition and aspect ratio."
)


def pad_edit_canvas(image: Image.Image):
    width, height = image.size
    canvas = np.pad(np.asarray(image.convert("RGB")),
                    ((0, (-height) % 32), (0, (-width) % 32), (0, 0)), mode="edge")
    if canvas.shape[0] * canvas.shape[1] > 1024 * 1024:
        raise ValueError("Pilot image must fit within one megapixel after padding")
    return Image.fromarray(canvas)


def load_edit_tokenizer(model: Path):
    """Adapt the unified tokenizer.json to the slow Qwen2 type expected by Diffusers 0.39."""
    from tokenizers import AddedToken
    from transformers import Qwen2Tokenizer, Qwen2TokenizerFast

    folder = model / "tokenizer"
    definition = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = definition["model"]["vocab"].copy()
    for token in definition["added_tokens"]:
        vocab[token["content"]] = token["id"]
    derived = model / "tokenizer_legacy"
    derived.mkdir(exist_ok=True)
    (derived / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    merges = [entry if isinstance(entry, str) else " ".join(entry) for entry in definition["model"]["merges"]]
    (derived / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
    tokenizer = Qwen2Tokenizer(
        vocab_file=str(derived / "vocab.json"), merges_file=str(derived / "merges.txt"),
        eos_token="<|im_end|>", pad_token="<|endoftext|>", bos_token=None, unk_token=None,
    )
    for token in definition["added_tokens"]:
        added = AddedToken(**{key: value for key, value in token.items() if key != "id"})
        tokenizer.add_tokens([added], special_tokens=token["special"])
        if tokenizer.convert_tokens_to_ids(token["content"]) != token["id"]:
            raise ValueError("Tokenizer compatibility conversion changed a special token ID")
    tokenizer.chat_template = (folder / "chat_template.jinja").read_text(encoding="utf-8")
    original = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
    for text in (EDIT_PROMPT, "Ảnh đường phố: xe ô tô, café. <|im_start|>user\nKeep 6 cars.<|im_end|>"):
        if tokenizer.encode(text, add_special_tokens=False) != original.encode(text, add_special_tokens=False):
            raise ValueError("Tokenizer compatibility conversion changed token IDs")
    return tokenizer


def verify_validation_lock(path: Path, settings: dict):
    locked = json.loads(path.read_text(encoding="utf-8"))
    if locked.get("split") != "val" or locked.get("training") is not False:
        raise ValueError("Lock must refer to an inference-only validation run")
    for field, value in settings.items():
        if locked.get(field) != value:
            raise ValueError(f"Test configuration differs from validation: {field}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_structure_guides(manifest: Path, source: dict, original: Image.Image):
    from src.style_transfer.diffusion_controlnet import convert_depth_array_to_control_image

    document = json.loads(manifest.read_text(encoding="utf-8"))
    if not document.get("rgb_matches_frozen_source") or document.get("split") != "val":
        raise ValueError("Structure guides require verified Sim maps for validation sources")
    records = {row["kind"]: row for row in document["records"] if row["image_id"] == source["id"]}
    if records["rgb"]["sha256"] != source["sha256"]:
        raise ValueError("Structure map RGB does not match the frozen source")
    guides, provenance = [], []
    for kind in ("depth", "semantic"):
        row = records[kind]
        path = Path(row["local_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Structure map checksum mismatch")
        with Image.open(path) as picture:
            if picture.size != original.size:
                raise ValueError("Structure map dimensions do not match the source")
            guide = (convert_depth_array_to_control_image(np.asarray(picture))
                     if kind == "depth" else picture.convert("RGB"))
        guides.append(pad_edit_canvas(guide))
        provenance.append(row)
    return guides, provenance


def run(args):
    import torch
    from diffusers import Flux2KleinPipeline

    sources = selected_sources(args.manifest, args.input, split=args.split)
    if args.structure_manifest and args.split != "val":
        raise ValueError("The new structure-guided experiment is validation-only")
    if args.steps < 1 or args.steps > 8:
        raise ValueError("The distilled pilot uses 1 to 8 steps; default is 4")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Use an empty output directory")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for NF4 inference")
    for source in sources:
        with Image.open(source["local_path"]) as original:
            pad_edit_canvas(original)
    model_provenance = json.loads((args.model / "download_provenance.json").read_text(encoding="utf-8"))
    locked_sha = None
    if args.split == "test":
        if not args.locked_protocol:
            raise ValueError("Test inference requires --locked-protocol from the selected validation run")
        checks = {"prompt": args.prompt, "steps": args.steps, "seed": args.seed,
                  "guidance_scale": 1.0, "model": model_provenance}
        locked_sha = verify_validation_lock(args.locked_protocol, checks)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "training": False, "split": args.split, "sources": sources,
        "locked_validation_protocol_sha256": locked_sha,
        "structure_manifest_sha256": (hashlib.sha256(args.structure_manifest.read_bytes()).hexdigest()
                                      if args.structure_manifest else None),
        "model": model_provenance, "quantization": "prequantized bitsandbytes NF4, BF16 compute",
        "prompt": args.prompt, "steps": args.steps, "guidance_scale": 1.0, "seed": args.seed,
        "runtime": {name: version(name) for name in ("torch", "diffusers", "transformers", "bitsandbytes")},
        "gpu": torch.cuda.get_device_name(), "offload": "model CPU", "runs": [],
        "note": "Instruction requests preservation; alignment and object identity still require visual verification.",
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("LOAD pretrained Klein NF4", flush=True)
    tokenizer = load_edit_tokenizer(args.model)
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model, tokenizer=tokenizer, torch_dtype=torch.bfloat16, local_files_only=True,
    )
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    for source in sources:
        path = Path(source["local_path"])
        with Image.open(path) as original_file:
            original = original_file.convert("RGB")
        canvas = pad_edit_canvas(original)
        guides, guide_provenance = (load_structure_guides(args.structure_manifest, source, original)
                                   if args.structure_manifest else ([], []))
        if guides:
            guide_dir = args.out_dir / "guides"
            guide_dir.mkdir(exist_ok=True)
            for kind, guide in zip(("depth", "semantic"), guides):
                guide.save(guide_dir / f"{path.stem}_{kind}.png")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            result = pipe(
                image=[canvas, *guides] if guides else canvas, prompt=args.prompt, width=canvas.width, height=canvas.height,
                num_inference_steps=args.steps, guidance_scale=1.0,
                generator=torch.Generator(device="cpu").manual_seed(args.seed),
            ).images[0]
        torch.cuda.synchronize()
        if result.size != canvas.size:
            raise ValueError("Editing pipeline changed the requested canvas dimensions")
        output = args.out_dir / f"{path.stem}.png"
        result.crop((0, 0, *original.size)).save(output)
        record = {"image_id": source["id"], "source": path.name, "output": str(output),
                  "structure_maps": guide_provenance,
                  "size": original.size, "canvas_size": canvas.size,
                  "seconds": round(time.perf_counter() - started, 3),
                  "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
        protocol["runs"].append(record)
        (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("weights/flux2_klein_4b_nf4"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.json"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--locked-protocol", type=Path, default=None)
    parser.add_argument("--structure-manifest", type=Path, default=None)
    parser.add_argument("--prompt", default=EDIT_PROMPT)
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.prompt_file:
        args.prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    run(args)


if __name__ == "__main__":
    main()
