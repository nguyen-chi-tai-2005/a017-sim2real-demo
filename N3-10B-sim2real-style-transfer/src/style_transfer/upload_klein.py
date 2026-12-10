"""Real local Klein inference for a user upload, independent of dataset splits."""
import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

from src.style_transfer.pretrained_klein import EDIT_PROMPT, load_edit_tokenizer, pad_edit_canvas


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Klein NF4 requires a CUDA GPU")
    source_path = args.folder / "original.png"
    with Image.open(source_path) as picture:
        original = picture.convert("RGB")
    canvas = pad_edit_canvas(original)
    model_path = root / "weights/flux2_klein_4b_nf4"
    provenance = json.loads((model_path / "download_provenance.json").read_text())
    for name, expected in provenance["sha256"].items():
        if sha(model_path / name) != expected:
            raise ValueError("Klein model checksum mismatch")
    tokenizer = load_edit_tokenizer(model_path)
    pipe = Flux2KleinPipeline.from_pretrained(model_path, tokenizer=tokenizer,
                                            torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    torch.cuda.reset_peak_memory_stats()
    inference_started = time.perf_counter()
    with torch.inference_mode():
        result = pipe(image=canvas, prompt=EDIT_PROMPT, width=canvas.width, height=canvas.height,
                      num_inference_steps=4, guidance_scale=1.0,
                      generator=torch.Generator(device="cpu").manual_seed(42)).images[0]
    torch.cuda.synchronize()
    if result.size != canvas.size:
        raise ValueError("Klein changed the requested canvas dimensions")
    output = args.folder / "klein.png"
    result.crop((0, 0, *original.size)).save(output)
    metadata = {"training": False, "split": "user_upload", "method": "klein",
                "model": provenance, "quantization": "NF4; BF16 compute", "prompt": EDIT_PROMPT,
                "steps": 4, "seed": 42, "guidance_scale": 1.0,
                "source_size": original.size, "canvas_size": canvas.size,
                "source_sha256": sha(source_path), "output_sha256": sha(output),
                "seconds": round(time.perf_counter() - started, 2),
                "inference_seconds": round(time.perf_counter() - inference_started, 2),
                "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "runtime": {name: version(name) for name in ("torch", "diffusers", "transformers", "bitsandbytes")},
                "limitation": "Instruction-based editing without true depth/semantic guides. May add, remove or change objects. Source GT reuse is not guaranteed."}
    (args.folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
