"""Real local Klein inference for a user upload, independent of dataset splits."""
import argparse
import hashlib
import json
import time
import gc
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

from src.style_transfer.pretrained_klein import load_edit_tokenizer, pad_edit_canvas


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, nargs="+", required=True)
    parser.add_argument("--protect-objects", action="store_true")
    parser.add_argument(
        "--protect-mode",
        choices=("conservative", "harmonized"),
        default=None,
        help="Protection mode: 'conservative' (legacy sky/veg only) or 'harmonized' (Tier 1+2 hybrid).",
    )
    parser.add_argument(
        "--reuse-candidate",
        action="store_true",
        help="Reuse existing klein_candidate.png in each folder instead of re-running Klein diffusion.",
    )
    args = parser.parse_args()
    protect_mode = args.protect_mode or ("conservative" if args.protect_objects else None)
    protect_enabled = protect_mode is not None
    root = Path(__file__).resolve().parents[2]
    started = time.perf_counter()
    from src.style_transfer.klein_protection import RETOUCH_PROMPT
    originals = []
    for folder in args.folder:
        with Image.open(folder / "original.png") as picture:
            original = picture.convert("RGB")
        pad_edit_canvas(original)
        originals.append(original)
    prompt = RETOUCH_PROMPT
    if protect_enabled:
        from src.style_transfer.klein_protection import checker_provenance
        checker_provenance(root)  # Fail before generation if the checker is unavailable.

    candidates, records = [], []
    if args.reuse_candidate:
        for folder, original in zip(args.folder, originals, strict=True):
            cand_path = folder / "klein_candidate.png"
            if not cand_path.exists():
                raise FileNotFoundError(f"--reuse-candidate requires existing {cand_path}")
            with Image.open(cand_path) as picture:
                candidate = picture.convert("RGB")
            candidates.append(candidate)
            records.append({
                "training": False,
                "split": "user_upload",
                "method": "klein_harmonized" if protect_mode == "harmonized" else "klein_guarded",
                "reused_candidate": True,
                "prompt": prompt,
                "source_size": original.size,
                "source_sha256": sha(folder / "original.png"),
                "candidate_sha256": sha(cand_path),
            })
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Klein NF4 requires a CUDA GPU")
        model_path = root / "weights/flux2_klein_4b_nf4"
        provenance = json.loads((model_path / "download_provenance.json").read_text())
        for name, expected in provenance["sha256"].items():
            if sha(model_path / name) != expected:
                raise ValueError("Klein model checksum mismatch")
        # Phase 1: Encode the fixed prompt with text_encoder only, then free Qwen2 (~3-4 GB RAM)
        # before loading the Flux2 transformer (prevents CPU OOM on 16 GB RAM laptops).
        tokenizer = load_edit_tokenizer(model_path)
        text_pipe = Flux2KleinPipeline.from_pretrained(
            model_path,
            tokenizer=tokenizer,
            transformer=None,
            vae=None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        text_pipe.enable_model_cpu_offload()
        with torch.inference_mode():
            encoded = text_pipe.encode_prompt(prompt=prompt, device=torch.device("cuda"))
            cached_prompt_embeds = (encoded[0] if isinstance(encoded, tuple) else encoded).detach().cpu()
        del text_pipe
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 2: Load only transformer + VAE without text_encoder in memory.
        pipe = Flux2KleinPipeline.from_pretrained(
            model_path,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()

        # Harmonized: cheap seed policy (primary seed, fallback only when the label-free check fails).
        checker = None
        if protect_mode == "harmonized":
            from src.style_transfer.seed_policy import SEED_ORDER, SeedChecker, passes, pick
            checker = SeedChecker(root)
            seed_order = SEED_ORDER
        else:
            seed_order = (42,)

        for folder, original in zip(args.folder, originals, strict=True):
            canvas = pad_edit_canvas(original)
            torch.cuda.reset_peak_memory_stats()
            inference_started = time.perf_counter()
            tried, scores = {}, {}
            for seed in seed_order:
                call_kwargs = {
                    "image": canvas,
                    "width": canvas.width,
                    "height": canvas.height,
                    "num_inference_steps": 4,
                    "guidance_scale": 1.0,
                    "prompt_embeds": cached_prompt_embeds.to("cuda"),
                    "generator": torch.Generator(device="cpu").manual_seed(seed),
                }
                with torch.inference_mode():
                    result = pipe(**call_kwargs).images[0]
                torch.cuda.synchronize()
                if result.size != canvas.size:
                    raise ValueError("Klein changed the requested canvas dimensions")
                tried[seed] = result.crop((0, 0, *original.size))
                if checker is None:
                    break
                scores[seed] = checker.score(original, tried[seed])
                if passes(scores[seed]):
                    break
            seed = pick(scores) if scores else seed_order[0]
            candidate = tried[seed]
            candidates.append(candidate)
            output = folder / ("klein_candidate.png" if protect_enabled else "klein.png")
            candidate.save(output)
            method_name = (
                "klein_harmonized" if protect_mode == "harmonized"
                else "klein_guarded" if protect_enabled else "klein"
            )
            records.append({"training": False, "split": "user_upload",
                            "method": method_name,
                            "model": provenance, "quantization": "NF4; BF16 compute", "prompt": prompt,
                            "prompt_embeds_cached": cached_prompt_embeds is not None,
                            "steps": 4, "seed": seed, "guidance_scale": 1.0,
                            "seed_policy": {"tried": list(tried), "scores": {str(k): v for k, v in scores.items()},
                                            "rule": "first seed with 0 lost SIM boxes, 0 new boxes, rollback<=5%; "
                                                    "else min (lost, new, rollback)"} if scores else None,
                            "source_size": original.size, "canvas_size": canvas.size,
                            "source_sha256": sha(folder / "original.png"),
                            "inference_seconds": round(time.perf_counter() - inference_started, 2),
                            "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                            "runtime": {name: version(name) for name in ("torch", "diffusers", "transformers", "bitsandbytes")},
                            "limitation": "Instruction-based editing may add/remove/change objects. Source GT reuse is not guaranteed."})
        del checker
        # Release diffusion weights before loading the checker, avoiding simultaneous
        # model residency on a 16 GB RAM machine. No additional diffusion passes.
        del cached_prompt_embeds
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    if protect_enabled:
        from src.style_transfer.klein_protection import protect_batch
        harmonized = protect_mode == "harmonized"
        protected = protect_batch(root, originals, candidates, mode=protect_mode, with_vivid=harmonized)
        out_name = "klein_harmonized.png" if harmonized else "klein_guarded.png"
        for folder, record, (result, mask, audit, *extra) in zip(args.folder, records, protected, strict=True):
            result.save(folder / out_name)
            if extra:  # Klein-colour variant: same rollback mask, Klein's own colours.
                extra[0].save(folder / "klein_harmonized_vivid.png")
                record["vivid_sha256"] = sha(folder / "klein_harmonized_vivid.png")
            mask.save(folder / ("ai_blend_mask_harmonized.png" if protect_mode == "harmonized" else "ai_blend_mask.png"))
            record["protection"] = audit
            record["candidate_sha256"] = sha(folder / "klein_candidate.png")
            record["blend_mask_sha256"] = sha(
                folder / ("ai_blend_mask_harmonized.png" if protect_mode == "harmonized" else "ai_blend_mask.png")
            )
    for folder, record in zip(args.folder, records, strict=True):
        record["output_sha256"] = sha(folder / f"{record['method']}.png")
        record["seconds"] = round(time.perf_counter() - started, 2)
        meta_file = "metadata_harmonized.json" if protect_mode == "harmonized" and args.reuse_candidate else "metadata.json"
        (folder / meta_file).write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
