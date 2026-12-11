"""Multi-seed Klein generation + cheap label-free seed choice for the TEST 8 / VAL 8 bundles.

  --generate : load Klein NF4 once (2-phase RAM-safe), write <bundle>/<id>/seeds/seed_<n>.png for the
               seeds in EXTRA_SEEDS (seed 42 = the original klein_candidate.png, copied).
  --select   : score every saved seed with src.style_transfer.seed_policy (YOLOv8m boxes of the SIM frame
               lost / added by the Klein-colour composition + rollback fraction; no ground truth), then
               apply the cheap policy: SEED_ORDER in turn, stop at the first seed that passes, else the
               best tried seed. The winner becomes klein_candidate.png (seed 42 kept in _seed42/).
               Scores for all seeds go to outputs/demo_uploads/multiseed_selection.json.

After --select run tools/rebuild_klein_baselines.py and tools/rebuild_harmonized_bundles.py.
"""
import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "outputs/demo_uploads"
BUNDLES = ("test8_harmonized", "val8_harmonized")
EXTRA_SEEDS = (7, 123, 2024, 31337)


def items():
    for bundle in BUNDLES:
        for folder in sorted((BASE / bundle).iterdir()):
            if folder.is_dir() and folder.name.isdigit():
                yield folder


def seed42_source(folder: Path) -> Path:
    backup = folder / "_seed42" / "klein_candidate.png"
    return backup if backup.is_file() else folder / "klein_candidate.png"


def generate():
    import torch
    from diffusers import Flux2KleinPipeline
    from src.style_transfer.klein_protection import RETOUCH_PROMPT
    from src.style_transfer.pretrained_klein import load_edit_tokenizer, pad_edit_canvas

    model_path = ROOT / "weights/flux2_klein_4b_nf4"
    provenance = json.loads((model_path / "download_provenance.json").read_text())
    for name, expected in provenance["sha256"].items():
        with (model_path / name).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected:
            raise ValueError("Klein model checksum mismatch")
    tokenizer = load_edit_tokenizer(model_path)
    text_pipe = Flux2KleinPipeline.from_pretrained(model_path, tokenizer=tokenizer, transformer=None, vae=None,
                                                   torch_dtype=torch.bfloat16, local_files_only=True)
    text_pipe.enable_model_cpu_offload()
    with torch.inference_mode():
        encoded = text_pipe.encode_prompt(prompt=RETOUCH_PROMPT, device=torch.device("cuda"))
        embeds = (encoded[0] if isinstance(encoded, tuple) else encoded).detach().cpu()
    del text_pipe, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    pipe = Flux2KleinPipeline.from_pretrained(model_path, text_encoder=None, tokenizer=None,
                                              torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    for folder in items():
        seeds_dir = folder / "seeds"
        seeds_dir.mkdir(exist_ok=True)
        if not (seeds_dir / "seed_42.png").is_file():
            shutil.copy2(seed42_source(folder), seeds_dir / "seed_42.png")
        original = Image.open(folder / "original.png").convert("RGB")
        canvas = pad_edit_canvas(original)
        for seed in EXTRA_SEEDS:
            out = seeds_dir / f"seed_{seed}.png"
            if out.is_file():
                continue
            started = time.perf_counter()
            with torch.inference_mode():
                result = pipe(image=canvas, width=canvas.width, height=canvas.height, num_inference_steps=4,
                              guidance_scale=1.0, prompt_embeds=embeds.to("cuda"),
                              generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
            if result.size != canvas.size:
                raise ValueError("Klein changed the requested canvas dimensions")
            result.crop((0, 0, *original.size)).save(out)
            print(f"{folder.parent.name}/{folder.name} seed {seed}: {time.perf_counter() - started:.1f}s", flush=True)


def select():
    """Stage 1 (SegFormer): vivid Klein-First output + rollback audit per seed.
    Stage 2 (YOLOv8m, no GT): SIM detections at conf>=0.4 are the reference; a seed is penalised for every
    SIM vehicle box its vivid output loses (IoU<0.5). Key = (lost SIM boxes, rollback fraction, hallucinated)."""
    import os
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    from src.style_transfer.klein_protection import VIVID_KWARGS, checker_provenance, compose_harmonized_hybrid
    from src.style_transfer.seed_policy import SEED_ORDER, passes, pick

    def count(value):
        return len(value) if isinstance(value, (list, tuple, dict)) else int(value)

    torch.set_num_threads(4)
    checker_provenance(ROOT)
    folder_w = ROOT / "weights/segformer_b0_cityscapes"
    processor = SegformerImageProcessor.from_pretrained(folder_w, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(folder_w, local_files_only=True).eval()

    def labels_of(picture):
        scale = 1024 / max(picture.size)
        size = {"height": max(32, round(picture.height * scale / 32) * 32),
                "width": max(32, round(picture.width * scale / 32) * 32)}
        with torch.inference_mode():
            out = model(**processor(images=picture, size=size, return_tensors="pt"))
        return processor.post_process_semantic_segmentation(out, target_sizes=[(picture.height, picture.width)])[0].numpy()

    scores = {}
    for folder in items():
        original = Image.open(folder / "original.png").convert("RGB")
        src_labels = labels_of(original)
        per = {}
        for path in sorted((folder / "seeds").glob("seed_*.png")):
            seed = int(path.stem.split("_")[1])
            cand = Image.open(path).convert("RGB")
            vivid, _, audit = compose_harmonized_hybrid(np.asarray(original), np.asarray(cand), src_labels,
                                                        labels_of(cand), model.config.id2label, **VIVID_KWARGS)
            Image.fromarray(vivid).save(folder / "seeds" / f"vivid_{seed}.png")
            per[seed] = {"rollback_fraction": audit["rollback_fraction"],
                         "hallucinated_components": count(audit["hallucinated_components_removed"])}
        scores[folder] = per
    del model, processor
    gc.collect()

    os.environ["YOLO_CONFIG_DIR"] = str(BASE / "val8_harmonized/yolo_settings")
    from ultralytics import YOLO
    from src.prelabeling.run_prelabeler import COCO80_TO_BDD10
    from src.qa.matching import match_tp_fp_fn
    weight = ROOT / "weights/yolov8m.pt"
    expected = json.loads((ROOT / "outputs/klein_realism_pilot/validation_smoke.json").read_text())["checkpoint_sha256"]
    with weight.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, "YOLO checkpoint mismatch"
    yolo = YOLO(weight)

    def dets(path):
        result = yolo.predict(str(path), imgsz=640, conf=.4, iou=.7, device=0, verbose=False)[0]
        out = []
        for box in result.boxes:
            category = COCO80_TO_BDD10.get(int(box.cls.item()))
            if category is None:
                continue
            x0, y0, x1, y1 = box.xyxy[0].cpu().tolist()
            out.append({"category_id": category, "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(box.conf.item())})
        return out

    report = {}
    for folder, per in scores.items():
        reference = dets(folder / "original.png")
        for seed in per:
            tp, fp, fn = match_tp_fp_fn(reference, dets(folder / "seeds" / f"vivid_{seed}.png"), .5)
            per[seed].update({"lost_sim_boxes": len(fn), "extra_boxes": len(fp)})
        tried = []
        for seed in SEED_ORDER:
            tried.append(seed)
            if passes(per[seed]):
                break
        best = pick({seed: per[seed] for seed in tried})
        (folder / "_seed42").mkdir(exist_ok=True)
        if not (folder / "_seed42" / "klein_candidate.png").is_file():
            shutil.copy2(folder / "klein_candidate.png", folder / "_seed42" / "klein_candidate.png")
        shutil.copy2(folder / "seeds" / f"seed_{best}.png", folder / "klein_candidate.png")
        report[f"{folder.parent.name}/{folder.name}"] = {"best_seed": best, "tried": tried,
                                                         "sim_reference_boxes": len(reference), "scores": per}
        line = "  ".join(f"{s}:lost{v['lost_sim_boxes']}/rb{v['rollback_fraction']:.3f}" for s, v in per.items())
        print(f"{folder.parent.name}/{folder.name} ref={len(reference)} best={best}  {line}", flush=True)
    (BASE / "multiseed_selection.json").write_text(json.dumps(
        {"criterion": "seed_policy: SEED_ORDER, first seed with 0 lost / 0 new SIM-reference YOLO boxes and "
                      "rollback <= 5%, else min (lost, new, rollback) over tried seeds; no ground truth used",
         "seeds": [42, *EXTRA_SEEDS], "items": report}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate()
    if args.select:
        select()
