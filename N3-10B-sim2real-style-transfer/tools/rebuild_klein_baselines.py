"""Rebuild the two Klein-derived baselines from the *current* klein_candidate.png so every Klein row
in the demo shares the same Klein image:

* klein_guarded.png         - "Guard cũ": conservative compose_protected (unchanged algorithm)
* klein_harmonized_prev.png - "Harmonized cũ": Klein-First as of commit b41e6a0 (frozen copy
                              tools/klein_protection_b41e6a0.py, i.e. before the smooth-colour work)

--verify reruns both on the seed-42 backup (_seed42/klein_candidate.png) and compares with the
files produced back then, to prove the frozen code reproduces the old outputs.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/demo_uploads"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("kp_b41e6a0", Path(__file__).with_name("klein_protection_b41e6a0.py"))
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def folders():
    for bundle in ("test8_harmonized", "val8_harmonized"):
        yield from sorted(p for p in (BASE / bundle).iterdir() if p.is_dir() and p.name.isdigit())


def run(verify: bool):
    items = list(folders())
    originals = [Image.open(f / "original.png").convert("RGB") for f in items]
    cand_name = "_seed42/klein_candidate.png" if verify else "klein_candidate.png"
    candidates = [Image.open(f / cand_name).convert("RGB") for f in items]
    guarded = old.protect_batch(ROOT, originals, candidates, mode="conservative")
    harmon = old.protect_batch(ROOT, originals, candidates, mode="harmonized")
    for f, (g_img, g_mask, g_audit), (h_img, h_mask, h_audit) in zip(items, guarded, harmon, strict=True):
        if verify:
            refs = {"guard": (g_img, f / "_seed42" / "klein_guarded.png"),
                    "harm_prev": (h_img, f / "_pre_smooth" / "klein_harmonized.png")}
            line = []
            for name, (img, ref) in refs.items():
                diff = np.abs(np.asarray(img, dtype=np.int16) - np.asarray(Image.open(ref).convert("RGB"), dtype=np.int16))
                line.append(f"{name}: max|d|={diff.max()} same={np.mean(diff.max(axis=2) == 0):.4f}")
            print(f.parent.name, f.name, "  ".join(line), flush=True)
            continue
        g_img.save(f / "klein_guarded.png")
        g_mask.save(f / "ai_blend_mask.png")
        h_img.save(f / "klein_harmonized_prev.png")
        meta_path = f / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["candidate_sha256"] = hashlib.sha256((f / "klein_candidate.png").read_bytes()).hexdigest()
        meta["output_sha256"] = hashlib.sha256((f / "klein_guarded.png").read_bytes()).hexdigest()
        meta["blend_mask_sha256"] = hashlib.sha256((f / "ai_blend_mask.png").read_bytes()).hexdigest()
        g_audit["checker"] = g_audit.get("checker")
        meta["protection"] = g_audit
        meta["rebuilt_from_selected_seed"] = True
        meta["harmonized_prev"] = {"algorithm": "klein_protection.py @ b41e6a0 (frozen copy)",
                                   "klein_retained_fraction": h_audit.get("klein_retained_fraction")}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f.parent.name, f.name, "rebuilt guard + harmonized_prev", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
