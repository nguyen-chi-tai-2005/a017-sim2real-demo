"""Bounded, verified BDD100K-train mirror subset for a local LoRA pilot.

Source is explicitly a research mirror, not the original hosting service. Group
splitting uses the first filename component conservatively; source split is train
for BOTH training and internal validation. Brightness is a proxy, not a weather label.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image

REPO = "karthik789338/BDD100K-Images"
PROMPT = "dashcam photograph of a road driving scene, natural camera colors, realistic texture, BDD100K style"


def split_group(group: str) -> str:
    return (
        "validation"
        if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0
        else "train"
    )


def prepare(
    out_dir: str, train_count: int = 128, val_count: int = 32, revision: str | None = None
) -> dict:
    if train_count < 1 or val_count < 1:
        raise ValueError("Subset target counts must be positive")
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a new dataset directory")
    session = requests.Session()
    response = session.get(f"https://huggingface.co/api/datasets/{REPO}", timeout=30)
    response.raise_for_status()
    revision = revision or response.json()["sha"]
    response = session.get(
        f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/images/100k/train/train_001",
        params={"limit": 1000},
        timeout=30,
    )
    response.raise_for_status()
    listing = response.json()
    entries = [r for r in listing if r["type"] == "file" and r["path"].endswith(".jpg")]
    # Stable randomized order in this bounded first shard, not a representative sample.
    entries.sort(key=lambda r: hashlib.sha256(("42:" + r["path"]).encode()).hexdigest())
    exclude_sha, exclude_groups = set(), set()
    refs = Path("data/splits/bdd100k_fda_ref40_manifest.json")
    if refs.exists():
        for r in json.loads(refs.read_text())["images"]:
            exclude_sha.add(r["sha256"])
            exclude_groups.add(r["video_id"].split("-")[0])
    for split in ("val", "test"):
        for p in Path(f"data/raw/bdd100k_inspection/100k/{split}").glob("*.jpg"):
            exclude_sha.add(hashlib.sha256(p.read_bytes()).hexdigest())
            exclude_groups.add(p.stem.split("-")[0])
    rows, rejected, hashes = [], [], set()
    counts = {"train": 0, "validation": 0}
    targets = {"train": train_count, "validation": val_count}
    root.mkdir(parents=True, exist_ok=True)

    def download(entry):
        path = entry["path"]
        group = Path(path).stem.split("-")[0]
        if group in exclude_groups:
            return None, "excluded_group"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{path}"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        digest = hashlib.sha256(r.content).hexdigest()
        if digest != entry["lfs"]["oid"]:
            raise ValueError(f"SHA256 mismatch: {path}")
        image = Image.open(io.BytesIO(r.content)).convert("RGB")
        if image.size != (1280, 720):
            return None, "unexpected_geometry"
        brightness = float(np.asarray(image.resize((128, 72))).mean())
        if brightness < 75 or brightness > 220:
            return None, "brightness_proxy"
        return {
            "source_path": path,
            "sha256": digest,
            "group": group,
            "split": split_group(group),
            "source_split": "train",
            "width": 1280,
            "height": 720,
            "mean_rgb": brightness,
            "url": url,
            "content": r.content,
        }, None

    # Fixed chunks of four concurrent requests, at most 512 candidate files.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, min(512, len(entries)), 4):
            for row, reason in pool.map(download, entries[offset : offset + 4]):
                if row is None:
                    rejected.append(reason)
                    continue
                split = row["split"]
                if counts[split] >= targets[split]:
                    continue
                if row["sha256"] in hashes or row["sha256"] in exclude_sha:
                    rejected.append("duplicate_or_excluded_sha")
                    continue
                data = row.pop("content")
                rel = f"images/{split}/{Path(row['source_path']).name}"
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                row.update(file_name=rel, caption=PROMPT)
                rows.append(row)
                hashes.add(row["sha256"])
                counts[split] += 1
            print(f"BDD subset: {counts}, examined <= {offset + 4}", flush=True)
            if counts == targets:
                break
    result = {
        "source_repo": REPO,
        "source_revision": revision,
        "source_split": "train",
        "selection": "Bounded first-shard, SHA-seeded order, brightness 75..220 proxy, not verified daylight.",
        "group_rule": "First filename component; SHA256(group) modulo 5 holds out validation groups.",
        "counts": counts,
        "targets": targets,
        "complete": counts == targets,
        "license_source": f"https://huggingface.co/datasets/{REPO}",
        "note": "Research mirror; consult original BDD100K terms. Images stay outside Git.",
        "prompt": PROMPT,
        "rejected_counts": {r: rejected.count(r) for r in set(rejected)},
        "images": rows,
    }
    (root / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if counts != targets:
        raise RuntimeError(f"Incomplete bounded subset: {counts}; manifest saved")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-count", type=int, default=128)
    p.add_argument("--val-count", type=int, default=32)
    p.add_argument("--revision", default=None, help="Frozen mirror commit for exact source replay")
    a = p.parse_args()
    prepare(a.out_dir, a.train_count, a.val_count, a.revision)


if __name__ == "__main__":
    main()
