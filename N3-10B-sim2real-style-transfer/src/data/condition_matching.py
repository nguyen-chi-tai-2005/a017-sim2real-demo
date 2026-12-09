"""Condition-Matched Sim2Real Data Search & Multi-Source Dataset Merger (TV3 / TV4).

Closes Week 2 VĐ-1 ("Tìm dữ liệu" & 10-class coverage) and links directly to `fda.py`:
  1. Profiling Sim (`VKITTI2` / `SHIFT`) and Real (`BDD100K`) frames by weather, time-of-day,
     perceptual luminance, and RGB color distribution.
  2. Deterministic Condition-Matched Retrieval (`match_sim_to_real_by_condition`) pairing each
     Sim frame with a condition-compatible Real `BDD100K` reference frame while strictly
     excluding held-out Real evaluation images/videos (preventing split & Clean-FID leakage).
  3. Multi-source COCO 10-class merger (`merge_coco_datasets`) to combine multi-weather
     `VKITTI2` (`car`, `truck`) with `SHIFT` (`pedestrian`, `rider`, `bicycle`, `motorcycle`,
     `bus`, `traffic light`, `traffic sign`) into a collision-free train/val/test package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.prepare_datasets import build_coco_categories
from src.data.taxonomy import UNIFIED_CLASSES
from src.evaluation.gt_normalization import normalize_coco_gt
from src.style_transfer.images import image_paths, read_rgb

# Canonical condition buckets bridging VKITTI2, SHIFT, and BDD100K metadata
VKITTI2_CONDITION_TO_STRATUM: dict[str, tuple[str, str]] = {
    "clone": ("clear", "daytime"),
    "morning": ("clear", "dawn_dusk"),
    "sunset": ("clear", "dawn_dusk"),
    "overcast": ("overcast", "daytime"),
    "rain": ("rainy", "daytime"),
    "fog": ("foggy", "daytime"),
}

WEATHER_SYNONYMS: dict[str, str] = {
    "clear": "clear",
    "sunny": "clear",
    "partly cloudy": "overcast",
    "cloudy": "overcast",
    "overcast": "overcast",
    "rain": "rainy",
    "rainy": "rainy",
    "wet": "rainy",
    "fog": "foggy",
    "foggy": "foggy",
    "snow": "snowy",
    "snowy": "snowy",
}

TIMEOFDAY_SYNONYMS: dict[str, str] = {
    "day": "daytime",
    "daytime": "daytime",
    "noon": "daytime",
    "afternoon": "daytime",
    "morning": "dawn_dusk",
    "sunset": "dawn_dusk",
    "dawn": "dawn_dusk",
    "dusk": "dawn_dusk",
    "dawn/dusk": "dawn_dusk",
    "dawn_dusk": "dawn_dusk",
    "twilight": "dawn_dusk",
    "night": "night",
    "nighttime": "night",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_lighting_signature(rgb_np: np.ndarray) -> dict[str, Any]:
    """Compute perceptual ITU-R BT.601 luminance and mean RGB signature of an HxWx3 uint8 frame."""
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3 or rgb_np.size == 0:
        raise ValueError("Expected non-empty HxWx3 RGB array")
    arr = rgb_np.astype(np.float32)
    mean_rgb = arr.mean(axis=(0, 1))
    luma_map = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    mean_luma = float(luma_map.mean())
    std_luma = float(luma_map.std())
    return {
        "mean_luminance": round(mean_luma, 3),
        "std_luminance": round(std_luma, 3),
        "mean_rgb": [round(float(c), 3) for c in mean_rgb],
    }


def infer_timeofday_from_luminance(mean_luma: float) -> str:
    """Fallback time-of-day bucket when Real/Sim frames lack explicit metadata."""
    if mean_luma < 50.0:
        return "night"
    if mean_luma < 80.0:
        return "dawn_dusk"
    return "daytime"


def normalize_condition_tags(
    raw_weather: str | None,
    raw_timeofday: str | None,
    file_name: str,
    mean_luma: float,
) -> tuple[str, str]:
    """Resolve canonical `(weather_bucket, timeofday_bucket)` from metadata, filename, or luminance."""
    w_key = (raw_weather or "").strip().lower()
    t_key = (raw_timeofday or "").strip().lower()

    weather = WEATHER_SYNONYMS.get(w_key, "unknown")
    timeofday = TIMEOFDAY_SYNONYMS.get(t_key, "unknown")

    lower_name = file_name.lower()
    if weather == "unknown" or timeofday == "unknown":
        for vk_token, (vk_w, vk_t) in VKITTI2_CONDITION_TO_STRATUM.items():
            if f"_{vk_token}_" in lower_name or f"/{vk_token}/" in lower_name:
                if weather == "unknown":
                    weather = vk_w
                if timeofday == "unknown":
                    timeofday = vk_t
                break

    if timeofday == "unknown":
        timeofday = infer_timeofday_from_luminance(mean_luma)
    if weather == "unknown":
        weather = "clear" if mean_luma >= 95.0 else "overcast"

    return weather, timeofday


def extract_bdd100k_video_id(file_name: str) -> str | None:
    """Extract BDD100K video prefix (e.g. `b1c66a42-6f7d68ca` from `b1c66a42-6f7d68ca-0000001.jpg`)."""
    stem = Path(file_name).stem
    parts = stem.split("-")
    if len(parts) >= 2 and len(parts[0]) == 8 and len(parts[1]) == 8:
        return f"{parts[0]}-{parts[1]}"
    return None


def _load_optional_metadata_index(meta_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Index optional COCO JSON or BDD100K/manifest JSON metadata by relative path and basename."""
    if meta_path is None:
        return {}
    payload = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        if "images" in payload and isinstance(payload["images"], list):
            records = payload["images"]
        elif "frames" in payload and isinstance(payload["frames"], list):
            records = payload["frames"]
    elif isinstance(payload, list):
        records = payload

    index: dict[str, dict[str, Any]] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        fname = item.get("file_name") or item.get("name")
        if not fname:
            continue
        attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else {}
        entry = {
            "weather": item.get("weather") or item.get("condition") or attrs.get("weather"),
            "timeofday": item.get("timeofday") or attrs.get("timeofday"),
            "video_id": item.get("video_id") or attrs.get("video_id"),
            "split": item.get("split"),
        }
        rel = str(fname).replace("\\", "/")
        index[rel] = entry
        index.setdefault(Path(rel).name, entry)
    return index


def profile_domain_directory(
    image_dir: str | Path,
    metadata_json: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Scan a Sim or Real folder and compute condition tags, SHA-256, and lighting signatures."""
    root = Path(image_dir)
    files = image_paths(root)
    if not files:
        raise ValueError(f"No images found in {root}")

    meta_idx = _load_optional_metadata_index(metadata_json)
    profiles: dict[str, dict[str, Any]] = {}
    for rel_name, path in files.items():
        rgb = np.asarray(read_rgb(path))
        sig = compute_lighting_signature(rgb)
        meta = meta_idx.get(rel_name) or meta_idx.get(Path(rel_name).name) or {}
        weather, timeofday = normalize_condition_tags(
            raw_weather=meta.get("weather"),
            raw_timeofday=meta.get("timeofday"),
            file_name=rel_name,
            mean_luma=sig["mean_luminance"],
        )
        vid = meta.get("video_id") or extract_bdd100k_video_id(rel_name)
        profiles[rel_name] = {
            "file_name": rel_name,
            "sha256": sha256_file(path),
            "weather": weather,
            "timeofday": timeofday,
            "video_id": vid,
            "split": meta.get("split"),
            **sig,
        }
    return profiles


def match_sim_to_real_by_condition(
    sim_dir: str | Path,
    real_ref_dir: str | Path,
    sim_meta_json: str | Path | None = None,
    real_meta_json: str | Path | None = None,
    exclude_real_dir: str | Path | None = None,
    diversity_penalty: float = 4.0,
) -> dict[str, Any]:
    """ deterministically pair each Sim frame with the best condition- & luminance-matched Real frame.

    Enforces zero leakage against `exclude_real_dir` (e.g., Luồng 2 `BDD100K val` or `Clean-FID` eval)
    by rejecting any Real reference sharing the same file SHA-256 or BDD100K `video_id`.
    """
    sim_profiles = profile_domain_directory(sim_dir, sim_meta_json)
    real_profiles = profile_domain_directory(real_ref_dir, real_meta_json)

    excluded_hashes: set[str] = set()
    excluded_videos: set[str] = set()
    if exclude_real_dir is not None and Path(exclude_real_dir).exists():
        eval_files = image_paths(Path(exclude_real_dir))
        for rel_name, path in eval_files.items():
            excluded_hashes.add(sha256_file(path))
            vid = extract_bdd100k_video_id(rel_name)
            if vid:
                excluded_videos.add(vid)

    eligible_real: dict[str, dict[str, Any]] = {}
    filtered_leakage_count = 0
    for r_name, r_prof in real_profiles.items():
        if r_prof["sha256"] in excluded_hashes or (
            r_prof["video_id"] and r_prof["video_id"] in excluded_videos
        ):
            filtered_leakage_count += 1
            continue
        eligible_real[r_name] = r_prof

    if not eligible_real:
        raise ValueError(
            "No eligible Real reference images remain after excluding evaluation hashes/videos."
        )

    usage_counts: Counter[str] = Counter()
    pairs: dict[str, str] = {}
    pair_records: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()

    real_names = sorted(eligible_real)
    for s_name in sorted(sim_profiles):
        s_prof = sim_profiles[s_name]
        s_w, s_t = s_prof["weather"], s_prof["timeofday"]
        s_luma = float(s_prof["mean_luminance"])
        s_rgb = np.asarray(s_prof["mean_rgb"], dtype=np.float32)

        tier1 = [
            rn
            for rn in real_names
            if eligible_real[rn]["weather"] == s_w and eligible_real[rn]["timeofday"] == s_t
        ]
        tier2 = [rn for rn in real_names if eligible_real[rn]["timeofday"] == s_t]
        if tier1:
            candidates, match_tier = tier1, "exact_weather_and_timeofday"
        elif tier2:
            candidates, match_tier = tier2, "same_timeofday_fallback"
        else:
            candidates, match_tier = real_names, "luminance_only_fallback"

        best_rn = candidates[0]
        best_cost = float("inf")
        for rn in candidates:
            r_prof = eligible_real[rn]
            luma_diff = abs(s_luma - float(r_prof["mean_luminance"]))
            rgb_diff = float(
                np.linalg.norm(s_rgb - np.asarray(r_prof["mean_rgb"], dtype=np.float32))
            )
            cost = luma_diff + 0.25 * rgb_diff + diversity_penalty * usage_counts[rn]
            if cost < best_cost:
                best_cost = cost
                best_rn = rn

        usage_counts[best_rn] += 1
        tier_counts[match_tier] += 1
        r_chosen = eligible_real[best_rn]
        pairs[s_name] = best_rn
        pair_records.append(
            {
                "sim_file": s_name,
                "real_file": best_rn,
                "match_tier": match_tier,
                "sim_weather": s_w,
                "sim_timeofday": s_t,
                "real_weather": r_chosen["weather"],
                "real_timeofday": r_chosen["timeofday"],
                "sim_luminance": s_prof["mean_luminance"],
                "real_luminance": r_chosen["mean_luminance"],
                "luminance_abs_diff": round(
                    abs(s_luma - float(r_chosen["mean_luminance"])), 3
                ),
                "sim_sha256": s_prof["sha256"],
                "real_sha256": r_chosen["sha256"],
                "real_video_id": r_chosen["video_id"],
            }
        )

    mean_luma_diff = round(
        sum(r["luminance_abs_diff"] for r in pair_records) / len(pair_records), 3
    )
    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sim_dir": str(Path(sim_dir).resolve()),
        "real_reference_dir": str(Path(real_ref_dir).resolve()),
        "excluded_real_eval_dir": str(Path(exclude_real_dir).resolve())
        if exclude_real_dir is not None
        else None,
        "summary": {
            "num_sim_images": len(sim_profiles),
            "num_real_candidates_total": len(real_profiles),
            "num_real_filtered_for_leakage": filtered_leakage_count,
            "num_real_eligible": len(eligible_real),
            "num_unique_real_used": len(usage_counts),
            "mean_luminance_abs_diff": mean_luma_diff,
            "match_tiers": dict(tier_counts),
        },
        "pairs": pairs,
        "pair_records": pair_records,
    }


def load_pairs_mapping(pairs_manifest_path: str | Path) -> dict[str, str]:
    """Load `{sim_file: real_file}` from a condition-matching JSON manifest (exact & basename keys)."""
    payload = json.loads(Path(pairs_manifest_path).read_text(encoding="utf-8"))
    raw_pairs: dict[str, str] = {}
    if isinstance(payload, dict) and isinstance(payload.get("pairs"), dict):
        raw_pairs = {str(k): str(v) for k, v in payload["pairs"].items()}
    elif isinstance(payload, dict) and isinstance(payload.get("pair_records"), list):
        for rec in payload["pair_records"]:
            if isinstance(rec, dict) and "sim_file" in rec and "real_file" in rec:
                raw_pairs[str(rec["sim_file"])] = str(rec["real_file"])
    elif isinstance(payload, dict):
        raw_pairs = {
            str(k): str(v) for k, v in payload.items() if isinstance(v, str)
        }

    if not raw_pairs:
        raise ValueError(f"No valid Sim->Real pairs found in {pairs_manifest_path}")
    return raw_pairs


def merge_coco_datasets(
    sources: list[tuple[str, str | Path]],
    output_coco_path: str | Path | None = None,
    van_policy: str = "car",
    min_box_side_px: float = 4.0,
) -> dict[str, Any]:
    """Merge multiple Sim COCO datasets (e.g. multi-weather VKITTI2 + SHIFT) into canonical 0..9 COCO.

    Re-indexes `image_id` and `annotation_id` sequentially to guarantee zero ID collisions while
    preserving `source_dataset`, `split`, `weather`, `timeofday`, and per-class statistics.
    """
    if not sources:
        raise ValueError("Provide at least one (source_tag, coco_json_path) entry to merge")

    merged_images: list[dict[str, Any]] = []
    merged_anns: list[dict[str, Any]] = []
    seen_file_names: set[str] = set()
    next_img_id = 1
    next_ann_id = 1

    for source_tag, coco_path in sources:
        raw_doc = json.loads(Path(coco_path).read_text(encoding="utf-8"))
        norm_doc, _ = normalize_coco_gt(
            raw_doc, van_policy=van_policy, min_box_side_px=min_box_side_px, split="all"
        )
        old_to_new_img: dict[int, int] = {}
        for img in norm_doc["images"]:
            fname = str(img["file_name"]).replace("\\", "/")
            if fname in seen_file_names:
                fname = f"{source_tag}/{fname}"
            if fname in seen_file_names:
                raise ValueError(f"Duplicate image file_name across merged datasets: {fname}")
            seen_file_names.add(fname)

            old_id = int(img["id"])
            new_id = next_img_id
            next_img_id += 1
            old_to_new_img[old_id] = new_id

            merged_images.append(
                {
                    **img,
                    "id": new_id,
                    "file_name": fname,
                    "source_dataset": source_tag,
                    "source_image_id": old_id,
                }
            )

        for ann in norm_doc["annotations"]:
            old_iid = int(ann["image_id"])
            if old_iid not in old_to_new_img:
                continue
            merged_anns.append(
                {
                    **ann,
                    "id": next_ann_id,
                    "image_id": old_to_new_img[old_iid],
                    "source_dataset": source_tag,
                }
            )
            next_ann_id += 1

    class_counts = Counter(int(a["category_id"]) for a in merged_anns)
    active_classes = [
        cname for cid, cname in UNIFIED_CLASSES.items() if class_counts.get(cid, 0) > 0
    ]
    split_counts = Counter(str(im.get("split", "unspecified")) for im in merged_images)

    merged_doc = {
        "info": {
            "description": "Merged Sim2Real 10-class BDD100K COCO dataset",
            "sources": [tag for tag, _ in sources],
            "num_images": len(merged_images),
            "num_annotations": len(merged_anns),
            "active_classes": active_classes,
            "num_active_classes": len(active_classes),
            "per_class_counts": {
                cname: class_counts.get(cid, 0) for cid, cname in UNIFIED_CLASSES.items()
            },
            "split_image_counts": dict(split_counts),
        },
        "categories": build_coco_categories(),
        "images": merged_images,
        "annotations": merged_anns,
    }
    if output_coco_path is not None:
        out_p = Path(output_coco_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(merged_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return merged_doc


def _validate_image_readable(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        im.load()
        return im.size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Condition-Matched Sim2Real Data Search & Multi-Source COCO Merger (TV3)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_match = sub.add_parser(
        "match",
        help="Pair Sim frames with condition- & luminance-matched Real BDD100K references.",
    )
    p_match.add_argument("--sim-dir", required=True, type=Path)
    p_match.add_argument("--real-dir", required=True, type=Path)
    p_match.add_argument("--out-manifest", required=True, type=Path)
    p_match.add_argument("--sim-meta", type=Path, default=None)
    p_match.add_argument("--real-meta", type=Path, default=None)
    p_match.add_argument(
        "--exclude-real-dir",
        type=Path,
        default=None,
        help="Optional Real BDD100K val/eval folder to exclude by SHA-256 and video_id.",
    )
    p_match.add_argument("--diversity-penalty", type=float, default=4.0)

    p_merge = sub.add_parser(
        "merge-coco",
        help="Merge multi-weather VKITTI2 + SHIFT COCO JSONs into canonical 0..9 BDD100K COCO.",
    )
    p_merge.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="TAG=COCO_JSON",
        help="Repeatable source specification, e.g. --source vkitti2=vk.json --source shift=sh.json",
    )
    p_merge.add_argument("--output", required=True, type=Path)
    p_merge.add_argument("--van-policy", choices=["car", "truck"], default="car")
    p_merge.add_argument("--min-box-side", type=float, default=4.0)

    args = parser.parse_args()
    if args.command == "match":
        manifest = match_sim_to_real_by_condition(
            sim_dir=args.sim_dir,
            real_ref_dir=args.real_dir,
            sim_meta_json=args.sim_meta,
            real_meta_json=args.real_meta,
            exclude_real_dir=args.exclude_real_dir,
            diversity_penalty=args.diversity_penalty,
        )
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        s = manifest["summary"]
        print(
            f"Matched {s['num_sim_images']} Sim frames -> {s['num_unique_real_used']} unique "
            f"Real BDD100K frames (mean Δluma={s['mean_luminance_abs_diff']}, "
            f"tiers={s['match_tiers']}) -> {args.out_manifest}"
        )
    elif args.command == "merge-coco":
        parsed_sources: list[tuple[str, Path]] = []
        for item in args.source:
            if "=" not in item:
                raise ValueError(f"Expected TAG=COCO_JSON format, got: {item!r}")
            tag, path_str = item.split("=", 1)
            parsed_sources.append((tag.strip(), Path(path_str.strip())))
        merged = merge_coco_datasets(
            parsed_sources,
            output_coco_path=args.output,
            van_policy=args.van_policy,
            min_box_side_px=args.min_box_side,
        )
        info = merged["info"]
        print(
            f"Merged {info['num_images']} images, {info['num_annotations']} boxes across "
            f"{info['num_active_classes']}/10 BDD100K classes ({info['active_classes']}) -> {args.output}"
        )


if __name__ == "__main__":
    main()
