"""Check TV4 handoff images and render original COCO boxes for human review."""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.data.taxonomy import UNIFIED_CLASSES
from src.style_transfer.fda import comparison_grid
from src.style_transfer.images import check_output, image_paths, save_image, write_csv, write_json

PRIORITY = {0, 1, 8, 9}
DEFAULT_EDGE_RADIUS_PX = 1
DEFAULT_CANNY_THRESHOLDS = (50, 120)
LOG = logging.getLogger(__name__)


def load_pixels(path: Path) -> np.ndarray:
    """Decode without silently clamping high-depth, invalid or non-finite source pixels."""
    with Image.open(path) as image:
        image.load()
        raw = np.asarray(image)
        if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 255 or raw.dtype.kind == "f":
            raise ValueError("invalid_pixel_values")
        return np.array(image.convert("RGB"))


def _validate_edge_settings(radius_px: int, canny_thresholds: tuple[int, int]) -> None:
    if radius_px < 0:
        raise ValueError("Edge radius must be nonnegative")
    low, high = canny_thresholds
    if not 0 <= low < high:
        raise ValueError("Canny thresholds must satisfy 0 <= LOW < HIGH")


def edge_recall(
    before: np.ndarray, after: np.ndarray, *, radius_px: int = DEFAULT_EDGE_RADIUS_PX,
    canny_thresholds: tuple[int, int] = DEFAULT_CANNY_THRESHOLDS,
) -> float | None:
    """Fraction of original Canny edges matched within the specified pixel radius.

    Apply the same thresholds to both images. An edge-free original has no recall
    denominator. Zero recall means the output has no matching edges at these thresholds.
    """
    _validate_edge_settings(radius_px, canny_thresholds)

    def edges(rgb: np.ndarray) -> np.ndarray:
        return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), *canny_thresholds)

    original = edges(before) > 0
    if not original.any():
        return None
    # Offsets beyond the raster cannot match an edge. Limit the kernel for small crops.
    height, width = after.shape[:2]
    kernel_shape = (2 * min(radius_px, height - 1) + 1, 2 * min(radius_px, width - 1) + 1)
    nearby = cv2.dilate(edges(after), np.ones(kernel_shape, np.uint8)) > 0
    return float(nearby[original].mean())


def read_coco(path: Path) -> tuple[dict, dict, list[dict]]:
    """Index valid COCO records and collect structural annotation errors without editing GT."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    images, boxes = {}, defaultdict(list)
    issues = []
    identifiers = set()
    folded_names = set()
    for record in payload["images"]:
        name, image_id = record.get("file_name"), record.get("id")
        relative = PurePosixPath(name) if isinstance(name, str) else None
        if (
            not relative or relative.as_posix() != name or relative.is_absolute()
            or ".." in relative.parts or ":" in name or "\\" in name
            or type(image_id) is not int or image_id in identifiers
            or name.casefold() in folded_names
        ):
            issues.append({"type": "image_id_mismatch", "file_name": name, "image_id": image_id})
            continue
        if any(type(record.get(key)) is not int or record[key] <= 0 for key in ("width", "height")):
            issues.append({"type": "annotation_mismatch", "file_name": name, "image_id": image_id})
            continue
        images[name] = record
        identifiers.add(image_id)
        folded_names.add(name.casefold())

    by_id = {image["id"]: image for image in images.values()}
    ann_ids = set()
    # TV3 uses provisional IDs 1..10. Resolve by label, as in Lead 1's evaluator.
    if "categories" in payload:
        by_name = {name: key for key, name in UNIFIED_CLASSES.items()}
        categories = {
            category["id"]: by_name.get(category["name"].strip().lower())
            for category in payload["categories"]
        }
    else:
        categories = {key: key for key in UNIFIED_CLASSES}
    for annotation in payload["annotations"]:
        image_id, ann_id = annotation.get("image_id"), annotation.get("id")
        image = by_id.get(image_id) if type(image_id) is int else None
        bbox = annotation.get("bbox")
        category = annotation.get("category_id")
        valid = (
            image is not None and type(ann_id) is int and ann_id not in ann_ids
            and type(category) is int and categories.get(category) is not None
            and isinstance(bbox, list) and len(bbox) == 4
            and all(type(value) in (int, float) and math.isfinite(value) for value in bbox)
        )
        if valid:
            x, y, w, h = bbox
            valid = (0 <= x < image["width"] and 0 <= y < image["height"] and w > 0 and h > 0
                     and x + w <= image["width"] + 0.01 and y + h <= image["height"] + 0.01)
        if valid:
            boxes[image_id].append({**annotation, "category_id": categories[category]})
            ann_ids.add(ann_id)
        else:
            issues.append({"type": "annotation_mismatch", "image_id": image_id,
                           "annotation_id": ann_id, "file_name": image["file_name"] if image else None})
    return images, boxes, issues


def overlay(pixels: np.ndarray, annotations: list[dict]) -> Image.Image:
    canvas = Image.fromarray(pixels)
    draw = ImageDraw.Draw(canvas)
    for annotation in annotations:
        x, y, w, h = annotation["bbox"]
        category = annotation["category_id"]
        color = "#ffdb65" if category in PRIORITY else "#54e6b4"
        draw.rectangle((x, y, x + w, y + h), outline=color, width=2)
        draw.text((x, max(0, y - 12)), UNIFIED_CLASSES[category], fill=color, stroke_width=1,
                  stroke_fill="black")
    return canvas


def audit(
    sim_dir: Path, stylized_dir: Path, gt: Path | None, gallery: Path, samples: int,
    brightness_limit: float, color_limit: float, edge_minimum: float,
    *, edge_radius_px: int = DEFAULT_EDGE_RADIUS_PX,
    canny_thresholds: tuple[int, int] = DEFAULT_CANNY_THRESHOLDS,
) -> dict:
    """Evaluate handoff integrity and flag appearance or geometry changes for TV5."""
    _validate_edge_settings(edge_radius_px, canny_thresholds)
    if samples < 0 or not all(0 <= value <= 255 for value in (brightness_limit, color_limit)) or not 0 <= edge_minimum <= 1:
        raise ValueError("Invalid review limits")
    check_output(gallery, sim_dir, stylized_dir, *([gt] if gt else []))
    if gallery.exists() and any(gallery.iterdir()):
        raise ValueError(f"Use an empty gallery: {gallery}")
    sim, styled = image_paths(sim_dir), image_paths(stylized_dir)
    records, boxes, issues = read_coco(gt) if gt else ({}, {}, [])
    if not sim and not records:
        raise ValueError("Expected at least one Sim image or COCO image record")
    flags_by_name = defaultdict(set)
    for issue in issues:
        flags_by_name[issue["file_name"]].add(issue["type"])

    rows, renderable = [], []
    names = sorted(sim.keys() | styled.keys() | records.keys())
    for name in names:
        record = records.get(name)
        image_id = record["id"] if record else None
        annotations = boxes.get(image_id, [])
        flags = flags_by_name[name]
        if name not in sim or (gt and not record):
            flags.add("image_id_mismatch")
        if name not in sim:
            flags.add("missing_sim")
        if name not in styled:
            flags.add("missing_stylized")
        priority_counts = Counter(UNIFIED_CLASSES[a["category_id"]] for a in annotations if a["category_id"] in PRIORITY)
        row = {"file_name": name, "image_id": image_id, "flags": [], "priority_objects": dict(priority_counts),
               "luminance_delta": None, "rgb_delta_max": None, "edge_recall": None,
               "suspect_annotations": []}
        pixels = {}
        for label, inventory in (("sim", sim), ("stylized", styled)):
            if name in inventory:
                try:
                    pixels[label] = load_pixels(inventory[name])
                except ValueError:
                    flags.add(f"invalid_pixels_{label}")
                except OSError:
                    flags.add(f"corrupted_{label}")

        if record and any(image.shape[:2] != (record["height"], record["width"]) for image in pixels.values()):
            flags.add("annotation_resolution_mismatch")
        if len(pixels) == 2:
            before, after = pixels["sim"], pixels["stylized"]
            if before.shape != after.shape:
                flags.add("resolution_mismatch")
            else:
                channel_delta = after.mean(axis=(0, 1)) - before.mean(axis=(0, 1))
                luminance = float(np.dot(channel_delta, [0.299, 0.587, 0.114]))
                color = float(np.abs(channel_delta - luminance).max())
                recall = edge_recall(
                    before, after, radius_px=edge_radius_px, canny_thresholds=canny_thresholds,
                )
                row.update(luminance_delta=luminance, rgb_delta_max=float(np.abs(channel_delta).max()),
                           chroma_delta_max=color, edge_recall=recall)
                if abs(luminance) >= brightness_limit:
                    flags.add("brightness_shift")
                if color >= color_limit:
                    flags.add("color_shift")
                if recall is not None and recall < edge_minimum:
                    flags.add("structure_change")
                if "annotation_resolution_mismatch" not in flags:
                    for ann in annotations:
                        x, y, w, h = ann["bbox"]
                        if ann["category_id"] not in PRIORITY and w * h >= 1024:
                            continue
                        crop = np.s_[int(y):math.ceil(y + h), int(x):math.ceil(x + w)]
                        local = edge_recall(
                            before[crop], after[crop], radius_px=edge_radius_px,
                            canny_thresholds=canny_thresholds,
                        )
                        if local is not None and local < edge_minimum:
                            flags.add("object_structure_change")
                            row["suspect_annotations"].append({"id": ann["id"], "category_id": ann["category_id"],
                                                               "edge_recall": local})
                    renderable.append((name, annotations, row))
        row["flags"] = sorted(flags)
        rows.append(row)

    renderable.sort(key=lambda entry: (not bool(entry[2]["flags"]), not bool(entry[2]["priority_objects"]), entry[0]))
    for name, annotations, _ in renderable[:samples]:
        panels = [("Original Sim", overlay(load_pixels(sim[name]), annotations)),
                  ("Stylized", overlay(load_pixels(styled[name]), annotations))]
        save_image(comparison_grid(panels, width=640), gallery / f"{name}.png")
    return {"coco_gt": str(gt) if gt else None, "image_count": len(rows),
            "thresholds": {"brightness": brightness_limit, "chroma": color_limit,
                           "edge_recall": edge_minimum, "edge_radius_px": edge_radius_px,
                           "canny_thresholds": list(canny_thresholds)},
            "flags": dict(Counter(flag for row in rows for flag in row["flags"])),
            "annotation_issues": issues, "rendered": min(samples, len(renderable)), "images": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("sim-dir", "stylized-dir", "gallery", "report", "review-csv"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument("--coco-gt", type=Path)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--brightness-limit", type=float, default=35)
    parser.add_argument("--color-limit", type=float, default=30)
    parser.add_argument("--edge-minimum", type=float, default=0.65)
    parser.add_argument("--edge-radius-px", type=int, default=DEFAULT_EDGE_RADIUS_PX,
                        help="Square edge matching radius in pixels (default: %(default)s).")
    parser.add_argument("--canny-thresholds", type=int, nargs=2, metavar=("LOW", "HIGH"),
                        default=DEFAULT_CANNY_THRESHOLDS, help="Shared Canny thresholds (default: 50 120).")
    args = parser.parse_args()
    low, high = args.canny_thresholds
    try:
        _validate_edge_settings(args.edge_radius_px, (low, high))
    except ValueError as exc:
        parser.error(str(exc))
    sources = [args.sim_dir, args.stylized_dir, args.gallery]
    if args.coco_gt:
        sources.append(args.coco_gt)
    check_output(args.report, args.review_csv, *sources)
    check_output(args.review_csv, *sources)
    report = audit(args.sim_dir, args.stylized_dir, args.coco_gt, args.gallery, args.samples,
                   args.brightness_limit, args.color_limit, args.edge_minimum,
                   edge_radius_px=args.edge_radius_px, canny_thresholds=(low, high))
    write_json(args.report, report)
    fields = ["file_name", "image_id", "flags", "priority_objects", "suspect_annotations"]
    review = [{key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (list, dict)) else row[key]
               for key in fields} for row in report["images"] if row["flags"] or row["priority_objects"]]
    write_csv(args.review_csv, fields, review)
    print(f"Checked {report['image_count']} images, {len(review)} for review, {report['rendered']} rendered")


if __name__ == "__main__":
    main()
