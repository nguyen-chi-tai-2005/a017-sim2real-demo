"""GT-assisted pixel blending; semantic preservation and AP gain require evaluation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def build_protection_mask(
    image_shape: tuple[int, ...],
    annotations: list[dict[str, Any]],
    max_small_area: float = 1024.0,
    small_instance_alpha: float = 0.35,
    protected_category_ids: tuple[int, ...] = (0, 1, 6, 7, 8, 9),
    feather_px: int = 5,
    method: str = "smoothstep",
    protect_all: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return raw-Sim weight p for J = S + p*(R-S), and an audit.

    Smoothstep holds p=1-alpha throughout each rasterized bbox, feathering
    outward by min(feather_px, min(clipped width, height)/4) pixels. Distance
    is measured from pixel centers to the rasterized rectangle. Overlaps use
    max (order independent). Gaussian is the legacy mask for comparison.
    Input categories must be canonical BDD100K 0..9. Selection uses source
    bbox width*height before clipping, consistently across both methods.
    protect_all bypasses area/category eligibility, retaining input validation.
    """
    if len(image_shape) < 2 or min(image_shape[:2]) <= 0:
        raise ValueError("Expected positive image height and width")
    if not np.isfinite(max_small_area) or max_small_area <= 0:
        raise ValueError("max_small_area must be finite and positive")
    if not np.isfinite(small_instance_alpha) or not 0 <= small_instance_alpha <= 1:
        raise ValueError("small_instance_alpha must be in [0, 1]")
    if not isinstance(feather_px, int) or feather_px < 0:
        raise ValueError("feather_px must be a nonnegative integer")
    if method not in {"smoothstep", "gaussian"}:
        raise ValueError("method must be smoothstep or gaussian")
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    boxes: list[tuple[int, int, int, int]] = []
    audit: dict[str, Any] = {
        "method": method,
        "scope": "all" if protect_all else "small_and_vulnerable_medium",
        "annotations": len(annotations),
        "eligible_boxes": 0,
        "protected_boxes": 0,
        "outside_boxes": 0,
        "clipped_boxes": 0,
        "max_small_area": max_small_area,
        "stylized_alpha": small_instance_alpha,
        "raw_weight_target": 1.0 - small_instance_alpha,
        "feather_px": feather_px,
    }
    for ann in annotations:
        bbox = np.asarray(ann["bbox"], dtype=np.float64)
        if bbox.shape != (4,) or not np.isfinite(bbox).all():
            raise ValueError("bbox must contain four finite xywh values")
        x, y, bw, bh = bbox
        if bw <= 0 or bh <= 0 or not np.isfinite(bw * bh):
            raise ValueError("bbox dimensions and area must be positive and finite")
        cid = ann["category_id"]
        if not isinstance(cid, (int, np.integer)) or cid not in range(10):
            raise ValueError("category_id must be a canonical BDD100K integer 0..9")
        area = bw * bh
        is_small = area <= max_small_area
        is_vulnerable_medium = (cid in protected_category_ids) and (area <= max_small_area * 4.0)
        if not (protect_all or is_small or is_vulnerable_medium):
            continue
        audit["eligible_boxes"] += 1
        end = np.asarray([x + bw, y + bh])
        if not np.isfinite(end).all():
            raise ValueError("bbox endpoints must be finite")
        x1, y1 = int(np.floor(np.clip(x, 0, w))), int(np.floor(np.clip(y, 0, h)))
        x2, y2 = int(np.ceil(np.clip(end[0], 0, w))), int(np.ceil(np.clip(end[1], 0, h)))
        if x2 <= x1 or y2 <= y1:
            audit["outside_boxes"] += 1
            continue
        audit["clipped_boxes"] += int(x < 0 or y < 0 or end[0] > w or end[1] > h)
        boxes.append((x1, y1, x2, y2))
        if method == "gaussian" or feather_px == 0:
            mask[y1:y2, x1:x2] = 1
            continue
        radius = min(float(feather_px), min(x2 - x1, y2 - y1) / 4.0)
        pad = int(np.ceil(radius))
        lx, ly = max(0, x1 - pad), max(0, y1 - pad)
        rx, ry = min(w, x2 + pad), min(h, y2 + pad)
        yy, xx = np.ogrid[ly:ry, lx:rx]
        dx = np.maximum(np.maximum(x1 - (xx + 0.5), (xx + 0.5) - x2), 0)
        dy = np.maximum(np.maximum(y1 - (yy + 0.5), (yy + 0.5) - y2), 0)
        t = np.clip(np.hypot(dx, dy) / radius, 0, 1)
        local = (1 - t * t * (3 - 2 * t)).astype(np.float32)
        np.maximum(mask[ly:ry, lx:rx], local, out=mask[ly:ry, lx:rx])
    if method == "gaussian" and feather_px > 0:
        mask = cv2.GaussianBlur(mask, (2 * feather_px + 1, 2 * feather_px + 1), 0)
    mask *= np.float32(1 - small_instance_alpha)
    audit["protected_boxes"] = len(boxes) if small_instance_alpha < 1 else 0
    audit["mask_pixels"] = int(np.count_nonzero(mask))
    audit["mask_fraction"] = float(np.count_nonzero(mask) / (h * w))
    audit["raw_weight_sum"] = float(mask.sum(dtype=np.float64))
    audit["raw_weight_peak"] = float(mask.max())
    audit["min_bbox_mean_raw_weight"] = min(
        (float(mask[y1:y2, x1:x2].mean()) for x1, y1, x2, y2 in boxes), default=None
    )
    return mask, audit


def blend_small_instances(
    sim_rgb: np.ndarray,
    stylized_rgb: np.ndarray,
    annotations: list[dict[str, Any]],
    max_small_area: float = 1024.0,
    small_instance_alpha: float = 0.35,
    protected_category_ids: tuple[int, ...] = (0, 1, 6, 7, 8, 9),
    feather_px: int = 5,
    method: str = "smoothstep",
    stats: dict[str, Any] | None = None,
    protect_all: bool = False,
) -> np.ndarray:
    """Blend uint8 RGB without implicit resizing or modifying either input.

    Rounds float32 results to nearest integer. Outside mask support pixels
    equal S exactly before subsequent image encoding (JPEG is lossy).
    """
    if sim_rgb.shape != stylized_rgb.shape:
        raise ValueError("Sim/stylized shapes must match; implicit resize is forbidden")
    if sim_rgb.ndim != 3 or sim_rgb.shape[2] != 3:
        raise ValueError("Expected H x W x 3 RGB arrays")
    if sim_rgb.dtype != np.uint8 or stylized_rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB arrays")
    mask, audit = build_protection_mask(
        sim_rgb.shape,
        annotations,
        max_small_area,
        small_instance_alpha,
        protected_category_ids,
        feather_px,
        method,
        protect_all,
    )
    if stats is not None:
        stats.update(audit)
    if not np.any(mask):
        return stylized_rgb.copy()
    raw, generated = sim_rgb.astype(np.float32), stylized_rgb.astype(np.float32)
    out = generated + mask[..., None] * (raw - generated)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def blend_background_only(
    reference_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    annotations: list[dict[str, Any]],
    feather_px: int = 5,
    stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Keep reference pixels exactly in all GT boxes; use generated background.

    Smoothstep feathering extends only outside box cores. Reference may be FDA,
    not necessarily raw Sim. This is GT-assisted box protection, not segmentation.
    Outside the union of boxes and transition bands, pixels equal generated_rgb.
    """
    return blend_small_instances(
        reference_rgb,
        generated_rgb,
        annotations,
        small_instance_alpha=0.0,
        feather_px=feather_px,
        method="smoothstep",
        stats=stats,
        protect_all=True,
    )
