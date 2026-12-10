"""Source-coordinate colour transfer and optional background-only compositing.

The colour-only path reads reference colour distributions, never reference pixel
positions. The hybrid path is experimental: semantic checking can miss objects.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.style_transfer.semantic_guard import palette_mask, VEHICLE_COLORS, ROADSIDE_COLORS

GROUPS = {
    "vegetation": (((0, 199, 0), (90, 240, 0)), ("vegetation",)),
    "terrain": (((210, 0, 200),), ("terrain",)),
    "road": (((100, 60, 100),), ("road",)),
    "sky": (((90, 200, 255),), ("sky",)),
    "building": (((140, 140, 140),), ("building",)),
    "vehicle": (VEHICLE_COLORS, ("car", "truck", "bus")),
}
OBJECT_NAMES = {"car", "truck", "bus", "train", "person", "rider", "bicycle", "motorcycle",
                "pole", "traffic light", "traffic sign"}


def validate(source, reference, semantic, labels, id2label):
    if (source.ndim != 3 or source.shape[-1] != 3 or reference.shape != source.shape
            or semantic.shape != source.shape or labels.shape != source.shape[:2]):
        raise ValueError("Images and labels must share source dimensions")
    if any(array.dtype != np.uint8 for array in (source, reference, semantic)):
        raise ValueError("RGB images must be uint8")
    names = {int(key): value for key, value in id2label.items()}
    if set(np.unique(labels)) - names.keys():
        raise ValueError("Unknown predicted class ID")
    required = OBJECT_NAMES | {name for _, group in GROUPS.values() for name in group}
    if not required.issubset(set(names.values())):
        raise ValueError("Incompatible checker vocabulary")
    return names


def colour_transfer(source, reference, semantic, labels, id2label, *, strength=.8):
    """Bounded per-material Lab distribution matching, without resampling.

    Label/reference pixels are pooled by class. Shuffling their positions together
    cannot change this output. Small/missing classes receive a mild global tone.
    """
    names = validate(source, reference, semantic, labels, id2label)
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between zero and one")
    if strength == 0:
        return source.copy(), {"strength": 0, "groups": []}
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB).astype(np.float32)
    result = lab.copy()
    # Global exposure only; protects sign colours and labels absent in Cityscapes.
    shift = float(np.clip(np.median(ref[..., 0]) - np.median(lab[..., 0]), -18, 18))
    result[..., 0] += strength * .35 * shift
    grid = np.arange(256, dtype=np.float32)
    audit = {"strength": strength, "global_L_shift": shift, "groups": [],
             "reference_spatial_pixels_copied": False}
    for group, (colors, reference_names) in GROUPS.items():
        mask = palette_mask(semantic, colors)
        reference_mask = np.isin(labels, [key for key, name in names.items() if name in reference_names])
        if mask.sum() < 64 or reference_mask.sum() < 64:
            continue
        source_values, target_values = lab[mask], ref[reference_mask]
        adjusted = source_values.copy()
        # Quantile curve is strictly increasing: preserve source intensity order.
        quantiles = np.linspace(0, 100, 17)
        x = np.percentile(source_values[:, 0], quantiles)
        y = np.percentile(target_values[:, 0], quantiles)
        x, indices = np.unique(x, return_index=True)
        if len(x) > 1:
            y = y[indices]
            curve = np.interp(grid, x, y)
            # Bounded exposure changes and bounded positive slope avoid crushing
            # shadows or turning low-contrast source detail into strong edges.
            increments = np.clip(np.diff(curve), .35, 2.0)
            curve = np.r_[curve[0], curve[0] + np.cumsum(increments)]
            curve += np.median(y - np.interp(x, grid, curve))
            curve = np.clip(curve, grid - 32, grid + 32)
            adjusted[:, 0] = np.interp(source_values[:, 0], grid, curve)
        for channel in (1, 2):
            median_s, median_t = np.median(source_values[:, channel]), np.median(target_values[:, channel])
            spread_s = np.percentile(source_values[:, channel], 90) - np.percentile(source_values[:, channel], 10)
            spread_t = np.percentile(target_values[:, channel], 90) - np.percentile(target_values[:, channel], 10)
            scale = np.clip(spread_t / max(spread_s, 4), .7, 1.3)
            mapped = (source_values[:, channel] - median_s) * scale + median_t
            adjusted[:, channel] = np.clip(mapped, source_values[:, channel] - 24, source_values[:, channel] + 24)
        result[mask] = source_values * (1 - strength) + adjusted * strength
        audit["groups"].append({"name": group, "source_pixels": int(mask.sum()),
                                "reference_pixels": int(reference_mask.sum())})
    output = cv2.cvtColor(np.clip(np.rint(result), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return output, audit


def background_composite(base, reference, semantic, labels, id2label, *, amount=.65, margin=16):
    """Only copy semantically agreeing vegetation/sky interiors.

    Entire detected-object bounding boxes, expanded by margin, are excluded.
    Road, vehicles, signs and class boundaries always come from the graded source.
    This does not guarantee rejection of objects missed by the checker.
    """
    names = validate(base, reference, semantic, labels, id2label)
    if not 0 <= amount <= 1 or margin < 0:
        raise ValueError("Invalid blend amount or margin")
    height, width = labels.shape
    blocked = palette_mask(semantic, VEHICLE_COLORS + ROADSIDE_COLORS).astype(np.uint8)
    blocked = cv2.dilate(blocked, np.ones((2 * margin + 1,) * 2, np.uint8))
    detected = np.isin(labels, [key for key, name in names.items() if name in OBJECT_NAMES])
    count, components, stats, _ = cv2.connectedComponentsWithStats(detected.astype(np.uint8), connectivity=8)
    for x, y, w, h, area in stats[1:]:
        if area >= 4:
            blocked[max(0, y-margin):min(height, y+h+margin), max(0, x-margin):min(width, x+w+margin)] = 1
    weight = np.zeros(labels.shape, np.float32)
    for group in ("vegetation", "sky"):
        colors, reference_names = GROUPS[group]
        allowed = (palette_mask(semantic, colors)
                   & np.isin(labels, [key for key, name in names.items() if name in reference_names])
                   & (blocked == 0)).astype(np.uint8)
        # Padding makes even an all-allowed frame have a finite border distance.
        distance = cv2.distanceTransform(np.pad(allowed, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        weight = np.maximum(weight, np.clip((distance - 5) / 20, 0, 1) * amount)
    result = np.rint(base * (1 - weight[..., None]) + reference * weight[..., None]).astype(np.uint8)
    return result, weight, {"amount": amount, "object_margin_px": margin,
                            "changed_pixels": int(np.count_nonzero(weight)),
                            "max_reference_weight": float(weight.max()),
                            "note": "Experimental background replacement; checker misses remain possible."}
