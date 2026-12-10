"""Conservative rollback of detected semantic changes using aligned simulator labels.

This is a heuristic checker, not a guarantee against hallucination. Model errors
can cause missed changes or unnecessary restoration of synthetic-looking pixels.
"""
from __future__ import annotations

import cv2
import numpy as np


VEHICLE_COLORS = ((160, 60, 60), (255, 127, 80), (0, 139, 139))
ROADSIDE_COLORS = ((255, 255, 0), (200, 200, 0), (255, 130, 0))
VEHICLE_LABELS = {"car", "truck", "bus", "train", "motorcycle", "bicycle", "person", "rider"}
ROADSIDE_LABELS = {"pole", "traffic light", "traffic sign"}


def palette_mask(semantic, colors):
    return np.any([np.all(semantic == color, axis=-1) for color in colors], axis=0)


def semantic_rollback(source, candidate, simulator_semantic, predicted_labels, id2label,
                      vehicle_boxes=(), *, outside_fraction=.35, missing_coverage=.35,
                      tolerance_px=4, min_component_pixels=4):
    """Return RGB, binary restoration core, and audit. Boxes are source xywh.

    Candidate labels must already be resized to source coordinates with nearest
    neighbour interpolation. Defaults are exploratory VAL settings, not calibrated.
    """
    if (source.ndim != 3 or source.shape[-1] != 3 or candidate.shape != source.shape
            or simulator_semantic.shape != source.shape or predicted_labels.shape != source.shape[:2]):
        raise ValueError("All images and labels must share source dimensions")
    if source.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise ValueError("RGB arrays must be uint8")
    if not (0 <= outside_fraction <= 1 and 0 <= missing_coverage <= 1):
        raise ValueError("Thresholds must be fractions")
    if tolerance_px < 0 or min_component_pixels < 1:
        raise ValueError("Invalid pixel thresholds")
    id2label = {int(key): name for key, name in id2label.items()}
    if set(np.unique(predicted_labels)) - id2label.keys():
        raise ValueError("Unknown predicted class ID")
    core = np.zeros(source.shape[:2], np.uint8)
    kernel = np.ones((2 * tolerance_px + 1,) * 2, np.uint8)
    audit = {"flagged_components": [], "missing_vehicle_boxes": [],
             "thresholds": {"outside_fraction": outside_fraction, "missing_coverage": missing_coverage,
                            "tolerance_px": tolerance_px, "min_component_pixels": min_component_pixels}}
    vehicle_prediction = np.isin(predicted_labels, [key for key, name in id2label.items() if name in VEHICLE_LABELS])
    for group, colors, names in (("vehicle_or_person", VEHICLE_COLORS, VEHICLE_LABELS),
                                  ("roadside", ROADSIDE_COLORS, ROADSIDE_LABELS)):
        if not names.issubset(set(id2label.values())):
            raise ValueError("Checker label vocabulary is incompatible")
        allowed = cv2.dilate(palette_mask(simulator_semantic, colors).astype(np.uint8), kernel).astype(bool)
        predicted = np.isin(predicted_labels, [key for key, name in id2label.items() if name in names])
        count, components, stats, _ = cv2.connectedComponentsWithStats(predicted.astype(np.uint8), 8)
        for index in range(1, count):
            pixels = int(stats[index, cv2.CC_STAT_AREA])
            if pixels < min_component_pixels:
                continue
            region = components == index
            fraction = float(np.mean(~allowed[region]))
            if fraction > outside_fraction:
                core[region] = 1
                audit["flagged_components"].append({"group": group, "pixels": pixels,
                    "outside_fraction": round(fraction, 4), "xywh": stats[index, :4].tolist()})
    source_vehicles = palette_mask(simulator_semantic, VEHICLE_COLORS)
    supported = cv2.dilate(vehicle_prediction.astype(np.uint8), kernel).astype(bool)
    height, width = core.shape
    for box in vehicle_boxes:
        x, y, w, h = box
        x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x1, y1 = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
        region = np.zeros_like(core, dtype=bool)
        region[y0:y1, x0:x1] = source_vehicles[y0:y1, x0:x1]
        if region.any():
            coverage = float(np.mean(supported[region]))
            if coverage < missing_coverage:
                core[region] = 1
                audit["missing_vehicle_boxes"].append({"xywh": list(box), "coverage": round(coverage, 4)})
    # Exact source within the restored core; feather only its outside boundary.
    core = cv2.dilate(core, np.ones((5, 5), np.uint8))
    weight = np.maximum(core.astype(np.float32), cv2.GaussianBlur(core.astype(np.float32), (7, 7), 1))
    result = np.rint(source * weight[..., None] + candidate * (1 - weight[..., None])).astype(np.uint8)
    audit.update({"restored_core_pixels": int(core.sum()), "feather_pixels": int(((weight > 0) & (core == 0)).sum()),
                  "restored_core_fraction": float(core.mean())})
    return result, core, audit
