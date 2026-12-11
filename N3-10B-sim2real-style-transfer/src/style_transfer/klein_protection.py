"""Conservative and Klein-First harmonized post-generation composition for Klein edits.

Modes:
- ``conservative`` (legacy): starts from raw CGI source and blends Klein only into
  agreeing sky/vegetation interiors.
- ``harmonized`` (upgraded Klein-First + Neutral Dashcam Lab Calibration):
    1. Calibrates Klein's oversaturated DSLR colors into neutral dashcam tones in CIE Lab
       (removes blue-tinted asphalt and neon green grass while preserving 100% Klein texture).
    2. Builds a geometry-exact, colour-matched fallback image via per-material Lab transfer
       + edge-aware Guided-Filter shading.
    3. Detects ONLY hallucinated additions (extra vehicles/signs/poles/guardrails) and
       distorted/missing source objects using SegFormer diff + Edge-Difference Gate.
    4. Selectively rolls back ONLY flagged error regions via 4-level Laplacian Pyramid
       Blending, keeping ~85-95% of the natural, calibrated Klein photograph intact.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.style_transfer.dashcam_isp import apply_dashcam_isp
from src.style_transfer.semantic_guard import ROADSIDE_COLORS, VEHICLE_COLORS, palette_mask
from src.style_transfer.structure_preserving import (
    GROUPS,
    OBJECT_NAMES,
    background_composite,
    colour_transfer,
    validate,
)

RETOUCH_PROMPT = (
    "Make this exact driving frame look like a neutral, unedited dashcam photograph. "
    "Change only surface materials and lighting. Preserve every object's count, position, "
    "size, silhouette and orientation, and all road markings. Do not add objects."
)

HALLUCINATION_WATCH_NAMES = OBJECT_NAMES | {"fence", "wall"}

# Softer, edge-aware dashcam calibration used when ``smooth_colour`` is on: keeps foliage
# natural green instead of muddy olive while still neutralising Klein's blue asphalt.
SMOOTH_NEUTRALIZE = {
    "road_chroma_scale": 0.32,
    "foliage_chroma_scale": 0.80,
    "global_chroma_scale": 0.90,
    "yellow_tame": 0.20,
    "edge_aware": True,
}

# "Klein colour" variant: Klein's own photo kept pixel-exact everywhere except repaired errors
# (hallucinated additions rolled back, erased cars restored); repairs are tone-matched to raw Klein.
# Road texture/shadows are not objects (edge gate on road guards lane markings only), and grass banks or
# hedges that SegFormer calls "wall"/"fence" are only treated as new structures when long new edges back it up.
VIVID_KWARGS = {
    "neutralize_color": False,
    "klein_exact": True,
    "texture_classes": ("terrain", "wall", "building"),
    "road_markings_only": True,
    "surface_wall_check": True,
}


def _build_source_semantic(source: np.ndarray, source_labels: np.ndarray, names: dict[int, str]) -> np.ndarray:
    """Encode SegFormer source predictions into the canonical RGB palette expected by guards."""
    semantic = np.zeros_like(source)
    for colors, group_names in GROUPS.values():
        semantic[np.isin(source_labels, [key for key, name in names.items() if name in group_names])] = colors[0]
    for name, color in zip(("traffic sign", "traffic light", "pole"), ROADSIDE_COLORS):
        semantic[np.isin(source_labels, [key for key, value in names.items() if value == name])] = color
    return semantic


def compose_protected(source, candidate, source_labels, candidate_labels, id2label):
    names = {int(key): value for key, value in id2label.items()}
    if source_labels.shape != source.shape[:2] or candidate_labels.shape != source.shape[:2]:
        raise ValueError("Label dimensions must match the source")
    if set(np.unique(source_labels)) - names.keys():
        raise ValueError("Unknown source semantic class")
    semantic = _build_source_semantic(source, source_labels, names)
    result, weight, audit = background_composite(source, candidate, semantic, candidate_labels, names,
                                                amount=.55, margin=16)
    audit.update({"mask_kind": "estimated on source and generated image with SegFormer",
                  "allowed_reference_regions": ["vegetation", "sky"],
                  "source_fraction_exactly_retained": float(np.mean(weight == 0)),
                  "scope": "Post-generation composition, not hard-constrained generation",
                  "limitation": "Source objects remain CGI; missed semantic objects may still change in allowed regions."})
    return result, weight, audit


def guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    *,
    radius: int = 16,
    eps: float = 0.02,
) -> np.ndarray:
    """Edge-preserving Guided Filter (He et al., 2013) on 2D float32 arrays."""
    k = max(3, 2 * int(radius) + 1)
    ksize = (k, k)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def laplacian_pyramid_blend(
    base_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    levels: int = 4,
) -> np.ndarray:
    """Multi-band Laplacian Pyramid Blending for seamless transitions."""
    if not np.any(mask > 0):
        return base_rgb.copy()
    h, w = base_rgb.shape[:2]
    max_levels = max(1, min(int(levels), int(np.floor(np.log2(max(4, min(h, w))))) - 2))

    gp_base = [base_rgb.astype(np.float32)]
    gp_cand = [cand_rgb.astype(np.float32)]
    gp_mask = [np.clip(mask.astype(np.float32), 0.0, 1.0)]
    for _ in range(max_levels):
        gp_base.append(cv2.pyrDown(gp_base[-1]))
        gp_cand.append(cv2.pyrDown(gp_cand[-1]))
        gp_mask.append(cv2.pyrDown(gp_mask[-1]))

    blended_pyr = [
        gp_base[-1] * (1.0 - gp_mask[-1][..., None]) + gp_cand[-1] * gp_mask[-1][..., None]
    ]
    for lvl in range(max_levels - 1, -1, -1):
        th, tw = gp_base[lvl].shape[:2]
        up_base = cv2.resize(cv2.pyrUp(gp_base[lvl + 1]), (tw, th), interpolation=cv2.INTER_LINEAR)
        up_cand = cv2.resize(cv2.pyrUp(gp_cand[lvl + 1]), (tw, th), interpolation=cv2.INTER_LINEAR)
        lap_base = gp_base[lvl] - up_base
        lap_cand = gp_cand[lvl] - up_cand
        m = gp_mask[lvl][..., None]
        lap_blend = lap_base * (1.0 - m) + lap_cand * m
        prev_up = cv2.resize(cv2.pyrUp(blended_pyr[-1]), (tw, th), interpolation=cv2.INTER_LINEAR)
        blended_pyr.append(prev_up + lap_blend)

    return np.rint(np.clip(blended_pyr[-1], 0.0, 255.0)).astype(np.uint8)


def neutralize_dashcam_color(
    rgb: np.ndarray,
    labels: np.ndarray,
    id2label: dict[int, str],
    *,
    road_chroma_scale: float = 0.28,
    foliage_chroma_scale: float = 0.68,
    global_chroma_scale: float = 0.86,
    yellow_tame: float = 0.35,
    edge_aware: bool = False,
    scale_radius: int = 12,
) -> np.ndarray:
    """Remove Klein's oversaturated DSLR color cast (blue asphalt, neon grass) in CIE Lab.

    Preserves 100% of Klein's luminance texture, shadows, and sharpness while bringing
    road asphalt to neutral gray and calming blown-out foliage to realistic dashcam tones.

    With ``edge_aware=True`` the per-class damping map is smoothed by a guided filter on
    Klein's own luminance instead of a plain Gaussian, so the transition between classes
    follows real image edges and noisy SegFormer labels do not leave colour blotches.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a_dev = lab[..., 1] - 128.0
    b_dev = lab[..., 2] - 128.0

    road_ids = [k for k, v in id2label.items() if v in {"road", "sidewalk"}]
    foliage_ids = [k for k, v in id2label.items() if v in {"vegetation", "terrain"}]
    sign_ids = [k for k, v in id2label.items() if v in {"traffic sign", "traffic light"}]

    road_hard = np.isin(labels, road_ids).astype(np.float32)
    foliage_hard = np.isin(labels, foliage_ids).astype(np.float32)
    sign_hard = np.isin(labels, sign_ids).astype(np.float32)

    if edge_aware:
        guide = lab[..., 0] / 255.0

        def _smooth(mask: np.ndarray, radius: int) -> np.ndarray:
            return np.clip(guided_filter_gray(guide, mask, radius=radius, eps=1e-3), 0.0, 1.0)

        road_mask = _smooth(road_hard, scale_radius)
        foliage_mask = _smooth(foliage_hard, scale_radius)
        sign_mask = _smooth(sign_hard, max(2, scale_radius // 3))
    else:
        road_mask = cv2.GaussianBlur(road_hard, (0, 0), sigmaX=4.0, sigmaY=4.0)
        foliage_mask = cv2.GaussianBlur(foliage_hard, (0, 0), sigmaX=4.0, sigmaY=4.0)
        sign_mask = cv2.GaussianBlur(sign_hard, (0, 0), sigmaX=2.0, sigmaY=2.0)

    # Per-pixel chroma damping factor: neutral asphalt on road, calmer greens on foliage, untouched signs.
    scale = np.full(labels.shape, float(global_chroma_scale), dtype=np.float32)
    scale = scale * (1.0 - foliage_mask) + float(foliage_chroma_scale) * foliage_mask
    scale = scale * (1.0 - road_mask) + float(road_chroma_scale) * road_mask
    scale = scale * (1.0 - sign_mask) + 1.0 * sign_mask

    new_a = 128.0 + a_dev * scale
    new_b = 128.0 + b_dev * scale

    # Gently tame blown-out yellow-green foliage highlights (VKITTI2 trees).
    yellow_excess = np.clip(new_b - 144.0, 0.0, None)
    new_b = new_b - float(yellow_tame) * foliage_mask * yellow_excess

    lab[..., 1] = np.clip(new_a, 0.0, 255.0)
    lab[..., 2] = np.clip(new_b, 0.0, 255.0)
    return cv2.cvtColor(np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2RGB)


def masked_lowpass_fill(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    sigmas: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0, 64.0),
    support: float = 0.3,
    downscale: int = 4,
) -> np.ndarray:
    """Multi-scale normalized convolution: low-pass ``values`` using only ``valid`` pixels.

    Fine scales are used wherever enough valid support exists nearby; deeper inside large
    invalid holes the estimate falls back smoothly to coarser scales (push-pull style),
    ending in the global weighted mean. ``values`` is (H, W, C) float32, ``valid`` (H, W) in [0, 1].
    The result is low-frequency by construction, so it is computed at ``1/downscale`` resolution.
    """
    h, w_full = valid.shape[:2]
    f = int(downscale)
    if f > 1 and min(h, w_full) >= 8 * f:
        small = (max(1, w_full // f), max(1, h // f))
        vals_s = cv2.resize(values.astype(np.float32), small, interpolation=cv2.INTER_AREA)
        valid_s = cv2.resize(valid.astype(np.float32), small, interpolation=cv2.INTER_AREA)
        if vals_s.ndim == 2:
            vals_s = vals_s[..., None]
        low = masked_lowpass_fill(
            vals_s, valid_s, sigmas=tuple(max(0.5, s / f) for s in sigmas), support=support, downscale=1,
        )
        up = cv2.resize(low, (w_full, h), interpolation=cv2.INTER_LINEAR)
        return up.reshape(values.shape)
    w = np.clip(valid.astype(np.float32), 0.0, 1.0)
    vals = values.astype(np.float32)
    total = float(w.sum())
    if total <= 0.0:
        return np.zeros_like(vals)
    out = np.broadcast_to((vals * w[..., None]).sum(axis=(0, 1)) / total, vals.shape).copy()
    for sigma in sorted(sigmas, reverse=True):
        den = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma, sigmaY=sigma)
        num = cv2.GaussianBlur(vals * w[..., None], (0, 0), sigmaX=sigma, sigmaY=sigma)
        if num.ndim == 2:
            num = num[..., None]
        est = num / np.maximum(den, 1e-6)[..., None]
        conf = np.clip(den / float(support), 0.0, 1.0)[..., None]
        out = conf * est + (1.0 - conf) * out
    return out


def match_rollback_colour(
    fallback_rgb: np.ndarray,
    klein_rgb: np.ndarray,
    rollback_weight: np.ndarray,
    *,
    source_labels: np.ndarray | None = None,
    candidate_labels: np.ndarray | None = None,
    trust_threshold: float = 0.02,
    min_class_support: int = 400,
    max_delta_l: float = 70.0,
    max_delta_ab: float = 25.0,
) -> np.ndarray:
    """Shift the fallback's low-frequency Lab colour to match the surrounding *trusted* Klein pixels.

    The colour offset (Klein - fallback) is measured only where Klein is kept, then propagated
    smoothly into the rolled-back holes. Hallucinated Klein content inside the holes never
    contributes, so the patch takes the local Klein tone of its surroundings while keeping the
    fallback's exact geometry and texture. This removes visible colour blotches at rollbacks.

    When labels are given the offset is material-aware: a rolled-back grass pixel takes its
    offset from trusted grass (source and Klein agree on the class), not from the nearby road.
    """
    fb_lab = cv2.cvtColor(fallback_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    kl_lab = cv2.cvtColor(klein_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    trusted = rollback_weight <= trust_threshold
    if not np.any(trusted):
        return fallback_rgb.copy()
    diff = kl_lab - fb_lab
    delta = masked_lowpass_fill(diff, trusted.astype(np.float32))
    if source_labels is not None and candidate_labels is not None:
        hole = rollback_weight > 0
        for cls in np.unique(source_labels[hole]):
            cls_valid = trusted & (source_labels == cls) & (candidate_labels == cls)
            if int(np.count_nonzero(cls_valid)) < min_class_support:
                continue
            target = hole & (source_labels == cls)
            delta[target] = masked_lowpass_fill(diff, cls_valid.astype(np.float32))[target]
        # SegFormer labels on flat CGI surfaces are noisy (wall/terrain/vegetation interleave), so a hard
        # per-class switch leaves blotches along label noise. Smooth the offset field edge-aware on the
        # fallback's own luminance: real material borders (luminance edges) stay sharp, label noise fades.
        guide = fb_lab[..., 0] / 255.0
        for ch in range(3):
            delta[..., ch] = guided_filter_gray(guide, delta[..., ch].astype(np.float32), radius=12, eps=1e-2)
    delta[..., 0] = np.clip(delta[..., 0], -max_delta_l, max_delta_l)
    delta[..., 1:] = np.clip(delta[..., 1:], -max_delta_ab, max_delta_ab)
    out = np.rint(np.clip(fb_lab + delta, 0.0, 255.0)).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def smooth_chroma(rgb: np.ndarray, *, radius: int = 4, eps: float = 4e-3) -> np.ndarray:
    """Edge-aware chroma smoothing: guided-filter Lab a/b with L as guide; L is untouched.

    Removes colour speckle and seam fringes while keeping every luminance detail, since
    human vision is far less sensitive to chroma resolution than to luminance.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide = lab[..., 0] / 255.0
    for ch in (1, 2):
        lab[..., ch] = guided_filter_gray(guide, lab[..., ch], radius=radius, eps=eps)
    return cv2.cvtColor(np.rint(np.clip(lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)


def frequency_harmonize(
    base_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    *,
    shade_strength: float = 0.45,
    radius: int = 16,
    eps: float = 0.02,
    max_delta_l: float = 22.0,
    max_delta_ab: float = 14.0,
    object_mask: np.ndarray | None = None,
    source_rgb: np.ndarray | None = None,
    object_luma_strength: float = 0.15,
) -> np.ndarray:
    """Edge-aware low-frequency illumination/colour transfer guided by source structure."""
    if shade_strength <= 0.0 and object_mask is None:
        return base_rgb.copy()
    if not 0.0 <= shade_strength <= 1.0:
        raise ValueError("shade_strength must be in [0, 1]")

    base_lab = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide_rgb = source_rgb if source_rgb is not None else base_rgb
    guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    low_base = np.empty_like(base_lab)
    low_ref = np.empty_like(ref_lab)
    for ch in range(3):
        low_base[..., ch] = guided_filter_gray(guide, base_lab[..., ch], radius=radius, eps=eps)
        low_ref[..., ch] = guided_filter_gray(guide, ref_lab[..., ch], radius=radius, eps=eps)

    delta = low_ref - low_base
    delta[..., 0] = np.clip(delta[..., 0], -max_delta_l, max_delta_l)
    delta[..., 1] = np.clip(delta[..., 1], -max_delta_ab, max_delta_ab)
    delta[..., 2] = np.clip(delta[..., 2], -max_delta_ab, max_delta_ab)

    out_lab = base_lab + shade_strength * delta

    if object_mask is not None and source_rgb is not None:
        src_lab = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        low_src_l = guided_filter_gray(guide, src_lab[..., 0], radius=radius, eps=eps)
        obj_delta_l = np.clip(low_ref[..., 0] - low_src_l, -12.0, 12.0)
        obj_l = src_lab[..., 0] + object_luma_strength * obj_delta_l
        mask_f = np.clip(object_mask.astype(np.float32), 0.0, 1.0)
        out_lab[..., 0] = (1.0 - mask_f) * out_lab[..., 0] + mask_f * obj_l

    out_lab = np.rint(np.clip(out_lab, 0.0, 255.0)).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def _edge_hallucination_mask(
    source_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    *,
    excess_threshold: float = 0.14,
    window: int = 17,
    texture_mask: np.ndarray | None = None,
    min_edge_extent: int = 20,
) -> np.ndarray:
    """Flag compact regions where Klein injects strong new edges absent in source.

    Inside ``texture_mask`` (e.g. grass) short, scattered novel edge fragments are ignored as
    realistic surface texture; only long connected edges (extent >= ``min_edge_extent`` px,
    like guardrails or poles) still count towards the hallucination density.
    """
    src_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    cand_gray = cv2.cvtColor(candidate_rgb, cv2.COLOR_RGB2GRAY)
    src_edges = (cv2.Canny(src_gray, 75, 165) > 0).astype(np.float32)
    cand_edges = (cv2.Canny(cand_gray, 75, 165) > 0).astype(np.float32)

    src_near = cv2.dilate(src_edges, np.ones((7, 7), np.uint8))
    novel_edges = np.clip(cand_edges - src_near, 0.0, 1.0)
    if texture_mask is not None and np.any(texture_mask):
        count, comps, stats, _ = cv2.connectedComponentsWithStats(novel_edges.astype(np.uint8), connectivity=8)
        extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        short = extent < int(min_edge_extent)
        short[0] = False
        novel_edges[short[comps] & texture_mask.astype(bool)] = 0.0
    k = max(3, window | 1)
    novel_density = cv2.boxFilter(novel_edges, ddepth=-1, ksize=(k, k), normalize=True)
    flagged = (novel_density >= excess_threshold).astype(np.uint8)
    if np.any(flagged):
        flagged = cv2.dilate(flagged, np.ones((9, 9), np.uint8))
    return flagged.astype(bool)


def _lane_marking_mask(rgb: np.ndarray) -> np.ndarray:
    """Bright, near-neutral, thin structures (white top-hat on L) -> painted road markings."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lum = lab[..., 0]
    tophat = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    chroma = np.hypot(lab[..., 1].astype(np.float32) - 128.0, lab[..., 2].astype(np.float32) - 128.0)
    # Paint is far brighter than the asphalt right around it; sunlit asphalt only lifts the local level.
    local = cv2.medianBlur(lum, 31).astype(np.int16)
    above_local = lum.astype(np.int16) - local
    mask = ((tophat >= 35) & (above_local >= 45) & (lum >= 160) & (chroma <= 22)).astype(np.uint8)
    # A 3x3 opening drops 1-2 px bright asphalt grain/glints; painted strokes are solid and survive.
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _marking_change_mask(
    source_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    *,
    tolerance_px: int = 6,
    min_area: int = 30,
    min_extent: int = 14,
    min_elongation: float = 2.5,
) -> np.ndarray:
    """Lane markings Klein added or erased (component-level, small misalignment tolerated).

    Markings are long thin strokes; round bright blobs (sun glints on asphalt) are ignored.
    """
    src = _lane_marking_mask(source_rgb)
    cand = _lane_marking_mask(candidate_rgb)
    kernel = np.ones((2 * tolerance_px + 1,) * 2, np.uint8)
    changed = np.zeros(src.shape, dtype=np.uint8)
    for present, other in ((cand, src), (src, cand)):  # added markings, then erased markings
        stray = (present.astype(bool) & ~cv2.dilate(other, kernel).astype(bool)).astype(np.uint8)
        count, comps, stats, _ = cv2.connectedComponentsWithStats(stray, connectivity=8)
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            w, h = int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT])
            extent = max(w, h)
            # Elongation of a stroke ~ length^2 / area (a filled square/disc scores ~1).
            if area >= min_area and extent >= min_extent and extent * extent / area >= min_elongation:
                changed[comps == idx] = 1
    if np.any(changed):
        changed = cv2.dilate(changed, np.ones((7, 7), np.uint8))
    return changed.astype(bool)


def compose_harmonized_hybrid(
    source: np.ndarray,
    candidate: np.ndarray,
    source_labels: np.ndarray,
    candidate_labels: np.ndarray,
    id2label: dict,
    *,
    colour_strength: float = 0.75,
    shade_strength: float = 0.45,
    tolerance_px: int = 6,
    outside_fraction: float = 0.35,
    missing_coverage: float = 0.55,
    missing_min_area: int = 40,
    edge_gate: bool = True,
    neutralize_color: bool = True,
    smooth_colour: bool = True,
    neutralize_kwargs: dict | None = None,
    chroma_radius: int = 4,
    texture_classes: tuple[str, ...] = ("terrain", "wall", "building"),
    canopy_band_px: int = 24,
    klein_exact: bool = False,
    road_markings_only: bool = False,
    surface_wall_check: bool = False,
    apply_isp: bool = False,
    isp_seed: int = 42,
):
    """Klein-First Selective Rollback + Neutral Dashcam Color Calibration.

    Starts from the full photorealistic Klein output (calibrated to neutral dashcam
    colors in CIE Lab), then detects and seamlessly rolls back ONLY hallucinated
    additions (extra cars, signs, poles, guardrails) and distorted/missing source
    objects using a colour-matched, geometry-exact fallback image.

    Returns ``(result_rgb, klein_weight_mask, audit)`` where ``klein_weight_mask`` is
    1.0 where calibrated Klein is kept and 0.0 where hallucinations were rolled back.
    """
    names = {int(key): value for key, value in id2label.items()}
    if source_labels.shape != source.shape[:2] or candidate_labels.shape != source.shape[:2]:
        raise ValueError("Label dimensions must match the source")
    if set(np.unique(source_labels)) - names.keys():
        raise ValueError("Unknown source semantic class")
    semantic = _build_source_semantic(source, source_labels, names)
    validate(source, candidate, semantic, candidate_labels, names)

    # Step 1: Neutralize Klein's oversaturated DSLR cast (blue asphalt, neon grass).
    if neutralize_kwargs is None:
        neutralize_kwargs = SMOOTH_NEUTRALIZE if smooth_colour else {}
    klein_cal = (
        neutralize_dashcam_color(candidate, candidate_labels, names, **neutralize_kwargs)
        if neutralize_color
        else candidate.copy()
    )

    # Step 2: Build geometry-exact fallback graded to match calibrated Klein seamlessly.
    graded_fallback, colour_audit = colour_transfer(
        source, klein_cal, semantic, candidate_labels, names, strength=colour_strength,
    )
    obj_raw = palette_mask(semantic, VEHICLE_COLORS + ROADSIDE_COLORS).astype(np.uint8)
    obj_soft = cv2.GaussianBlur(
        cv2.dilate(obj_raw, np.ones((11, 11), np.uint8)).astype(np.float32),
        (0, 0),
        sigmaX=3.0,
        sigmaY=3.0,
    )
    fallback_base = frequency_harmonize(
        graded_fallback,
        klein_cal,
        shade_strength=shade_strength,
        object_mask=obj_soft,
        source_rgb=source,
        object_luma_strength=0.15,
    )

    # Step 3: Detect ONLY hallucinated additions & distorted/missing source objects.
    height, width = candidate_labels.shape
    rollback_core = np.zeros((height, width), dtype=np.uint8)
    tol_kernel = np.ones((2 * tolerance_px + 1,) * 2, np.uint8)

    # 3a. Hallucinated additions: objects or fences/walls/guardrails in Klein absent in source.
    hallucinated_components = 0
    structure_edges = None
    if surface_wall_check:
        # Long novel edges only (short texture fragments dropped everywhere): evidence of a new structure.
        structure_edges = _edge_hallucination_mask(
            source, candidate, texture_mask=np.ones(source.shape[:2], dtype=bool),
        )
    for watch_name in sorted(HALLUCINATION_WATCH_NAMES):
        watch_ids = [k for k, v in names.items() if v == watch_name]
        if not watch_ids:
            continue
        src_present = np.isin(source_labels, watch_ids)
        # Vehicles may shift class slightly (car<->truck/bus), so allow any vehicle in source.
        if watch_name in {"car", "truck", "bus"}:
            veh_ids = [k for k, v in names.items() if v in {"car", "truck", "bus"}]
            src_allowed = cv2.dilate(np.isin(source_labels, veh_ids).astype(np.uint8), tol_kernel).astype(bool)
        else:
            src_allowed = cv2.dilate(src_present.astype(np.uint8), tol_kernel).astype(bool)

        cand_mask = np.isin(candidate_labels, watch_ids).astype(np.uint8)
        count, comps, stats, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 12:
                continue
            region = comps == idx
            out_frac = float(np.mean(~src_allowed[region]))
            if out_frac > outside_fraction:
                # A large textured surface (grass bank, hedge) that SegFormer calls "wall"/"fence" is not a new
                # object: require long new edges inside before rolling back these two ambiguous classes.
                if (structure_edges is not None and watch_name in {"wall", "fence"}
                        and float(np.mean(structure_edges[region])) < 0.15):
                    continue
                rollback_core[region] = 1
                hallucinated_components += 1

    # 3b. Missing / heavily distorted source objects: restore from geometry-exact fallback.
    missing_components = 0
    veh_ids = [k for k, v in names.items() if v in {"car", "truck", "bus", "person", "rider", "motorcycle", "bicycle"}]
    cand_veh_dil = cv2.dilate(np.isin(candidate_labels, veh_ids).astype(np.uint8), tol_kernel).astype(bool)
    src_veh = np.isin(source_labels, veh_ids).astype(np.uint8)
    count, comps, stats, _ = cv2.connectedComponentsWithStats(src_veh, connectivity=8)
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 16:
            continue
        region = comps == idx
        coverage = float(np.mean(cand_veh_dil[region]))
        if coverage < missing_coverage:
            rollback_core[region] = 1
            missing_components += 1

    # 3b'. Partially erased clusters: overlapping source cars merge into one SegFormer component, so a car
    # that Klein erased behind/next to a surviving car escapes the per-component coverage test. Look at the
    # uncovered source-vehicle pixels themselves (slivers from small misalignment removed by an opening).
    uncovered = (src_veh.astype(bool) & ~cand_veh_dil).astype(np.uint8)
    uncovered = cv2.morphologyEx(uncovered, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    src_veh_near = cv2.dilate(src_veh, np.ones((5, 5), np.uint8)).astype(bool)
    count, comps, stats, _ = cv2.connectedComponentsWithStats(uncovered, connectivity=8)
    for idx in range(1, count):
        if int(stats[idx, cv2.CC_STAT_AREA]) < missing_min_area:
            continue
        piece = (comps == idx).astype(np.uint8)
        # Restore the whole source car around the erased piece (its covered half would otherwise stay Klein
        # and the car ends up half-ghosted): source-vehicle pixels inside the piece's box grown by half its size.
        x, y, w, h = (int(v) for v in stats[idx, :4])
        pad = max(4, max(w, h) // 2)
        box = np.zeros_like(uncovered, dtype=bool)
        box[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = True
        grown = (cv2.dilate(piece, np.ones((9, 9), np.uint8)).astype(bool) | box) & src_veh_near
        if not np.any(rollback_core[grown] == 0):
            continue  # already restored above
        rollback_core[grown | piece.astype(bool)] = 1
        missing_components += 1

    # 3c. Edge-Difference Hallucination Gate on non-vegetation background (catches unlabelled guardrails/signs).
    edge_blocked_pixels = 0
    if edge_gate:
        texture_mask = None
        if texture_classes:
            texture_ids = [k for k, v in names.items() if v in set(texture_classes)]
            texture_mask = np.isin(source_labels, texture_ids)
        edge_hall = _edge_hallucination_mask(source, candidate, texture_mask=texture_mask)
        # Ignore dense foliage texture where Klein naturally adds realistic leaf detail.
        foliage_ids = [k for k, v in names.items() if v == "vegetation"]
        non_foliage = ~np.isin(source_labels, foliage_ids)
        edge_hall = edge_hall & non_foliage
        if canopy_band_px > 0:
            # Klein redraws tree crowns with a slightly different silhouette and finer leaf edges. Rolling
            # back the tree/sky border pastes the CGI silhouette over Klein's and leaves a ghostly pale
            # outline, while no object lives there (signs/poles in the sky are still caught semantically).
            # Also covers distant trees that SegFormer mislabels as "building" on the CGI frame.
            near_src_foliage = cv2.dilate(
                (~non_foliage).astype(np.uint8), np.ones((2 * canopy_band_px + 1,) * 2, np.uint8),
            ).astype(bool)
            sky_ids = [k for k, v in names.items() if v == "sky"]
            building_ids = [k for k, v in names.items() if v == "building"]
            canopy_border = near_src_foliage & (
                np.isin(source_labels, sky_ids)
                | (np.isin(source_labels, building_ids) & np.isin(candidate_labels, foliage_ids))
            )
            edge_hall = edge_hall & ~canopy_border
        if road_markings_only:
            # On asphalt Klein adds realistic texture, cracks and tree shadows (long edges, no objects). Objects
            # on the road are already caught semantically, so on road the edge gate only guards lane markings.
            road_ids = [k for k, v in names.items() if v in {"road", "sidewalk"}]
            on_road = np.isin(source_labels, road_ids)
            edge_hall = (edge_hall & ~on_road) | (_marking_change_mask(source, candidate) & on_road)
        edge_blocked_pixels = int(np.count_nonzero(edge_hall))
        rollback_core = np.maximum(rollback_core, edge_hall.astype(np.uint8))

    # Dilate rollback core slightly and build smooth Klein retention mask (1 = keep Klein, 0 = rollback).
    if np.any(rollback_core > 0):
        rollback_dil = cv2.dilate(rollback_core, np.ones((9, 9), np.uint8)).astype(np.float32)
        rollback_weight = np.maximum(
            rollback_core.astype(np.float32),
            cv2.GaussianBlur(rollback_dil, (0, 0), sigmaX=4.0, sigmaY=4.0),
        )
        rollback_weight = np.clip(rollback_weight, 0.0, 1.0)
    else:
        rollback_weight = np.zeros((height, width), dtype=np.float32)

    klein_weight = 1.0 - rollback_weight

    # Step 3d: Match the fallback's local tone to the trusted Klein surroundings so rollbacks don't read as patches.
    if smooth_colour and np.any(rollback_weight > 0):
        fallback_base = match_rollback_colour(
            fallback_base, klein_cal, rollback_weight,
            source_labels=source_labels, candidate_labels=candidate_labels,
        )

    # Step 4: Multi-band Laplacian Pyramid Blending (keeps calibrated Klein everywhere except rolled-back errors).
    result = laplacian_pyramid_blend(fallback_base, klein_cal, klein_weight, levels=4)
    if np.any(rollback_core > 0):
        # Guarantee zero hallucination bleed inside hard rollback cores.
        core_bool = rollback_core > 0
        result[core_bool] = fallback_base[core_bool]

    # Step 5: Edge-aware chroma smoothing removes colour speckle/seam fringes; luminance texture untouched.
    if smooth_colour and chroma_radius > 0:
        result = smooth_chroma(result, radius=chroma_radius)

    # Step 6 (optional): pixel-exact Klein wherever nothing was rolled back, so blending and smoothing only
    # touch the repaired holes and their thin transition band; everything else is the untouched Klein photo.
    if klein_exact:
        keep = klein_weight >= 0.999
        result[keep] = klein_cal[keep]

    if apply_isp:
        result = apply_dashcam_isp(
            result,
            s_curve_strength=0.08,
            blur_sigma=0.0,
            noise_std=1.2,
            vignette_strength=0.04,
            jpeg_quality=92,
            seed=isp_seed,
        )

    audit = {
        "mode": "klein_first_selective_rollback",
        "neutralize_color": neutralize_color,
        "smooth_colour": smooth_colour,
        "klein_exact": klein_exact,
        "klein_retained_fraction": round(float(np.mean(klein_weight)), 4),
        "rollback_fraction": round(float(np.mean(rollback_weight)), 4),
        "hallucinated_components_removed": hallucinated_components,
        "missing_source_objects_restored": missing_components,
        "edge_blocked_pixels": edge_blocked_pixels,
        "blending": "laplacian_pyramid_4lvl",
        "low_freq_filter": "guided_filter",
        "dashcam_isp_enabled": apply_isp,
        "colour_groups": colour_audit["groups"],
        "mask_kind": "Klein-First selective rollback (SegFormer diff + Edge Gate; bright=Klein kept, dark=rolled back)",
    }
    return result, klein_weight, audit


def checker_provenance(root):
    import hashlib
    import json
    folder = root / "weights/segformer_b0_cityscapes"
    provenance = json.loads((folder / "download_provenance.json").read_text())
    for filename, expected in provenance["sha256"].items():
        with (folder / filename).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError("SegFormer model checksum mismatch")
    return provenance


def protect_batch(root, originals, candidates, *, mode: str = "conservative", with_vivid: bool = False):
    """Run SegFormer once per pair and compose the protected output.

    With ``mode="harmonized"`` and ``with_vivid=True`` each result gains a 4th item: the same Klein-First
    composition keeping Klein's own colours (no dashcam neutralisation; identical rollback mask).
    """
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    if mode not in ("conservative", "harmonized"):
        raise ValueError(f"Unsupported protection mode: {mode!r}")

    torch.set_num_threads(4)
    folder = root / "weights/segformer_b0_cityscapes"
    provenance = checker_provenance(root)
    processor = SegformerImageProcessor.from_pretrained(folder, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(folder, local_files_only=True).eval()
    results = []
    for original, candidate in zip(originals, candidates, strict=True):
        if original.size != candidate.size:
            raise ValueError("Candidate must match source coordinates")
        labels = []
        scale = 1024 / max(original.size)
        size = {"height": max(32, round(original.height * scale / 32) * 32),
                "width": max(32, round(original.width * scale / 32) * 32)}
        for picture in (original, candidate):
            with torch.inference_mode():
                outputs = model(**processor(images=picture, size=size, return_tensors="pt"))
                labels.append(processor.post_process_semantic_segmentation(
                    outputs, target_sizes=[(original.height, original.width)])[0].numpy())
        vivid = None
        if mode == "harmonized":
            result, weight, audit = compose_harmonized_hybrid(
                np.asarray(original), np.asarray(candidate), *labels, model.config.id2label,
            )
            if with_vivid:
                vivid, _, _ = compose_harmonized_hybrid(
                    np.asarray(original), np.asarray(candidate), *labels, model.config.id2label, **VIVID_KWARGS,
                )
        else:
            result, weight, audit = compose_protected(
                np.asarray(original), np.asarray(candidate), *labels, model.config.id2label,
            )
        audit["checker"] = provenance
        item = (Image.fromarray(result), Image.fromarray(np.rint(weight * 255).astype(np.uint8)), audit)
        if with_vivid and mode == "harmonized":
            item = (*item, Image.fromarray(vivid))
        results.append(item)
    return results
