"""Conservative and harmonized-hybrid post-generation composition for Klein edits.

Modes:
- ``conservative`` (legacy default): only agreeing vegetation/sky interiors receive
  generated pixels; all other regions stay exact raw source pixels.
- ``harmonized`` (upgraded Tier 1 + Tier 2, 100% training-free math):
    1. Per-material CIE Lab colour transfer from Klein onto source (0 spatial copy).
    2. Edge-aware Guided-Filter frequency separation (Klein lighting + Sim edges,
       with luminance-edge lock around foreground objects).
    3. SegFormer + Edge-Difference Anti-Hallucination Gate + Multi-band Laplacian
       Pyramid Blending for seamless clean background textures.
    4. Mid-frequency road asphalt texture injection (excluding lane markings & objects).
    5. Optional lightweight Dashcam ISP.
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

HARMONIZED_BG_GROUPS = ("vegetation", "sky", "terrain", "building")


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
    """Edge-preserving Guided Filter (He et al., 2013) on 2D float32 arrays.

    ``guide`` should be normalized to [0, 1]; ``src`` can be any float32 scale.
    Prevents low-frequency lighting from bleeding across object/sky silhouettes.
    """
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
    """Multi-band Laplacian Pyramid Blending for seamless foreground/background transitions."""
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


def _inject_road_asphalt_texture(
    result_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    source_rgb: np.ndarray,
    semantic: np.ndarray,
    candidate_labels: np.ndarray,
    names: dict[int, str],
    blocked: np.ndarray,
    *,
    strength: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Transfer mid-frequency asphalt grain from Klein to clean road interior only.

    Excludes bright road markings (lane lines) and blocked object/hallucination regions.
    """
    if strength <= 0.0:
        return result_rgb, 0
    road_colors, road_names = GROUPS["road"]
    road_ids = [key for key, name in names.items() if name in road_names]
    road_clean = (
        palette_mask(semantic, road_colors)
        & np.isin(candidate_labels, road_ids)
        & (blocked == 0)
    )
    if not np.any(road_clean):
        return result_rgb, 0

    src_l = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    src_l_smooth = cv2.GaussianBlur(src_l, (0, 0), sigmaX=5.0, sigmaY=5.0)
    # Bright local ridges on road are lane markings; exclude them with a small margin.
    lane_markings = ((src_l - src_l_smooth) > 12.0).astype(np.uint8)
    lane_markings = cv2.dilate(lane_markings, np.ones((5, 5), np.uint8)).astype(bool)
    road_allowed = (road_clean & (~lane_markings)).astype(np.uint8)
    if not np.any(road_allowed):
        return result_rgb, 0

    dist = cv2.distanceTransform(np.pad(road_allowed, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    road_weight = np.clip((dist - 2.0) / 10.0, 0.0, 1.0) * float(strength)
    road_weight = cv2.GaussianBlur(road_weight, (0, 0), sigmaX=2.0, sigmaY=2.0)
    road_weight[road_allowed == 0] = 0.0

    cand_l = cv2.cvtColor(candidate_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    cand_detail = np.clip(cand_l - cv2.GaussianBlur(cand_l, (0, 0), sigmaX=4.0, sigmaY=4.0), -14.0, 14.0)

    out_lab = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab[..., 0] = np.clip(out_lab[..., 0] + road_weight * cand_detail, 0.0, 255.0)
    out_rgb = cv2.cvtColor(np.rint(out_lab).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_rgb, int(np.count_nonzero(road_weight > 0.01))


def frequency_harmonize(
    base_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    *,
    shade_strength: float = 0.35,
    radius: int = 16,
    eps: float = 0.02,
    max_delta_l: float = 20.0,
    max_delta_ab: float = 12.0,
    object_mask: np.ndarray | None = None,
    source_rgb: np.ndarray | None = None,
    object_luma_strength: float = 0.05,
) -> np.ndarray:
    """Edge-aware low-frequency illumination/colour transfer guided by source structure.

    Uses Guided Filtering instead of Gaussian blur so sky/road lighting never bleeds
    across vehicle silhouettes. When ``object_mask`` and ``source_rgb`` are provided,
    luminance contrast inside foreground objects stays anchored to ``source_rgb``.
    """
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
        obj_delta_l = np.clip(low_ref[..., 0] - low_src_l, -10.0, 10.0)
        obj_l = src_lab[..., 0] + object_luma_strength * obj_delta_l
        mask_f = np.clip(object_mask.astype(np.float32), 0.0, 1.0)
        out_lab[..., 0] = (1.0 - mask_f) * out_lab[..., 0] + mask_f * obj_l

    out_lab = np.rint(np.clip(out_lab, 0.0, 255.0)).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def _edge_hallucination_mask(
    source_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    *,
    excess_threshold: float = 0.12,
    window: int = 15,
) -> np.ndarray:
    """Flag compact regions where Klein injects strong new edges absent in source."""
    src_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    cand_gray = cv2.cvtColor(candidate_rgb, cv2.COLOR_RGB2GRAY)
    src_edges = (cv2.Canny(src_gray, 70, 160) > 0).astype(np.float32)
    cand_edges = (cv2.Canny(cand_gray, 70, 160) > 0).astype(np.float32)

    src_near = cv2.dilate(src_edges, np.ones((5, 5), np.uint8))
    novel_edges = np.clip(cand_edges - src_near, 0.0, 1.0)
    k = max(3, window | 1)
    novel_density = cv2.boxFilter(novel_edges, ddepth=-1, ksize=(k, k), normalize=True)
    flagged = (novel_density >= excess_threshold).astype(np.uint8)
    if np.any(flagged):
        flagged = cv2.dilate(flagged, np.ones((9, 9), np.uint8))
    return flagged.astype(bool)


def compose_harmonized_hybrid(
    source: np.ndarray,
    candidate: np.ndarray,
    source_labels: np.ndarray,
    candidate_labels: np.ndarray,
    id2label: dict,
    *,
    colour_strength: float = 0.60,
    shade_strength: float = 0.35,
    bg_amount: float = 0.70,
    road_texture_strength: float = 0.35,
    margin: int = 14,
    edge_gate: bool = True,
    apply_isp: bool = False,
    isp_seed: int = 42,
):
    """Structure-locked Tier 1 + Tier 2 hybrid composition for Klein edits.

    1. Grades the entire source image using Klein's per-material Lab distributions.
    2. Injects edge-aware Guided-Filter Klein lighting with object luminance-edge lock.
    3. Composites clean Klein background textures via Multi-band Laplacian Pyramid
       Blending, gated by SegFormer agreement + Edge-Difference hallucination rejection.
    4. Injects mid-frequency asphalt grain into clean road interior (preserving lane lines).
    5. Optionally applies lightweight Dashcam ISP.
    """
    names = {int(key): value for key, value in id2label.items()}
    if source_labels.shape != source.shape[:2] or candidate_labels.shape != source.shape[:2]:
        raise ValueError("Label dimensions must match the source")
    if set(np.unique(source_labels)) - names.keys():
        raise ValueError("Unknown source semantic class")
    semantic = _build_source_semantic(source, source_labels, names)
    validate(source, candidate, semantic, candidate_labels, names)

    # Step 1: Self-referenced per-material Lab grading (zero spatial pixel copying).
    graded_base, colour_audit = colour_transfer(
        source, candidate, semantic, candidate_labels, names, strength=colour_strength,
    )

    # Step 2: Edge-aware Guided-Filter shading transfer with object luminance-edge lock.
    obj_raw = palette_mask(semantic, VEHICLE_COLORS + ROADSIDE_COLORS).astype(np.uint8)
    obj_soft = cv2.GaussianBlur(
        cv2.dilate(obj_raw, np.ones((17, 17), np.uint8)).astype(np.float32),
        (0, 0),
        sigmaX=4.0,
        sigmaY=4.0,
    )
    harmonized_base = frequency_harmonize(
        graded_base,
        candidate,
        shade_strength=shade_strength,
        object_mask=obj_soft,
        source_rgb=source,
        object_luma_strength=0.05,
    )

    # Step 3: Anti-hallucination background gating (SegFormer + Edge-Difference gate).
    height, width = candidate_labels.shape
    blocked = palette_mask(semantic, VEHICLE_COLORS + ROADSIDE_COLORS).astype(np.uint8)
    blocked = cv2.dilate(blocked, np.ones((2 * margin + 1,) * 2, np.uint8))

    detected_obj = np.isin(
        candidate_labels, [key for key, name in names.items() if name in OBJECT_NAMES],
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(detected_obj.astype(np.uint8), connectivity=8)
    for x, y, w, h, area in stats[1:]:
        if area >= 4:
            blocked[
                max(0, y - margin):min(height, y + h + margin),
                max(0, x - margin):min(width, x + w + margin),
            ] = 1

    edge_blocked_pixels = 0
    if edge_gate:
        edge_hallucinations = _edge_hallucination_mask(source, candidate)
        edge_blocked_pixels = int(np.count_nonzero(edge_hallucinations))
        blocked = np.maximum(blocked, edge_hallucinations.astype(np.uint8))

    weight = np.zeros((height, width), dtype=np.float32)
    for group in HARMONIZED_BG_GROUPS:
        colors, ref_names = GROUPS[group]
        allowed = (
            palette_mask(semantic, colors)
            & np.isin(candidate_labels, [key for key, name in names.items() if name in ref_names])
            & (blocked == 0)
        ).astype(np.uint8)
        if not np.any(allowed):
            continue
        distance = cv2.distanceTransform(np.pad(allowed, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        group_cap = bg_amount if group in ("vegetation", "sky") else bg_amount * 0.75
        weight = np.maximum(weight, np.clip((distance - 4.0) / 18.0, 0.0, 1.0) * group_cap)

    if np.any(weight > 0):
        weight = cv2.GaussianBlur(weight, (0, 0), sigmaX=2.5, sigmaY=2.5)
        weight[blocked > 0] = 0.0

    # Multi-band Laplacian Pyramid Blending eliminates linear-blend seams.
    result = laplacian_pyramid_blend(harmonized_base, candidate, weight, levels=4)
    # Keep blocked foreground strictly equal to harmonized_base (zero pyramid bleed).
    if np.any(blocked > 0):
        result[blocked > 0] = harmonized_base[blocked > 0]

    # Step 4: Mid-frequency asphalt grain on clean road interior (preserving lane markings).
    result, road_tex_pixels = _inject_road_asphalt_texture(
        result, candidate, source, semantic, candidate_labels, names, blocked,
        strength=road_texture_strength,
    )

    # Step 5: Optional unified Dashcam ISP (zero-blur to keep tight IoU box edges).
    if apply_isp:
        result = apply_dashcam_isp(
            result,
            s_curve_strength=0.10,
            blur_sigma=0.0,
            noise_std=1.2,
            vignette_strength=0.04,
            jpeg_quality=92,
            seed=isp_seed,
        )

    audit = {
        "mode": "harmonized_hybrid",
        "colour_strength": colour_strength,
        "shade_strength": shade_strength,
        "bg_amount": bg_amount,
        "road_texture_strength": road_texture_strength,
        "road_texture_pixels": road_tex_pixels,
        "blending": "laplacian_pyramid_4lvl",
        "low_freq_filter": "guided_filter",
        "object_margin_px": margin,
        "edge_gate_enabled": edge_gate,
        "edge_blocked_pixels": edge_blocked_pixels,
        "dashcam_isp_enabled": apply_isp,
        "allowed_reference_regions": list(HARMONIZED_BG_GROUPS),
        "bg_texture_pixels": int(np.count_nonzero(weight)),
        "max_reference_weight": float(weight.max()),
        "colour_groups": colour_audit["groups"],
        "mask_kind": "SegFormer agreement + Edge-Difference hallucination gate",
    }
    return result, weight, audit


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


def protect_batch(root, originals, candidates, *, mode: str = "conservative"):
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
        if mode == "harmonized":
            result, weight, audit = compose_harmonized_hybrid(
                np.asarray(original), np.asarray(candidate), *labels, model.config.id2label,
            )
        else:
            result, weight, audit = compose_protected(
                np.asarray(original), np.asarray(candidate), *labels, model.config.id2label,
            )
        audit["checker"] = provenance
        results.append((Image.fromarray(result), Image.fromarray(np.rint(weight * 255).astype(np.uint8)), audit))
    return results
