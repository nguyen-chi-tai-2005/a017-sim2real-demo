"""Unit tests for Soft-Window FDA, Dashcam ISP, and Harmonized Klein Protection."""
from __future__ import annotations

import numpy as np

from src.style_transfer.dashcam_isp import apply_dashcam_isp, soft_fda_np
import cv2

from src.style_transfer.klein_protection import (
    _edge_hallucination_mask,
    compose_harmonized_hybrid,
    frequency_harmonize,
    guided_filter_gray,
    laplacian_pyramid_blend,
    match_rollback_colour,
    neutralize_dashcam_color,
    smooth_chroma,
)


def _dummy_id2label() -> dict[int, str]:
    return {
        0: "road",
        1: "sidewalk",
        2: "building",
        3: "wall",
        4: "fence",
        5: "pole",
        6: "traffic light",
        7: "traffic sign",
        8: "vegetation",
        9: "terrain",
        10: "sky",
        11: "person",
        12: "rider",
        13: "car",
        14: "truck",
        15: "bus",
        16: "train",
        17: "motorcycle",
        18: "bicycle",
    }


def test_soft_fda_preserves_shape_dtype_and_beta_zero_identity() -> None:
    rng = np.random.default_rng(0)
    src = rng.integers(20, 235, size=(64, 96, 3), dtype=np.uint8)
    trg = rng.integers(20, 235, size=(48, 80, 3), dtype=np.uint8)

    same = soft_fda_np(src, trg, beta=0.0)
    assert np.array_equal(same, src)

    for window in ("gaussian", "cosine"):
        out = soft_fda_np(src, trg, beta=0.02, window=window, lab_mode=True)
        assert out.shape == src.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, src)


def test_dashcam_isp_is_deterministic_and_noop_when_disabled() -> None:
    rng = np.random.default_rng(1)
    img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)

    noop = apply_dashcam_isp(
        img, s_curve_strength=0.0, blur_sigma=0.0, noise_std=0.0, vignette_strength=0.0, jpeg_quality=0,
    )
    assert np.array_equal(noop, img)

    a = apply_dashcam_isp(img, seed=42)
    b = apply_dashcam_isp(img, seed=42)
    assert np.array_equal(a, b)
    assert a.shape == img.shape and a.dtype == np.uint8


def test_frequency_harmonize_shifts_low_freq_and_bounds_delta() -> None:
    base = np.full((64, 64, 3), 100, dtype=np.uint8)
    ref = np.full((64, 64, 3), 200, dtype=np.uint8)
    out = frequency_harmonize(base, ref, shade_strength=0.5, radius=6, max_delta_l=20.0)
    assert out.shape == base.shape and out.dtype == np.uint8
    assert float(out.mean()) > float(base.mean())
    assert float(out.mean()) < float(ref.mean())


def test_guided_filter_and_laplacian_blend_shapes_and_bounds() -> None:
    guide = np.zeros((64, 64), dtype=np.float32)
    guide[:, 32:] = 1.0
    src = guide * 100.0
    filtered = guided_filter_gray(guide, src, radius=4, eps=0.01)
    assert filtered.shape == src.shape
    # Edge-preserving: left stays near 0, right stays near 100.
    assert float(filtered[:, :24].mean()) < 5.0
    assert float(filtered[:, 40:].mean()) > 95.0

    a = np.full((65, 83, 3), 50, dtype=np.uint8)  # odd dimensions test resize handling
    b = np.full((65, 83, 3), 200, dtype=np.uint8)
    mask = np.zeros((65, 83), dtype=np.float32)
    mask[:, 42:] = 1.0
    blended = laplacian_pyramid_blend(a, b, mask, levels=4)
    assert blended.shape == a.shape and blended.dtype == np.uint8
    assert float(blended[:, :20].mean()) < 70.0
    assert float(blended[:, 60:].mean()) > 180.0


def test_compose_harmonized_hybrid_blocks_hallucinated_objects_in_background() -> None:
    h, w = 96, 128
    source = np.full((h, w, 3), 110, dtype=np.uint8)
    candidate = np.full((h, w, 3), 140, dtype=np.uint8)
    # Inject a bright sharp hallucinated "sign" square in the sky region of candidate.
    candidate[10:26, 20:36] = 250

    source_labels = np.full((h, w), 10, dtype=np.int32)  # sky
    source_labels[50:, :] = 0  # road
    source_labels[60:85, 50:90] = 13  # car

    cand_labels = source_labels.copy()
    cand_labels[10:26, 20:36] = 7  # Klein hallucinated a traffic sign in sky

    result, weight, audit = compose_harmonized_hybrid(
        source, candidate, source_labels, cand_labels, _dummy_id2label(),
        apply_isp=False,
    )
    assert result.shape == source.shape and result.dtype == np.uint8
    # Hallucinated traffic sign region in sky must be rolled back (Klein weight == 0.0).
    assert float(weight[10:26, 20:36].max()) == 0.0
    # Valid sky & matching source/candidate car keep Klein photorealism.
    assert float(weight[65:80, 55:85].mean()) > 0.5
    assert audit["mode"] == "klein_first_selective_rollback"
    assert audit["hallucinated_components_removed"] >= 1


def test_compose_restores_car_erased_from_overlapping_cluster() -> None:
    h, w = 96, 160
    source = np.full((h, w, 3), 100, dtype=np.uint8)
    source[50:80, 30:80] = 40   # big car
    source[45:65, 75:105] = 220  # small white car overlapping the big one (one merged SegFormer blob)
    candidate = np.full((h, w, 3), 120, dtype=np.uint8)
    candidate[50:80, 30:80] = 50  # Klein keeps the big car but erases the white one
    source_labels = np.zeros((h, w), dtype=np.int32)  # road
    source_labels[:30, :] = 10  # sky
    source_labels[50:80, 30:80] = 13
    source_labels[45:65, 75:105] = 13
    cand_labels = np.zeros((h, w), dtype=np.int32)
    cand_labels[:30, :] = 10
    cand_labels[50:80, 30:80] = 13
    result, weight, audit = compose_harmonized_hybrid(source, candidate, source_labels, cand_labels, _dummy_id2label())
    assert audit["missing_source_objects_restored"] >= 1
    assert float(weight[50:62, 88:102].max()) == 0.0  # erased white car rolled back to source geometry
    assert float(result[50:62, 88:102].mean()) > 180.0
    assert float(weight[60:75, 35:60].mean()) > 0.5  # surviving big car stays Klein


def test_klein_exact_keeps_untouched_klein_pixels() -> None:
    h, w = 96, 128
    rng = np.random.default_rng(5)
    source = np.full((h, w, 3), 110, dtype=np.uint8)
    candidate = rng.integers(60, 200, size=(h, w, 3), dtype=np.uint8)
    candidate[10:26, 20:36] = 250
    source_labels = np.full((h, w), 10, dtype=np.int32)
    source_labels[50:, :] = 0
    cand_labels = source_labels.copy()
    cand_labels[10:26, 20:36] = 7  # hallucinated sign
    result, weight, _ = compose_harmonized_hybrid(
        source, candidate, source_labels, cand_labels, _dummy_id2label(),
        neutralize_color=False, klein_exact=True, edge_gate=False,
    )
    keep = weight >= 0.999
    assert keep.mean() > 0.5
    assert np.array_equal(result[keep], candidate[keep])
    assert float(weight[10:26, 20:36].max()) == 0.0


def test_marking_change_ignores_asphalt_grain_but_catches_moved_marking() -> None:
    from src.style_transfer.klein_protection import _marking_change_mask
    h, w = 120, 200
    rng = np.random.default_rng(7)
    source = np.full((h, w, 3), 70, dtype=np.uint8)
    cv2.rectangle(source, (20, 90), (90, 96), (235, 235, 235), -1)  # lane marking
    candidate = source.copy()
    grain = rng.random((h, w)) > 0.985  # bright 1-px asphalt grain/glints added by Klein
    candidate[grain] = 230
    cv2.rectangle(candidate, (120, 40), (190, 46), (235, 235, 235), -1)  # extra marking Klein invented
    changed = _marking_change_mask(source, candidate)
    assert changed[40:47, 125:185].any()
    assert not changed[90:97, 25:85].any()  # unchanged marking kept
    assert changed[60:85, :].mean() < 0.01  # grain alone is never flagged


def test_neutralize_dashcam_color_removes_blue_asphalt_cast() -> None:
    # Strong blue-tinted road (R=60, G=90, B=160)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 60, 90, 160
    labels = np.zeros((32, 32), dtype=np.int32)  # 0 = road
    out = neutralize_dashcam_color(rgb, labels, _dummy_id2label())
    # Blue excess (B - R) must drop substantially while keeping brightness.
    assert (int(out[..., 2].mean()) - int(out[..., 0].mean())) < 40
    edge_aware = neutralize_dashcam_color(rgb, labels, _dummy_id2label(), edge_aware=True)
    assert (int(edge_aware[..., 2].mean()) - int(edge_aware[..., 0].mean())) < 40


def test_match_rollback_colour_takes_surrounding_klein_tone() -> None:
    fallback = np.full((64, 64, 3), (60, 90, 60), dtype=np.uint8)  # dark flat CGI grass
    klein = np.full((64, 64, 3), (120, 170, 110), dtype=np.uint8)  # brighter Klein grass
    klein[24:40, 24:40] = (250, 20, 20)  # hallucinated content inside the hole must not leak
    rollback = np.zeros((64, 64), dtype=np.float32)
    rollback[20:44, 20:44] = 1.0
    out = match_rollback_colour(fallback, klein, rollback)
    hole = out[28:36, 28:36].reshape(-1, 3).astype(int).mean(axis=0)
    assert np.all(np.abs(hole - np.array([120, 170, 110])) < 12)


def test_smooth_chroma_keeps_luminance() -> None:
    rng = np.random.default_rng(2)
    img = rng.integers(40, 220, size=(48, 48, 3), dtype=np.uint8)
    out = smooth_chroma(img, radius=3)
    l_in = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(int)
    l_out = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0].astype(int)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert float(np.abs(l_in - l_out).mean()) < 6.0


def test_edge_gate_texture_filter_ignores_grass_but_keeps_long_structures() -> None:
    h, w = 96, 160
    source = np.full((h, w, 3), 90, dtype=np.uint8)
    candidate = source.copy()
    for y in range(6, h - 10, 9):  # dense but disconnected short grass-blade strokes on the left half
        for x in range(6, 66, 6):
            cv2.line(candidate, (x, y), (x + 1, y + 4), (230, 230, 230), 1)
    for y in (40, 46, 52):  # a long hallucinated guardrail on the right half
        cv2.line(candidate, (95, y), (155, y), (240, 240, 240), 2)
    terrain = np.ones((h, w), dtype=bool)
    plain = _edge_hallucination_mask(source, candidate)
    textured = _edge_hallucination_mask(source, candidate, texture_mask=terrain)
    assert plain[:, :70].any()
    assert not textured[20:80, 15:60].any()
    assert textured[40:53, 100:150].any()


def test_seed_policy_prefers_no_lost_box_then_no_new_box_then_low_rollback():
    from src.style_transfer.seed_policy import passes, pick

    scores = {
        31337: {"lost_sim_boxes": 0, "extra_boxes": 1, "rollback_fraction": 0.01},
        2024: {"lost_sim_boxes": 1, "extra_boxes": 0, "rollback_fraction": 0.005},
        7: {"lost_sim_boxes": 0, "extra_boxes": 0, "rollback_fraction": 0.20},
    }
    assert not any(passes(v) for v in scores.values())
    assert pick(scores) == 7  # never lose a SIM box; a new box is worse than a large rollback
    assert passes({"lost_sim_boxes": 0, "extra_boxes": 0, "rollback_fraction": 0.03})
