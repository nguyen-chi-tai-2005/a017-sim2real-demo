"""Unit tests for Soft-Window FDA, Dashcam ISP, and Harmonized Klein Protection."""
from __future__ import annotations

import numpy as np

from src.style_transfer.dashcam_isp import apply_dashcam_isp, soft_fda_np
from src.style_transfer.klein_protection import (
    compose_harmonized_hybrid,
    frequency_harmonize,
    guided_filter_gray,
    laplacian_pyramid_blend,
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
    # Hallucinated traffic sign region and source car region must have zero Klein texture weight.
    assert float(weight[10:26, 20:36].max()) == 0.0
    assert float(weight[60:85, 50:90].max()) == 0.0
    assert audit["mode"] == "harmonized_hybrid"
    assert audit["edge_gate_enabled"] is True
