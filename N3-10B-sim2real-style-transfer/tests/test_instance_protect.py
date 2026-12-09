import json

import numpy as np
import pytest
from PIL import Image

from src.style_transfer.diffusion_controlnet import load_protection_annotations
from src.style_transfer.instance_protect import (
    blend_background_only,
    blend_small_instances,
    build_protection_mask,
)
from src.style_transfer.protection_ablation import run_ablation


def ann(box, cid=2):
    return {"bbox": box, "category_id": cid}


def test_background_only_preserves_large_and_small_fda_boxes_exactly():
    fda = np.full((100, 100, 3), 200, np.uint8)
    generated = np.full_like(fda, 20)
    annotations = [ann([10, 10, 50, 50]), ann([70, 70, 4, 4])]
    audit = {}
    output = blend_background_only(fda, generated, annotations, stats=audit)
    np.testing.assert_array_equal(output[10:60, 10:60], fda[10:60, 10:60])
    np.testing.assert_array_equal(output[70:74, 70:74], fda[70:74, 70:74])
    np.testing.assert_array_equal(output[:5], generated[:5])
    assert audit["protected_boxes"] == 2 and audit["scope"] == "all"
    np.testing.assert_array_equal(
        blend_background_only(fda, generated, annotations[::-1] + [annotations[0]]), output
    )
    np.testing.assert_array_equal(blend_background_only(fda, generated, []), generated)


def test_tiny_core_is_not_diluted_and_support_is_bounded():
    mask, audit = build_protection_mask((32, 32), [ann([12, 12, 4, 4])])
    np.testing.assert_allclose(mask[12:16, 12:16], 0.65)
    assert mask.min() == 0 and mask.max() <= 0.65
    assert np.count_nonzero(mask[:11]) == 0
    assert audit["protected_boxes"] == 1
    old, _ = build_protection_mask((32, 32), [ann([12, 12, 4, 4])], method="gaussian")
    assert old.max() < 0.30


def test_overlap_order_duplicates_clipping_and_outside():
    anns = [ann([-2, -2, 8, 8]), ann([3, 3, 4, 4]), ann([40, 40, 4, 4])]
    mask, audit = build_protection_mask((16, 16), anns)
    reverse, _ = build_protection_mask((16, 16), list(reversed(anns)) + [anns[0]])
    np.testing.assert_array_equal(mask, reverse)
    assert audit["clipped_boxes"] == 1 and audit["outside_boxes"] == 1
    assert audit["protected_boxes"] == 2


@pytest.mark.parametrize("alpha", [0, 0.35, 1])
def test_blend_bound_error_and_identity(alpha):
    raw = np.full((20, 20, 3), 200, np.uint8)
    gen = np.full_like(raw, 20)
    box = ann([8, 8, 4, 4])
    mask, _ = build_protection_mask(raw.shape, [box], small_instance_alpha=alpha)
    result = blend_small_instances(raw, gen, [box], small_instance_alpha=alpha)
    expected = gen.astype(float) + mask[..., None] * (raw.astype(float) - gen)
    assert np.max(np.abs(result.astype(float) - expected)) <= 0.5001
    np.testing.assert_array_equal(result[mask == 0], gen[mask == 0])
    assert raw.min() == 200 and gen.max() == 20
    np.testing.assert_array_equal(blend_small_instances(raw, gen, []), gen)


@pytest.mark.parametrize("bbox", [[1, 1, -2, 4], [0, 0, float("nan"), 4], [1, 2, 3]])
def test_invalid_bbox_fails(bbox):
    with pytest.raises(ValueError):
        build_protection_mask((20, 20), [ann(bbox)])


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan")])
def test_invalid_alpha_fails(alpha):
    with pytest.raises(ValueError):
        build_protection_mask((20, 20), [], small_instance_alpha=alpha)


def test_no_resize_and_canonical_categories():
    with pytest.raises(ValueError, match="shapes"):
        blend_small_instances(np.zeros((10, 10, 3), np.uint8), np.zeros((5, 5, 3), np.uint8), [])
    with pytest.raises(ValueError, match="canonical"):
        build_protection_mask((20, 20), [ann([0, 0, 4, 4], 10)])
    # Medium cars are outside the promised small-car protection scope.
    mask, _ = build_protection_mask((100, 100), [ann([0, 0, 40, 40], 2)])
    assert not mask.any()
    mask, _ = build_protection_mask((100, 100), [ann([0, 0, 40, 40], 0)])
    assert mask.any()


def test_gt_resolution_distinguishes_empty_missing_ambiguous_and_size(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (20, 20)).save(p)
    gt = {
        "images": [{"id": 0, "file_name": "images/a.png", "width": 20, "height": 20}],
        "annotations": [],
        "categories": [],
    }
    g = tmp_path / "gt.json"
    g.write_text(json.dumps(gt))
    anns, ids, _ = load_protection_annotations(g, [("a.png", p)])
    assert anns == {"a.png": []} and ids == {"a.png": 0}
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        load_protection_annotations(g, [("missing.png", tmp_path / "missing.png")])
    gt["images"].append({"id": 1, "file_name": "other/a.png", "width": 20, "height": 20})
    g.write_text(json.dumps(gt))
    with pytest.raises(ValueError, match="ambiguous"):
        load_protection_annotations(g, [("a.png", p)])
    gt["images"] = [gt["images"][0]]
    gt["images"][0]["width"] = 30
    g.write_text(json.dumps(gt))
    with pytest.raises(ValueError, match="dimensions"):
        load_protection_annotations(g, [("a.png", p)])


def test_lossless_ablation_and_manifest_preserve_image_zero_id(tmp_path):
    sim = tmp_path / "sim"
    sim.mkdir()
    raw = np.full((20, 20, 3), 200, np.uint8)
    gen = np.full_like(raw, 20)
    Image.fromarray(raw).save(sim / "a.png")
    cache = tmp_path / "generated.png"
    Image.fromarray(gen).save(cache)
    gt = {
        "images": [{"id": 0, "file_name": "images/a.png", "width": 20, "height": 20}],
        "categories": [{"id": 3, "name": "car"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 0,
                "category_id": 3,
                "bbox": [8, 8, 4, 4],
                "area": 16,
                "iscrowd": 0,
            }
        ],
    }
    g = tmp_path / "gt.json"
    g.write_text(json.dumps(gt))
    meta = tmp_path / "run.json"
    meta.write_text(json.dumps({"images": [{"file_name": "a.png", "unprotected_png": str(cache)}]}))
    out = tmp_path / "results"
    report = run_ablation(str(sim), str(g), str(meta), str(out))
    np.testing.assert_array_equal(np.asarray(Image.open(out / "off/a.png")), gen)
    protected = np.asarray(Image.open(out / "smoothstep/a.png"))
    np.testing.assert_array_equal(protected[8:12, 8:12], 137)
    assert report["variants"]["smoothstep"][0]["image_id"] == 0
    manifest = json.loads((out / "smoothstep/output_manifest.json").read_text())
    assert manifest[0]["source_file_name"] == "a.png"
    with pytest.raises(ValueError, match="empty output"):
        run_ablation(str(sim), str(g), str(meta), str(out))
