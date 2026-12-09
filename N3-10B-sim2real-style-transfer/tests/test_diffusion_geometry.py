import numpy as np
import pytest
from PIL import Image

from src.style_transfer.diffusion_controlnet import (
    prepare_diffusion_geometry,
    restore_diffusion_geometry,
)


@pytest.mark.parametrize("shape", [(375, 1242, 3), (8, 8, 3), (1, 1, 3)])
def test_padding_preserves_pixels_coordinates_and_conditions(shape):
    original = np.random.default_rng(42).integers(0, 256, shape, dtype=np.uint8)
    condition = 255 - original
    image, control = prepare_diffusion_geometry(
        Image.fromarray(original), Image.fromarray(condition), "pad"
    )
    h, w = shape[:2]
    assert image.size == control.size == (w + (-w) % 8, h + (-h) % 8)
    np.testing.assert_array_equal(np.asarray(image)[:h, :w], original)
    np.testing.assert_array_equal(np.asarray(control)[:h, :w], condition)
    np.testing.assert_array_equal(
        np.asarray(restore_diffusion_geometry(image, (w, h), "pad")), original
    )
    # Replicated bottom/right edge, no coordinate shift or interpolation.
    np.testing.assert_array_equal(np.asarray(image)[-1, -1], original[-1, -1])


def test_geometry_fails_on_unexpected_pipeline_size_or_condition_mismatch():
    image = Image.new("RGB", (10, 11))
    with pytest.raises(ValueError, match="dimensions"):
        prepare_diffusion_geometry(image, Image.new("RGB", (9, 11)), "pad")
    with pytest.raises(ValueError, match="unexpectedly"):
        restore_diffusion_geometry(image, (10, 11), "pad")
    assert restore_diffusion_geometry(image, (10, 11), "resize").size == (10, 11)
