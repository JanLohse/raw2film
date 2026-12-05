"""Tests for image processing effects."""

import numpy as np
import pytest

from raw2film.effects import crop_image
from raw2film.raw_conversion import crop_rotate_zoom


@pytest.mark.component
def test_crop_pan_and_tilt_stay_within_image_bounds():
    """Extreme pan and tilt select valid edges without changing crop dimensions."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)
    image = np.repeat(image, 3, axis=2)

    center = crop_image(image, zoom=2, aspect=1)
    upper_left = crop_image(image, zoom=2, aspect=1, pan=-1, tilt=-1)
    lower_right = crop_image(image, zoom=2, aspect=1, pan=1, tilt=1)

    assert center.shape == upper_left.shape == lower_right.shape == (10, 10, 3)
    assert upper_left[0, 0, 0] == image[0, 0, 0]
    assert lower_right[-1, -1, 0] == image[-1, -1, 0]
    assert np.array_equal(crop_image(image, zoom=2, aspect=1, pan=0, tilt=0), center)


@pytest.mark.component
def test_crop_pan_uses_aspect_crop_margins_without_zoom():
    """Pan can use margins created by the aspect crop even at 1x zoom."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)
    image = np.repeat(image, 3, axis=2)

    centered = crop_image(image, zoom=1, aspect=1)
    left = crop_image(image, zoom=1, aspect=1, pan=-1)
    right = crop_image(image, zoom=1, aspect=1, pan=1)

    assert centered.shape == left.shape == right.shape == (20, 20, 3)
    assert left[0, 0, 0] == image[0, 0, 0]
    assert right[-1, -1, 0] == image[-1, -1, 0]
    assert not np.array_equal(left, right)


@pytest.mark.component
def test_crop_rotate_zoom_tilt_uses_source_margins_without_zoom():
    """Tilt can shift a wide frame crop vertically at 1x zoom."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)
    image = np.repeat(image, 3, axis=2)

    top = crop_rotate_zoom(image, frame_width=1.85, frame_height=1, tilt=-1)
    bottom = crop_rotate_zoom(image, frame_width=1.85, frame_height=1, tilt=1)

    assert top.shape == bottom.shape
    assert top[0, 0, 0] == image[0, 0, 0]
    assert bottom[-1, 0, 0] == image[-1, 0, 0]
    assert not np.array_equal(top, bottom)
