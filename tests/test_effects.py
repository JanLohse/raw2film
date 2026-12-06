"""Tests for image processing effects."""

import numpy as np
import pytest

from raw2film.effects import crop_image, rotate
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


@pytest.mark.component
def test_crop_rotate_zoom_flip_uses_vertical_frame_aspect():
    """Flip switches the crop to the inverse frame aspect."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)
    image = np.repeat(image, 3, axis=2)

    horizontal = crop_rotate_zoom(image, frame_width=1.85, frame_height=1)
    vertical = crop_rotate_zoom(image, frame_width=1.85, frame_height=1, flip=True)
    rotated_vertical = crop_rotate_zoom(
        image, frame_width=1.85, frame_height=1, rotation=10, flip=True
    )
    quarter_turned = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotate_times=1)

    assert horizontal.shape == (17, 30, 3)
    assert vertical.shape == (20, 11, 3)
    assert rotated_vertical.shape[1] / rotated_vertical.shape[0] == pytest.approx(
        1 / 1.85, abs=0.05
    )
    assert np.all(rotated_vertical > 0)
    assert quarter_turned.shape == (30, 20, 3)


@pytest.mark.component
@pytest.mark.parametrize(
    ("flip", "expected_shape"),
    [(False, (1000, 1500, 3)), (True, (2250, 1500, 3))],
)
def test_slider_quarter_turn_uses_requested_frame_aspect(flip, expected_shape):
    """Slider rotation retains the requested frame aspect after rotating."""
    image = np.ones((1500, 2250, 3), dtype=np.float32)

    rotated = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=90, flip=flip)

    assert rotated.shape == expected_shape
    assert np.all(rotated == 1)


@pytest.mark.component
@pytest.mark.parametrize(
    ("degrees", "expected_quarter_turns"),
    [(90, -1), (-90, 1)],
)
def test_exact_slider_quarter_turn_matches_rotation_direction(degrees, expected_quarter_turns):
    """Exact slider quarter-turns use the same direction as nearby angles."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)

    rotated = rotate(image, degrees)

    assert np.array_equal(rotated, np.rot90(image, k=expected_quarter_turns))


@pytest.mark.component
@pytest.mark.parametrize("direction", [-1, 1])
def test_rotate_button_rotates_the_same_cropped_image(direction):
    """Either rotate button changes only the orientation of the cropped frame."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)
    image = np.repeat(image, 3, axis=2)

    original = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, flip=True)
    rotated = crop_rotate_zoom(
        image, frame_width=1.5, frame_height=1, flip=True, rotate_times=direction
    )

    assert np.array_equal(rotated, np.rot90(original, k=direction))


@pytest.mark.component
@pytest.mark.parametrize(
    ("flip", "quarter_turn_shape"),
    [(False, (1000, 1500, 3)), (True, (2250, 1500, 3))],
)
def test_rotation_near_quarter_turn_matches_quarter_turn_aspect(flip, quarter_turn_shape):
    """89 degrees keeps nearly the same frame size as a 90-degree rotation."""
    image = np.ones((1500, 2250, 3), dtype=np.float32)

    rotated = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=89, flip=flip)

    assert rotated.shape == pytest.approx(quarter_turn_shape, rel=0.04)
    assert np.all(rotated > 0.99)


@pytest.mark.component
@pytest.mark.parametrize(
    ("pan", "tilt"),
    [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)],
)
def test_pan_and_tilt_remain_effective_with_angle_rotation(pan, tilt):
    """Angle rotation preserves panning and tilting without exposing empty pixels."""
    image = np.arange(60 * 90, dtype=np.float32).reshape(60, 90, 1)
    image = np.repeat(image, 3, axis=2)

    centered = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=12)
    positioned = crop_rotate_zoom(
        image,
        frame_width=1.5,
        frame_height=1,
        rotation=12,
        pan=pan,
        tilt=tilt,
    )

    assert positioned.shape == centered.shape
    assert not np.array_equal(positioned, centered)
    assert np.all(positioned > 0)
