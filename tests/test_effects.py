"""Tests for image processing effects."""

from typing import Any

import numpy as np
import pytest

from raw2film.effects import crop_image, rotate
from raw2film.raw_conversion import crop_rotate_zoom


@pytest.mark.component
def test_crop_pan_and_tilt_stay_within_image_bounds() -> None:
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
def test_crop_pan_uses_aspect_crop_margins_without_zoom() -> None:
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
def test_crop_rotate_zoom_tilt_uses_source_margins_without_zoom() -> None:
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
def test_crop_rotate_zoom_flip_uses_vertical_frame_aspect() -> None:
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
    ("image_shape", "flipped", "expects_portrait_crop"),
    [
        ((30, 20, 3), False, True),
        ((30, 20, 3), True, False),
        ((20, 30, 3), False, False),
        ((20, 30, 3), True, True),
    ],
)
def test_crop_rotate_zoom_defaults_to_source_orientation(
    image_shape: tuple[int, int, int],
    flipped: bool,
    expects_portrait_crop: bool,
) -> None:
    """The frame defaults to the source orientation and flip toggles it."""
    image = np.ones(image_shape, dtype=np.float32)

    cropped = crop_rotate_zoom(image, frame_width=1.85, frame_height=1, flip=flipped)

    assert (cropped.shape[0] > cropped.shape[1]) is expects_portrait_crop


@pytest.mark.component
@pytest.mark.parametrize(
    ("flip", "expected_shape"),
    [(False, (1000, 1500, 3)), (True, (2250, 1500, 3))],
)
def test_slider_quarter_turn_uses_requested_frame_aspect(
    flip: Any,  # noqa: ANN401
    expected_shape: Any,  # noqa: ANN401
) -> None:
    """Slider rotation retains the requested frame aspect after rotating."""
    image = np.ones((1500, 2250, 3), dtype=np.float32)

    rotated = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=90, flip=flip)

    assert rotated.shape == expected_shape
    assert np.all(rotated == 1)


@pytest.mark.component
def test_quarter_turn_pan_stays_aligned_to_original_horizontal_axis() -> None:
    """A clockwise quarter-turn maps source horizontal pan to output vertical pan."""
    y, x = np.indices((60, 90), dtype=np.float32)
    image = np.stack((x, y, np.ones_like(x)), axis=-1)

    centered = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=90)
    panned = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=90, pan=1)

    assert np.mean(panned[..., 0]) > np.mean(centered[..., 0])
    assert np.mean(panned[..., 1]) == pytest.approx(np.mean(centered[..., 1]), abs=1)

    centered = crop_rotate_zoom(image, frame_width=1, frame_height=2, rotation=90)
    tilted = crop_rotate_zoom(image, frame_width=1, frame_height=2, rotation=90, tilt=1)

    assert np.mean(tilted[..., 1]) > np.mean(centered[..., 1])
    assert np.mean(tilted[..., 0]) == pytest.approx(np.mean(centered[..., 0]), abs=1)


@pytest.mark.component
@pytest.mark.parametrize(
    ("degrees", "expected_quarter_turns"),
    [(90, -1), (-90, 1)],
)
def test_exact_slider_quarter_turn_matches_rotation_direction(
    degrees: Any,  # noqa: ANN401
    expected_quarter_turns: Any,  # noqa: ANN401
) -> None:
    """Exact slider quarter-turns use the same direction as nearby angles."""
    image = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30, 1)

    rotated = rotate(image, degrees)

    assert np.array_equal(rotated, np.rot90(image, k=expected_quarter_turns))


@pytest.mark.component
@pytest.mark.parametrize("direction", [-1, 1])
def test_rotate_button_rotates_the_same_cropped_image(direction: Any) -> None:  # noqa: ANN401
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
def test_rotation_near_quarter_turn_matches_quarter_turn_aspect(
    flip: Any,  # noqa: ANN401
    quarter_turn_shape: Any,  # noqa: ANN401
) -> None:
    """89 degrees keeps nearly the same frame size as a 90-degree rotation."""
    image = np.ones((1500, 2250, 3), dtype=np.float32)

    rotated = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=89, flip=flip)

    assert rotated.shape == pytest.approx(quarter_turn_shape, rel=0.04)
    assert np.all(rotated > 0.99)


@pytest.mark.component
@pytest.mark.parametrize("flip", [False, True])
def test_diagonal_rotation_uses_maximum_crop_without_zoom(flip: Any) -> None:  # noqa: ANN401
    """A diagonal rotation retains the largest frame that fits the source."""
    image = np.ones((1500, 2250, 3), dtype=np.float32)
    aspect = 1 / 1.5 if flip else 1.5

    rotated = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=45, flip=flip)

    angle = np.deg2rad(45)
    max_height = min(
        2250 / (abs(np.cos(angle)) * aspect + abs(np.sin(angle))),
        1500 / (abs(np.sin(angle)) * aspect + abs(np.cos(angle))),
    )
    assert rotated.shape[0] == pytest.approx(max_height, abs=5)
    assert rotated.shape[1] == pytest.approx(max_height * aspect, abs=4)
    assert np.all(rotated == 1)


@pytest.mark.component
@pytest.mark.parametrize(
    ("aspect", "pan", "tilt"),
    [(1.5, -1, 0), (1.5, 1, 0), (3, 0, -1), (3, 0, 1)],
)
def test_pan_and_tilt_follow_original_frame_axes_with_angle_rotation(
    aspect: Any,  # noqa: ANN401
    pan: Any,  # noqa: ANN401
    tilt: Any,  # noqa: ANN401
) -> None:
    """Rotated pan/tilt move along only their corresponding source-image axis."""
    y, x = np.indices((60, 90), dtype=np.float32)
    image = np.stack((x, y, np.ones_like(x)), axis=-1)

    centered = crop_rotate_zoom(image, frame_width=aspect, frame_height=1, rotation=12)
    positioned = crop_rotate_zoom(
        image,
        frame_width=aspect,
        frame_height=1,
        rotation=12,
        pan=pan,
        tilt=tilt,
    )

    assert positioned.shape == centered.shape
    x_delta = np.mean(positioned[..., 0]) - np.mean(centered[..., 0])
    y_delta = np.mean(positioned[..., 1]) - np.mean(centered[..., 1])
    if pan:
        assert x_delta * pan > 0
        assert abs(y_delta) < 1
    if tilt:
        assert y_delta * tilt > 0
        assert abs(x_delta) < 1
    assert np.all(positioned[..., 2] > 0.99)


@pytest.mark.component
@pytest.mark.parametrize("tilt", [-1, 1])
def test_zoomed_original_aspect_rotation_keeps_tilt_active(tilt: Any) -> None:  # noqa: ANN401
    """Zoom after an angle rotation retains tilt movement in source-frame axes."""
    y, x = np.indices((90, 135), dtype=np.float32)
    image = np.stack((x, y, np.ones_like(x)), axis=-1)

    centered = crop_rotate_zoom(image, frame_width=1.5, frame_height=1, rotation=12, zoom=2)
    tilted = crop_rotate_zoom(
        image, frame_width=1.5, frame_height=1, rotation=12, zoom=2, tilt=tilt
    )

    assert tilted.shape == centered.shape
    x_delta = np.mean(tilted[..., 0]) - np.mean(centered[..., 0])
    y_delta = np.mean(tilted[..., 1]) - np.mean(centered[..., 1])
    assert y_delta * tilt > 0
    assert abs(x_delta) < 1
    assert np.all(tilted[..., 2] > 0.99)
