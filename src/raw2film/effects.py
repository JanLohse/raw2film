"""Image processing effects."""

import math
from collections.abc import Callable
from functools import lru_cache

import cv2 as cv
import lensfunpy
import numpy as np
from lensfunpy import util as lensfunpy_util
from numba import njit, prange
from scipy import ndimage
from spectral_film_lut.config import DEFAULT_DTYPE
from spectral_film_lut.film_spectral import FilmSpectral
from spectral_film_lut.ui.grain_generation import generate_grain

from raw2film.raw_conversion import CANVAS_MODES


def lens_correction(
    rgb: np.ndarray, metadata: dict, cam: str | None, lens: str | None
) -> np.ndarray:
    """Apply lens correction using lensfunpy."""
    # noinspection PyUnresolvedReferences
    rgb = rgb.astype(np.float64)
    if lens is None or cam is None:
        return rgb
    try:
        focal_length = metadata["EXIF:FocalLength"]
        aperture = float(metadata["EXIF:FNumber"])
    except (KeyError, ValueError):
        return rgb
    height, width = rgb.shape[0], rgb.shape[1]
    # noinspection PyUnresolvedReferences
    mod = lensfunpy.Modifier(lens, cam.crop_factor, width, height)
    mod.initialize(focal_length, aperture, pixel_format=np.float64)
    undistorted_cords = mod.apply_geometry_distortion()
    rgb = np.clip(lensfunpy_util.remap(rgb, undistorted_cords), a_min=0, a_max=None)
    mod.apply_color_modification(rgb)

    return rgb


def rotate(
    rgb: np.ndarray,
    degrees: float,
    aspect: float | None = None,
    pan: float = 0.0,
    tilt: float = 0.0,
) -> np.ndarray:
    """Rotate an image, keeping its full content without black corner padding."""
    if degrees:
        quarter_turns = round(degrees / 90)
        if math.isclose(degrees, quarter_turns * 90, abs_tol=1e-8):
            return np.rot90(rgb, k=-quarter_turns)

        input_height, input_width = rgb.shape[:2]
        center = (input_width / 2, input_height / 2)
        rot_mat = cv.getRotationMatrix2D(center, -degrees, 1.0)
        cos_angle = abs(rot_mat[0, 0])
        sin_angle = abs(rot_mat[0, 1])
        output_width = round(input_width * cos_angle + input_height * sin_angle)
        output_height = round(input_height * cos_angle + input_width * sin_angle)
        rot_mat[0, 2] += output_width / 2 - center[0]
        rot_mat[1, 2] += output_height / 2 - center[1]
        rgb = cv.warpAffine(
            rgb,
            rot_mat,
            (output_width, output_height),
            flags=cv.INTER_LINEAR,
        )
        inverse = cv.invertAffineTransform(rot_mat)
        aspect = aspect or input_width / input_height
        max_height = min(output_height, output_width / aspect)
        max_width = max_height * aspect
        low, high = 0.0, 1.0
        for _ in range(32):
            scale = (low + high) / 2
            crop_width = max_width * scale
            crop_height = max_height * scale
            half_width = crop_width / 2
            half_height = crop_height / 2
            corners = np.array(
                [
                    [output_width / 2 - half_width, output_height / 2 - half_height, 1],
                    [output_width / 2 + half_width, output_height / 2 - half_height, 1],
                    [output_width / 2 - half_width, output_height / 2 + half_height, 1],
                    [output_width / 2 + half_width, output_height / 2 + half_height, 1],
                ]
            )
            source_corners = corners @ inverse.T
            if (
                np.all(source_corners[:, 0] >= 2)
                and np.all(source_corners[:, 0] <= input_width - 2)
                and np.all(source_corners[:, 1] >= 2)
                and np.all(source_corners[:, 1] <= input_height - 2)
            ):
                low = scale
            else:
                high = scale
        rotation_margin = 1 - 0.1 * abs(math.sin(2 * math.radians(degrees)))
        crop_width = int(max_width * low * rotation_margin)
        crop_height = int(max_height * low * rotation_margin)
        pan = max(-1, min(1, pan))
        tilt = max(-1, min(1, tilt))
        shift_low, shift_high = 0.0, 1.0
        for _ in range(32):
            shift = (shift_low + shift_high) / 2
            test_center = np.array(
                [
                    output_width / 2 + pan * (output_width - crop_width) / 2 * shift,
                    output_height / 2 + tilt * (output_height - crop_height) / 2 * shift,
                    1,
                ]
            )
            corners = np.array(
                [
                    [test_center[0] - crop_width / 2, test_center[1] - crop_height / 2, 1],
                    [test_center[0] + crop_width / 2, test_center[1] - crop_height / 2, 1],
                    [test_center[0] - crop_width / 2, test_center[1] + crop_height / 2, 1],
                    [test_center[0] + crop_width / 2, test_center[1] + crop_height / 2, 1],
                ]
            )
            source_corners = corners @ inverse.T
            if (
                np.all(source_corners[:, 0] >= 2)
                and np.all(source_corners[:, 0] <= input_width - 2)
                and np.all(source_corners[:, 1] >= 2)
                and np.all(source_corners[:, 1] <= input_height - 2)
            ):
                shift_low = shift
            else:
                shift_high = shift
        crop_center = np.array(
            [
                output_width / 2 + pan * (output_width - crop_width) / 2 * shift_low,
                output_height / 2 + tilt * (output_height - crop_height) / 2 * shift_low,
                1,
            ]
        )
        left = round(crop_center[0] - crop_width / 2)
        top = round(crop_center[1] - crop_height / 2)
        rgb = rgb[top : top + crop_height, left : left + crop_width]
    return rgb


def crop_image(rgb: np.ndarray, zoom=1, aspect=1.5, flip=False, pan=0, tilt=0) -> np.ndarray:
    """Crop RGB data to aspect ratio and pan/tilt within available image bounds."""
    source = rgb
    x, y, _ = rgb.shape
    source_top = 0
    source_left = 0
    if flip:
        aspect = 1 / aspect
    if y / x > aspect:
        crop_width = math.ceil(x * aspect)
        source_left = (y - crop_width) // 2
        rgb = rgb[:, source_left : source_left + crop_width, :]
    elif y / x < aspect:
        crop_height = math.ceil(y / aspect)
        source_top = (x - crop_height) // 2
        rgb = rgb[source_top : source_top + crop_height, :, :]

    if zoom > 1:
        x, y, _ = rgb.shape
        zoom_factor = (zoom - 1) / (2 * zoom)
        crop_top = math.ceil(zoom_factor * x)
        crop_left = math.ceil(zoom_factor * y)
        source_top += crop_top
        source_left += crop_left
        rgb = rgb[
            crop_top : x - crop_top,
            crop_left : y - crop_left,
            :,
        ]

    crop_height, crop_width = rgb.shape[:2]
    source_height, source_width = source.shape[:2]
    max_top = source_height - source_top - crop_height
    max_left = source_width - source_left - crop_width
    tilt = max(-1, min(1, tilt))
    pan = max(-1, min(1, pan))
    source_top += round((max_top if tilt >= 0 else source_top) * tilt)
    source_left += round((max_left if pan >= 0 else source_left) * pan)

    return source[
        source_top : source_top + crop_height,
        source_left : source_left + crop_width,
        :,
    ]


def mtf_curve(logf, vals):
    """Turn mtf values into an interpolated function on log space."""

    def func(x):
        return np.interp(np.log1p(x), logf, vals, left=1, right=0)

    return func


def compute_kernel_from_function(func, kernel_size_mm, pixel_size_mm):
    """Compute a convolution kernel from an MTF function."""
    kernel_size = round(kernel_size_mm / pixel_size_mm)
    if kernel_size % 2 == 0:
        kernel_size += 1

    # Frequency grid
    fx = np.fft.fftfreq(kernel_size, d=pixel_size_mm)
    fy = np.fft.fftfreq(kernel_size, d=pixel_size_mm)
    FX, FY = np.meshgrid(fx, fy)
    f = np.sqrt(FX**2 + FY**2)  # radial frequency magnitude

    # Apply transfer function in frequency domain
    H = func(f)

    # Get spatial kernel by inverse FFT
    kernel = np.fft.ifft2(H)
    kernel = np.fft.fftshift(np.abs(kernel))  # center it
    kernel /= np.sum(kernel)

    return kernel


def convolve_2d(rgb: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve an RGB image with a 2D kernel."""
    if len(kernel.shape) == 2:
        rgb = cv.filter2D(rgb, -1, kernel)
    elif rgb.shape[-1] == 1:
        rgb = cv.filter2D(rgb, -1, kernel[..., 0])
    elif len(kernel.shape) == 3:
        for c in range(kernel.shape[-1]):
            rgb[..., c] = cv.filter2D(rgb[..., c], -1, kernel[..., c])
    if len(rgb.shape) == 2:
        rgb = rgb[..., np.newaxis]
    return rgb


def mtf_kernel_layer(logf, vals, scale):
    """Build a MTF convolution kernel for an image scale."""
    mtf_func = mtf_curve(np.asarray(logf), np.asarray(vals))
    kernel = compute_kernel_from_function(mtf_func, 0.1, 1 / scale)
    return kernel


@lru_cache(maxsize=50)
def mtf_kernel(
    stock: FilmSpectral,
    scale,
    sharpening_strength: float = 0.0,
    sharpening_sigma: float = 1.0,
):
    """Cache a mtf convolution kernel."""
    kernel = np.stack(
        [mtf_kernel_layer(logf, vals, scale) for logf, vals in stock.mtf],
        axis=-1,
        dtype=DEFAULT_DTYPE,
    )

    if sharpening_strength:
        sigma = sharpening_sigma * scale / 50
        unsharp_kernel = ndimage.gaussian_filter(kernel, sigma=sigma)

        kernel += sharpening_strength * (kernel - unsharp_kernel)

    return kernel


def film_sharpness(
    rgb: np.ndarray,
    stock: FilmSpectral,
    scale: float,
    sharpening_strength,
    sharpening_sigma,
):
    """Apply the sharpness and micro-contrast of a film stock ot an image."""
    kernel = mtf_kernel(stock, scale, sharpening_strength, sharpening_sigma)
    return convolve_2d(rgb, kernel)


@njit
def exponential_blur_kernel(size):
    """Compute an exponential blur kernel for halation."""
    radius = size / 2
    size = 2 * math.floor(math.ceil(size) / 2) + 1
    center = math.ceil(size / 2)
    kernel = np.zeros((size, size))

    for i in range(size):
        for j in range(size):
            dist = (i + 1 - center) ** 2 + (j + 1 - center) ** 2
            if not dist:
                kernel[i, j] = 1
            else:
                kernel[i, j] = (1 / dist) * max((radius - np.sqrt(dist)) / radius, 0)
    kernel /= np.sum(kernel)

    return kernel


def apply_grain(
    rgb: np.ndarray,
    stock: FilmSpectral,
    scale: float,
    grain_size_mm: float = 0.01,
    grain_sigma: float = 0.4,
    bw_grain: bool = False,
    adx: bool = True,
    grain_intensity: float = 1.0,
):
    """Apply a grain filter to an image."""
    grain = generate_grain(
        rgb.shape, scale, grain_size_mm, bw_grain, cached=True, grain_sigma=grain_sigma
    )
    grain_factors = stock.grain_transform(rgb, scale, adx=adx, bw_grain=bw_grain)
    grain = grain * grain_factors
    # Apply intensity multiplier (0..2) to control how strong the grain effect is
    if grain_intensity != 1.0:
        rgb += grain * grain_intensity
    else:
        rgb += grain
    return rgb


def compute_halation_kernel(
    scale: float,
    halation_size: float = 1.0,
    halation_red_factor: float = 1.0,
    halation_green_factor: float = 0.4,
    halation_blue_factor: float = 0.0,
    halation_intensity: float = 1.0,
    bw: bool = False,
):
    """Compute an RGB kernel for the halation effect."""
    if bw:
        halation_red_factor = halation_green_factor
        halation_blue_factor = halation_green_factor
    kernel = np.asarray(exponential_blur_kernel(scale / 4 * halation_size), dtype=DEFAULT_DTYPE)
    kernel = np.dstack([kernel] * 3)
    color_factors = halation_intensity * np.array(
        [halation_red_factor, halation_green_factor, halation_blue_factor],
        dtype=DEFAULT_DTYPE,
    )
    kernel *= color_factors
    size = kernel.shape[0]
    kernel[size // 2, size // 2, :] += 1.0
    kernel /= color_factors + 1.0
    return kernel


def halation(
    rgb: np.ndarray,
    scale: float,
    halation_size: float = 1.0,
    halation_red_factor: float = 1.0,
    halation_green_factor: float = 0.4,
    halation_blue_factor: float = 0.0,
    halation_intensity: float = 1.0,
    bw: bool = False,
) -> np.ndarray:
    """Apply a halation image processing effect."""
    kernel = compute_halation_kernel(
        scale,
        halation_size,
        halation_red_factor,
        halation_green_factor,
        halation_blue_factor,
        halation_intensity,
        bw,
    )
    rgb = convolve_2d(rgb, kernel)
    return rgb


def get_canvas_data(
    shape,
    canvas_mode: CANVAS_MODES,
    canvas_scale: float = 1.0,
    canvas_ratio: float = 1.0,
):
    """Calculate the output canvas size, color, and offset."""
    if "white" in canvas_mode:
        canvas_color = (255, 255, 255)
    elif "black" in canvas_mode:
        canvas_color = (0, 0, 0)
    else:
        canvas_color = (128, 128, 128)

    if "Proportional" in canvas_mode:
        canvas_ratio = shape[1] / shape[0]
        img_ratio = shape[1] / shape[0]
        if img_ratio > canvas_ratio:
            output_resolution = (
                int(shape[1] / canvas_ratio * canvas_scale),
                int(shape[1] * canvas_scale),
            )
        else:
            output_resolution = (
                int(shape[0] * canvas_scale),
                int(shape[0] * canvas_ratio * canvas_scale),
            )
    elif "Fixed" in canvas_mode:
        img_ratio = shape[1] / shape[0]
        if img_ratio > canvas_ratio:
            output_resolution = (
                int(shape[1] / canvas_ratio * canvas_scale),
                int(shape[1] * canvas_scale),
            )
        else:
            output_resolution = (
                int(shape[0] * canvas_scale),
                int(shape[0] * canvas_ratio * canvas_scale),
            )
    elif "Uniform" in canvas_mode:
        side_length = max(shape[:2])
        border_size = int(side_length * (canvas_scale - 1))
        output_resolution = (shape[0] + border_size, shape[1] + border_size)

    offset = np.subtract(output_resolution, shape[:2]) // 2

    return output_resolution, canvas_color, offset


def add_canvas(
    image: np.ndarray,
    canvas_mode: CANVAS_MODES,
    canvas_scale: float = 1.0,
    canvas_ratio: float = 1.0,
):
    """Add a background canvas to an image."""
    if canvas_mode == "No":
        return image

    output_resolution, canvas_color, offset = get_canvas_data(
        image.shape, canvas_mode, canvas_scale, canvas_ratio
    )

    canvas = np.tensordot(np.ones(output_resolution), canvas_color, axes=0)
    canvas[offset[0] : offset[0] + image.shape[0], offset[1] : offset[1] + image.shape[1]] = image

    return canvas.astype(dtype="uint8")


def down_up_blur(image: np.ndarray, scale: int = 50, func: Callable | None = None):
    """Blur an image by downsampling and upsampling.

    This is very fast on CPU compared with accurate blur filters.
    """
    scale = math.ceil(min(image.shape[:2]) / scale)
    # Downsample
    blurred_channels = []
    for c in range(image.shape[-1]):
        # Downsample
        down = cv.resize(
            image[:, :, c],
            (image.shape[1] // scale, image.shape[0] // scale),
            interpolation=cv.INTER_AREA,
        )
        if func is not None:
            down = func(down)
        # Downsample channel
        blurred = ndimage.gaussian_filter(down, sigma=3, truncate=2)

        # Upsample back
        up = ndimage.zoom(blurred, scale, order=1)
        # Crop or pad to match original shape
        up_resized = np.pad(
            up,
            [(0, max(x - y, 0)) for x, y in zip(image.shape, up.shape, strict=False)],
            mode="edge",
        )[: image.shape[0], : image.shape[1]]
        blurred_channels.append(up_resized)

    # Stack back into (H, W, 3)
    return np.stack(blurred_channels, axis=-1)


def burn(
    image: np.ndarray,
    negative_film: FilmSpectral,
    highlight_burn: float,
    burn_scale: float,
):
    """Simulate highlight burning in the log exposure stage.

    The burn amount is interpreted in stops: a value of 1.0 reduces fully burned
    highlights by one stop, 2.0 by two stops, and so on.
    """

    def func(x):
        return np.clip(
            x - negative_film.log_H_ref[1 if len(negative_film.log_H_ref) > 1 else 0],
            0,
            None,
        )

    highlight_burn_log10 = highlight_burn * np.log10(2)

    if image.shape[-1] == 3:
        image = image - highlight_burn_log10 * down_up_blur(image[..., 1:2], burn_scale, func)
    else:
        image = image - highlight_burn_log10 * down_up_blur(image, burn_scale, func)

    return image


@njit
def gaussian_kernel_1d(size: int, sigma: float) -> np.ndarray:
    """Create a fast 1D Gaussian kernel."""
    assert size % 2 == 1
    k = size // 2

    kernel = np.zeros(size, dtype=DEFAULT_DTYPE)
    s2 = 2.0 * sigma * sigma

    for i in range(size):
        x = i - k
        kernel[i] = math.exp(-(x * x) / s2)

    kernel /= kernel.sum()
    return kernel


@njit(parallel=True)
def blur_horizontal_masked(image: np.ndarray, kernel: np.ndarray, blur_mask: np.ndarray):
    """Horizontal blur with a mask."""
    h, w, c = image.shape
    k = kernel.shape[0] // 2
    temp = np.empty_like(image)

    for y in prange(h):
        for x in range(w):
            for ch in range(c):
                if blur_mask[ch]:
                    acc = 0.0
                    for i in range(-k, k + 1):
                        ix = min(max(x + i, 0), w - 1)
                        acc += image[y, ix, ch] * kernel[i + k]
                    temp[y, x, ch] = acc
                else:
                    # pass-through for unblurred channels
                    temp[y, x, ch] = image[y, x, ch]

    return temp


@njit(parallel=True)
def blur_vertical_masked(image: np.ndarray, kernel: np.ndarray, blur_mask: np.ndarray):
    """Vertical blur with a mask."""
    h, w, c = image.shape
    k = kernel.shape[0] // 2
    output = np.empty_like(image)

    for y in prange(h):
        for x in range(w):
            for ch in range(c):
                if blur_mask[ch]:
                    acc = 0.0
                    for i in range(-k, k + 1):
                        iy = min(max(y + i, 0), h - 1)
                        acc += image[iy, x, ch] * kernel[i + k]
                    output[y, x, ch] = acc
                else:
                    output[y, x, ch] = image[y, x, ch]

    return output


@njit
def gaussian_blur_separable_masked(image, kernel, blur_channels):
    """Apply a separable Gaussian blur to selected channels.

    Parameters
    ----------
    image : ndarray
        Image in (H, W, C) float32 format.
    kernel : ndarray
        1D Gaussian kernel.
    blur_channels : iterable of bool
        Blur mask with one value per channel.

    """
    blur_mask = np.asarray(blur_channels, dtype=np.bool_)
    temp = blur_horizontal_masked(image, kernel, blur_mask)
    return blur_vertical_masked(temp, kernel, blur_mask)


@njit(parallel=True)
def XYZ_to_xyY(image: np.ndarray, eps: float = 1e-8):
    """Convert CIE XYZ values to xyY."""
    h, w, _ = image.shape
    out = np.empty_like(image)

    for y in prange(h):
        for x in range(w):
            X = image[y, x, 0]
            Y = image[y, x, 1]
            Z = image[y, x, 2]

            denom = X + Y + Z
            if denom > eps:
                out[y, x, 0] = X / denom  # x
                out[y, x, 1] = Y / denom  # y
            else:
                out[y, x, 0] = 0.0
                out[y, x, 1] = 0.0

            out[y, x, 2] = Y

    return out


@njit(parallel=True)
def xyY_to_XYZ(image: np.ndarray, eps: float = 1e-8):
    """Convert CIE xyY values to XYZ."""
    h, w, _ = image.shape
    out = np.empty_like(image)

    for y in prange(h):
        for x in range(w):
            cx = image[y, x, 0]
            cy = image[y, x, 1]
            Y = image[y, x, 2]

            if cy > eps:
                inv = Y / cy
                out[y, x, 0] = cx * inv  # X
                out[y, x, 1] = Y  # Y
                out[y, x, 2] = (1.0 - cx - cy) * inv  # Z
            else:
                out[y, x, 0] = 0.0
                out[y, x, 1] = 0.0
                out[y, x, 2] = 0.0

    return out


@njit
def chroma_nr_filter(image: np.ndarray, size: int = 0):
    """Reduce chroma noise by blurring only color channels."""
    image = XYZ_to_xyY(image)
    size = int(size) * 2 + 1
    sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    kernel = gaussian_kernel_1d(size, sigma)

    # Correct blur
    image = gaussian_blur_separable_masked(image, kernel, [True, True, False])

    image = xyY_to_XYZ(image)

    return image
