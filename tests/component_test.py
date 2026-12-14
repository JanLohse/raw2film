"""Focused tests for the processing and export components."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from raw2film import cpu_processor, gpu_processor
from raw2film.gpu_processor import GpuProcessor
from raw2film.ui import export
from raw2film.ui.export import ExportMixin


class _FakeFilm:
    name = "test film"
    density_measure = "color"
    stage = "camera"
    film_type = "negative"
    d_max = np.ones(3, dtype=np.float32)
    mtf = None
    rms_density = None

    def get_input_lut(self, *_args: Any) -> Any:  # noqa: ANN401
        size = 32
        x, y = np.meshgrid(
            np.linspace(0, 1, size, dtype=np.float32),
            np.linspace(0, 1, size, dtype=np.float32),
            indexing="ij",
        )
        return np.stack((x, y, 1 - x - y), axis=-1)

    def get_density_curve(self, **_kwargs: Any) -> Any:  # noqa: ANN401
        exposure = np.linspace(-16, 2, 256, dtype=np.float32)
        density = np.clip((exposure + 16) / 18, 0, 1)
        return np.vstack((exposure, density, density, density))


def _identity_output_lut(*_args: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
    size = 16
    axis = np.linspace(0, 1, size, dtype=np.float32)
    red, green, blue = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack((red, green, blue), axis=-1)


@pytest.fixture
def cpu_pipeline_output(monkeypatch: Any) -> Any:  # noqa: ANN401
    """Run the CPU pipeline on synthetic image and film data."""
    image = np.linspace(0.03, 0.8, 12 * 12 * 3, dtype=np.float32).reshape(12, 12, 3)
    monkeypatch.setattr(cpu_processor, "raw_to_linear", lambda *_args, **_kwargs: image.copy())
    monkeypatch.setattr(cpu_processor, "create_lut", _identity_output_lut)
    monkeypatch.setattr(
        cpu_processor, "get_default_device", lambda: SimpleNamespace(queue=object())
    )

    film = _FakeFilm()
    cpu = cpu_processor.CpuProcessor({}, {})
    processing_args = {
        "src": "synthetic.raw",
        "negative_film": film,
        "grain_size": 1,
        "grain_sigma": 0.4,
        "lens_correction": False,
        "frame_width": 1,
        "frame_height": 1,
        "halation": False,
        "sharpness": False,
        "grain": 0,
        "color_masking": None,
        "dye_inhibition": 0,
        "max_scale": 400,
    }

    cpu_image = cpu.process(**processing_args)
    return image, cpu_image


@pytest.mark.component
def test_cpu_processing_pipeline_runs(cpu_pipeline_output: Any) -> None:  # noqa: ANN401
    """The CPU pipeline is covered even when no GPU adapter is available."""
    input_image, cpu_image = cpu_pipeline_output
    assert cpu_image.shape == input_image.shape
    assert cpu_image.dtype == np.uint8


@pytest.mark.component
def test_gpu_processing_pipeline_matches_cpu(
    cpu_pipeline_output: Any,  # noqa: ANN401
    monkeypatch: Any,  # noqa: ANN401
) -> None:
    """Compare the real CPU and GPU LUT passes when a WebGPU adapter is available."""
    if not gpu_processor.wgpu.gpu.enumerate_adapters_sync():
        pytest.skip("No WebGPU adapter is available")

    input_image, cpu_image = cpu_pipeline_output
    monkeypatch.setattr(
        gpu_processor, "raw_to_linear", lambda *_args, **_kwargs: input_image.copy()
    )
    monkeypatch.setattr(gpu_processor, "create_lut", _identity_output_lut)

    film = _FakeFilm()
    gpu = GpuProcessor({}, {})
    processing_args = {
        "src": "synthetic.raw",
        "negative_film": film,
        "grain_size": 1,
        "grain_sigma": 0.4,
        "lens_correction": False,
        "frame_width": 1,
        "frame_height": 1,
        "halation": False,
        "sharpness": False,
        "grain": 0,
        "color_masking": None,
        "dye_inhibition": 0,
        "max_scale": 400,
    }

    gpu_image = gpu.process(**processing_args)

    assert cpu_image.shape == gpu_image.shape == input_image.shape
    np.testing.assert_allclose(gpu_image, cpu_image, atol=1)


@pytest.mark.component
def test_save_image_processes_and_exports_jpeg(tmp_path: Any, monkeypatch: Any) -> None:  # noqa: ANN401
    """Exercise the save-image flow while replacing processing and metadata tools."""
    source = tmp_path / "source.raw"
    source.touch()
    expected_image = np.full((6, 8, 3), (30, 100, 220), dtype=np.uint8)
    export_calls = []

    class _Processor:
        def process(self, src: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            assert src == str(source)
            assert kwargs["half_size"] is False
            assert kwargs["cache"] is False
            return expected_image

    class _Control:
        def isChecked(self) -> bool:
            return False

    class _ExportHost(ExportMixin):
        auto_lens_correct = _Control()
        gpu_processing = _Control()
        cpu_processor = _Processor()
        gpu_processor = None
        et = object()

        def _build_processing_params(
            self,
            src: Any,  # noqa: ANN401
            auto_lens_correct: Any,  # noqa: ANN401
            resolution: Any,  # noqa: ANN401
        ) -> Any:  # noqa: ANN401
            assert src == str(source)
            assert auto_lens_correct is False
            assert resolution is None
            return {"exp_comp": 0.5}, {"EXIF:Artist": "Test"}

    monkeypatch.setattr(
        export,
        "add_metadata",
        lambda et, path, metadata, exp_comp: export_calls.append((et, path, metadata, exp_comp)),
    )
    output = tmp_path / "export" / "processed"

    result = _ExportHost().save_image(str(source), str(output), quality=95)

    output_file = output.with_suffix(".jpg")
    assert result == f"exported {output_file.name}"
    assert output_file.is_file()
    with Image.open(output_file) as saved_image:
        assert saved_image.format == "JPEG"
        assert saved_image.size == (8, 6)
    assert len(export_calls) == 1
    assert export_calls[0][1:] == (
        str(output_file),
        {"EXIF:Artist": "Test"},
        0.5,
    )
