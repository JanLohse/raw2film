"""Tests for image management and profile indicators."""

from typing import Any, Never

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication
from spectral_film_lut.ui.theme import oklch_to_hex
from spectral_film_lut.ui.widgets.controls import WideComboBox

from raw2film.image_bar import Thumbnail
from raw2film.ui.image_management import (
    _GOLDEN_RATIO_CONJUGATE,
    _PROFILE_COLOR_CHROMA,
    _PROFILE_COLOR_HUE_OFFSET,
    _PROFILE_COLOR_LIGHTNESS,
    ImageManagementMixin,
    _profile_color,
)


@pytest.fixture
def qapp() -> Any:  # noqa: ANN401
    """Provide the Qt application needed for widget behavior tests."""
    return QApplication.instance() or QApplication([])


@pytest.mark.component
def test_profile_colors_are_distinct_and_valid() -> None:
    """Golden-ratio OKLCH hue rotation produces distinct displayable colors."""
    colors = [_profile_color(index) for index in range(12)]

    assert all(color.isValid() for color in colors)
    assert len({color.name() for color in colors}) == len(colors)
    assert (
        _profile_color(0).name()
        == QColor(
            oklch_to_hex(
                _PROFILE_COLOR_LIGHTNESS,
                _PROFILE_COLOR_CHROMA,
                _PROFILE_COLOR_HUE_OFFSET / 360,
            )
        ).name()
    )
    assert (
        _profile_color(1).name()
        == QColor(
            oklch_to_hex(
                _PROFILE_COLOR_LIGHTNESS,
                _PROFILE_COLOR_CHROMA,
                (_PROFILE_COLOR_HUE_OFFSET + 360 * _GOLDEN_RATIO_CONJUGATE) % 360 / 360,
            )
        ).name()
    )


@pytest.mark.component
def test_profile_color_is_applied_to_dot_and_selector(qapp: Any) -> None:  # noqa: ANN401
    """The thumbnail indicator and profile selector use matching colored dots."""
    color = _profile_color(1)
    thumbnail = Thumbnail("image.raw")
    thumbnail.show()
    thumbnail.set_settings_profile("Profile", color)
    qapp.processEvents()

    assert thumbnail.settings_dot.isVisible()
    assert color.name() in thumbnail.settings_dot.styleSheet()

    class _ImageBar:
        def set_profile_colors(self, colors: Any) -> None:  # noqa: ANN401
            self.profile_colors = colors

    class _Harness(ImageManagementMixin):
        profile_selector = WideComboBox()
        image_bar = _ImageBar()

    selector = _Harness.profile_selector
    selector.addItems(["Default", "Profile"])
    selector.setCurrentText("Profile")
    _Harness.refresh_profile_colors(_Harness())

    icon = selector.itemData(1, Qt.ItemDataRole.DecorationRole)
    assert icon.isNull() is False
    pixmap = icon.pixmap(12, 12)
    assert pixmap.toImage().pixelColor(6, 6).name() == color.name()
    current_icon = selector.currentData(Qt.ItemDataRole.DecorationRole)
    assert current_icon.isNull() is False
    assert current_icon.pixmap(12, 12).toImage().pixelColor(6, 6).name() == color.name()


@pytest.mark.component
def test_setting_changed_updates_only_highlighted_thumbnail_profiles(monkeypatch: Any) -> None:  # noqa: ANN401
    """Changing profiles avoids rebuilding thumbnail state for all open images."""

    class _ImageBar:
        def current_image(self) -> str:
            return "/images/selected.raw"

        def get_highlighted(self) -> Any:  # noqa: ANN401
            return ["/images/selected.raw"]

        def set_image_profiles(self, profiles: Any) -> None:  # noqa: ANN401
            self.updated_profiles = profiles

    class _Host(ImageManagementMixin):
        def __init__(self) -> None:
            self.loading = False
            self.save_timer = float("inf")
            self.dflt_img_params = {}
            self.dflt_prf_params = {}
            self.image_params = {
                "selected.raw": {
                    "cam": "camera",
                    "lens": "lens",
                    "_metadata_checked": True,
                },
                **{f"other-{index}.raw": {"profile": "Default"} for index in range(1000)},
            }
            self.image_bar = _ImageBar()
            self.profile_selector = self._ProfileSelector()
            self.exp_wb = self._ExpWb()

        class _ProfileSelector:
            def currentText(self) -> str:
                return "New profile"

        class _ExpWb:
            def getValue(self) -> int:
                return 6500

        def parameter_changed(self) -> None:
            pass

        def sync_thumbnail_settings(self) -> Never:
            raise AssertionError("Profile changes must not synchronize every image")

    monkeypatch.setattr("raw2film.ui.image_management.time.time", lambda: 1)
    host = _Host()

    ImageManagementMixin.setting_changed(host, "New profile", "profile")

    assert host.image_params["selected.raw"]["profile"] == "New profile"
    assert host.image_bar.updated_profiles == {"selected.raw": "New profile"}


class _ValueControl:
    def __init__(self, value: Any = None, on_change: Any = None) -> None:  # noqa: ANN401
        self.value = value
        self.on_change = on_change

    def getValue(self) -> Any:  # noqa: ANN401
        return self.value

    def setValue(self, value: Any) -> None:  # noqa: ANN401
        changed = value != self.value
        self.value = value
        if changed and self.on_change is not None:
            self.on_change(value)


class _TextSelector:
    def __init__(self) -> None:
        self.value = None

    def setCurrentText(self, value: Any) -> None:  # noqa: ANN401
        self.value = value


class _Signal:
    def emit(self, *_args: Any) -> None:  # noqa: ANN401
        pass


class _WhiteBalanceHost(ImageManagementMixin):
    def __init__(self, kelvin: Any = 5500, tint: Any = 0.0) -> None:  # noqa: ANN401
        self.wb_modes = {
            "Default": (6000, 0.0),
            "Daylight": (5500, 0.0),
            "Cloudy": (6500, 0.0),
            "Shade": (7500, 0.0),
            "Tungsten": (2800, 0.0),
            "Fluorescent": (3800, 0.0),
            "Custom": None,
        }
        self.image_params = {
            "selected.raw": {
                "cam": "camera",
                "lens": "lens",
                "_metadata_checked": True,
                "exp_kelvin": kelvin,
                "tint": tint,
            }
        }
        self.loading = False
        self.save_timer = float("inf")
        self.dflt_img_params = {}
        self.dflt_prf_params = {}
        self.exp_wb = _ValueControl(kelvin)
        self.tint = _ValueControl(tint)
        self.wb_mode = _TextSelector()
        self.profile_selector = self._ProfileSelector()
        self.image_bar = self._ImageBar()
        self.auto_lens_correct = _ValueControl(False)
        self.info_update = _Signal()
        self.active = False
        self.exp_wb.on_change = lambda value: self.setting_changed(value, "exp_kelvin")
        self.tint.on_change = lambda value: self.setting_changed(value, "tint")

    class _ProfileSelector:
        def currentText(self) -> str:
            return "Default"

    class _ImageBar:
        def current_image(self) -> str:
            return "/images/selected.raw"

        def get_highlighted(self) -> Any:  # noqa: ANN401
            return ["/images/selected.raw"]

        def set_image_profiles(self, _profiles: Any) -> None:  # noqa: ANN401
            pass

    def _ensure_image_metadata(self, src_short: Any, _src: Any) -> None:  # noqa: ANN401
        self.image_params.setdefault(src_short, {})

    def load_image_params(self, src: Any, _full_src: Any) -> None:  # noqa: ANN401
        self.loaded_params = self.image_params[src]

    def parameter_changed(self) -> None:
        pass

    def start_worker(self, *_args: Any, **_kwargs: Any) -> Never:  # noqa: ANN401
        raise AssertionError("This test should not start a metadata worker")


@pytest.mark.component
class TestWhiteBalance:
    """Cover white-balance image defaults and preset transitions."""

    def test_new_image_inherits_kelvin_and_tint(self, monkeypatch: Any) -> None:  # noqa: ANN401
        """Unedited images inherit both current controls on selection."""
        monkeypatch.setattr("raw2film.ui.image_management.load_metadata", lambda _src: {})
        host = _WhiteBalanceHost(kelvin=4800, tint=-0.17)

        ImageManagementMixin.load_image_process(host, "/images/new.raw")

        assert host.loaded_params["exp_kelvin"] == 4800
        assert host.loaded_params["tint"] == -0.17

    def test_preset_sets_kelvin_and_neutral_tint(self) -> None:
        """Selecting a preset applies its Kelvin and tint without losing its label."""
        host = _WhiteBalanceHost(kelvin=5500, tint=0.1)
        host.wb_mode.value = "Fluorescent"

        ImageManagementMixin.changed_wb_mode(host, "Fluorescent")

        assert host.exp_wb.value == 3800
        assert host.tint.value == 0.0
        assert host.wb_mode.value == "Fluorescent"

    def test_custom_tint_selects_custom_mode(self) -> None:
        """A non-neutral tint does not retain a preset label."""
        host = _WhiteBalanceHost(kelvin=5500, tint=0.1)

        ImageManagementMixin.update_wb_mode(host, 5500, 0.1)

        assert host.wb_mode.value == "Custom"

    def test_preset_tint_matches_slider_precision(self) -> None:
        """Floating-point noise around neutral tint still matches a preset."""
        host = _WhiteBalanceHost(kelvin=7500, tint=1e-10)

        ImageManagementMixin.update_wb_mode(host, 7500, host.tint.getValue())

        assert host.wb_mode.value == "Shade"
