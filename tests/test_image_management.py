"""Tests for image management and profile indicators."""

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
def qapp():
    """Provide the Qt application needed for widget behavior tests."""
    return QApplication.instance() or QApplication([])


@pytest.mark.component
def test_profile_colors_are_distinct_and_valid():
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
def test_profile_color_is_applied_to_dot_and_selector(qapp):
    """The thumbnail indicator and profile selector use matching colored dots."""
    color = _profile_color(1)
    thumbnail = Thumbnail("image.raw")
    thumbnail.show()
    thumbnail.set_settings_profile("Profile", color)
    qapp.processEvents()

    assert thumbnail.settings_dot.isVisible()
    assert color.name() in thumbnail.settings_dot.styleSheet()

    class _ImageBar:
        def set_profile_colors(self, colors):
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
def test_setting_changed_updates_only_highlighted_thumbnail_profiles(monkeypatch):
    """Changing profiles avoids rebuilding thumbnail state for all open images."""

    class _ImageBar:
        def current_image(self):
            return "/images/selected.raw"

        def get_highlighted(self):
            return ["/images/selected.raw"]

        def set_image_profiles(self, profiles):
            self.updated_profiles = profiles

    class _Host(ImageManagementMixin):
        def __init__(self):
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
            def currentText(self):
                return "New profile"

        class _ExpWb:
            def getValue(self):
                return 6500

        def parameter_changed(self):
            pass

        def sync_thumbnail_settings(self):
            raise AssertionError("Profile changes must not synchronize every image")

    monkeypatch.setattr("raw2film.ui.image_management.time.time", lambda: 1)
    host = _Host()

    ImageManagementMixin.setting_changed(host, "New profile", "profile")

    assert host.image_params["selected.raw"]["profile"] == "New profile"
    assert host.image_bar.updated_profiles == {"selected.raw": "New profile"}
