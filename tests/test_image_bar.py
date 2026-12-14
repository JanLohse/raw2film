"""Tests for image-bar selection and lazy thumbnail visibility."""

from types import SimpleNamespace
from typing import Any

import pytest

from raw2film.image_bar import ImageBar


class _Label:
    def __init__(self, index: Any) -> None:  # noqa: ANN401
        self.image_path = f"{index}.raw"
        self.loaded = False
        self.loading = False
        self.failed = False
        self.state = None
        self.profile = None

    def set_state(self, state: Any) -> None:  # noqa: ANN401
        self.state = state

    def set_settings_profile(self, profile: Any, _color: Any) -> None:  # noqa: ANN401
        self.profile = profile


class _Signal:
    def emit(self, _value: Any) -> None:  # noqa: ANN401
        pass


class _ImageBarHarness:
    def __init__(self, labels: Any) -> None:  # noqa: ANN401
        self.image_labels = labels
        self.selected_label = labels[0]
        self.highlighted_labels = {labels[0]}
        self.image_changed = _Signal()
        self.refreshed_labels = set()

    def _refresh_thumbnail_states(self, labels: Any) -> None:  # noqa: ANN401
        self.refreshed_labels.update(labels)

    def ensure_visible(self, _label: Any) -> None:  # noqa: ANN401
        pass


@pytest.mark.component
def test_select_image_refreshes_only_changed_thumbnail_states() -> None:
    """Selection updates the old and new thumbnails, not the full collection."""
    labels = [_Label(index) for index in range(1000)]
    bar = _ImageBarHarness(labels)

    ImageBar.select_image(bar, labels[1])

    assert bar.selected_label is labels[1]
    assert bar.highlighted_labels == {labels[1]}
    assert bar.refreshed_labels == {labels[0], labels[1]}


@pytest.mark.component
def test_check_visible_queues_only_thumbnails_in_viewport_and_buffer() -> None:
    """Visible thumbnail indices are calculated from scroll and tile dimensions."""
    labels = [_Label(index) for index in range(1000)]

    class _Harness:
        def __init__(self) -> None:
            self.image_labels = labels
            self._pending_labels = []
            self._active_loads = 0
            self.image_layout = SimpleNamespace(spacing=lambda: 3)

        def viewport(self) -> Any:  # noqa: ANN401
            return SimpleNamespace(width=lambda: 300, height=lambda: 100)

        def horizontalScrollBar(self) -> Any:  # noqa: ANN401
            return SimpleNamespace(value=lambda: 1000)

        def _dispatch_thumbnail_loads(self) -> None:
            pass

    bar = _Harness()
    ImageBar.check_visible(bar)

    assert [label.image_path for label in bar._pending_labels] == [
        f"{index}.raw" for index in range(8, 14)
    ]


@pytest.mark.component
def test_set_image_profiles_refreshes_only_updated_thumbnail() -> None:
    """Incremental profile changes do not visit the full thumbnail collection."""
    labels = [_Label(index) for index in range(1000)]

    class _Harness:
        def __init__(self) -> None:
            self.image_labels = labels
            self.selected_label = None
            self.highlighted_labels = set()
            self.settings_images = {}
            self.profile_colors = {"New": "#123456"}
            self._labels_by_image_name = {label.image_path: [label] for label in labels}

        def _state_for_label(self, label: Any) -> str:  # noqa: ANN401
            return "selected" if label is self.selected_label else "default"

        def _refresh_thumbnail_state(self, label: Any) -> None:  # noqa: ANN401
            label.set_state(self._state_for_label(label))
            profile = self.settings_images.get(label.image_path)
            label.set_settings_profile(profile, self.profile_colors.get(profile))

        def _refresh_thumbnail_settings(self, image_names: Any) -> None:  # noqa: ANN401
            for image_name in image_names:
                for label in self._labels_by_image_name.get(image_name, ()):
                    self._refresh_thumbnail_state(label)

    bar = _Harness()
    ImageBar.set_image_profiles(bar, {"500.raw": "New"})

    assert labels[500].profile == "New"
    assert labels[500].state == "default"
    assert sum(label.profile is not None for label in labels) == 1
