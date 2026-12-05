"""Tests for image-bar selection and lazy thumbnail visibility."""

from types import SimpleNamespace

import pytest

from raw2film.image_bar import ImageBar


class _Label:
    def __init__(self, index):
        self.image_path = f"{index}.raw"
        self.loaded = False
        self.loading = False
        self.failed = False


class _Signal:
    def emit(self, _value):
        pass


class _ImageBarHarness:
    def __init__(self, labels):
        self.image_labels = labels
        self.selected_label = labels[0]
        self.highlighted_labels = {labels[0]}
        self.image_changed = _Signal()
        self.refreshed_labels = set()

    def _refresh_thumbnail_states(self, labels):
        self.refreshed_labels.update(labels)

    def ensure_visible(self, _label):
        pass


@pytest.mark.component
def test_select_image_refreshes_only_changed_thumbnail_states():
    """Selection updates the old and new thumbnails, not the full collection."""
    labels = [_Label(index) for index in range(1000)]
    bar = _ImageBarHarness(labels)

    ImageBar.select_image(bar, labels[1])

    assert bar.selected_label is labels[1]
    assert bar.highlighted_labels == {labels[1]}
    assert bar.refreshed_labels == {labels[0], labels[1]}


@pytest.mark.component
def test_check_visible_queues_only_thumbnails_in_viewport_and_buffer():
    """Visible thumbnail indices are calculated from scroll and tile dimensions."""
    labels = [_Label(index) for index in range(1000)]

    class _Harness:
        def __init__(self):
            self.image_labels = labels
            self._pending_labels = []
            self._active_loads = 0
            self.image_layout = SimpleNamespace(spacing=lambda: 3)

        def viewport(self):
            return SimpleNamespace(width=lambda: 300, height=lambda: 100)

        def horizontalScrollBar(self):
            return SimpleNamespace(value=lambda: 1000)

        def _dispatch_thumbnail_loads(self):
            pass

    bar = _Harness()
    ImageBar.check_visible(bar)

    assert [label.image_path for label in bar._pending_labels] == [
        f"{index}.raw" for index in range(8, 14)
    ]
