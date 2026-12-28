"""The image bar on the bottom of the application."""

import io
import logging
from typing import Any

import rawpy
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QObject,
    QRect,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPixmap,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from spectral_film_lut.ui.theme import BUTTON_RADIUS

logger = logging.getLogger(__name__)


class _ThumbnailSignals(QObject):
    """Signals emitted by a thumbnail-loading worker."""

    loaded = Signal(str, int, QImage)
    failed = Signal(str, int)


class _ThumbnailLoader(QRunnable):
    """Extract and decode an embedded thumbnail away from the GUI thread."""

    def __init__(self, image_path: Any, generation: Any) -> None:  # noqa: ANN401
        super().__init__()
        self.image_path = image_path
        self.generation = generation
        self.signals = _ThumbnailSignals()

    def run(self) -> None:
        """Decode an embedded thumbnail and return an owned QImage."""
        try:
            with rawpy.imread(self.image_path) as raw:
                thumb = raw.extract_thumb()
            with Image.open(io.BytesIO(thumb.data)) as image:
                image = ImageOps.exif_transpose(image)
                image.thumbnail((256, 256), Image.Resampling.BILINEAR)
                image = image.convert("RGBA")
                data = image.tobytes("raw", "RGBA")
                qimage = QImage(
                    data,
                    image.width,
                    image.height,
                    image.width * 4,
                    QImage.Format.Format_RGBA8888,
                ).copy()
            self.signals.loaded.emit(self.image_path, self.generation, qimage)
        except Exception:
            logger.exception("Could not load thumbnail for %s", self.image_path)
            self.signals.failed.emit(self.image_path, self.generation)


class RoundedLabel(QLabel):
    """A label with rounded corners."""

    def __init__(self, radius: Any = 12, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401, D107
        super().__init__(*args, **kwargs)
        self.radius = radius
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event: Any) -> None:  # noqa: ANN401, D102
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(rect, self.radius, self.radius)
        painter.setClipPath(path)

        # draw the pixmap (if present)
        pix = self.pixmap()
        if pix is not None and not pix.isNull():
            scaled = pix.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            target = QRect(
                (self.width() - scaled.width()) // 2,
                (self.height() - scaled.height()) // 2,
                scaled.width(),
                scaled.height(),
            )
            painter.drawPixmap(target, scaled)
        else:
            # fallback: draw normal background & text
            super().paintEvent(event)


_thumbnail_color = {
    "default": "transparent",
    "highlighted": "#808080",
    "selected": "#dedede",
}


class Thumbnail(QFrame):
    """A thumbnail frame for the image bar."""

    def __init__(self, image_path: Any, parent: Any = None) -> None:  # noqa: ANN401, D107
        super().__init__(parent)
        self.image_path = image_path
        self.setToolTip(image_path)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        # QLabel for image
        self.label = RoundedLabel(BUTTON_RADIUS)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)

        self.settings_dot = QFrame(self)
        self.settings_dot.setFixedSize(8, 8)
        self.settings_dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.settings_dot.setStyleSheet(
            """
            QFrame {
                background-color: #dedede;
                border: 1px solid rgba(0, 0, 0, 70);
                border-radius: 4px;
            }
            """
        )
        shadow = QGraphicsDropShadowEffect(self.settings_dot)
        shadow.setBlurRadius(8)
        shadow.setOffset(0, 0)
        shadow.setColor(Qt.GlobalColor.black)
        self.settings_dot.setGraphicsEffect(shadow)
        self.settings_dot.hide()

        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)

        self.setObjectName("Thumbnail")
        self.set_state()

        self._pixmap = None
        self.loaded = False
        self.loading = False
        self.failed = False

    def resizeEvent(self, event: Any) -> None:  # noqa: ANN401
        """Keep the settings indicator aligned when the thumbnail is resized."""
        self.settings_dot.move(self.width() - self.settings_dot.width() - 6, 6)
        self.settings_dot.raise_()

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: D102  # noqa: ANN401
        if pixmap:
            self._pixmap = pixmap
            self.label.setPixmap(pixmap)

    def set_state(self, state: Any = "default") -> None:  # noqa: ANN401
        """Apply the visual state for the thumbnail."""
        bq_color = _thumbnail_color.get(state, _thumbnail_color["default"])
        outline_thickness = 3
        self.setStyleSheet(f"""
#Thumbnail {{
    border-radius: {BUTTON_RADIUS + outline_thickness}px;
    border: {outline_thickness}px solid {bq_color};
    background-color: {bq_color};
}}
""")

    def set_settings_profile(self, profile: str | None, color: Any = None) -> None:  # noqa: ANN401
        """Show the settings indicator in the assigned profile color."""
        self.settings_dot.setVisible(profile is not None)
        if profile is not None:
            color_name = color.name() if color is not None else "#dedede"
            self.settings_dot.setStyleSheet(
                f"""
                QFrame {{
                    background-color: {color_name};
                    border: 1px solid rgba(0, 0, 0, 70);
                    border-radius: 4px;
                }}
                """
            )

    def sizeHint(self) -> Any:  # noqa: ANN401, D102
        return QSize(120, 120)

    def minimumSizeHint(self) -> Any:  # noqa: ANN401, D102
        return QSize(120, 120)


class ImageBar(QScrollArea):
    """A vertical scrollable image selector bar."""

    image_changed = Signal(str)
    """The selected image has changed."""
    copy_settings = Signal(str)
    """Settings are to be copied between images."""
    images_empty = Signal()
    """Emitted when the image list becomes empty after closing images."""

    def __init__(self) -> None:  # noqa: D107  # noqa: ANN401
        super().__init__()
        self.selected_label = None
        self.highlighted_labels = set()
        self.image_labels = []
        self._labels_by_image_name = {}
        self.settings_images = {}
        self.profile_colors = {}
        self._load_generation = 0
        self._pending_labels = []
        self._active_loads = 0
        self._resize_anchor = None
        self._resize_generation = 0

        self.threadpool = QThreadPool()
        self.threadpool.setMaxThreadCount(2)

        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.container = QWidget()
        self.container.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(100)
        self.setMaximumHeight(250)
        self.height_hint = 130

        self.image_layout = QHBoxLayout(self.container)
        self.image_layout.setContentsMargins(0, 0, 0, 0)
        self.image_layout.setSpacing(3)
        self.image_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.container.setLayout(self.image_layout)

        self.setWidget(self.container)

        def create_shortcut(key_sequence: str, func: Any, name: str | None = None) -> None:  # noqa: ANN401
            shortcut = QShortcut(QKeySequence(key_sequence), self)
            if name is not None:
                shortcut.setObjectName(name)
            shortcut.activated.connect(func)

        create_shortcut("Ctrl+A", self.highlight_all, "Highlight all images")
        create_shortcut("Right", lambda: self.arrow_pressed("right"), "Next image")
        create_shortcut(
            "Shift+Right",
            lambda: self.arrow_pressed("right", shift=True),
            "Extend selection right",
        )
        create_shortcut("Left", lambda: self.arrow_pressed("left"), "Previous image")
        create_shortcut(
            "Shift+Left",
            lambda: self.arrow_pressed("left", shift=True),
            "Extend selection left",
        )
        create_shortcut("Home", lambda: self.select_boundary("first"), "First image")
        create_shortcut(
            "Shift+Home",
            lambda: self.select_boundary("first", shift=True),
            "Extend selection to first image",
        )
        create_shortcut("End", lambda: self.select_boundary("last"), "Last image")
        create_shortcut(
            "Shift+End",
            lambda: self.select_boundary("last", shift=True),
            "Extend selection to last image",
        )

        self.horizontalScrollBar().valueChanged.connect(self.check_visible)
        self.horizontalScrollBar().rangeChanged.connect(self.check_visible)

    def resizeEvent(self, event: Any) -> None:  # noqa: ANN401, D102
        anchor = self._center_thumbnail()
        super().resizeEvent(event)
        self._update_thumbnail_sizes()
        if anchor is not None:
            self._resize_generation += 1
            generation = self._resize_generation
            QTimer.singleShot(0, lambda: self._restore_resize_anchor(anchor, generation))

    def sizeHint(self) -> Any:  # noqa: ANN401, D102
        return QSize(super().sizeHint().width(), self.height_hint)

    def clear_images(self) -> None:
        """Remove all thumbnails from the image bar."""
        self._load_generation += 1
        for label in self._pending_labels:
            label.loading = False
        self._pending_labels = []
        for i in reversed(range(self.image_layout.count())):
            widget = self.image_layout.takeAt(i).widget()
            widget.deleteLater()
        self.image_labels = []
        self._labels_by_image_name = {}
        self.highlighted_labels = set()
        self.selected_label = None

    def _state_for_label(self, label: Any) -> str:  # noqa: ANN401
        if label == self.selected_label:
            return "selected"
        if label in self.highlighted_labels:
            return "highlighted"
        return "default"

    def refresh_thumbnail_states(self) -> None:
        """Refresh selection and settings indicators for every thumbnail."""
        for label in self.image_labels:
            self._refresh_thumbnail_state(label)

    def _refresh_thumbnail_state(self, label: Any) -> None:  # noqa: ANN401
        """Refresh the visual state for one thumbnail."""
        label.set_state(self._state_for_label(label))
        profile = self.settings_images.get(label.image_path.split("/")[-1])
        color = self.profile_colors.get(profile)
        label.set_settings_profile(profile, color)

    def _refresh_thumbnail_states(self, labels: Any) -> None:  # noqa: ANN401
        """Refresh only thumbnails whose visual state may have changed."""
        for label in labels:
            self._refresh_thumbnail_state(label)

    def _refresh_thumbnail_settings(self, image_names: Any) -> None:  # noqa: ANN401
        """Refresh profile indicators for thumbnails with the given basenames."""
        for image_name in image_names:
            for label in self._labels_by_image_name.get(image_name, ()):
                self._refresh_thumbnail_state(label)

    def set_settings_images(self, image_profiles: Any) -> None:  # noqa: ANN401
        """Replace thumbnail profile assignments and refresh only changed dots."""
        settings_images = {
            image_path.split("/")[-1]: profile for image_path, profile in image_profiles.items()
        }
        if settings_images == self.settings_images:
            return
        changed_names = {
            image_name
            for image_name in self.settings_images.keys() | settings_images.keys()
            if self.settings_images.get(image_name) != settings_images.get(image_name)
        }
        self.settings_images = settings_images
        self._refresh_thumbnail_settings(changed_names)

    def set_image_profiles(self, image_profiles: Any) -> None:  # noqa: ANN401
        """Update profile assignments for only the specified image basenames."""
        changed_names = set()
        for image_name, profile in image_profiles.items():
            image_name = image_name.split("/")[-1]
            if profile is None:
                if image_name in self.settings_images:
                    self.settings_images.pop(image_name)
                    changed_names.add(image_name)
            elif self.settings_images.get(image_name) != profile:
                self.settings_images[image_name] = profile
                changed_names.add(image_name)
        self._refresh_thumbnail_settings(changed_names)

    def set_profile_colors(self, profile_colors: Any) -> None:  # noqa: ANN401
        """Update the colors used by image profile indicators."""
        if profile_colors == self.profile_colors:
            return
        self.profile_colors = profile_colors
        self.refresh_thumbnail_states()

    def load_images(self, image_paths: Any) -> None:  # noqa: ANN401
        """Load thumbnails for a sorted collection of image paths."""
        self.clear_images()
        for img_path in sorted(image_paths, key=lambda x: x.split("/")[-1]):
            label = Thumbnail(img_path, self)
            label.mousePressEvent = lambda event, lbl=label: self.label_mouse_event(event, lbl)
            self.image_layout.addWidget(label)
            self.image_labels.append(label)
            self._labels_by_image_name.setdefault(img_path.split("/")[-1], []).append(label)
        self._update_thumbnail_sizes()
        self.refresh_thumbnail_states()

        if self.image_labels:
            self.select_image(self.image_labels[0])

        QTimer.singleShot(0, self.check_visible)

    def _update_thumbnail_sizes(self) -> None:
        """Size all thumbnail tiles to the available image-bar height."""
        side = max(1, self.viewport().height())
        for label in self.image_labels:
            if label.size() != QSize(side, side):
                label.setFixedSize(side, side)

    def _center_thumbnail(self) -> Any:  # noqa: ANN401
        """Return the thumbnail currently closest to the viewport center."""
        if not self.image_labels:
            return None
        center_x = self.horizontalScrollBar().value() + self.viewport().width() / 2
        return min(
            self.image_labels,
            key=lambda label: abs(label.x() + label.width() / 2 - center_x),
        )

    def _restore_resize_anchor(self, label: Any, generation: Any) -> None:  # noqa: ANN401
        """Keep the same thumbnail centered after the layout has resized."""
        if generation != self._resize_generation or label not in self.image_labels:
            return
        center_x = label.mapTo(self.container, label.rect().center()).x()
        self.horizontalScrollBar().setValue(round(center_x - self.viewport().width() / 2))

    def label_mouse_event(self, event: Any, label: Any) -> None:  # noqa: ANN401
        """Handle mouse selection and copy-settings actions on a thumbnail."""
        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.highlight_image(label)
            elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.highlight_shift(label)
            else:
                self.select_image(label)
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.copy_settings.emit(label.image_path)

    def highlight_shift(self, label: Any) -> None:  # noqa: ANN401
        """Extend the highlighted range from the selected image to a label."""
        if self.selected_label is None or self.selected_label == label:
            return
        selected_index = self.image_labels.index(self.selected_label)
        clicked_index = self.image_labels.index(label)
        previous_highlights = self.highlighted_labels
        self.highlighted_labels = {
            self.image_labels[index]
            for index in range(
                min(selected_index, clicked_index),
                max(selected_index, clicked_index) + 1,
            )
        }
        self._refresh_thumbnail_states(previous_highlights ^ self.highlighted_labels)

    def highlight_image(self, label: Any, friendly: Any = False) -> None:  # noqa: ANN401
        """Toggle one image in the highlighted selection."""
        if self.selected_label != label:
            if label in self.highlighted_labels and not friendly:
                self.highlighted_labels.remove(label)
            else:
                self.highlighted_labels.add(label)
            self._refresh_thumbnail_state(label)

    def highlight_all(self) -> None:
        """Select or clear all thumbnails."""
        if len(self.highlighted_labels) == len(self.image_labels):
            self.highlighted_labels = set()
        else:
            self.highlighted_labels = set(self.image_labels)
        self.refresh_thumbnail_states()

    def select_image(self, label: Any) -> None:  # noqa: ANN401
        """Select an image and emit its path to update the application."""
        if label == self.selected_label:
            return
        previous_selected = self.selected_label
        changed_labels = set()
        if self.selected_label:
            if label in self.highlighted_labels:
                self.highlighted_labels.add(label)
            else:
                changed_labels.update(self.highlighted_labels - {label})
                self.highlighted_labels = {label}
        elif label not in self.highlighted_labels:
            changed_labels.update(self.highlighted_labels - {label})
            self.highlighted_labels = {label}
        self.selected_label = label
        if previous_selected is not None:
            changed_labels.add(previous_selected)
        changed_labels.add(label)
        self._refresh_thumbnail_states(changed_labels)
        self.image_changed.emit(label.image_path)
        self.ensure_visible(label)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: D102  # noqa: ANN401
        delta = event.angleDelta().y()
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta)

    def current_image(self) -> Any:  # noqa: ANN401
        """Return the path of the currently selected image, if any."""
        if self.selected_label is None:
            return None
        else:
            return self.selected_label.image_path

    def arrow_pressed(self, key: Any, shift: Any = False) -> None:  # noqa: ANN401
        """Move selection with the left or right arrow key."""
        if not self.image_labels:
            return

        if self.selected_label in self.image_labels:
            current_index = self.image_labels.index(self.selected_label)
        else:
            current_index = -1

        if key == "right":
            target_index = current_index + 1 if current_index < len(self.image_labels) - 1 else 0
        elif key == "left":
            target_index = current_index - 1 if current_index > 0 else -1
        else:
            return
        if shift:
            self.highlight_image(self.image_labels[target_index], friendly=True)
        self.select_image(self.image_labels[target_index])

    def ensure_visible(self, label: Any) -> None:  # noqa: ANN401
        """Scrolls the view to make sure the selected image is visible."""
        x = label.pos().x()
        label_width = label.width()
        area_width = self.width()
        scrollbar_x = self.horizontalScrollBar().value()
        if x < scrollbar_x:
            self.horizontalScrollBar().setValue(x - label_width)
        elif x + label_width > scrollbar_x + area_width:
            self.horizontalScrollBar().setValue(x - area_width + 2 * label_width)

    def get_highlighted(self) -> Any:  # noqa: ANN401
        """Return sorted paths for all highlighted images."""
        return sorted([label.image_path for label in self.highlighted_labels])

    def get_all(self) -> Any:  # noqa: ANN401
        """Return paths for all loaded images."""
        return [label.image_path for label in self.image_labels]

    def close_labels(self, labels: Any) -> Any:  # noqa: ANN401
        """Close thumbnails and return the index for the next selection."""
        # Copy labels to avoid modifying the iterable while iterating
        labels_to_close = list(labels)

        if self.selected_label is not None:
            new_selected = self.image_labels.index(self.selected_label)
        else:
            new_selected = None

        for image_label in labels_to_close:
            # skip labels that are no longer present
            if image_label not in self.image_labels:
                continue
            index = self.image_labels.index(image_label)
            # Remove widget from layout and list
            widget = self.image_layout.itemAt(index).widget()
            if widget is not None:
                widget.setParent(None)
            self.image_labels.pop(index)
            image_name = image_label.image_path.split("/")[-1]
            matching_labels = self._labels_by_image_name.get(image_name, [])
            if image_label in matching_labels:
                matching_labels.remove(image_label)
            if not matching_labels:
                self._labels_by_image_name.pop(image_name, None)
            if image_label in self._pending_labels:
                self._pending_labels.remove(image_label)
                image_label.loading = False
            if image_label == self.selected_label:
                self.selected_label = None
            self.highlighted_labels.discard(image_label)
            if new_selected is not None and index <= new_selected and (index or new_selected):
                if index < new_selected:
                    new_selected -= 1
                if new_selected >= len(self.image_labels) - 1:
                    new_selected = len(self.image_labels) - 1
        self._dispatch_thumbnail_loads()
        self.refresh_thumbnail_states()
        QTimer.singleShot(0, self.check_visible)
        # Notify listeners if the bar is now empty
        if not self.image_labels:
            self.images_empty.emit()
        return new_selected

    def close_highlighted(self) -> None:
        """Close every highlighted thumbnail."""
        new_selected = self.close_labels(self.highlighted_labels)
        self.highlighted_labels = set()
        if self.image_labels:
            self.select_image(self.image_labels[new_selected])

    def deselect_all(self) -> None:
        """Reset the selection while preserving the current image."""
        previous_highlights = self.highlighted_labels
        if self.selected_label is not None:
            self.highlighted_labels = {self.selected_label}
        else:
            self.highlighted_labels = set()
        self._refresh_thumbnail_states(previous_highlights ^ self.highlighted_labels)

    def close_single_image(self, src: Any) -> None:  # noqa: ANN401
        """Close the thumbnail matching an image path."""
        for label in self.image_labels:
            if label.image_path == src:
                new_selected = self.close_labels(
                    [
                        label,
                    ]
                )
                if new_selected is not None and self.image_labels:
                    self.select_image(self.image_labels[new_selected])
                return

    def check_visible(self) -> None:
        """Queue thumbnails near the visible viewport without blocking the GUI."""
        if not self.image_labels:
            return

        side = max(1, self.viewport().height())
        stride = side + self.image_layout.spacing()
        scroll_x = self.horizontalScrollBar().value()
        viewport_width = self.viewport().width()
        buffer = 120

        # Tiles are laid out from x=0 with a fixed square size and spacing.
        first_index = max(0, (scroll_x - buffer - side) // stride + 1)
        right_edge = scroll_x + viewport_width + buffer
        end_index = min(len(self.image_labels), (right_edge + stride - 1) // stride)
        nearby_labels = self.image_labels[first_index:end_index]

        nearby_set = set(nearby_labels)
        previous_pending = self._pending_labels
        self._pending_labels = [label for label in previous_pending if label in nearby_set]
        for label in previous_pending:
            if label not in nearby_set:
                label.loading = False
        for label in nearby_labels:
            if not (label.loaded or label.loading or label.failed):
                label.loading = True
                self._pending_labels.append(label)
        self._dispatch_thumbnail_loads()

    def _dispatch_thumbnail_loads(self) -> None:
        """Start only a small number of nearby loads at a time."""
        while self._pending_labels and self._active_loads < self.threadpool.maxThreadCount():
            label = self._pending_labels.pop(0)
            worker = _ThumbnailLoader(label.image_path, self._load_generation)
            worker.signals.loaded.connect(self._thumbnail_loaded)
            worker.signals.failed.connect(self._thumbnail_failed)
            self._active_loads += 1
            self.threadpool.start(worker)

    def _thumbnail_loaded(
        self,
        image_path: Any,  # noqa: ANN401
        generation: Any,  # noqa: ANN401
        image: Any,  # noqa: ANN401
    ) -> None:
        """Apply a decoded thumbnail if it still belongs to the current image list."""
        self._active_loads -= 1
        if generation != self._load_generation:
            self._dispatch_thumbnail_loads()
            return
        for label in self.image_labels:
            if label.image_path == image_path:
                label.loading = False
                label.loaded = True
                label.setPixmap(QPixmap.fromImage(image))
                break
        self._dispatch_thumbnail_loads()

    def _thumbnail_failed(self, image_path: Any, generation: Any) -> None:  # noqa: ANN401
        """Keep failed thumbnails as placeholders and avoid repeatedly retrying them."""
        self._active_loads -= 1
        if generation != self._load_generation:
            self._dispatch_thumbnail_loads()
            return
        for label in self.image_labels:
            if label.image_path == image_path:
                label.loading = False
                label.failed = True
                break
        self._dispatch_thumbnail_loads()

    def select_boundary(self, boundary: str, shift: bool = False) -> None:
        """Select the first or last image in the bar."""
        if not self.image_labels:
            return

        target_index = 0 if boundary == "first" else len(self.image_labels) - 1
        target_label = self.image_labels[target_index]

        if shift and self.selected_label is not None and self.selected_label != target_label:
            selected_index = self.image_labels.index(self.selected_label)
            previous_highlights = self.highlighted_labels
            self.highlighted_labels = {
                self.image_labels[index]
                for index in range(
                    min(selected_index, target_index),
                    max(selected_index, target_index) + 1,
                )
            }
            self._refresh_thumbnail_states(previous_highlights ^ self.highlighted_labels)

        self.select_image(target_label)
