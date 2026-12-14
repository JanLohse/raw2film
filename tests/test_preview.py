"""Tests for preview worker coordination."""

from typing import Any

import pytest

from raw2film.ui.preview import PreviewMixin


class _Signal:
    def connect(self, callback: Any) -> None:  # noqa: ANN401
        self.callback = callback


class _Worker:
    def __init__(self, function: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.signals = type("Signals", (), {"finished": _Signal()})()


class _ThreadPool:
    def __init__(self) -> None:
        self.workers = []

    def start(self, worker: Any) -> None:  # noqa: ANN401
        self.workers.append(worker)


class _PreviewHost(PreviewMixin):
    def __init__(self) -> None:
        self.running = True
        self.waiting = False
        self._pending_image_load = None
        self.threadpool = _ThreadPool()
        self.context_created = False

    def load_image_process(self, src: Any) -> None:  # noqa: ANN401
        pass

    def update_preview(self, src: Any = None) -> None:  # noqa: ANN401
        pass

    def create_context(self) -> None:
        self.context_created = True


@pytest.mark.component
def test_busy_preview_runs_latest_pending_image_load(monkeypatch: Any) -> None:  # noqa: ANN401
    """A busy preview preserves the latest selected image load and its arguments."""
    monkeypatch.setattr("raw2film.ui.preview.Worker", _Worker)
    host = _PreviewHost()

    host.start_worker(host.update_preview, src="/images/previous.raw")
    host.start_worker(host.load_image_process, src="/images/first.raw")
    host.start_worker(host.load_image_process, src="/images/selected.raw")
    host.update_finished()

    assert len(host.threadpool.workers) == 1
    worker = host.threadpool.workers[0]
    assert worker.function == host.load_image_process
    assert worker.args == ()
    assert worker.kwargs == {"src": "/images/selected.raw"}
    assert host._pending_image_load is None
    assert host.waiting


@pytest.mark.component
def test_pending_preview_runs_after_pending_image_load(monkeypatch: Any) -> None:  # noqa: ANN401
    """A coalesced preview update runs after the queued image load completes."""
    monkeypatch.setattr("raw2film.ui.preview.Worker", _Worker)
    host = _PreviewHost()

    host.start_worker(host.update_preview)
    host.start_worker(host.load_image_process, src="/images/selected.raw")
    host.update_finished()
    host.update_finished()

    assert [worker.function for worker in host.threadpool.workers] == [
        host.load_image_process,
        host.update_preview,
    ]
    assert host.threadpool.workers[1].kwargs == {}
    assert host.context_created
