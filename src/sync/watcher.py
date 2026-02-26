"""Filesystem watcher for vault-kb using the watchdog library."""

from __future__ import annotations

import os
import threading
from typing import Callable, List, Optional

from watchdog.events import (
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
    FileSystemEvent,
    FileSystemEventHandler,
)
from watchdog.observers import Observer

from src.utils.logging import get_logger

logger = get_logger(__name__)

OnEventCallback = Callable[[str], None]


class _DebounceTimer:
    """Fire *callback* once after *delay* seconds with no new events.

    If a new event arrives before the timer fires, the timer is reset.
    """

    def __init__(self, delay: float, callback: Callable[[], None]) -> None:
        self._delay = delay
        self._callback = callback
        self._timer: Optional[threading.Timer] = None
        self._lock = threading.Lock()

    def trigger(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._delay, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self) -> None:
        with self._lock:
            self._timer = None
        self._callback()

    def cancel(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None


class _VaultEventHandler(FileSystemEventHandler):
    """Translate watchdog events into vault-kb callbacks with debouncing."""

    def __init__(
        self,
        exclude_folders: List[str],
        debounce_seconds: float,
        on_create: OnEventCallback,
        on_modify: OnEventCallback,
        on_delete: OnEventCallback,
    ) -> None:
        super().__init__()
        self._exclude = set(exclude_folders)
        self._debounce = debounce_seconds
        self._on_create = on_create
        self._on_modify = on_modify
        self._on_delete = on_delete

        # Per-path debounce timers: path -> (event_type, timer)
        self._pending: dict[str, tuple[str, _DebounceTimer]] = {}
        self._lock = threading.Lock()

    def _is_excluded(self, path: str) -> bool:
        parts = path.replace("\\", "/").split("/")
        return any(p in self._exclude for p in parts)

    def _is_markdown(self, path: str) -> bool:
        return path.endswith(".md")

    def _schedule(self, event_type: str, path: str) -> None:
        """Schedule a debounced callback for *path*."""
        if not self._is_markdown(path) or self._is_excluded(path):
            return

        with self._lock:
            existing = self._pending.get(path)
            if existing:
                old_type, old_timer = existing
                old_timer.cancel()
            # Delete always wins; otherwise latest event type wins.
            etype = event_type
            if existing and existing[0] == "delete" and event_type != "delete":
                etype = "delete"

            timer = _DebounceTimer(
                self._debounce,
                callback=lambda p=path, et=etype: self._fire(p, et),
            )
            self._pending[path] = (etype, timer)
            timer.trigger()

    def _fire(self, path: str, event_type: str) -> None:
        with self._lock:
            self._pending.pop(path, None)
        logger.debug(
            "Watcher firing event",
            extra={"event_type": event_type, "path": path},
        )
        try:
            if event_type == "create":
                self._on_create(path)
            elif event_type == "modify":
                self._on_modify(path)
            elif event_type == "delete":
                self._on_delete(path)
        except Exception as exc:
            logger.error(
                "Watcher callback raised exception",
                extra={"event_type": event_type, "path": path, "error": str(exc)},
            )

    # ------------------------------------------------------------------
    # watchdog event handlers
    # ------------------------------------------------------------------

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule("create", event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule("modify", event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule("delete", event.src_path)

    def on_moved(self, event: FileMovedEvent) -> None:
        if not event.is_directory:
            # Treat the old path as deleted and the new path as created.
            self._schedule("delete", event.src_path)
            self._schedule("create", event.dest_path)


class VaultWatcher:
    """Watch an Obsidian vault directory for file changes.

    Parameters
    ----------
    vault_path:
        Root directory to watch recursively.
    exclude_folders:
        Folder names to ignore (matched against path components).
    debounce_seconds:
        How long to wait after the last event before triggering the callback.
    on_create:
        Called with the path of a newly created ``.md`` file.
    on_modify:
        Called with the path of a modified ``.md`` file.
    on_delete:
        Called with the path of a deleted ``.md`` file.
    """

    def __init__(
        self,
        vault_path: str,
        exclude_folders: List[str],
        on_create: OnEventCallback,
        on_modify: OnEventCallback,
        on_delete: OnEventCallback,
        debounce_seconds: float = 1.5,
    ) -> None:
        self._vault_path = vault_path
        self._observer = Observer()
        handler = _VaultEventHandler(
            exclude_folders=exclude_folders,
            debounce_seconds=debounce_seconds,
            on_create=on_create,
            on_modify=on_modify,
            on_delete=on_delete,
        )
        self._observer.schedule(handler, path=vault_path, recursive=True)

    def start(self) -> None:
        """Start the background observer thread."""
        self._observer.start()
        logger.info("VaultWatcher started", extra={"vault_path": self._vault_path})

    def stop(self) -> None:
        """Stop the observer thread and wait for it to finish."""
        self._observer.stop()
        self._observer.join()
        logger.info("VaultWatcher stopped")
