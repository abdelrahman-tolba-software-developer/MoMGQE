"""Logging helpers for MoMQGE.

Library code MUST NOT call ``print()``; it MUST use the logger returned by
:func:`get_logger` so that every run emits the telemetry docs/03 §11.1 requires and so
that a single call to :func:`setup_logging` redirects the whole package.

Two sinks are provided:

* the standard :mod:`logging` hierarchy, rooted at the ``momqge`` package logger;
* :class:`JsonlMetricWriter`, an append-only JSON Lines sink for the per-step metrics
  that docs/03 §11.2 stores under ``metrics/`` in a checkpoint.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

__all__ = ["JsonlMetricWriter", "get_logger", "setup_logging"]

_PACKAGE_LOGGER_NAME = "momqge"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


def _make_stream_handler() -> logging.StreamHandler[Any]:
    """Return a stderr stream handler with the project format.

    Returns:
        A configured :class:`logging.StreamHandler` writing to ``sys.stderr``.
    """
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    return handler


def _make_file_handler(log_file: str | Path) -> logging.FileHandler:
    """Return a file handler for ``log_file``, creating parent directories.

    Args:
        log_file: Destination path for the log file.

    Returns:
        A configured :class:`logging.FileHandler` opened in append mode.
    """
    path = Path(log_file)
    if str(path.parent) != "":
        path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    return handler


def _has_effective_handler(logger: logging.Logger) -> bool:
    """Return whether a record emitted on ``logger`` would reach any handler.

    Args:
        logger: The logger to inspect, including its ancestors.

    Returns:
        ``True`` when the logger or one of its propagating ancestors owns a handler.
    """
    current: logging.Logger | None = logger
    while current is not None:
        if current.handlers:
            return True
        if not current.propagate:
            break
        current = current.parent
    return False


def _attach_file_handler(logger: logging.Logger, log_file: str | Path) -> None:
    """Attach a file handler to ``logger`` unless one already targets the same path.

    Args:
        logger: The logger to extend.
        log_file: Destination path for the log file.
    """
    target = Path(log_file).resolve()
    for existing in logger.handlers:
        if isinstance(existing, logging.FileHandler):
            if Path(existing.baseFilename).resolve() == target:
                return
    logger.addHandler(_make_file_handler(log_file))


def setup_logging(level: int = logging.INFO, log_file: str | Path | None = None) -> None:
    """Configure the ``momqge`` package logger.

    Calling this repeatedly is safe: handlers are only added when missing, so a second
    call with a different level changes the level without duplicating output.

    Args:
        level: Minimum level for the package logger.
        log_file: Optional file to mirror records into, in addition to stderr.
    """
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    logger.setLevel(level)
    if not any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    ):
        logger.addHandler(_make_stream_handler())
    if log_file is not None:
        _attach_file_handler(logger, log_file)
    # Records already reach the package handler; forwarding them to the root logger
    # would print everything twice in an application that also configures logging.
    logger.propagate = False


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Return a project logger, attaching a handler when none is reachable.

    Args:
        name: Logger name, normally ``__name__`` of the calling module.
        level: Minimum level for the returned logger.
        log_file: Optional file to mirror this logger's records into.

    Returns:
        The configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not _has_effective_handler(logger):
        logger.addHandler(_make_stream_handler())
    if log_file is not None:
        _attach_file_handler(logger, log_file)
    return logger


def _json_default(value: Any) -> Any:
    """Convert a non-JSON-native scalar to a JSON-serialisable value.

    Args:
        value: The object :mod:`json` could not serialise.

    Returns:
        A Python scalar for objects exposing ``.item()`` (NumPy scalars, single-element
        tensors) or a string for paths.

    Raises:
        TypeError: If the object has no lossless JSON representation.
    """
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


class JsonlMetricWriter:
    """Append-only JSON Lines metric sink, usable as a context manager.

    One JSON object is written per line, which is the format docs/03 §11.2 stores under
    ``metrics/`` in a checkpoint. Records are flushed after every write so that a crashed
    run still leaves usable telemetry.
    """

    def __init__(self, path: str | Path) -> None:
        """Create a writer for ``path``.

        The file is opened lazily on first use (or on ``__enter__``), so constructing a
        writer never creates an artifact by itself.

        Args:
            path: Destination JSON Lines file; parent directories are created on open.
        """
        self._path = Path(path)
        self._handle: TextIO | None = None

    @property
    def path(self) -> Path:
        """Return the destination path.

        Returns:
            The JSON Lines file this writer appends to.
        """
        return self._path

    def __enter__(self) -> JsonlMetricWriter:
        """Open the sink and return ``self``.

        Returns:
            This writer, with the underlying file open.
        """
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the sink, whether or not the block raised.

        Args:
            exc_type: Exception class raised in the block, if any.
            exc: The exception instance, if any.
            traceback: The exception traceback, if any.
        """
        self.close()

    def log(self, record: Mapping[str, Any]) -> None:
        """Append one record as a single JSON line.

        Args:
            record: The metric record; keys are preserved in insertion order.
        """
        handle = self._ensure_open()
        handle.write(json.dumps(dict(record), default=_json_default))
        handle.write("\n")
        handle.flush()

    def close(self) -> None:
        """Close the underlying file if it is open."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _ensure_open(self) -> TextIO:
        """Open the file if needed and return the handle.

        Returns:
            The open text handle.
        """
        if self._handle is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open("a", encoding="utf-8")
        return self._handle
