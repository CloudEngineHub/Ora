"""Opt-in server latency timestamps, written outside inference/event-loop threads."""

from __future__ import annotations

import atexit
import json
import logging
import os
import time
from logging.handlers import QueueHandler, QueueListener
from pathlib import Path
from queue import SimpleQueue
from typing import Any

_logger = logging.getLogger(__name__)
_logger.setLevel(logging.WARNING)


def trace_latency(
    stage: str,
    session_id: str,
    observation_seq: int | None,
    *,
    timestamp_ns: int | None = None,
    **fields: Any,
) -> None:
    """Record one server-clock timestamp correlated by session and observation."""
    if _logger.isEnabledFor(logging.INFO):
        _logger.info(
            json.dumps(
                {
                    "stage": stage,
                    "session_id": session_id,
                    "observation_seq": observation_seq,
                    "monotonic_ns": time.monotonic_ns() if timestamp_ns is None else timestamp_ns,
                    **fields,
                }
            )
        )


def configure_latency_trace(path: Path) -> None:
    """Append JSONL through a logging queue; never log image or token payloads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    output = logging.FileHandler(path)
    output.setFormatter(logging.Formatter("%(message)s"))
    queue = SimpleQueue()
    _logger.addHandler(QueueHandler(queue))
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    listener = QueueListener(queue, output)
    listener.start()
    atexit.register(listener.stop)
    trace_latency(
        "trace_started",
        "",
        None,
        unix_time_ns=time.time_ns(),
        pid=os.getpid(),
        source_file=__file__,
    )
