# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Collect per-request intersection construction counters."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_metrics = ContextVar("intersection_construction_metrics", default=None)


@contextmanager
def collect_construction_metrics():
    """Collect connector-search counters for one construction request."""
    metrics = {}
    token = _metrics.set(metrics)
    try:
        yield metrics
    finally:
        _metrics.reset(token)


def record_construction_metric(name: str, value: int = 1) -> None:
    """Add a connector-search counter when collection is active."""
    metrics = _metrics.get()
    if metrics is not None:
        metrics[name] = metrics.get(name, 0) + value
