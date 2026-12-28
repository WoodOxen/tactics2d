# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reuse connector work across junction layout trials."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

from shapely import symmetric_difference

_active = ContextVar("junction_construction_cache", default=None)


@contextmanager
def reuse_construction():
    """Scope deterministic layout search and bounded reuse to one request."""
    token = _active.set(
        dict(
            bundles=OrderedDict(),
            exact_bundles=OrderedDict(),
            pavement_changes=lru_cache(3)(symmetric_difference),
            failures={},
            continuous_recovery=False,
        )
    )
    try:
        yield
    finally:
        _active.reset(token)


def construction_cache():
    """Return the active request cache, or None outside a layout search."""
    return _active.get()


@contextmanager
def continuous_recovery():
    """Enable one final continuous recovery after layout search is exhausted."""
    state = _active.get()
    if state is None:
        yield
        return
    previous = state["continuous_recovery"]
    state["continuous_recovery"] = True
    try:
        yield
    finally:
        state["continuous_recovery"] = previous
