# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bounded, ordered execution for offline scenario batches."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager

from tactics2d.participant.trajectory.sampling import integer as _integer

_worker_function = None


def _init_process(function):
    # Install the recording once per worker. Tasks carry only time and participant IDs.
    global _worker_function
    _worker_function = function


def _process(item):
    if _worker_function is None:
        raise RuntimeError("Scenario worker has not been initialized")
    return _worker_function(item)


def _ordered(pool, function, items, workers):
    pending = deque()
    try:
        for item in items:
            pending.append(pool.submit(function, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


@contextmanager
def ordered_map(function, items, workers, backend="thread"):
    """Keep the queue bounded even on Python versions with eager Executor.map."""
    workers = _integer(workers, "workers")
    if workers < 1 or backend not in ("thread", "process"):
        raise ValueError("Use positive workers and backend 'thread' or 'process'")
    if workers == 1:
        yield map(function, items)
    elif backend == "thread":
        with ThreadPoolExecutor(workers) as pool:
            yield _ordered(pool, function, items, workers)
    else:
        with ProcessPoolExecutor(workers, initializer=_init_process, initargs=(function,)) as pool:
            yield _ordered(pool, _process, items, workers)
