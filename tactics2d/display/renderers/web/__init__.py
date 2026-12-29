# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Web (browser) renderer module."""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

if TYPE_CHECKING:
    from .renderer import (
        FrontendRenderer,
        FrontendServer,
        start_server_process,
        stop_server_process,
    )
    from .server import run_server

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "FrontendRenderer": ".renderer",
        "FrontendServer": ".renderer",
        "run_server": ".server",
        "start_server_process": ".renderer",
        "stop_server_process": ".renderer",
    },
)

__all__ = [
    "FrontendRenderer",
    "FrontendServer",
    "run_server",
    "start_server_process",
    "stop_server_process",
]
