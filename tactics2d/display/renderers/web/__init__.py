# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Web (browser) renderer module."""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

if TYPE_CHECKING:
    from .preview import build_map_preview_sensor, ensure_frontend_server, stream_levelx_preview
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
        "build_map_preview_sensor": ".preview",
        "ensure_frontend_server": ".preview",
        "run_server": ".server",
        "start_server_process": ".renderer",
        "stop_server_process": ".renderer",
        "stream_levelx_preview": ".preview",
    },
    submodules=("preview", "renderer", "server"),
)

__all__ = [
    "FrontendRenderer",
    "FrontendServer",
    "build_map_preview_sensor",
    "ensure_frontend_server",
    "run_server",
    "start_server_process",
    "stop_server_process",
    "stream_levelx_preview",
]
