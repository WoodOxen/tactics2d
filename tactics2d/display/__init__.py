# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Render scene snapshots through a common `DisplayBackend` interface.

Call `reset()` before rendering the first frame of a scene. Pass each
`SceneSnapshot` to `render()`, then release the backend with `close()`.
"""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .snapshot import (
    CameraMetadata,
    ParticipantElement,
    PointCloudElement,
    RoadElement,
    SceneSnapshot,
    TrafficLightState,
)

if TYPE_CHECKING:
    from .backend import DisplayBackend, NullBackend
    from .backends.matplotlib import MatplotlibBackend
    from .backends.pygame import PygameBackend
    from .backends.web import BrowserBackend
    from .converter import SceneSnapshotConverter
    from .factory import create_display_backend
    from .recorder import FrameCollector, FrameExporter, GifRecorder
    from .renderers import MatplotlibRenderer, PygameRenderer, RenderManager
    from .renderers.web import (
        FrontendRenderer,
        FrontendServer,
        build_map_preview_sensor,
        ensure_frontend_server,
        run_server,
        stream_levelx_preview,
    )

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "BrowserBackend": ".backends.web",
        "DisplayBackend": ".backend",
        "FrameCollector": ".recorder",
        "FrameExporter": ".recorder",
        "FrontendRenderer": ".renderers.web",
        "FrontendServer": ".renderers.web",
        "GifRecorder": ".recorder",
        "MatplotlibBackend": ".backends.matplotlib",
        "MatplotlibRenderer": ".renderers",
        "NullBackend": ".backend",
        "PygameBackend": ".backends.pygame",
        "PygameRenderer": ".renderers",
        "RenderManager": ".renderers",
        "SceneSnapshotConverter": ".converter",
        "build_map_preview_sensor": ".renderers.web",
        "create_display_backend": ".factory",
        "ensure_frontend_server": ".renderers.web",
        "run_server": ".renderers.web",
        "stream_levelx_preview": ".renderers.web",
    },
    submodules=("backend", "backends", "converter", "factory", "recorder", "renderers", "sensor"),
)

__all__ = [
    "BrowserBackend",
    "CameraMetadata",
    "DisplayBackend",
    "FrameCollector",
    "FrameExporter",
    "FrontendRenderer",
    "FrontendServer",
    "GifRecorder",
    "MatplotlibBackend",
    "MatplotlibRenderer",
    "NullBackend",
    "ParticipantElement",
    "PointCloudElement",
    "PygameBackend",
    "PygameRenderer",
    "RenderManager",
    "RoadElement",
    "SceneSnapshot",
    "SceneSnapshotConverter",
    "TrafficLightState",
    "build_map_preview_sensor",
    "create_display_backend",
    "ensure_frontend_server",
    "run_server",
    "stream_levelx_preview",
]
