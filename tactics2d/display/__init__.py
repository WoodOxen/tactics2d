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
    from .converter import SceneSnapshotConverter
    from .factory import create_display_backend
    from .recorder import FrameCollector, FrameExporter, GifRecorder

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "DisplayBackend": ".backend",
        "FrameCollector": ".recorder",
        "FrameExporter": ".recorder",
        "GifRecorder": ".recorder",
        "NullBackend": ".backend",
        "SceneSnapshotConverter": ".converter",
        "create_display_backend": ".factory",
    },
    submodules=("backends", "renderers", "sensor"),
)

__all__ = [
    "CameraMetadata",
    "DisplayBackend",
    "FrameCollector",
    "FrameExporter",
    "GifRecorder",
    "NullBackend",
    "ParticipantElement",
    "PointCloudElement",
    "RoadElement",
    "SceneSnapshot",
    "SceneSnapshotConverter",
    "TrafficLightState",
    "create_display_backend",
]
