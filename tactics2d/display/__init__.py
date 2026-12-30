# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Render scene snapshots through a common `DisplayBackend` interface.

Call `reset()` before rendering the first frame of a scene. Pass each
`SceneSnapshot` to `render()`, then release the backend with `close()`.
"""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .backend import DisplayBackend, NullBackend
from .factory import create_display_backend
from .recorder import FrameCollector, FrameExporter, GifRecorder
from .snapshot import (
    CameraMetadata,
    ParticipantElement,
    PointCloudElement,
    RoadElement,
    SceneSnapshot,
    TrafficLightState,
)

if TYPE_CHECKING:
    from .converter import SceneSnapshotConverter

# Rendering an existing snapshot does not need the map, sensors or participants.
_LAZY = {"SceneSnapshotConverter": ".converter"}

__getattr__, __dir__ = lazy_exports(globals(), _LAZY)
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
    "TrafficLightState",
    "create_display_backend",
    *_LAZY,
]
