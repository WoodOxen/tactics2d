# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Collision implementation."""


from typing import Optional

from shapely.geometry import Polygon
from shapely.strtree import STRtree

from tactics2d.geometry import spatial
from tactics2d.map.element.map import HAS_STRTREE

from .event_base import EventBase


class DynamicCollision(EventBase):
    """Detect collisions between the ego vehicle and other participants.

    Bodies are tested as oriented boxes through `spatial.boxes_overlap()`,
    which is exact for rectangles and needs no polygon construction, so the
    detector is usable in a per-frame loop over raw agent footprints.
    """

    def __init__(self, margin: float = 1.0):
        """Initialize the detector.

        Args:
            margin: Shrink factor applied to both bodies before testing, so
                contacts that merely graze are reported as collision-free.
                Defaults to 1.0.
        """
        super().__init__()
        self.margin = margin

    def update(self, agent_box, other_boxes, margin: Optional[float] = None) -> bool:
        """Check the agent's footprint against the other agents' footprints.

        Args:
            agent_box (Sequence[float]): `(x, y, yaw, length, width)` in meters with yaw
                in radians.
            other_boxes (Iterable[Sequence[float]]): Other footprints in the same format.
            margin (float, optional): Shrink factor for this call, overriding
                the instance default. Defaults to None.

        Returns:
            True when the agent's footprint overlaps any of the others.
        """
        margin = self.margin if margin is None else margin
        return any(spatial.boxes_overlap(agent_box, other, margin) for other in other_boxes)

    def reset(self):
        """Keep the configured margin. This detector stores no collision history."""
        return


class StaticCollision(EventBase):
    """Detect collisions between the ego vehicle and static objects.

    A Shapely ``STRtree`` is built once over the static-object geometries and
    queried with the agent bounding box per update, so the exact ``intersects``
    check runs only on candidates instead of every static object.
    """

    def __init__(self, static_objects: list = None):
        super().__init__()
        self.static_objects = static_objects
        self._static_index = None
        self._static_geometries = []
        self._build_index()

    def _build_index(self):
        """(Re)build the spatial index over the current static objects."""
        self._static_geometries = [
            obj.geometry for obj in (self.static_objects or []) if obj.geometry is not None
        ]
        if HAS_STRTREE and self._static_geometries:
            self._static_index = STRtree(self._static_geometries)
        else:
            self._static_index = None

    def update(self, agent_pose: Polygon) -> bool:
        """Return whether the agent's footprint intersects any static object."""
        if self._static_index is not None:
            for idx in self._static_index.query(agent_pose):
                if agent_pose.intersects(self._static_geometries[idx]):
                    return True
            return False

        collide = False
        for static_object in self.static_objects:
            if agent_pose.intersects(static_object.geometry):
                collide = True
                break
        return collide

    def reset(self, static_objects=None):
        """Replace the static objects and rebuild the index from their geometries."""
        self.static_objects = static_objects
        self._build_index()
