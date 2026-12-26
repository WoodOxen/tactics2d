# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Detect departures from the combined lane surface."""

from __future__ import annotations

from typing import Mapping

import shapely
from shapely.geometry import LinearRing, Polygon

from tactics2d.map.element import Lane

from .event_base import EventBase


class OffLane(EventBase):
    """Check the entire vehicle footprint against the union of lane surfaces.

    A vehicle may span adjoining lanes or touch the outer boundary. Detection
    is inactive until `reset()` receives lanes with surface geometry.
    """

    def __init__(self) -> None:
        self.lanes = None
        self._surface = None

    def update(self, agent_pose: Polygon | LinearRing) -> bool:
        """Return whether any part of the footprint lies outside the lane surface."""
        return self._surface is not None and not self._surface.covers(Polygon(agent_pose))

    def reset(self, lanes: Mapping[str, Lane]) -> None:
        """Rebuild the surface from a map's lane dictionary after a map change.

        For self-crossing track tiles, retain both lobes of the outline.
        Lanes with only a centerline contribute no area.
        """
        polygons = [Polygon(lane.geometry) for lane in lanes.values() if lane.geometry is not None]
        surface = shapely.union_all(shapely.make_valid(polygons))
        shapely.prepare(surface)
        self._surface = None if surface.is_empty else surface
        self.lanes = lanes
