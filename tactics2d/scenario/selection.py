# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spatial selection of participants using Shapely regions in map coordinates."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import Callable

from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from tactics2d.participant.element import ParticipantBase

ParticipantID = int | str


def check_id(pid):
    if isinstance(pid, bool) or not isinstance(pid, (str, Integral)):
        raise ValueError(f"Expected a string or integer ID, got {pid!r}")


def check_region(region):
    if (
        not isinstance(region, BaseGeometry)
        or region.is_empty
        or not region.is_valid
        or region.area <= 0
    ):
        raise ValueError("Expected a non-empty valid polygonal region in map coordinates")
    return region


class Region:
    """Construct regions in the same metric coordinate system as the participants and map."""

    @staticmethod
    def polygon(vertices):
        """Return a valid polygon from XY vertices in metres."""
        return check_region(Polygon(vertices))

    @staticmethod
    def bbox(min_x, max_x, min_y, max_y):
        """Return a rectangle using Map.query_bbox ordering, in metres."""
        if min_x >= max_x or min_y >= max_y:
            raise ValueError("Invalid bounds")
        return check_region(box(min_x, min_y, max_x, max_y))

    @staticmethod
    def circle(center, radius_m):
        """Buffer a centre point by a positive radius in metres."""
        return check_region(Point(center).buffer(radius_m))

    @staticmethod
    def from_trajectory(trajectory, buffer_m, time_range=None):
        """Buffer observed XY positions in an optional half-open millisecond interval."""
        points = [
            s.location
            for t, s in trajectory.history_states.items()
            if time_range is None or time_range[0] <= t < time_range[1]
        ]
        if not points:
            raise ValueError("No observations in the requested interval")
        line = Point(points[0]) if len(points) == 1 else LineString(points)
        return check_region(line.buffer(buffer_m))


@dataclass(frozen=True)
class ParticipantFilter:
    """Select actors by centre positions in metres, retaining all their in-window states.

    Use any_frame, all_frames or at_frame (absolute reference_time_ms). Limit by
    distance to the core, then stable typed ID. Mandatory IDs count toward max_count.
    A custom_filter receives an isolated participant and returns a boolean.
    """

    buffer_m: float = 0
    types: tuple | None = None
    min_duration_s: float = 0
    max_count: int | None = None
    selection_mode: str = "any_frame"
    reference_time_ms: int | None = None
    include_ids: tuple = ()
    exclude_ids: tuple = ()
    custom_filter: Callable[[ParticipantBase], bool] | None = None

    def __post_init__(self):
        if self.custom_filter is not None and not callable(self.custom_filter):
            raise ValueError("custom_filter must be callable")

    def select(self, actors, region, required, fps):
        """Return selected participants, raising ValueError on conflicting rules."""
        if not all(isfinite(x) and x >= 0 for x in (self.buffer_m, self.min_duration_s)):
            raise ValueError("Negative or non-finite participant buffer or duration")
        if self.selection_mode not in {"any_frame", "all_frames", "at_frame"}:
            raise ValueError("Unknown selection_mode")
        if self.selection_mode == "at_frame" and self.reference_time_ms is None:
            raise ValueError("at_frame requires reference_time_ms")
        if region is None and self.buffer_m:
            raise ValueError("A participant buffer requires a region")
        for ids in (self.include_ids, self.exclude_ids):
            if isinstance(ids, str):
                raise ValueError("Pass a collection of IDs, e.g. ['AV']")
            for pid in ids:
                check_id(pid)
        required = required.union(self.include_ids)
        if missing := required.difference(actors):
            raise ValueError(f"Required participants missing in window: {missing}")
        if conflict := required.intersection(self.exclude_ids):
            raise ValueError(f"Cannot exclude required participants: {conflict}")
        if self.max_count is not None and (
            not isinstance(self.max_count, int) or self.max_count < len(required)
        ):
            raise ValueError("max_count cannot drop required participants")
        candidates = []
        for pid, actor in actors.items():
            if pid in required or pid in self.exclude_ids:
                continue
            distance = self._distance(actor, region, fps)
            if distance is None:
                continue
            candidates.append((distance, type(pid).__name__, pid))
        available = None if self.max_count is None else self.max_count - len(required)
        chosen = required.union(row[2] for row in sorted(candidates)[:available])
        return {pid: p for pid, p in actors.items() if pid in chosen}

    def _distance(self, actor, region, fps):
        if self.types is not None and not {actor.type_, type(actor).__name__.lower()}.intersection(
            self.types
        ):
            return None
        states = actor.trajectory.history_states
        if len(states) / fps < self.min_duration_s:
            return None
        if self.custom_filter is not None and not self.custom_filter(actor):
            return None
        if self.selection_mode == "at_frame":
            if self.reference_time_ms not in states:
                return None
            observed = [states[self.reference_time_ms]]
        else:
            observed = states.values()
        distance = 0
        if region is not None:
            reduce_distance = max if self.selection_mode == "all_frames" else min
            distance = reduce_distance(region.distance(Point(s.location)) for s in observed)
            if distance > self.buffer_m:
                return None
        return distance
