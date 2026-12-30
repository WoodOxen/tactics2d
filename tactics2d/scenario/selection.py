# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spatial selection of participants using Shapely regions in map coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import nsmallest
from math import inf, isfinite
from numbers import Integral
from typing import Callable, Union

from shapely.geometry import LineString, Point, Polygon, box

from tactics2d.map.extraction.selection import check_region
from tactics2d.participant.element import ParticipantBase

ParticipantID = Union[int, str]


def check_id(pid):
    if isinstance(pid, bool) or not isinstance(pid, (str, Integral)):
        raise ValueError(f"Expected a string or integer ID, got {pid!r}")


class Region:
    """Construct regions in the same metric coordinate system as the participants and map."""

    @staticmethod
    def polygon(vertices):
        """Return a valid polygon from XY vertices in meters."""
        return check_region(Polygon(vertices))

    @staticmethod
    def bbox(min_x, max_x, min_y, max_y):
        """Return a rectangle using Map.query_bbox ordering, in meters."""
        if min_x >= max_x or min_y >= max_y:
            raise ValueError("Invalid bounds")
        return check_region(box(min_x, min_y, max_x, max_y))

    @staticmethod
    def circle(center, radius_m):
        """Buffer a center point by a positive radius in meters."""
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
    """Select participants by center position in meters, retaining all their in-window states.

    Use any_frame, all_frames or at_frame (absolute reference_time_ms). Limit by
    distance to the core, then stable typed ID. Mandatory IDs count toward max_count.
    A custom_filter takes a participant and returns a boolean. ScenarioBuilder
    passes window-local copies to the callback. Direct calls to select share inputs.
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
        # A filter may be reused across multiple windows or worker threads.
        for name in ("include_ids", "exclude_ids"):
            ids = getattr(self, name)
            if isinstance(ids, str):
                raise ValueError("Pass a collection of IDs, e.g. ['AV']")
            ids = tuple(ids)
            for pid in ids:
                check_id(pid)
            object.__setattr__(self, name, ids)
        if self.types is not None:
            if isinstance(self.types, str):
                raise ValueError("Pass a collection of participant types, e.g. ['vehicle']")
            object.__setattr__(self, "types", tuple(self.types))

    def _matches_type(self, actor):
        """Match a parser label or a lowercase participant class name."""
        return (
            self.types is None
            or actor.type_ in self.types
            or type(actor).__name__.lower() in self.types
        )

    def select(self, actors, region, required, fps):
        """Select participants from one sampled window.

        Args:
            actors (dict): Participants keyed by ID, sampled at the same rate.
            region (Polygon | MultiPolygon | None): Region in meters. None skips spatial filtering.
            required (set): IDs to retain regardless of the filters. Use set() for none.
            fps (float): Positive sampling rate of the window in Hz.

        Returns:
            selected (dict): Selected IDs mapped to the original participants. Treat these objects
                as read-only, including inside custom_filter.

        Raises:
            ValueError: If rules conflict or a required participant is missing.
        """
        if not all(isfinite(x) and x >= 0 for x in (self.buffer_m, self.min_duration_s)):
            raise ValueError("Negative or non-finite participant buffer or duration")
        if self.selection_mode not in {"any_frame", "all_frames", "at_frame"}:
            raise ValueError("Unknown selection_mode")
        if self.selection_mode == "at_frame" and self.reference_time_ms is None:
            raise ValueError("at_frame requires reference_time_ms")
        if region is None and self.buffer_m:
            raise ValueError("A participant buffer requires a region")
        excluded = set(self.exclude_ids)
        required = required.union(self.include_ids)
        if missing := required.difference(actors):
            raise ValueError(f"Required participants missing in window: {missing}")
        if conflict := required.intersection(excluded):
            raise ValueError(f"Cannot exclude required participants: {conflict}")
        if self.max_count is not None and (
            type(self.max_count) is not int or self.max_count < len(required)
        ):
            raise ValueError("max_count cannot drop required participants")
        bounds = None
        if region is not None:
            xmin, ymin, xmax, ymax = region.bounds
            bounds = (
                xmin - self.buffer_m,
                ymin - self.buffer_m,
                xmax + self.buffer_m,
                ymax + self.buffer_m,
            )

        def candidates():
            for pid, actor in actors.items():
                if pid in required or pid in excluded:
                    continue
                distance = self._distance(actor, region, fps, bounds)
                if distance is not None:
                    yield distance, type(pid).__name__, pid

        ranked = candidates()
        if self.max_count is not None:
            ranked = nsmallest(self.max_count - len(required), ranked)
        chosen = required.union(row[2] for row in ranked)
        return {pid: p for pid, p in actors.items() if pid in chosen}

    def _distance(self, actor, region, fps, bounds):
        if not self._matches_type(actor):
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
        if region is None:
            return 0

        # A bounding-box miss rules out a hit even when ranking by distance.
        xmin, ymin, xmax, ymax = bounds
        every = self.selection_mode == "all_frames"
        best = 0 if every else inf
        for state in observed:
            distance = inf
            if xmin <= state.x <= xmax and ymin <= state.y <= ymax:
                distance = region.distance(Point(state.location))
            if every:
                if distance > self.buffer_m:
                    return None
                best = max(best, distance)
            elif distance <= self.buffer_m:
                if distance == 0 or self.max_count is None:
                    return distance
                best = min(best, distance)
        return best if best <= self.buffer_m else None
