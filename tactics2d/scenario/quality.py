# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Count scenario observations, interpolated states and gaps without changing the sample."""

from dataclasses import dataclass

from tactics2d.map.extraction.clipping import lane_shape as _shape
from tactics2d.participant.element import Obstacle


@dataclass(frozen=True)
class ScenarioQuality:
    """Grid and actor-state counts for one scenario.

    A frame is observed if any participant has a non-interpolated state. An
    interpolated-only frame contains states but no observations. Counts of states
    use participant/time pairs instead. Map bounds refer to the axis-aligned map
    extent in metres, independent of lane membership. None denotes unavailable
    evidence. Static poses count throughout their inclusive lifetime, as in replay.
    """

    frames: int
    observed_frames: int
    interpolated_only_frames: int
    empty_frames: int
    states: int
    interpolated_states: int
    participants: int
    complete_tracks: int
    ego_observed_frames: int | None
    lanes: int | None
    invalid_lane_outlines: int | None
    outside_bounds_states: int | None
    external_links: int

    @property
    def coverage(self):
        """Fraction of the grid containing at least one state, including interpolations."""
        return (self.frames - self.empty_frames) / self.frames

    @property
    def observed_coverage(self):
        """Fraction of the grid with at least one original observation."""
        return self.observed_frames / self.frames

    @property
    def interpolation_fraction(self):
        """Fraction of interpolated actor states, or None for a map-only sample."""
        return self.interpolated_states / self.states if self.states else None


def _active_history(actor, frames):
    """Match replay for sparse static obstacles without modifying the source track."""
    history = actor.trajectory.history_states
    if isinstance(actor, Obstacle) and actor.static_time_range is not None:
        return {t: actor.get_state(t) for t in frames if actor.is_active(t)}
    return history


def _map_bounds(m):
    if m is None:
        return None
    bounds = m.boundary
    has_geometry = bool(m.lanes or m.roadlines or m.areas or m.nodes)
    if not has_geometry and bounds == (0.0, 0.0, 0.0, 0.0):
        return None
    return bounds


def summarize(scene):
    """Summarize a validated scene using only its stored interpolation provenance."""
    grid = scene.frames
    frames = len(grid)
    occupied, observed = set(), set()
    count = interpolated = complete = 0
    ego_observed = None
    m = scene.map_
    bounds = _map_bounds(m)
    outside = 0 if bounds is not None else None
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds
    for key, actor in scene.participants.items():
        history = _active_history(actor, grid)
        derived = set(scene.interpolated_frames.get(key, ()))
        occupied.update(history)
        observed.update(history.keys() - derived)
        count += len(history)
        interpolated += len(derived)
        complete += len(history) == frames
        if key == scene.ego_id:
            ego_observed = len(history) - len(derived)
        if outside is not None:
            outside += sum(
                not (xmin <= s.x <= xmax and ymin <= s.y <= ymax) for s in history.values()
            )
    return ScenarioQuality(
        frames=frames,
        observed_frames=len(observed),
        interpolated_only_frames=len(occupied - observed),
        empty_frames=frames - len(occupied),
        states=count,
        interpolated_states=interpolated,
        participants=scene.num_participants,
        complete_tracks=complete,
        ego_observed_frames=ego_observed,
        lanes=len(m.lanes) if m is not None else None,
        invalid_lane_outlines=(
            sum(not _shape(lane).is_valid for lane in m.lanes.values()) if m is not None else None
        ),
        outside_bounds_states=outside,
        external_links=sum(
            len(ids) for rel in scene.external_links.values() for ids in rel.values()
        ),
    )
