# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Opt-in, per-track quality checks on independent scenario windows."""

from dataclasses import dataclass
from math import hypot, isfinite

import shapely

from tactics2d.map.extraction.clipping import lane_shape as _shape

from .quality import _active_history
from .selection import ParticipantID


@dataclass(frozen=True)
class TrackQuality:
    """Measurements on one output grid. None means unavailable or not requested.

    Motion peaks use position differences in metres and actual timestamp deltas.
    Proximity measures the longest consecutive run with the same other participant.
    Lane fraction counts stored positions covered by a valid lane, including edges.
    """

    participant_id: ParticipantID
    coverage: float
    observed_coverage: float
    continuous_frames: int
    peak_speed_mps: float | None
    peak_accel_mps2: float | None
    lane_fraction: float | None
    proximity_frames: int | None
    failures: tuple[str, ...]


@dataclass(frozen=True)
class ScreeningResult:
    """Per-participant measurements and any missing annotation for a window."""

    tracks: tuple[TrackQuality, ...]
    missing_role: str | None = None

    @property
    def accepted(self):
        """True if the requested role exists and every selected participant passes."""
        return bool(self.tracks) and not any(track.failures for track in self.tracks)


def _motion(history, index):
    longest = run = 0
    speed = accel = previous = velocity = None
    for t, state in history.items():
        if previous is None or index[t] != index[previous.frame] + 1:
            run = 1
            velocity = None
        else:
            run += 1
            dt = (t - previous.frame) / 1000
            vx, vy = (state.x - previous.x) / dt, (state.y - previous.y) / dt
            speed = max(speed or 0, hypot(vx, vy))
            if velocity is not None:
                x, y, last_dt = velocity
                accel = max(accel or 0, 2 * hypot(vx - x, vy - y) / (dt + last_dt))
            velocity = vx, vy, dt
        longest = max(longest, run)
        previous = state
    return longest, speed, accel


def _proximity(histories, frames, ids, radius):
    # A different neighbor cannot extend a previous pair's run.
    longest = dict.fromkeys(ids, 0)
    runs = {}
    for t in frames:
        states = {pid: track[t] for pid, track in histories.items() if t in track}
        current = {}
        for pid in ids:
            if pid not in states:
                continue
            a = states[pid]
            for other, b in states.items():
                if pid != other and hypot(a.x - b.x, a.y - b.y) <= radius:
                    length = runs.get((pid, other), 0) + 1
                    current[pid, other] = length
                    longest[pid] = max(longest[pid], length)
        runs = current
    return longest


def _lane_index(map_):
    if map_ is None:
        return None
    shapes = [_shape(lane) for lane in map_.lanes.values()]
    valid = [
        shape
        for shape in shapes
        if shape.geom_type in {"Polygon", "MultiPolygon"} and shape.is_valid and shape.area > 0
    ]
    return shapely.STRtree(valid) if valid else None


def _lane_fraction(tree, history):
    if tree is None:
        return None
    points = shapely.points([(s.x, s.y) for s in history.values()])
    matched, _ = tree.query(points, predicate="covered_by")
    return len(set(matched)) / len(history)


@dataclass(frozen=True)
class QualityRules:
    """Screen the ego, every target, or all participants. No implicit thresholds.

    Fractions are in [0, 1]. Coverage divides by the entire grid. Only observed
    coverage excludes builder interpolations. Motion and proximity never bridge
    missing frames. Specify both proximity parameters or neither. Lane matching
    and proximity are computed only when requested. Missing required evidence
    fails the rule. Invalid settings raise ValueError.

    Speed (m/s) uses consecutive positions. Acceleration (m/s²) divides the
    change in velocity by the time between segment midpoints. Lane fraction
    counts positions inside or on valid lane polygons. Proximity counts a run
    within `proximity_m` meters of the same other participant.
    """

    scope: str = "targets"
    min_coverage: float | None = None
    min_observed_coverage: float | None = None
    min_continuous_frames: int | None = None
    max_speed_mps: float | None = None
    max_accel_mps2: float | None = None
    min_lane_fraction: float | None = None
    proximity_m: float | None = None
    min_proximity_frames: int | None = None

    def __post_init__(self):
        if self.scope not in ("ego", "targets", "all"):
            raise ValueError("scope must be ego, targets or all")
        for name, value in vars(self).items():
            if name == "scope" or value is None:
                continue
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            if name.endswith("frames") and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer")
            if name.endswith(("coverage", "fraction")) and value > 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if (self.proximity_m is None) != (self.min_proximity_frames is None):
            raise ValueError("Set proximity_m and min_proximity_frames together")

    def evaluate(self, scene) -> ScreeningResult:
        """Validate a scenario and return a decision without changing its participants."""
        scene.validate()
        return self._evaluate(scene)

    def _evaluate(self, scene):
        ids = scene.participants.keys()
        if self.scope == "targets":
            ids = scene.target_ids
        elif self.scope == "ego":
            ids = [] if scene.ego_id is None else [scene.ego_id]
        if not ids:
            return ScreeningResult((), self.scope)
        frames = scene.frames
        index = {t: i for i, t in enumerate(frames)}
        tree = _lane_index(scene.map_) if self.min_lane_fraction is not None else None
        needed = scene.participants if self.proximity_m is not None else ids
        histories = {pid: _active_history(scene.participants[pid], frames) for pid in needed}
        near = (
            _proximity(histories, frames, ids, self.proximity_m)
            if self.proximity_m is not None
            else {}
        )
        tracks = []
        for pid in ids:
            history = histories[pid]
            observed = len(history) - len(set(scene.interpolated_frames.get(pid, ())))
            run, speed, accel = _motion(history, index)
            lane_fraction = _lane_fraction(tree, history)
            metrics = dict(
                coverage=len(history) / len(index),
                observed_coverage=observed / len(index),
                continuous_frames=run,
                peak_speed_mps=speed,
                peak_accel_mps2=accel,
                lane_fraction=lane_fraction,
                proximity_frames=near.get(pid),
            )
            failures = []
            for key, value in metrics.items():
                upper = key.startswith("peak_")
                name = key.replace("peak_", "max_") if upper else "min_" + key
                limit = getattr(self, name)
                if limit is not None and (
                    value is None or (value > limit if upper else value < limit)
                ):
                    failures.append(name)
            tracks.append(TrackQuality(participant_id=pid, failures=tuple(failures), **metrics))
        return ScreeningResult(tuple(tracks))
