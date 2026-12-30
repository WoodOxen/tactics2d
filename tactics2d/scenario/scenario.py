# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent, offline traffic samples using native Tactics2D objects."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite

from tactics2d.map.element import Map
from tactics2d.map.extraction import validate_map
from tactics2d.participant.element import Obstacle, ParticipantBase
from tactics2d.participant.trajectory import State, frame_grid

from . import io
from .quality import ScenarioQuality, summarize
from .selection import ParticipantID, check_id


def checked_ids(ids, participants):
    if isinstance(ids, str):
        raise ValueError("Pass a collection of IDs, e.g. ['AV']")
    ids = list(ids)
    for pid in ids:
        check_id(pid)
        if pid not in participants:
            raise ValueError(f"Unknown participant {pid!r}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate participant annotation")
    return ids


def _validate_track(pid, p, valid):
    check_id(pid)
    traj = p.trajectory
    check_id(p.id_)
    check_id(traj.id_)
    if p.id_ != pid or traj.id_ != pid:
        raise ValueError(f"Participant/trajectory ID mismatch for {pid!r}")
    if (
        not traj.frames
        or traj.frames != sorted(set(traj.frames))
        or traj.frames != list(traj.history_states)
    ):
        raise ValueError(f"Invalid or unordered frames for {pid!r}")
    for frame, s in traj.history_states.items():
        if frame not in valid or frame != s.frame:
            raise ValueError(f"Off-grid frame {frame} on {pid!r}")
        for name in State.__annotations__:
            value = getattr(s, name)
            if value is None and name not in ("x", "y"):
                continue
            if value is None or not isfinite(value):
                raise ValueError(f"Invalid state on {pid!r} at {frame} ms")


@dataclass
class Scenario:
    """A self-contained sample of participants, trajectories, annotations and an optional map.

    `time_range` is the half-open interval `[start_ms, stop_ms)` in absolute milliseconds.
    `frames` gives the full grid at `fps` Hz. A participant's `trajectory.frames` lists
    only available states. `interpolated_frames` maps participant IDs to interpolated
    timestamps. Positions use map coordinates in meters and headings use radians.

    IDs retain their types, so `0`, `"0"` and `"001"` are distinct. Use `ego_id`,
    `target_ids` and `groups` to annotate participants. `external_links` records lane
    relations removed during map extraction.

    For a map-only sample, pass an empty participant dictionary and a map with at
    least one registered element. The same grid and map checks apply.
    """

    id_: str
    participants: dict[ParticipantID, ParticipantBase]
    map_: Map | None
    time_range: tuple[int, int]
    fps: float
    ego_id: ParticipantID | None = None
    target_ids: list[ParticipantID] = field(default_factory=list)
    groups: dict[str, list[ParticipantID]] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    external_links: dict = field(default_factory=dict)
    interpolated_frames: dict = field(default_factory=dict)

    @property
    def frames(self):
        """Return grid timestamps in absolute milliseconds."""
        return frame_grid(*self.time_range, self.fps)

    @property
    def duration(self):
        """Duration in seconds, including the final sample period."""
        return (self.time_range[1] - self.time_range[0]) / 1000

    @property
    def num_frames(self):
        """Number of grid points."""
        return len(self.frames)

    @property
    def num_participants(self):
        """Number of retained participants."""
        return len(self.participants)

    @property
    def ego(self):
        """Return the reference participant, if annotated."""
        return self.participants[self.ego_id] if self.ego_id is not None else None

    @property
    def targets(self):
        """Return target participants in annotation order."""
        return [self.participants[key] for key in self.target_ids]

    def set_ego(self, participant_id):
        """Assign an existing ego ID or clear it with None."""
        if participant_id is not None:
            checked_ids([participant_id], self.participants)
        self.ego_id = participant_id

    def set_targets(self, participant_ids):
        """Assign distinct existing IDs, independent of the ego."""
        self.target_ids = checked_ids(participant_ids, self.participants)

    def add_group(self, name, participant_ids):
        """Add a uniquely named group. A participant can belong to many groups."""
        if not isinstance(name, str) or not name or name in self.groups:
            raise ValueError(f"Invalid or duplicate group name {name!r}")
        self.groups[name] = checked_ids(participant_ids, self.participants)

    def validate(self):
        """Return warnings about missing states, map bounds, geometry and topology.

        Static obstacles count as present throughout their declared lifetimes.
        For maps with lanes, the bounds check uses each participant's center.
        Invalid annotations, tracks, map references, geometry or signal times
        raise `ValueError`.
        """
        if not isinstance(self.participants, Mapping):
            raise ValueError("Expected a participant dictionary")
        if not self.participants and (self.map_ is None or not self.map_.ids):
            raise ValueError("Empty scenario")
        if self.ego_id is not None:
            checked_ids([self.ego_id], self.participants)
        checked_ids(self.target_ids, self.participants)
        for name, ids in self.groups.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid group name {name!r}")
            checked_ids(ids, self.participants)
        grid = self.frames
        valid = set(grid)
        warnings = []
        for pid, participant in self.participants.items():
            traj = participant.trajectory
            _validate_track(pid, participant, valid)
            count = len(traj.frames)
            if isinstance(participant, Obstacle) and participant.static_time_range is not None:
                first, last = participant.static_time_range
                if traj.first_frame < first or traj.last_frame > last:
                    raise ValueError(f"Observation outside static lifetime for {pid!r}")
                count = bisect_right(grid, last) - bisect_left(grid, first)
            if count < len(grid):
                warnings.append(f"{pid!r} present on {count}/{len(grid)} frames")
        for key, times in self.interpolated_frames.items():
            if key not in self.participants or not set(times).issubset(
                self.participants[key].trajectory.frames
            ):
                raise ValueError(f"Invalid interpolation provenance for {key!r}")
        if self.map_ is not None:
            warnings.extend(validate_map(self.map_, self.time_range))
            if self.map_.lanes:
                xmin, xmax, ymin, ymax = self.map_.boundary
                for pid, participant in self.participants.items():
                    if any(
                        not (xmin <= s.x <= xmax and ymin <= s.y <= ymax)
                        for s in participant.trajectory.history_states.values()
                    ):
                        warnings.append(f"{pid!r} leaves the local map bounds")
        return warnings

    def save(self, path, *, compression_level=None):
        """Write a validated sample atomically and return validation warnings.

        Both formats use the `tactics2d.scenario/1` schema. Choose `.tactics` for
        gzip-compressed JSON with WKB geometry or `.pt` for PyTorch. Custom map
        elements, arbitrary Python objects and model runtime state need separate adapters.

        For `.tactics`, `compression_level` sets the gzip level from 0 to 9 (default 9).
        Passing a level for `.pt` or an invalid level raises `ValueError`.

        Metadata preserves NumPy array shapes, including empty axes. Supported types
        include booleans, integers, Unicode and 16-, 32- or 64-bit floats. Object arrays,
        extended-precision floats and non-finite numbers raise `ValueError` with
        the field name.
        """
        return io.save(self, path, compression_level=compression_level)

    @classmethod
    def load(cls, path):
        """Load and validate a `.tactics` or `.pt` sample without the source recording.

        PyTorch files load on the CPU with `weights_only=True`. The optional
        `map_boundary` field stores `(min_x, max_x, min_y, max_y)` in meters.
        For older samples without this field, the map derives bounds from geometry.
        """
        scene, _ = cls._load_checked(path)
        return scene

    @classmethod
    def _load_checked(cls, path):
        scene = cls(**io.load(path))
        return scene, scene.validate()

    def quality(self) -> ScenarioQuality:
        """Validate and count grid coverage, actor observations, gaps and map diagnostics."""
        self.validate()
        return summarize(self)

    def inspect_html(self, path):
        """Write a self-contained .html playback and quality report. Return its Path.

        The report embeds participant positions, IDs, lane outlines and diagnostics.
        No server or external resource is needed. Invalid samples raise ValueError.
        """
        from .inspection import write_inspection

        return write_inspection(self, path)

    def visualize(self, ax=None, *, labels=False):
        """Draw trajectories in meters, optionally labeling IDs and groups. Return the axes."""
        from matplotlib import pyplot as plt
        from shapely.geometry.polygon import orient
        from shapely.plotting import patch_from_polygon

        if ax is None:
            _, ax = plt.subplots()
        if self.map_ is not None:
            for area in self.map_.areas.values():
                ax.add_patch(patch_from_polygon(orient(area.geometry), color="0.92"))
            for lane in self.map_.lanes.values():
                line = lane.geometry if lane.geometry is not None else lane.explicit_centerline
                ax.plot(*line.xy, color="0.75", linewidth=0.8)
            for line in self.map_.roadlines.values():
                ax.plot(*line.geometry.xy, color="0.5", linewidth=0.5)
        for key, participant in self.participants.items():
            color = (
                "tab:red"
                if key == self.ego_id
                else "tab:orange" if key in self.target_ids else "tab:blue"
            )
            if labels:
                names = [name for name, members in self.groups.items() if key in members]
                point = participant.trajectory.initial_state.location
                ax.annotate(" ".join([repr(key), *names]), point, color=color)
            states = participant.trajectory.history_states.values()
            ax.plot([s.x for s in states], [s.y for s in states], color=color, marker=".")
        ax.set_aspect("equal")
        ax.set(xlabel="x (m)", ylabel="y (m)")
        return ax
