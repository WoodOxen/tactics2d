# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Joint behavior replay implementation."""

from typing import Dict, Iterable, Iterator, Optional

import numpy as np

from tactics2d.geometry import spatial
from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle
from tactics2d.participant.trajectory import Trajectory

from .results import ClosedLoopMetrics
from .rollout_metrics import pose_available, progress_window
from .trajectory_processing import trajectory_from_poses


class JointReplayState:
    """Keep recorded and predicted world poses on a shared simulation clock.

    Attributes:
        participants (dict): Source participants, never modified by replay.
        base_frame_ms (int): Time of index zero in milliseconds.
        step_ms (int): Simulation interval in milliseconds.
        steps (int): Number of slots, including history.
        poses (dict): Per-agent rows of (x, y, z, yaw) in meters and radians.
        dims (dict): Body lengths and widths in meters.
        types (dict): Participant classes for rebuilding model-specific snapshots.
    """

    def __init__(
        self, participants, base_frame_ms: int, step_ms: int, steps: int, vehicle_extent=(4.8, 1.9)
    ):
        """Lay the recording onto the replay clock.

        Args:
            participants (dict): Participants indexed by agent ID.
            base_frame_ms (int): Window origin in milliseconds.
            step_ms (int): Simulation interval in milliseconds.
            steps (int): Number of slots in the window.
            vehicle_extent (tuple, optional): Default length and width (m). Defaults to (4.8, 1.9).
        """
        self.participants = participants
        self.base_frame_ms = base_frame_ms
        self.step_ms = step_ms
        self.steps = steps
        self.poses = {}
        self.dims = {}
        self.types = {}
        self._predicted = {}
        for agent_id, participant in participants.items():
            poses = np.full((steps, 4), -1.0)
            self.load_recording(poses, participant.trajectory)
            self.poses[agent_id] = poses
            fallback = vehicle_extent if isinstance(participant, Vehicle) else (0.6, 0.5)
            length = getattr(participant, "length", None)
            width = getattr(participant, "width", None)
            self.dims[agent_id] = (
                float(length if length and length > 0 else fallback[0]),
                float(width if width and width > 0 else fallback[1]),
            )
            self.types[agent_id] = type(participant)

    def index(self, frame_ms: int) -> int:
        """Return the nearest simulation index for a timestamp in milliseconds."""
        return round((frame_ms - self.base_frame_ms) / self.step_ms)

    def frame(self, index: int) -> int:
        """Return the timestamp of a simulation index in milliseconds."""
        return self.base_frame_ms + index * self.step_ms

    def load_recording(self, poses: np.ndarray, trajectory: Trajectory) -> None:
        """Overlay recorded poses without counting them as model predictions."""
        for frame in trajectory.frames:
            index = self.index(frame)
            if 0 <= index < self.steps:
                state = trajectory.get_state(frame)
                poses[index] = (state.x, state.y, 0.0, spatial.normalize_angle(state.heading))

    def nearby(self, ego_id, current: int, radius: float) -> Iterator:
        """Yield visible supported participants within ``radius`` meters of the ego."""
        ego = self.poses[ego_id][current]
        if not pose_available(ego):
            return
        for agent_id, poses in self.poses.items():
            pose = poses[current]
            if not pose_available(pose) or self.types[agent_id] not in (
                Vehicle,
                Pedestrian,
                Cyclist,
            ):
                continue
            if agent_id == ego_id or np.hypot(pose[0] - ego[0], pose[1] - ego[1]) <= radius:
                yield agent_id

    def speed_at(self, agent_id, index: int, offsets: Iterable[int], dt: float) -> float:
        """Estimate speed in m/s using the model's preferred lookback order and step in s."""
        poses = self.poses[agent_id]
        for back in offsets:
            if index >= back and pose_available(poses[index - back]):
                dx, dy = poses[index, :2] - poses[index - back, :2]
                return float(np.hypot(dx, dy)) / (back * dt)
        return 0.0

    def commit(self, agent_id, trajectory: Trajectory, current: int) -> int:
        """Write future predictions and return the number of poses written.

        Args:
            agent_id (object): Participant whose plan is being committed.
            trajectory (Trajectory): Predicted world states with timestamps in ms.
            current (int): Simulation index at planning time, which must not be overwritten.

        Returns:
            The number of predictions inside the remaining window.
        """
        if agent_id not in self._predicted:
            self._predicted[agent_id] = np.zeros(self.steps, dtype=bool)
        written = 0
        for frame in trajectory.frames:
            index = self.index(frame)
            if current < index < self.steps:
                state = trajectory.get_state(frame)
                self.poses[agent_id][index] = (state.x, state.y, 0.0, state.heading)
                self._predicted[agent_id][index] = True
                written += 1
        return written

    def result_fields(self, ids, end_index: int, collision: Optional[int], progress_ids) -> Dict:
        """Export native tracks and count only predictions reached before the stop.

        Args:
            ids (list): Native agent selection for trajectory export.
            end_index (int): Last executed index, inclusive.
            collision (int | None): Front, side or rear collision index, or None.
            progress_ids (list): Native selection for progress and controlled-agent metrics.

        Returns:
            Shared keyword arguments for a model-specific rollout result.
        """
        stop = end_index + 1
        frames = [self.frame(i) for i in range(stop)]
        trajectories = {}
        for agent_id in ids:
            poses = self.poses[agent_id][:stop]
            trajectories[agent_id] = trajectory_from_poses(
                agent_id,
                poses[:, :2],
                poses[:, 3],
                frames,
                availabilities=pose_available(poses),
                step_ms=self.step_ms,
            )
        executed = np.zeros(stop, dtype=bool)
        committed_ids = []
        for agent_id, mask in self._predicted.items():
            if mask[:stop].any():
                committed_ids.append(agent_id)
                executed |= mask[:stop]
        indices = np.flatnonzero(executed)
        progress = sum(
            progress_window(self.poses, agent_id, end_index, self.steps)[0]
            for agent_id in progress_ids
        )
        return dict(
            start_frame=self.base_frame_ms,
            frames=frames,
            controlled_ids=list(ids),
            trajectories=trajectories,
            poses=self.poses,
            committed_ids=committed_ids,
            committed_from_ms=frames[indices[0]] if len(indices) else None,
            committed_until_ms=frames[indices[-1]] if len(indices) else None,
            completed_steps=len(indices),
            metrics=ClosedLoopMetrics(
                front_collisions=int(collision == 0),
                side_collisions=int(collision == 1),
                rear_collisions=int(collision == 2),
                progress=progress,
                total_agents_controlled=len(progress_ids),
                collided=collision is not None,
            ),
        )
