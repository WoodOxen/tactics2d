# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared receding-horizon replay for trajectory-producing behavior models."""

from copy import copy
from typing import Callable, Dict, Iterable, Optional

import numpy as np

from tactics2d.geometry.spatial import normalize_angle
from tactics2d.participant.trajectory import Trajectory

from .results import TrajectoryRolloutResult
from .selection import validate_controlled_ids
from .trajectory_processing import resample_participants

DEFAULT_WARMUP_MS = 1000
_MIN_HEADING_STEP = 1e-6


def resample_replayed_trajectory(
    agent_id,
    recorded_states,
    stable_freq,
    fps,
    history_frames,
    future_frames,
    samples,
    sample_headings=None,
) -> Trajectory:
    """Interpolate committed poses onto the recorded grid, never past the last sample.

    ``sample_headings`` contains one predicted heading in radians per sample.
    Only callers without predicted headings need the position-based fallback.
    """
    replayed = Trajectory(id_=agent_id, fps=fps, stable_freq=stable_freq)
    for frame in history_frames:
        if frame in recorded_states:
            replayed.add_state(recorded_states[frame])
    if not future_frames or not samples:
        return replayed
    start = history_frames[-1]
    if start not in recorded_states:
        raise ValueError(f"No takeover state for controlled agent {agent_id!r} at {start} ms.")
    initial = recorded_states[start]
    times, x, y = zip((start, initial.x, initial.y), *samples)
    frames = [frame for frame in future_frames if start < frame <= times[-1]]
    xs = np.interp(frames, times, x)
    ys = np.interp(frames, times, y)
    heading = initial.heading
    if sample_headings is not None:
        headings = np.interp(frames, times, np.unwrap([heading, *sample_headings]))
    for index, frame in enumerate(frames):
        if sample_headings is not None:
            heading = normalize_angle(headings[index])
        elif index + 1 < len(frames):
            dx = xs[index + 1] - xs[index]
            dy = ys[index + 1] - ys[index]
            if abs(dx) > _MIN_HEADING_STEP or abs(dy) > _MIN_HEADING_STEP:
                heading = np.arctan2(dy, dx)
        replayed.add_state(
            type(initial)(frame=frame, x=float(xs[index]), y=float(ys[index]), heading=heading)
        )
    return replayed


class TrajectoryReplayRunner:
    """Run a shared closed-loop schedule around a model-specific predictor."""

    def __init__(
        self,
        step_ms: int,
        horizon_ms: int,
        commit_steps: int = 1,
        *,
        suppress_prediction_errors: bool = False,
    ):
        if commit_steps < 1:
            raise ValueError("commit_steps must be at least 1.")
        self.step_ms = int(step_ms)
        self.horizon_ms = int(horizon_ms)
        self.commit_steps = int(commit_steps)
        self.suppress_prediction_errors = suppress_prediction_errors

    def run(
        self,
        participants: Dict[object, object],
        ego_id: object,
        predictor: Callable,
        frame_ms: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        prepare: Optional[Callable] = None,
    ) -> TrajectoryRolloutResult:
        """Replay with ``predictor(scene, frame, ids, context)`` on private working tracks.

        Raises:
            ValueError: If a controlled agent lacks a takeover state or a required prediction.
        """
        requested_ids = validate_controlled_ids(ego_id, controlled_ids)
        controlled = requested_ids or [ego_id]
        scene = dict(resample_participants(participants, self.step_ms))
        recorded_frames = scene[ego_id].trajectory.frames
        if not recorded_frames:
            raise ValueError(f"participant {ego_id!r} has no recorded trajectory to replay.")
        requested = recorded_frames[0] + DEFAULT_WARMUP_MS if frame_ms is None else frame_ms
        take_over = next((frame for frame in recorded_frames if frame >= requested), None)
        if take_over is None:
            raise ValueError(
                f"participant {ego_id!r} has no frame at or after {requested} ms; its track "
                f"spans {recorded_frames[0]}-{recorded_frames[-1]} ms."
            )
        records = {agent_id: scene[agent_id].trajectory for agent_id in controlled}
        for agent_id, track in records.items():
            if not track.has_state(take_over):
                raise ValueError(
                    f"No takeover state for controlled agent {agent_id!r} at {take_over} ms."
                )
            participant = copy(scene[agent_id])
            participant.trajectory = copy(track)
            participant.trajectory.truncate(take_over)
            scene[agent_id] = participant

        context = prepare(scene, take_over, controlled) if prepare is not None else None
        total_steps = self.horizon_ms // self.step_ms
        completed = 0
        current = take_over
        plans = {}
        reason = "completed"
        while completed < total_steps:
            try:
                predicted = predictor(scene, current, controlled, context)
            except Exception:
                if not self.suppress_prediction_errors:
                    raise
                reason = "prediction_error"
                break
            for agent_id in controlled:
                if agent_id not in predicted:
                    raise ValueError(
                        f"No prediction for controlled agent {agent_id!r} at {current} ms."
                    )
            plan = predicted[ego_id]
            ahead = [frame for frame in plan.frames if frame > current]
            if not ahead:
                raise ValueError(
                    f"No future prediction for controlled agent {ego_id!r} at {current} ms."
                )
            count = min(self.commit_steps, len(ahead), total_steps - completed)
            window = [current + i * self.step_ms for i in range(1, count + 1)]
            # Validate the entire interval before advancing any agent.
            for agent_id in controlled:
                missing = [f for f in window if not predicted[agent_id].has_state(f)]
                if missing:
                    raise ValueError(
                        f"Missing prediction frames for controlled agent {agent_id!r} "
                        f"at {current} ms: {missing!r}."
                    )
            plans[current] = [(f, *plan.get_state(f).location) for f in ahead]
            for agent_id in controlled:
                for frame in window:
                    scene[agent_id].trajectory.add_state(predicted[agent_id].get_state(frame))
            completed += count
            current = window[-1]

        history = [f for f in recorded_frames if f <= take_over]
        future = [f for f in recorded_frames if take_over < f <= current]
        trajectories = {}
        for agent_id, track in records.items():
            working = scene[agent_id].trajectory
            samples = [working.get_state(f) for f in working.frames if f > take_over]
            trajectories[agent_id] = resample_replayed_trajectory(
                agent_id,
                track.history_states,
                track.stable_freq,
                track.fps,
                history,
                future,
                [(s.frame, s.x, s.y) for s in samples],
                sample_headings=[s.heading for s in samples],
            )
        return TrajectoryRolloutResult(
            ego_id=ego_id,
            frames=history + future,
            trajectories=trajectories,
            trajectory=trajectories[ego_id],
            plans=plans,
            cycles=len(plans),
            controlled_ids=controlled,
            requested_ids=requested_ids,
            committed_ids=list(controlled) if completed else [],
            start_frame=take_over,
            committed_from_ms=take_over + self.step_ms if completed else None,
            committed_until_ms=current if completed else None,
            completed_steps=completed,
            termination_reason=reason,
        )
