# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Adapted from SMART (github.com/rainmaker22/SMART), Apache-2.0.

"""Closed-loop joint rollout for the SMART port."""

from dataclasses import field
from typing import Dict, Iterable, List, Optional

import numpy as np

from tactics2d.map.element import Map
from tactics2d.participant.element import Vehicle

from ..joint_replay import JointReplayState
from ..results import BehaviorRolloutResult, rollout_result
from ..rollout_metrics import collision_kind, pose_available
from ..selection import validate_controlled_ids
from ..trajectory_processing import resample_participants, trajectory_from_poses
from .config import SmartConfig


@rollout_result
class SmartRolloutResult(BehaviorRolloutResult):
    """SMART-specific rollout state plus shared closed-loop metrics.

    ``termination_reason`` records normal completion, ego collision, or a
    missing explicitly controlled prediction. ``frames`` bounds valid poses.
    """

    modeled_ids: List[object] = field(default_factory=list)
    poses: Dict[object, np.ndarray] = field(default_factory=dict)


def _build_replay_snapshot(config, state, ego_id, current):
    """Rebuild histories from committed poses, not the original future recording."""
    scene = {}
    start = max(0, current - config.history_steps + 1)
    indices = range(start, current + 1)
    frames = [state.frame(index) for index in indices]
    for agent_id in state.nearby(ego_id, current, config.valid_radius):
        poses = state.poses[agent_id][start : current + 1]
        history = trajectory_from_poses(
            agent_id,
            poses[:, :2],
            poses[:, 3],
            frames,
            availabilities=pose_available(poses),
            speeds=[
                state.speed_at(agent_id, i, range(1, 6), config.step_ms / 1000.0) for i in indices
            ],
            step_ms=config.step_ms,
        )
        length, width = state.dims[agent_id]
        scene[agent_id] = state.types[agent_id](
            agent_id,
            state.participants[agent_id].type_,
            trajectory=history,
            length=length,
            width=width,
        )
    return scene


def _commit_prediction(config, state, agent_id, trajectory, current, steps, frame_ms0):
    """Keep the positional hook used by the long-horizon experiment recorder."""
    return state.commit(agent_id, trajectory, current)


class SmartRolloutRunner:
    """Replay a scenario closed-loop with the joint decoder.

    Every ``planning_interval`` steps after a ``planning_warmup_steps`` warmup
    the whole modeled set is decoded once and committed together.

    Attributes:
        model (SmartBehaviorModel): The port model being replayed.
        config (SmartConfig): The port configuration.
        warmup_steps (int): Steps of ground truth before the first replan.
        planning_interval (int): Steps between replans.
        scenario_steps (int): Number of steps in a scenario.
    """

    def __init__(
        self,
        model,
        config: Optional[SmartConfig] = None,
        warmup_steps: Optional[int] = None,
        planning_interval: int = 10,
        scenario_steps: Optional[int] = None,
    ):
        """Initialize the runner.

        Args:
            model (SmartBehaviorModel): The model to replay, exposing
                ``predict_scene``.
            config (Optional[SmartConfig], optional): Port configuration.
                Defaults to None, which uses the model's own.
            warmup_steps (Optional[int], optional): Steps before the first
                replan. Defaults to ``config.history_steps``.
            planning_interval (int, optional): Steps between replans. Defaults
                to 10, i.e. one replan per second at 10 Hz.
            scenario_steps (Optional[int], optional): Steps in a scenario.
                Defaults to ``history_steps + future_steps``.
        """

        self.model = model
        self.config = config if config is not None else model.config
        self.warmup_steps = self.config.history_steps if warmup_steps is None else int(warmup_steps)
        self.planning_interval = int(planning_interval)
        self.scenario_steps = (
            self.config.history_steps + self.config.future_steps
            if scenario_steps is None
            else int(scenario_steps)
        )

    def run(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        ego_id: object,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
    ) -> SmartRolloutResult:
        """Replay the scenario closed-loop and return its outcome.

        Args:
            participants (Dict[object, object]): All participants.
            map_ (Optional[Map]): The map, or None to fail on the first replan.
            ego_id (object): The agent the loop is centered on.
            start_frame (Optional[int], optional): Timestamp of index 0, in
                milliseconds. Defaults to None, which uses the scenario's own
                first observed frame - pass this only for a scenario whose frames
                are stamped relative to another origin.
            controlled_ids (Optional[Iterable], optional): The set of agents to
                commit each cycle. Defaults to None, which commits every agent
                the joint decoder returns. When given, *ego_id* must be a member
                and only ids in the set are committed.

                If a requested agent lacks a complete prediction for the
                next execution interval, the rollout stops at the current
                frame with ``termination_reason`` set accordingly.

        Returns:
            The closed-loop outcome, with the metrics and the final poses.

        Raises:
            KeyError: If *ego_id* is not a participant.
            ValueError: If *controlled_ids* is given without *ego_id* in it.
        """

        if ego_id not in participants:
            raise KeyError(f"ego_id {ego_id!r} is not a participant of this scenario.")
        controlled_ids = validate_controlled_ids(ego_id, controlled_ids)
        step_ms = self.config.step_ms
        participants = resample_participants(participants, step_ms)
        if start_frame is None:
            start_frame = int(participants[ego_id].trajectory.first_frame)
        state = JointReplayState(participants, start_frame, step_ms, self.scenario_steps)
        modeled_union = []
        reason = "completed"
        collision = None
        end_index = self.scenario_steps - 2
        cycles = 0
        for current in range(1, end_index + 1):
            elapsed = current - self.warmup_steps
            if elapsed >= 0 and elapsed % self.planning_interval == 0:
                scene = _build_replay_snapshot(self.config, state, ego_id, current)
                if controlled_ids is not None and any(
                    agent_id not in scene
                    or (self.config.vehicle_only and not isinstance(scene[agent_id], Vehicle))
                    for agent_id in controlled_ids
                ):
                    reason = "controlled_prediction_unavailable"
                    if not scene:
                        end_index = current - 1
                        break
                elif scene:
                    cycles += 1
                    horizon = min(self.planning_interval, end_index - current)
                    trajectories = self._predict_interval(
                        state, scene, map_, ego_id, current, controlled_ids, horizon
                    )
                    if trajectories is None:
                        reason = "controlled_prediction_unavailable"
                    else:
                        for agent_id, trajectory in trajectories.items():
                            _commit_prediction(
                                self.config,
                                state,
                                agent_id,
                                trajectory,
                                current,
                                self.scenario_steps,
                                start_frame,
                            )
                            if agent_id not in modeled_union:
                                modeled_union.append(agent_id)
            collision = collision_kind(state.poses, state.dims, ego_id, current, "linear")
            if collision is not None or reason != "completed":
                if reason == "completed":
                    reason = "ego_collision"
                end_index = current
                break

        return SmartRolloutResult(
            ego_id=ego_id,
            requested_ids=controlled_ids,
            cycles=cycles,
            modeled_ids=modeled_union,
            termination_reason=reason,
            **state.result_fields(modeled_union, end_index, collision, modeled_union),
        )

    def _predict_interval(self, state, scene, map_, ego_id, current, controlled_ids, horizon):
        """Return None before committing any part of an incomplete explicit request."""
        prediction = self.model.predict_scene(
            scene,
            map_,
            state.frame(current),
            agent_ids=controlled_ids if controlled_ids is not None else [ego_id],
            future_steps=max(1, horizon),
        )
        trajectories = {
            agent_id: prediction.trajectory(agent_id)
            for agent_id in prediction.agent_ids
            if controlled_ids is None or agent_id in controlled_ids
        }
        if controlled_ids is not None and horizon:
            required = set(range(current + 1, current + horizon + 1))
            for agent_id in controlled_ids:
                trajectory = trajectories.get(agent_id)
                if trajectory is None or not required.issubset(map(state.index, trajectory.frames)):
                    return None
        return trajectories
