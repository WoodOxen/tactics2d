# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Receding-horizon closed-loop replay for LimSim."""

from copy import copy
from itertools import islice
from typing import Dict, Iterable, Optional, Tuple

from tactics2d.geometry.spatial import normalize_angle
from tactics2d.map.element import Map
from tactics2d.participant.trajectory import State

from ..results import TrajectoryRolloutResult
from ..trajectory_rollout import TrajectoryReplayRunner
from .config import LimSimConfig


def _align_background(participant, origin_ms, step_ms):
    """Fill only planning instants bracketed by nearby raw observations."""
    trajectory = participant.trajectory
    extra = {}
    frames = trajectory.frames
    for start, end in zip(frames, islice(frames, 1, None)):
        gap = end - start
        if gap > 2 * step_ms or end <= origin_ms:
            continue
        first = max(origin_ms, start + step_ms - (start - origin_ms) % step_ms)
        for frame in range(first, end, step_ms):
            a, b = trajectory.get_state(start), trajectory.get_state(end)
            fraction = (frame - start) / gap
            dx, dy = b.x - a.x, b.y - a.y
            extra[frame] = State(
                frame=frame,
                x=a.x + fraction * dx,
                y=a.y + fraction * dy,
                heading=normalize_angle(
                    a.heading + fraction * normalize_angle(b.heading - a.heading)
                ),
                vx=dx * 1000 / gap,
                vy=dy * 1000 / gap,
            )
    if not extra:
        return participant
    aligned = copy(participant)
    aligned.trajectory = copy(trajectory)
    aligned.trajectory.replace_states({**trajectory.history_states, **extra})
    aligned.trajectory.stable_freq = False
    return aligned


class LimSimRolloutRunner:
    """Configure the shared trajectory replay for LimSim predictions."""

    def __init__(
        self, model, config: Optional[LimSimConfig] = None, horizon_ms: Optional[int] = None
    ):
        self.model = model
        self.config = config if config is not None else model.config
        self.horizon_ms = (
            self.config.planning_steps * self.config.step_ms
            if horizon_ms is None
            else int(horizon_ms)
        )

    def run(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        ego_id: object,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        *,
        route_map: Optional[Dict[object, Tuple[str | int, ...]]] = None,
    ) -> TrajectoryRolloutResult:
        runner = TrajectoryReplayRunner(self.config.step_ms, self.horizon_ms)

        def prepare(scene, take_over, controlled):
            # Global resampling can bridge gaps. Always align background from the raw log.
            background = [agent_id for agent_id in participants if agent_id not in controlled]
            for agent_id in background:
                scene[agent_id] = _align_background(
                    participants[agent_id], take_over, self.config.step_ms
                )
            routes = route_map
            if routes is None:
                from tactics2d.routing import extract_all_lane_sequences

                routes = extract_all_lane_sequences(scene, map_, take_over, agent_ids=controlled)
            return routes, background

        def predict(scene, current, controlled, context):
            routes, background = context
            return self.model.predict(
                scene,
                map_,
                current,
                agent_ids=controlled,
                route_map=routes,
                background_agent_ids=background,
            )

        return runner.run(
            participants,
            ego_id,
            predict,
            frame_ms=start_frame,
            controlled_ids=controlled_ids,
            prepare=prepare,
        )
