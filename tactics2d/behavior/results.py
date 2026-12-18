# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared results returned by behavior-model rollouts."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tactics2d.participant.trajectory import Trajectory


@dataclass
class ClosedLoopMetrics:
    """Metrics shared by joint closed-loop behavior benchmarks."""

    front_collisions: int = 0
    side_collisions: int = 0
    rear_collisions: int = 0
    progress: float = 0.0
    total_agents_controlled: int = 0
    collided: bool = False


@dataclass
class BehaviorRolloutResult:
    """Common result returned by every behavior-model rollout.

    ``start_frame`` is the takeover time for trajectory replay and the grid origin
    for joint replay. ``committed_from_ms`` and ``committed_until_ms`` bound the
    executed predictions, excluding warmup and any unexecuted plan suffix. All
    timestamps are in milliseconds. Both bounds are None without a commitment.

    ``completed_steps`` counts distinct executed prediction steps, not replans
    (``cycles``). ``requested_ids`` is None for automatic selection; ``committed_ids``
    lists agents with executed predictions. ``controlled_ids`` retains each model's
    native reporting convention, which can include replayed agents in InterSim.
    """

    ego_id: object = None
    frames: List[int] = field(default_factory=list)
    controlled_ids: List[object] = field(default_factory=list)
    trajectories: Dict[object, Trajectory] = field(default_factory=dict)
    cycles: int = 0
    metrics: Optional[ClosedLoopMetrics] = None
    start_frame: Optional[int] = field(default=None, kw_only=True)
    committed_from_ms: Optional[int] = field(default=None, kw_only=True)
    committed_until_ms: Optional[int] = field(default=None, kw_only=True)
    completed_steps: int = field(default=0, kw_only=True)
    termination_reason: str = field(default="completed", kw_only=True)
    requested_ids: Optional[List[object]] = field(default=None, kw_only=True)
    committed_ids: List[object] = field(default_factory=list, kw_only=True)


@dataclass
class TrajectoryRolloutResult(BehaviorRolloutResult):
    """Output of a receding-horizon replay on the recorded frame grid."""

    trajectory: Optional[Trajectory] = None
    plans: Dict[int, List[Tuple[int, float, float]]] = field(default_factory=dict)
