# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared results returned by behavior-model rollouts."""

import sys
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, List, Optional, Tuple

from tactics2d.participant.trajectory import Trajectory

if sys.version_info >= (3, 10):
    rollout_result = dataclass
    _keyword_field = partial(field, kw_only=True)
else:
    from dataclasses import fields
    from functools import wraps
    from inspect import Parameter, signature

    _keyword_field = partial(field, metadata={"kw_only": True})

    def rollout_result(cls):
        """Keep inherited replay metadata keyword-only on Python 3.9."""
        cls = dataclass(cls)
        init = cls.__init__
        sig = signature(init)
        # Subclass fields such as trajectory must precede the shared keyword-only fields.
        names = [f.name for f in fields(cls) if f.metadata.get("kw_only")]
        positional = [p for p in sig.parameters.values() if p.name not in names]
        keywords = [sig.parameters[name].replace(kind=Parameter.KEYWORD_ONLY) for name in names]
        sig = sig.replace(parameters=positional + keywords)

        @wraps(init)
        def initialize(*args, **kwargs):
            init(**sig.bind(*args, **kwargs).arguments)

        initialize.__signature__ = sig
        cls.__init__ = initialize
        return cls


@dataclass
class ClosedLoopMetrics:
    """Metrics shared by joint closed-loop behavior benchmarks."""

    front_collisions: int = 0
    side_collisions: int = 0
    rear_collisions: int = 0
    progress: float = 0.0
    total_agents_controlled: int = 0
    collided: bool = False


@rollout_result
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
    start_frame: Optional[int] = _keyword_field(default=None)
    committed_from_ms: Optional[int] = _keyword_field(default=None)
    committed_until_ms: Optional[int] = _keyword_field(default=None)
    completed_steps: int = _keyword_field(default=0)
    termination_reason: str = _keyword_field(default="completed")
    requested_ids: Optional[List[object]] = _keyword_field(default=None)
    committed_ids: List[object] = _keyword_field(default_factory=list)


@rollout_result
class TrajectoryRolloutResult(BehaviorRolloutResult):
    """Output of a receding-horizon replay on the recorded frame grid."""

    trajectory: Optional[Trajectory] = None
    plans: Dict[int, List[Tuple[int, float, float]]] = field(default_factory=dict)
