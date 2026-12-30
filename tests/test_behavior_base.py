# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the shared behavior-model batch interface."""

import inspect
import logging
import subprocess
import sys
from dataclasses import replace
from threading import Barrier

import numpy as np
import pytest

from tactics2d.behavior import BehaviorModelBase, BehaviorRolloutResult
from tactics2d.behavior.intersim.relation_geometry import Edge, detect_relation_edges
from tactics2d.behavior.joint_replay import JointReplayState
from tactics2d.behavior.lane_access import routing_participant
from tactics2d.behavior.results import TrajectoryRolloutResult
from tactics2d.behavior.rollout_metrics import collision_kind, progress_window
from tactics2d.participant.element import Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory


def test_joint_replay_crosses_negative_coords_without_disappearing():
    car = Vehicle(0)
    for frame, x in [(0, -2), (100, -1), (200, 0)]:
        car.add_state(State(frame, x=x, y=-1, heading=-1))
    replay = JointReplayState({0: car}, base_frame_ms=0, step_ms=100, steps=4)
    assert list(replay.nearby(0, 1, 10)) == [0]
    assert list(replay.nearby(0, 3, 10)) == []
    assert replay.speed_at(0, 2, [1], 0.1) == pytest.approx(10)
    assert progress_window(replay.poses, 0, 3, 4, start=0) == (2, 2)
    result = replay.result_fields([0], 3, None, [0])
    assert result["trajectories"][0].frames == [0, 100, 200]
    assert result["trajectories"][0].get_state(100).location == (-1, -1)


@pytest.mark.parametrize("heading,kind", [(0, 2), (np.pi / 2, 1), (-np.pi / 2, 1), (np.pi, 0)])
def test_collision_classification_tracks_relative_headings(heading, kind):
    poses = {
        "ego": np.array([[-1, -1, 0, 2 * np.pi], [-1, -1, -1, -1]]),
        "other": np.array([[-1, -1, 0, heading], [-1, -1, 0, heading]]),
    }
    dims = dict.fromkeys(poses, (4, 2))
    assert collision_kind(poses, dims, "ego", 0) == kind
    assert collision_kind(poses, dims, "other", 0) == kind
    assert collision_kind(poses, dims, "ego", 1) is None


def test_intersim_relation_uses_world_coordinates_across_a_gap():
    poses = {
        "leader": np.array([[-1, -1, -1, -1], [0, 0, 0, 0]]),
        "follower": np.array([[-1, -1, -1, -1], [-1, 0, 0, 0]]),
    }
    edges = detect_relation_edges(poses, dict.fromkeys(poses, (4, 2)), dict.fromkeys(poses, True))
    assert edges == [Edge("leader", "follower", 0)]


@pytest.mark.parametrize(
    "kind, name, expected",
    [
        (Vehicle, "medium_car", "car"),
        (Vehicle, "vehicle", "car"),
        (Vehicle, "bus", "bus"),
        (Vehicle, "emergency", "emergency"),
        (Pedestrian, "adult_male", None),
    ],
)
def test_routing_class_by_participant_type(kind, name, expected):
    participant = kind(1, type_=name)
    assert participant.type_ == name
    assert routing_participant(participant) == expected


def test_public_module_and_configs_do_not_import_torch():
    """The public facade and pure configs remain usable without model extras."""
    script = """
import sys

class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith(('torch.', 'torchvision')):
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, BlockTorch())
import pydoc
import tactics2d.behavior
pydoc.render_doc(tactics2d.behavior)
from tactics2d.behavior import BehaviorModelBase, BitsConfig, SmartConfig
assert 'torch' not in sys.modules
assert not any(
    name.startswith('tactics2d.behavior.') and name.endswith('.model') for name in sys.modules
)
assert BehaviorModelBase.__name__ == 'BehaviorModelBase'
assert BitsConfig().future_steps == 20
assert SmartConfig().future_steps == 80
"""

    subprocess.run([sys.executable, "-c", script], check=True)


class _StubModel(BehaviorModelBase):
    """Model that marks every requested agent and can fail on chosen frames."""

    def __init__(self, parallel_workers=0, fail_on=(), barrier=None):
        self.parallel_workers = parallel_workers
        self.fail_on = set(fail_on)
        self.barrier = barrier

    def predict(self, participants, map_, frame, agent_ids=None):
        """Return a marker per requested agent, optionally synchronizing two predictions."""
        if self.barrier is not None:
            self.barrier.wait()
        if frame in self.fail_on:
            raise RuntimeError(f"cannot predict frame {frame}")
        return {agent_id: (frame, agent_id) for agent_id in agent_ids or ()}

    def rollout(
        self, participants, map_, ego_id, start_frame=None, controlled_ids=None, **model_options
    ):
        """Return the common result without running a model."""
        return BehaviorRolloutResult(
            ego_id=ego_id,
            frames=[] if start_frame is None else [start_frame],
            controlled_ids=list(controlled_ids or [ego_id]),
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    "workers, options, parallel",
    [(0, {}, False), (2, {}, True), (2, {"max_workers": 1}, False), (0, {"max_workers": 2}, True)],
    ids=["default", "parallel", "force-sequential", "force-parallel"],
)
def test_predict_batch_reuses_agent_ids_across_frames(workers, options, parallel):
    # The barrier requires both predictions to run concurrently.
    barrier = Barrier(2, timeout=5) if parallel else None
    model = _StubModel(parallel_workers=workers, barrier=barrier)
    frames = [20, 10]
    result = model.predict_batch({}, None, frames, agent_ids=iter([1, 2]), **options)

    if not parallel:
        assert list(result) == frames
    assert result == {frame: {1: (frame, 1), 2: (frame, 2)} for frame in frames}


@pytest.mark.integration
@pytest.mark.parametrize("workers", [0, 2], ids=["sequential", "parallel"])
def test_predict_batch_isolates_failed_frames(caplog, workers):
    model = _StubModel(parallel_workers=workers, fail_on=(20,))

    with caplog.at_level(logging.WARNING, logger="tactics2d.behavior.base"):
        result = model.predict_batch({}, None, [10, 20, 30], agent_ids=[1])

    assert result[10] == {1: (10, 1)}
    assert result[20] == {}
    assert result[30] == {1: (30, 1)}
    assert any(
        record.levelno == logging.WARNING and record.exc_info and record.exc_info[0] is RuntimeError
        for record in caplog.records
    )


@pytest.mark.parametrize("option", ["route_map", "decider"])
def test_predict_batch_rejects_model_specific_options(option):
    with pytest.raises(TypeError):
        _StubModel().predict_batch({}, None, [10], **{option: {}})


def test_rollout_declares_the_shared_arguments():
    """The common interface accepts a minimal rollout and optional model parameters."""
    signature = inspect.signature(BehaviorModelBase.rollout)
    call = signature.bind(_StubModel(), {}, None, ego_id=1, horizon_ms=1000)
    call.apply_defaults()

    assert call.arguments["start_frame"] is None
    assert call.arguments["controlled_ids"] is None


def test_rollout_result_start_frame_is_keyword_only():
    trajectory = Trajectory(7)
    plans = {100: [(200, 1.0, 2.0)]}
    args = (7, [100, 200], [7], {7: trajectory}, 1, None, trajectory, plans)
    result = TrajectoryRolloutResult(*args, start_frame=100)

    assert result.trajectory is trajectory and result.plans is plans
    assert replace(result, completed_steps=1).start_frame == 100
    with pytest.raises(TypeError):
        TrajectoryRolloutResult(*args, 100)
