# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the shared behavior-model batch interface."""

import inspect
import logging
import subprocess
import sys
from dataclasses import replace
from threading import Barrier

import pytest

from tactics2d.behavior import BehaviorModelBase, BehaviorRolloutResult
from tactics2d.behavior.lane_access import routing_participant
from tactics2d.behavior.results import TrajectoryRolloutResult
from tactics2d.participant.element import Pedestrian, Vehicle
from tactics2d.participant.trajectory import Trajectory


@pytest.mark.parametrize(
    "name, expected",
    [("medium_car", "car"), ("vehicle", "car"), ("bus", "bus"), ("emergency", "emergency")],
)
def test_vehicle_access_uses_the_declared_type(name, expected):
    vehicle = Vehicle(1, type_=name)
    assert vehicle.type_ == name
    assert routing_participant(vehicle) == expected


def test_non_vehicle_observations_do_not_use_car_permissions():
    assert routing_participant(Pedestrian(1)) is None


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
def test_predict_batch_runs_sequentially_by_default():
    """A model that asks for no parallelism predicts every frame in order."""
    model = _StubModel()

    frames = [30, 10, 20]
    result = model.predict_batch({}, None, frames, agent_ids=[1, 2])

    assert list(result) == frames
    for frame in frames:
        assert result[frame] == {1: (frame, 1), 2: (frame, 2)}


@pytest.mark.integration
def test_predict_batch_dispatches_across_workers():
    """Two predictions must overlap and both must return their own frame's result."""
    model = _StubModel(parallel_workers=2, barrier=Barrier(2, timeout=5))

    result = model.predict_batch({}, None, [10, 20], agent_ids=[1])

    assert result == {10: {1: (10, 1)}, 20: {1: (20, 1)}}


@pytest.mark.integration
@pytest.mark.parametrize("workers", [1, 2])
def test_predict_batch_reuses_agent_id_iterator(workers):
    results = _StubModel().predict_batch(
        {}, None, [10, 20], agent_ids=iter([1]), max_workers=workers
    )
    assert results == {10: {1: (10, 1)}, 20: {1: (20, 1)}}


@pytest.mark.integration
def test_predict_batch_maps_a_failing_frame_to_an_empty_result(caplog):
    """One frame raising leaves the other frames in the batch intact."""
    model = _StubModel(fail_on=(20,))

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


def test_rollout_metadata_keeps_the_trajectory_and_plans_positional():
    trajectory = Trajectory(7)
    plans = {100: [(200, 1.0, 2.0)]}
    args = (7, [100, 200], [7], {7: trajectory}, 1, None, trajectory, plans)
    result = TrajectoryRolloutResult(*args, start_frame=100)

    assert result.trajectory is trajectory and result.plans is plans
    assert replace(result, completed_steps=1).start_frame == 100
    start = inspect.signature(TrajectoryRolloutResult).parameters["start_frame"]
    assert start.kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        TrajectoryRolloutResult(*args, 100)
