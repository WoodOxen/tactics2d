# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for trajectory rendering and forecast errors in the tutorials."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory


@pytest.fixture(scope="module")
def tutorial():
    """Load the notebook helpers without changing the test suite's import path."""
    path = Path(__file__).resolve().parents[1] / "docs" / "tutorial" / "tutorial_common.py"
    spec = spec_from_file_location("tutorial_common", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_intersim_renders_executed_ego_until_stop(tutorial):
    recording = Trajectory(id_=8)
    recording.add_state(State(frame=1000, x=2.0, y=0.0, heading=0.0))
    recording.add_state(State(frame=1100, x=3.0, y=0.0, heading=0.0))
    ego = Vehicle(id_=8, trajectory=recording)
    # InterSim stores ego poses separately from the neighbor trajectories.
    result = SimpleNamespace(
        ego_id=8,
        frames=[1000, 1100],
        committed_ids=[8],
        trajectories={},
        poses={8: np.array([[2, 0, 0, 0], [4, 0, 0, 0.2], [6, 0, 0, 0.3]])},
    )

    replay = tutorial.rollout_participants(result, {8: ego})[8].trajectory

    assert replay.last_frame == 1100
    assert replay.get_state(1100).x == 4.0
    assert replay.get_state(1100).heading == pytest.approx(0.2)
    assert ego.trajectory.get_state(1100).x == 3.0
    assert not result.trajectories


def test_forecast_errors_use_only_matched_steps(tutorial):
    """The last matching observation determines FDE even if the forecast continues."""
    predicted = Trajectory(id_=8)
    recorded = Trajectory(id_=8)
    predicted.add_state(State(frame=100, x=1, y=0))
    predicted.add_state(State(frame=200, x=3, y=0))
    predicted.add_state(State(frame=300, x=5, y=0))
    recorded.add_state(State(frame=100, x=0, y=0))
    recorded.add_state(State(frame=210, x=0, y=0))

    shared, full = tutorial.report_displacement_errors(predicted, recorded, shared_horizon_steps=1)

    assert shared == pytest.approx((1.0, 1.0, 1))
    assert full == pytest.approx((2.0, 3.0, 2))


def test_forecast_without_a_match_has_no_finite_error(tutorial):
    predicted = Trajectory(id_=8)
    recorded = Trajectory(id_=8)
    predicted.add_state(State(frame=100, x=1, y=0))
    recorded.add_state(State(frame=151, x=1, y=0))

    errors = tutorial.displacement_errors(predicted, recorded, tolerance_ms=50)

    assert errors == (np.inf, np.inf, 0)
