# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for behavior tutorial summaries and replay rendering."""

from pathlib import Path

import numpy as np
import pytest

from tactics2d.behavior import BehaviorRolloutResult
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory


@pytest.fixture
def tutorial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "docs" / "tutorial"))
    import tutorial_common

    return tutorial_common


def test_intersim_renders_executed_ego_until_stop(tutorial):
    pytest.importorskip("torch", reason="InterSim requires the behavior extra.")
    from tactics2d.behavior.intersim.rollout import InterSimRolloutResult

    recording = Trajectory(id_=8)
    recording.add_state(State(frame=1000, x=2.0, y=0.0, heading=0.0))
    recording.add_state(State(frame=1100, x=3.0, y=0.0, heading=0.0))
    ego = Vehicle(id_=8, trajectory=recording)
    result = InterSimRolloutResult(
        ego_id=8,
        frames=[1000, 1100],
        committed_ids=[8],
        poses={8: np.array([[2, 0, 0, 0], [4, 0, 0, 0.2], [6, 0, 0, 0.3]])},
    )

    replay = tutorial.rollout_participants(result, {8: ego})[8].trajectory

    assert replay.last_frame == 1100
    assert replay.get_state(1100).x == 4.0
    assert replay.get_state(1100).heading == pytest.approx(0.2)
    assert ego.trajectory.get_state(1100).x == 3.0
    assert not result.trajectories


def test_rollout_reports_executed_ego_with_empty_relevant_set(tutorial, capsys):
    result = BehaviorRolloutResult(
        ego_id=8,
        frames=[1000, 1100, 1200],
        cycles=1,
        controlled_ids=[],
        committed_ids=[8],
        completed_steps=2,
        committed_from_ms=1100,
        committed_until_ms=1200,
        termination_reason="ego_collision",
    )

    tutorial.report_rollout(result)

    output = capsys.readouterr().out
    assert "ego_collision" in output
    assert "2 steps (1100-1200 ms)" in output
    assert "agents: 1 | ego: True" in output


def test_forecast_reports_partial_coverage(tutorial, capsys):
    predicted = Trajectory(id_=8)
    recorded = Trajectory(id_=8)
    predicted.add_state(State(frame=100, x=1, y=0))
    predicted.add_state(State(frame=200, x=2, y=0))
    recorded.add_state(State(frame=100, x=0, y=0))

    _, full = tutorial.report_displacement_errors(predicted, recorded, shared_horizon_steps=1)

    assert full == (1.0, 1.0, 1)
    assert "0.2 s forecast | 1/2 matched" in capsys.readouterr().out
