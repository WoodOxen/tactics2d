# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for env."""


import sys

sys.path.append(".")
sys.path.append("..")

import logging
import os
import time

import numpy as np
import pytest
from gymnasium.error import InvalidAction

logging.basicConfig(level=logging.INFO)

_HAS_DISPLAY = bool(os.getenv("DISPLAY"))


from tactics2d.envs import ParkingEnv, RacingEnv
from tactics2d.traffic import ScenarioStatus, TrafficStatus


@pytest.fixture
def seeded_map():
    """The map generators use NumPy's global random state."""
    state = np.random.get_state()
    np.random.seed(7)
    yield
    np.random.set_state(state)


@pytest.mark.env
def test_parking_discrete_actions(seeded_map):
    """Exercise all five commands, steering while the vehicle is moving."""
    with ParkingEnv(render_mode="none", continuous=False) as env:
        _, info = env.reset(seed=7)
        for invalid in (-1, 5, 1.5):
            with pytest.raises(InvalidAction):
                env.step(invalid)

        model = env.scenario_manager.agent.physics_model
        commands = [(3, 0, 1), (1, -0.5, 0), (0, 0, 0), (2, 0.5, 0), (np.array(4), 0, -1)]
        for action, steering, accel in commands:
            expected, _, _ = model.step(info["state"], accel, steering)
            _, _, terminated, truncated, info = env.step(action)
            state = info["state"]
            assert not terminated and not truncated
            assert state.location == pytest.approx(expected.location)
            assert state.heading == pytest.approx(expected.heading)
            assert state.speed == pytest.approx(expected.speed)


@pytest.mark.env
def test_racing_lane_departure(seeded_map):
    """Steer off the track without being credited for a complete lap."""
    with RacingEnv(render_mode="none", continuous=False) as env:
        env.reset(seed=7)
        _, _, terminated, truncated, _ = env.step(142)
        assert not terminated and not truncated
        for _ in range(30):
            _, reward, terminated, truncated, info = env.step(142)
            if terminated or truncated:
                break

        assert truncated and not terminated
        assert info["scenario_status"] is ScenarioStatus.FAILED
        assert info["traffic_status"] is TrafficStatus.OFF_LANE
        assert reward == -5


def _simulate(env_type, render_mode, n_iter=600):
    env = env_type(render_mode=render_mode, render_fps=60, max_step=2000)
    env.reset(42)

    t1 = time.time()
    for i in range(n_iter):
        _ = env.step(action=env.action_space.sample())
        if render_mode == "human":
            env.render()
    t2 = time.time()
    env.close()

    name = env_type.__name__
    logging.info(f"{name}[{render_mode}] simulation took {t2 - t1:.2f} seconds.")
    logging.info(f"{name}[{render_mode}] average fps is {n_iter / (t2 - t1): .2f} Hz.")


@pytest.mark.env
@pytest.mark.slow
@pytest.mark.parametrize(
    "render_mode",
    [
        "rgb_array",
        pytest.param(
            "human",
            marks=pytest.mark.skipif(
                not _HAS_DISPLAY, reason="DISPLAY not available, cannot open window."
            ),
        ),
    ],
)
def test_racing_env(render_mode):
    _simulate(RacingEnv, render_mode)


@pytest.mark.env
@pytest.mark.slow
@pytest.mark.parametrize(
    "render_mode",
    [
        "rgb_array",
        pytest.param(
            "human",
            marks=pytest.mark.skipif(
                not _HAS_DISPLAY, reason="DISPLAY not available, cannot open window."
            ),
        ),
    ],
)
def test_parking_env(render_mode):
    _simulate(ParkingEnv, render_mode)


@pytest.mark.env
@pytest.mark.skip(reason="Terminal only")
def test_manual_control():
    pass
