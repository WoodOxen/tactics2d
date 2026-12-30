# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Physics model base implementation."""


from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from tactics2d.participant.trajectory import State, Trajectory

StepResultT = TypeVar("StepResultT", covariant=True)


class PhysicsModelBase(ABC, Generic[StepResultT]):
    """Abstract base for traffic participant motion models.

    Attributes:
        _DELTA_T (int): The default time interval between the current state and the new state, 5 milliseconds (ms).
        _MIN_DELTA_T (int): The minimum time interval between the current state and the new state, 1 millisecond (ms).
        _G (float): The gravitational acceleration, 9.81 m/s^2.
    """

    _DELTA_T: int = 5
    _MIN_DELTA_T: int = 1
    _G = 9.81  # gravitational acceleration, m/s^2

    @abstractmethod
    def step(self, state: State, *args: Any, **kwargs: Any) -> StepResultT:
        """Advance a state with the controls defined by the concrete model.

        The optional interval is in milliseconds. PointMass returns a State.
        Single-track models also return applied controls and, for drift,
        the updated wheel angular velocities.
        """

    @abstractmethod
    def verify_state(self, state: State, last_state: State, interval: int = None) -> bool:
        """This abstract function defines an interface to verify the validity of the new state based on the physics model.

        Args:
            state (State): The new state of the traffic participant.
            last_state (State): The last state of the traffic participant.
            interval (int): The time interval between the last state and the new state. The unit is millisecond.

        Returns:
            True if the new state is valid, False otherwise.
        """

    def verify_states(self, trajectory: Trajectory) -> bool:
        """This function verifies a sequence of states over time based on the physics model. The default implementation calls verify_state() for each state in the sequence. However, this function is expected to be overridden to implement more efficient verification.

        Args:
            trajectory (Trajectory): The trajectory of the traffic participant.

        Returns:
            True if the trajectory is valid, False otherwise.
        """
        observations = iter(trajectory.history_states.values())
        last_state = next(observations, None)
        for state in observations:
            if not self.verify_state(state, last_state, state.frame - last_state.frame):
                return False
            last_state = state

        return True
