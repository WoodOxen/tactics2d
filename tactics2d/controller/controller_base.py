# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Base controller implementation."""

from abc import ABC, abstractmethod

from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl


class ControllerBase(ABC):
    """Abstract base class for all controllers in Tactics2D.

    Controllers are responsible for converting high-level goals into low-level
    control commands (steering, acceleration). Each controller implements a
    specific control algorithm (e.g., PID, pure pursuit, IDM) and must define
    how to compute control outputs given the current state and optional
    additional inputs.
    """

    @abstractmethod
    def step(self, ego_state: State, **kwargs) -> VehicleControl:
        """Compute control commands for the ego vehicle.

        This is the main interface for controllers. Subclasses must implement
        this method to compute steering and acceleration commands based on
        the current ego state and any additional required inputs.

        Args:
            ego_state (State): Current state of the ego vehicle.
            **kwargs (dict): Controller inputs such as `leading_state`, `waypoints` or `wheel_base`.

        Returns:
            VehicleControl: Steering angle in radians and longitudinal acceleration in m/s².
        """
        pass

    def reset(self) -> None:
        """Reset the controller's internal state.

        This method should be called when the simulation resets or the
        controller is reused. Default implementation does nothing.
        """
        pass

    def configure(self, **kwargs) -> None:
        """Configure controller parameters.

        Update controller parameters dynamically. Subclasses should override
        this to validate and apply parameter updates.

        Args:
            **kwargs (dict): Parameter names and values to update.

        Raises:
            AttributeError: If any name is not a public controller parameter.
                No parameters are changed in that case.
        """
        # Check the whole set first so a bad key cannot leave a partial update.
        for key in kwargs:
            if (
                key.startswith("_")
                or key.isupper()
                or not hasattr(self, key)
                or callable(getattr(self, key))
            ):
                raise AttributeError(f"{type(self).__name__} has no parameter '{key}'")
        for key, value in kwargs.items():
            setattr(self, key, value)

    @staticmethod
    def _create_style_interpolator(
        y_left: float, y_right: float, x_left: float = -1.0, x_right: float = 1.0
    ):
        """Create a linear interpolator for driving style adjustment.

        Args:
            y_left: Parameter value at style_id = x_left (typically -1.0).
            y_right: Parameter value at style_id = x_right (typically 1.0).
            x_left: Left bound of style_id range. Default -1.0.
            x_right: Right bound of style_id range. Default 1.0.

        Returns:
            interpolator (interp1d): Linear function clamped to `y_left` and `y_right`
                outside the style range.
        """
        from scipy.interpolate import interp1d

        return interp1d(
            [x_left, x_right],
            [y_left, y_right],
            kind="linear",
            bounds_error=False,
            fill_value=(y_left, y_right),
        )
