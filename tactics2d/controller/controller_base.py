# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Base controller implementation."""

from abc import ABC, abstractmethod

import numpy as np

from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl


def _style_value(style_id: float, conservative: float, aggressive: float) -> float:
    """Interpolate a parameter between the two driving styles, clamping at the endpoints."""
    if not isinstance(style_id, (int, float)):
        raise TypeError("style_id must be int or float")
    return float(np.interp(style_id, (-1.0, 1.0), (conservative, aggressive)))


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
        """Compute steering (rad) and acceleration (m/s²) for a single-track model.

        Supply the current vehicle state and the inputs defined by the controller,
        such as a path, speed target or leading vehicle state.
        """

    def reset(self) -> None:
        """Reset the controller's internal state.

        This method should be called when the simulation resets or the
        controller is reused. Default implementation does nothing.
        """

    def configure(self, **kwargs) -> None:
        """Update public controller parameters without resetting control history.

        An unknown parameter raises AttributeError before any updates are applied.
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
