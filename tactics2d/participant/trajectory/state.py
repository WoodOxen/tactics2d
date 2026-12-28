# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""State implementation."""


from typing import Any, Tuple

import numpy as np


def _initialize_cache(assign):
    assign("_cached_speed", None)
    assign("_cached_velocity", None)
    assign("_cached_accel", None)
    assign("_cached_acceleration", None)


class State:
    """This class defines the state element of a trajectory in a 2D Cartesian coordinate system.

    !!! note
        Given that the attributes of this class are commonly utilized across various applications, their types will be verified upon assignment. Whenever feasible, they will be converted to the appropriate type.

    Attributes:
        frame (int): The time stamp. The unit is millisecond (ms).
        x (float): The x-axis coordinate. The unit is meter.
        y (float): The y-axis coordinate. The unit is meter.
        heading (float): The heading direction. The unit is radian.
        vx (float): The velocity in the x-axis. The unit is meter per second (m/s).
        vy (float): The velocity in the y-axis. The unit is meter per second (m/s).
        speed (float): The scalar speed value. The unit is meter per second (m/s). This attribute can be set while initialization or by `set_speed`. If it is not set while vx and vy are available, speed will be obtained by sqrt(vx$^2$+vy$^2$). Otherwise, the speed will be None.
        ax (float): The acceleration in the x-axis. The unit is meter per second squared (m/s$^2$).
        ay (float): The acceleration in the y-axis. The unit is meter per second squared (m/s$^2$).
        accel (float): The scalar acceleration value. The unit is meter per second squared (m/s$^2$). This attribute can be set while initialization or by `set_accel`. If it is not set while ax and ay are available, accel will be obtained by sqrt(ax$^2$+ay$^2$). Otherwise, the accel will be None.
        yaw_rate (float, optional): The yaw rate (angular velocity of the heading). The unit is radian per second (rad/s). Defaults to None. Used by the single-track dynamics/drift models to carry the yaw rate between integration steps; other participants leave it None.
        slip_angle (float, optional): The slip angle at the center of the vehicle. The unit is radian. Defaults to None. Used by the single-track dynamics/drift models to carry the slip angle between integration steps; other participants leave it None.
        location (Tuple[float, float]): The location. The unit is meter. This attribute is **read-only**.
        velocity (Tuple[float, float]): The velocity vector (vx, vy). The unit is meter per second (m/s). If vx and vy are not available but speed and heading are available, the velocity will be obtained by (speed * cos(heading), speed * sin(heading)). Otherwise, the velocity will be None. This attribute is **read-only**.
        acceleration (Tuple[float, float]): The acceleration vector (ax, ay). The unit is meter per second squared (m/s$^2$). If ax and ay are not available, the acceleration will be None. This attribute is **read-only**.
    """

    __annotations__ = {
        "frame": int,
        "x": float,
        "y": float,
        "heading": float,
        "vx": float,
        "vy": float,
        "_speed": float,
        "ax": float,
        "ay": float,
        "_accel": float,
        "yaw_rate": float,
        "slip_angle": float,
    }
    _fields = tuple(__annotations__)

    def __init__(
        self,
        frame: int,
        x: float = 0,
        y: float = 0,
        heading: float = 0,
        vx: float = None,
        vy: float = None,
        speed: float = None,
        ax: float = None,
        ay: float = None,
        accel: float = None,
        yaw_rate: float = None,
        slip_angle: float = None,
    ):
        """Initialize the state of a traffic participant.

        Args:
            frame (int): The time stamp. The unit is millisecond (ms).
            x (float, optional): The x-axis coordinate. The unit is meter.
            y (float, optional): The y-axis coordinate. The unit is meter.
            heading (float, optional): The heading direction. The unit is radian.
            vx (float, optional): The velocity in the x-axis. The unit is meter per second (m/s).
            vy (float, optional): The velocity in the y-axis. The unit is meter per second (m/s).
            speed (float, optional): The scalar speed value. The unit is meter per second (m/s).
            ax (float, optional): The acceleration in the x-axis. The unit is meter per second squared (m/s$^2$).
            ay (float, optional): The acceleration in the y-axis. The unit is meter per second squared (m/s$^2$).
            accel (float, optional): The scalar acceleration value. The unit is meter per second squared (m/s$^2$).
            yaw_rate (float, optional): The yaw rate. The unit is radian per second (rad/s).
            slip_angle (float, optional): The slip angle at the vehicle center. The unit is radian.

        Raises:
            ValueError: If the type of the input value cannot be converted to the expected type, the function will raise a ValueError.
        """
        # Bind the base setter once to preserve descriptors and shared instance
        # dictionary keys without invalidating caches during construction.
        assign = object.__setattr__.__get__(self)
        annotations = self.__annotations__
        values = (frame, x, y, heading, vx, vy, speed, ax, ay, accel, yaw_rate, slip_angle)
        for name, value in zip(State._fields, values):
            expected = annotations[name]
            if value is not None and not isinstance(value, expected):
                try:
                    value = expected(value)
                except Exception:
                    raise ValueError(
                        f"Failed to convert {value} to the expected type of {name}: ({expected})."
                    )
            assign(name, value)

        _initialize_cache(assign)

    def _invalidate_cache(self, attr_name: str) -> None:
        """Invalidate cache based on which attribute changed."""
        # Cache variables may not exist during __init__
        if attr_name in {"vx", "vy", "_speed", "heading"}:
            if hasattr(self, "_cached_speed"):
                self._cached_speed = None
            if hasattr(self, "_cached_velocity"):
                self._cached_velocity = None
        if attr_name in {"ax", "ay", "_accel", "heading"}:
            if hasattr(self, "_cached_accel"):
                self._cached_accel = None
            if hasattr(self, "_cached_acceleration"):
                self._cached_acceleration = None

    def __setattr__(self, __name: str, __value: Any) -> None:
        if __name in self.__annotations__:
            if __value is None:
                super().__setattr__(__name, None)
                self._invalidate_cache(__name)
            elif isinstance(__value, self.__annotations__[__name]):
                super().__setattr__(__name, __value)
                self._invalidate_cache(__name)
            else:
                try:
                    super().__setattr__(__name, self.__annotations__[__name](__value))
                    self._invalidate_cache(__name)
                except:
                    raise ValueError(
                        f"Failed to convert {__value} to the expected type of {__name}: ({self.__annotations__[__name]})."
                    )
        else:
            super().__setattr__(__name, __value)
            self._invalidate_cache(__name)

    def __str__(self):
        return f"{self.__class__.__name__}(frame={self.frame}, x={self.x}, y={self.y}, heading={self.heading}, vx={self.vx}, vy={self.vy}, speed={self.speed}, ax={self.ax}, ay={self.ay}, accel={self.accel})"

    @property
    def location(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def speed(self):
        # Return cached value if available
        if self._cached_speed is not None:
            return self._cached_speed

        if self._speed is not None:
            self._cached_speed = self._speed
            return self._cached_speed

        if None not in [self.vx, self.vy]:
            # Keep derived speed separate from an explicitly supplied measurement.
            self._cached_speed = np.linalg.norm([self.vx, self.vy])
            return self._cached_speed

        return None

    @property
    def velocity(self) -> Tuple[float, float]:
        # Return cached value if available
        if self._cached_velocity is not None:
            return self._cached_velocity

        if None not in [self.vx, self.vy]:
            self._cached_velocity = (self.vx, self.vy)
            return self._cached_velocity

        if None not in [self.speed, self.heading]:
            self._cached_velocity = (
                self.speed * np.cos(self.heading),
                self.speed * np.sin(self.heading),
            )
            return self._cached_velocity

        return None

    @property
    def accel(self) -> float:
        # Return cached value if available
        if self._cached_accel is not None:
            return self._cached_accel

        if None not in [self.ax, self.ay]:
            self._cached_accel = np.linalg.norm([self.ax, self.ay])
            return self._cached_accel

        if self.acceleration is not None:
            self._cached_accel = np.linalg.norm(self.acceleration)
            return self._cached_accel

        return None

    @property
    def acceleration(self) -> Tuple[float, float]:
        # Return cached value if available
        if self._cached_acceleration is not None:
            return self._cached_acceleration

        if None not in [self.ax, self.ay]:
            self._cached_acceleration = (self.ax, self.ay)
            return self._cached_acceleration

        elif None not in [self._accel, self.heading]:
            self._cached_acceleration = (
                self._accel * np.cos(self.heading),
                self._accel * np.sin(self.heading),
            )
            return self._cached_acceleration

        return None

    def set_heading(self, heading: float):
        """This function sets the heading direction (radian)."""
        self.heading = heading

    def set_velocity(self, vx: float, vy: float):
        """This function sets vx, vy."""
        self.vx = vx
        self.vy = vy

    def set_speed(self, speed: float):
        """This function sets the speed."""
        self._speed = speed

    def set_accel(self, ax: float, ay: float):
        """This function sets ax, ay and calculate the scalar value of acceleration."""
        self.ax = ax
        self.ay = ay
        self._accel = np.linalg.norm([self.ax, self.ay])


def state_from_observation(frame, x, y, heading, vx, vy, speed, ax, ay) -> State:
    """Build a State from an integer millisecond stamp and typed, nullable SI measurements."""
    state = object.__new__(State)
    assign = object.__setattr__.__get__(state)
    assign("frame", frame)
    assign("x", x)
    assign("y", y)
    assign("heading", heading)
    assign("vx", vx)
    assign("vy", vy)
    assign("_speed", speed)
    assign("ax", ax)
    assign("ay", ay)
    assign("_accel", None)
    assign("yaw_rate", None)
    assign("slip_angle", None)
    _initialize_cache(assign)
    return state
