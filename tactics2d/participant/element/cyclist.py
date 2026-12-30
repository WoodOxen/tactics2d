# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cyclist implementation."""


import logging
from typing import Any, Tuple

from shapely.geometry import LinearRing, LineString

from tactics2d.geometry.spatial import _box_outline, _place_outline
from tactics2d.participant.trajectory import Trajectory
from tactics2d.physics import SingleTrackKinematics

from .participant_base import ParticipantBase
from .participant_template import CYCLIST_TEMPLATE


class Cyclist(ParticipantBase):
    """This class defines a cyclist with its common properties.

    Attributes:
        id_ (Any): The unique identifier of the cyclist.
        type_ (str): The type of the cyclist. Defaults to "cyclist".
        trajectory (Trajectory): The trajectory of the cyclist. Defaults to an empty trajectory.
        color (Any): The color of the cyclist. This attribute will be left to the sensor module to verify and convert to the appropriate type. You can refer to [Matplotlib's way](https://matplotlib.org/stable/users/explain/colors/colors.html) to specify validate colors. Defaults to light-orange "#fd9644".
        length (float): The length of the cyclist. The unit is meter. Defaults to None.
        width (float): The width of the cyclist. The unit is meter. Defaults to None.
        height (float): The height of the cyclist. The unit is meter. Defaults to None.
        max_steer (float): The maximum steering angle of the cyclist. The unit is radian. Defaults to 1.05.
        max_speed (float): The maximum speed of the cyclist. The unit is meter per second. Defaults to 22.78.
        max_accel (float): The maximum acceleration of the cyclist. The unit is meter per second squared. Defaults to 5.8.
        max_decel (float): The maximum deceleration of the cyclist. The unit is meter per second squared. Defaults to 7.8.
        steer_range (Tuple[float, float]): The steering angle range of the cyclist. The unit is radian. Defaults to (-1.05, 1.05).
        speed_range (Tuple[float, float]): The speed range of the cyclist. The unit is meter per second. Defaults to (0, 22.78).
        accel_range (Tuple[float, float]): The acceleration range of the cyclist. The unit is meter per second squared. Defaults to (-7.8, 5.8).
        verify (bool): Whether to verify the trajectory to bind or the state to add. Defaults to False.
        physics_model (PhysicsModelBase): The physics model of the cyclist. Defaults to SingleTrackKinematics.
        geometry (float): The geometry shape of the cyclist. It is represented as a bounding box with its original point located at the center. This attribute is **read-only**.
        current_state (State): The current state of the cyclist. This attribute is **read-only**.
    """

    __annotations__ = {
        "type_": str,
        "length": float,
        "width": float,
        "height": float,
        "max_steer": float,
        "max_speed": float,
        "max_accel": float,
        "max_decel": float,
        "verify": bool,
    }
    _default_color = "#fd9644"  # light-orange

    def __init__(self, id_: Any, type_: str = "cyclist", trajectory: Trajectory = None, **kwargs):
        """Initialize a cyclist participant. `tactics2d` treat motorcyclists as cyclists by default.

        Args:
            id_ (Any): The unique identifier of the cyclist.
            type_ (str, optional): The type of the cyclist.
            trajectory (Trajectory, optional): The trajectory of the cyclist.

        Keyword Args:
            color (Any): The color of the cyclist. This argument will be left to the sensor module to verify and convert to the appropriate type.
            length (float): The length of the cyclist. The unit is meter.
            width (float): The width of the cyclist. The unit is meter.
            height (float): The height of the cyclist. The unit is meter.
            max_steer (float): The maximum steering angle of the cyclist. The unit is radian.
            max_speed (float): The maximum speed of the cyclist. The unit is meter per second.
            max_accel (float): The maximum acceleration of the cyclist. The unit is meter per second squared.
            verify (bool): Whether to verify the trajectory to bind or the state to add.
            physics_model (PhysicsModelBase): Custom [physics model][tactics2d.physics.PhysicsModelBase].
                Used when `verify=True`.
        """
        super().__init__(id_, type_, trajectory, **kwargs)

    def _configure_motion(self):
        self.load_from_template(
            self.type_ if self.type_ in CYCLIST_TEMPLATE else "cyclist", overwrite=False
        )

    @property
    def geometry(self) -> LinearRing:
        return self._bbox

    def load_from_template(self, type_name: str, overwrite: bool = True, template: dict = None):
        """Apply a template and refresh the footprint and motion limits.

        Args:
            type_name (str): The name of the template parameter set to load.
            overwrite (bool, optional): Whether to overwrite attributes that are not None with the template's value.
            template (dict, CYCLIST_TEMPLATE): The template to load from. The available template names are ["cyclist", "moped", "motorcycle"]. You can check the details by calling [list_cyclist_templates()][tactics2d.participant.element.list_cyclist_templates].
        """
        if template is None:
            template = CYCLIST_TEMPLATE

        if type_name in template:
            for key, value in template[type_name].items():
                if getattr(self, key, None) is None or overwrite:
                    setattr(self, key, value)
        else:
            logging.warning(
                f"{type_name} is not in the cyclist template. Cannot auto-complete the empty attributes"
            )
            return

        self.steer_range = (-self.max_steer, self.max_steer)
        self.speed_range = (0, self.max_speed)
        self.accel_range = (-self.max_decel, self.max_accel)
        self._bbox = _box_outline(self.length, self.width)
        if self.verify and self.physics_model is self._auto_physics:
            self.physics_model = self._auto_physics = SingleTrackKinematics(
                lf=self.length / 2,
                lr=self.length / 2,
                steer_range=self.steer_range,
                speed_range=self.speed_range,
                accel_range=self.accel_range,
            )

    def get_pose(self, frame: int = None) -> LinearRing:
        """This function gets the pose of the cyclist at the requested frame.

        Args:
            frame (int, optional): The frame to get the cyclist's pose.

        Returns:
            pose (LinearRing): The cyclist's bounding box which is rotated and moved based on the current state.
        """
        state = self.trajectory.get_state(frame)
        return _place_outline(self._bbox, *state.location, state.heading)

    def get_trace(self, frame_range: Tuple[int, int] = None) -> LinearRing:
        """This function gets the trace of the cyclist within the requested frame range.

        Args:
            frame_range (Tuple[int, int], optional): The requested frame range. The first element is the start frame, and the second element is the end frame. The unit is millisecond (ms).

        Returns:
            The trace of the cyclist within the requested frame range.
        """
        center_line = LineString(self.trajectory.get_trace(frame_range))
        buffer = center_line.buffer(self.width / 2, cap_style="square")
        return LinearRing(buffer.exterior.coords)
