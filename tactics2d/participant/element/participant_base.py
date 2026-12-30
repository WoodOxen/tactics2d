# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Base implementation."""


import logging
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple, Union

from tactics2d.participant.trajectory import State, Trajectory


class ParticipantBase(ABC):
    """This class defines the essential interfaces required to describe a dynamic traffic participant.

    Subclass it to implement a custom traffic participant.
    With verification enabled a physics model must be supplied or inferred.
    Rejected updates leave the current trajectory unchanged.

    !!! note
        Given that the attributes of this class are commonly utilized across various applications, their types will be verified upon assignment. Whenever feasible, they will be converted to the appropriate type.

    Attributes:
        id_ (Any): The unique identifier of the traffic participant.
        type_ (str): The type of the traffic participant.
        trajectory (Trajectory): The trajectory of the traffic participant.
        color (Any): The color of the traffic participant. This attribute will be left to the sensor module to verify and convert to the appropriate type. You can refer to [Matplotlib's way](https://matplotlib.org/stable/users/explain/colors/colors.html) to specify validate colors. Defaults to black (0, 0, 0).
        length (float): The length of the traffic participant. The unit is meter. Defaults to None.
        width (float): The width of the traffic participant. The unit is meter. Defaults to None.
        height (float): The height of the traffic participant. The unit is meter. Defaults to None.
        verify (bool): Whether to verify the trajectory to bind or the state to add. Defaults to False.
        physics_model (PhysicsModelBase): The physics model of the traffic participant. Defaults to None.
        geometry (Any): The geometry shape of the traffic participant. *It should be overridden to implement.* This attribute is **read-only**.
        current_state (State): The current state of the traffic participant. This attribute is **read-only**.
    """

    __annotations__ = {
        "type_": str,
        "length": float,
        "width": float,
        "height": float,
        "verify": bool,
    }
    _default_color = (0, 0, 0, 255)
    # Template reloads may replace only the model we created. Comparing by identity
    # also protects a custom model assigned after construction.
    _auto_physics = None

    def __init__(self, id_: Any, type_: str, trajectory: Trajectory = None, **kwargs):
        """Initialize the traffic participant.

        Args:
            id_ (Any): The unique identifier of the traffic participant.
            type_ (str): The type of the traffic participant.
            trajectory (Trajectory, optional): The trajectory of the traffic participant.

        Keyword Args:
            color (Any): The color of the traffic participant. This argument will be left to the sensor module to verify and convert to the appropriate type.
            length (float): The length of the traffic participant. The unit is meter.
            width (float): The width of the traffic participant. The unit is meter.
            height (float): The height of the traffic participant. The unit is meter.
            verify (bool): Whether to verify the trajectory to bind or the state to add. Defaults to False.
            physics_model (PhysicsModelBase, optional): The model used to verify state transitions.

        Raises:
            ValueError: If verification is enabled and no physics model can be inferred or supplied.
            RuntimeError: If the physics model rejects the initial trajectory.
        """
        setattr(self, "id_", id_)

        if "color" not in kwargs or kwargs["color"] is None:
            self.color = self._default_color
        else:
            self.color = kwargs["color"]

        for key in self.__annotations__.keys():
            setattr(self, key, kwargs.get(key, None))

        self.type_ = type_
        self.verify = False if self.verify is None else self.verify
        self.physics_model = kwargs.get("physics_model")
        self._configure_motion()
        if self.verify and self.physics_model is None:
            raise ValueError(f"Participant {self.id_} requires a physics model for verification.")

        if trajectory is not None:
            self.bind_trajectory(trajectory)
        else:
            self.trajectory = Trajectory(id_=self.id_)

    def _configure_motion(self):
        """Set up motion limits and the default model before binding an initial trajectory."""

    def __setattr__(self, __name: str, __value: Any):
        if __name in self.__annotations__:
            if __value is None:
                super().__setattr__(__name, None)
            elif isinstance(__value, self.__annotations__[__name]):
                super().__setattr__(__name, __value)
            else:
                try:
                    if isinstance(__value, tuple):
                        # Handle tuple type annotations (e.g., Union[Type1, Type2] stored as tuple)
                        annotation = self.__annotations__[__name]
                        if isinstance(annotation, tuple):
                            for __type in annotation:
                                if isinstance(__value, __type):
                                    super().__setattr__(__name, __type(__value))
                                    break
                        else:
                            # annotation is a single type
                            if isinstance(__value, annotation):
                                super().__setattr__(__name, annotation(__value))
                    else:
                        super().__setattr__(__name, self.__annotations__[__name](__value))
                except:
                    super().__setattr__(__name, None)
                    logging.warning(f"Cannot set {__name} to {__value}. Set to None instead.")
        else:
            super().__setattr__(__name, __value)

    def bind_trajectory(self, trajectory: Trajectory):
        """Bind a trajectory to the traffic participant, verifying it first when enabled.

        Args:
            trajectory (Trajectory): A trajectory to be bound to the traffic participant.

        Raises:
            TypeError: If the input trajectory is not of type [Trajectory][tactics2d.participant.trajectory.Trajectory].
            RuntimeError: If the physics model rejects the trajectory. The current trajectory stays unchanged.
        """
        if not isinstance(trajectory, Trajectory):
            raise TypeError("The trajectory must be an instance of Trajectory.")
        if self.verify and not self.physics_model.verify_states(trajectory):
            raise RuntimeError(f"Invalid trajectory for participant {self.id_}.")
        self.trajectory = trajectory

    @property
    @abstractmethod
    def geometry(self) -> Union["LinearRing", float, None]:
        """The geometry shape of the traffic participant. *It should be overridden in implementation.*"""

    @property
    def current_state(self) -> State:
        return self.trajectory.get_state()

    @abstractmethod
    def get_pose(self, frame: int = None):
        """This function gets the pose of the traffic participant at the requested frame. *It should be overridden in implementation.*

        Args:
            frame (int, optional): The requested frame. The unit is millisecond (ms).
        """

    @abstractmethod
    def get_trace(self, frame_range: Tuple[int, int] = None):
        """This function gets the trace of the traffic participant within the requested frame range. *It should be overridden in implementation.*

        Args:
            frame_range (Tuple[int, int], optional): The requested frame range. The first element is the start frame, and the second element is the end frame. The unit is millisecond (ms).
        """

    def is_active(self, frame: Optional[int]) -> bool:
        """Check for a state at the exact timestamp in milliseconds.

        Pass `None` to check for a current state, as in `get_state(None)`.
        Missing timestamps within a trajectory always return False.
        """
        if not self.trajectory:
            return False
        return frame is None or self.trajectory.has_state(frame)

    def add_state(self, state: State):
        """Record the first state and verify subsequent transitions when enabled.

        Args:
            state (State): The state to be added to the trajectory.

        Raises:
            RuntimeError: If the physics model rejects the transition. History stays unchanged.
        """
        if self.verify and self.current_state is not None:
            if not self.physics_model.verify_state(state, self.current_state):
                raise RuntimeError(f"Invalid state for participant {self.id_} at {state.frame} ms.")
        self.trajectory.add_state(state)

    def get_state(self, frame: int = None) -> State:
        """This function returns the state of the participant at the requested frame.

        Args:
            frame (int, optional): The requested frame. The unit is millisecond (ms). If the frame is not specified, the function will return the current state.

        Returns:
            State: The state of the participant at the requested frame.

        Raises:
            KeyError: The requested frame is not found in the trajectory.
        """
        return self.trajectory.get_state(frame)

    def get_states(self, frame_range: Tuple[int] = None, frames: List[int] = None) -> List[State]:
        """Get the traffic participant's states within the requested frame range.

        Args:
            frame_range (Tuple[int, int], optional): The requested frame range. The first element is the start frame, and the second element is the end frame. The unit is millisecond (ms).
            frames (List[int], optional): The requested frames. The unit is millisecond (ms). If the frames are not in the ascending order, they will be sorted before the states are returned.

        Returns:
            List[State]: A list of the traffic participant's states. If the frame_range is specified, the function will return the states within the requested range. If the frames is specified, the function will return the states at the requested frames. If neither is specified, the function will return all states.

        Raises:
            ValueError: The `frame_range` must be a tuple with two elements.
            KeyError: Any requested frame in `frames` is not found in the trajectory.
        """

        if frame_range is None and frames is None:
            return [self.trajectory.get_state(frame) for frame in self.trajectory.frames]
        elif frame_range is not None:
            if len(frame_range) == 2:
                start_frame, end_frame = frame_range
                return [
                    self.trajectory.get_state(frame)
                    for frame in self.trajectory.frames
                    if frame >= start_frame and frame <= end_frame
                ]
            else:
                raise ValueError("The frame range must be a tuple with two elements.")
        elif frames is not None:
            frames = sorted(frames)
            return [self.trajectory.get_state(frame) for frame in frames]

    def reset(self, state: State = None, keep_history: bool = False):
        """Reset the object to a requested state. If the initial state is not specified, the object will be reset to the same initial state as previous.

        Args:
            state (State, optional): The initial state of the object.
            keep_history (bool, optional): Whether to keep the record of history trajectory.
                This argument only works when the state is not specified. When the state is
                not `None`, the trajectory will be reset to the new state.
                Defaults to False.
        """
        self.trajectory.reset(state, keep_history)
