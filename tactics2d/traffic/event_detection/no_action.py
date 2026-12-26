# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""No action implementation."""

from __future__ import annotations

from shapely.geometry import Polygon

from .event_base import EventBase


class NoAction(EventBase):
    """This class defines a detector to check whether the agent has no action for a long time.

    Attributes:
        last_pose (Polygon | None): The previous footprint used for comparison.
        cnt_no_action (int): The counter of the no-action time period.
        max_step (int): The maximum tolerant time step for no action. Defaults to 100.
    """

    def __init__(self, max_step=100):
        """Initialize the attributes in the class.

        Args:
            max_step (int, optional): Number of consecutive nearly unchanged poses
                tolerated before the detector triggers. Defaults to 100.
        """
        self.last_pose = None
        self.cnt_no_action = 0
        self.max_step = max_step

    def update(self, agent_pose: Polygon) -> bool:
        """This function updates the no-action counter based on the given agent pose.

        Args:
            agent_pose (Polygon): The current pose of the agent.

        Returns:
            `True` when more than `max_step` consecutive updates have an intersection
            over union above 0.999 with the preceding pose.
        """
        if self.last_pose is None:
            self.last_pose = agent_pose
        else:
            intersection = agent_pose.intersection(self.last_pose)
            union = agent_pose.union(self.last_pose)
            iou = intersection.area / union.area
            if iou > 0.999:
                self.cnt_no_action += 1
            else:
                self.cnt_no_action = 0
            self.last_pose = agent_pose

        return self.cnt_no_action > self.max_step

    def reset(self):
        """This function resets the no-action counter."""
        self.last_action = None
        self.cnt_no_action = 0
