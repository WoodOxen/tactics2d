# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Guess type implementation."""


from pathlib import Path

import joblib
import numpy as np

from tactics2d.participant.trajectory.trajectory import Trajectory


class GuessType:
    """This class provides a set of SVM classifiers to roughly guess the type of a traffic participant based on different features.

    The training process of the SVM classifiers are in the ./utils folder.
    """

    def __init__(self):
        model_path = Path(__file__).resolve().parent / "trajectory_classifier.m"
        self.trajectory_clf = joblib.load(model_path)

    def guess_by_size(self, size_info: tuple, hint_type: str):
        """Guess the type of the participant by the size information with SVM model.

        This method is usually used to distinguish different type of vehicles.

        [TODO]: To be implemented.

        Args:
            size_info (tuple): _description_
            hint_type (str): _description_
        """
        return

    def guess_by_trajectory(self, trajectory: Trajectory) -> str:
        """Guess the type of the participant by the trajectory with SVM model.

        The classifier uses four speed statistics and the standard deviation
        of heading changes between consecutive observations.

        Args:
            trajectory (Trajectory): A nonempty track with speeds in m/s and headings in radians.

        Returns:
            str: Predicted participant type.
        """
        history_speed = np.array([state.speed for state in trajectory.history_states.values()])
        history_heading = np.array([state.heading for state in trajectory.history_states.values()])
        speed_max = np.max(history_speed)
        speed_min = np.min(history_speed)
        speed_mean = np.mean(history_speed)
        speed_std = np.std(history_speed)
        # A heading crossing from 179° to -179° turns by 2°.
        heading_changing_std = (
            np.std(np.diff(np.unwrap(history_heading))) if len(history_heading) > 1 else 0
        )

        X = np.array([[speed_min, speed_max, speed_mean, speed_std, heading_changing_std]])
        y_predict = self.trajectory_clf.predict(X)

        return y_predict[0]
