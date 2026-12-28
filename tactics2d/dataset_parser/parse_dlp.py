# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dragon Lake Parking dataset parser implementation."""


from pathlib import Path
from typing import Tuple

import numpy as np
import orjson

from tactics2d.participant.element import Cyclist, Obstacle, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

from .trajectory_parse_result import TrajectoryParseResult


class DLPParser:
    """This class implements a parser of the Dragon Lake Parking Dataset.

    Attributes:
        frame_ids (list[int]): Recorded timestamps in milliseconds from the last selection,
            including frames with no moving agents.

    !!! quote "Reference"
        Shen, Xu, et al. "Parkpredict: Motion and intent prediction of vehicles in parking lots." 2020 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2020.
    """

    _TYPE_MAPPING = {
        "Car": "car",
        "Medium Vehicle": "car",
        "Bus": "bus",
        "Motorcycle": "motorcycle",
        "Bicycle": "bicycle",
        "Pedestrian": "pedestrian",
        "Undefined": "other",
    }

    _CLASS_MAPPING = {
        "Car": Vehicle,
        "Medium Vehicle": Vehicle,
        "Bus": Vehicle,
        "Motorcycle": Cyclist,
        "Bicycle": Cyclist,
        "Pedestrian": Pedestrian,
        "Undefined": Other,
    }

    def __init__(self):
        self.frame_ids = []

    def _generate_participant(self, token, row):
        return self._CLASS_MAPPING[row["type"]](
            id_=token,
            type_=self._TYPE_MAPPING[row["type"]],
            length=row["size"][0],
            width=row["size"][1],
            trajectory=Trajectory(id_=token, fps=25.0, stable_freq=False),
        )

    def _generate_obstacle(self, row, time_range):
        token = row["obstacle_token"]
        state = State(
            frame=time_range[0],
            x=row["coords"][0],
            y=row["coords"][1],
            heading=row["heading"],
            vx=0,
            vy=0,
            ax=0,
            ay=0,
        )
        trajectory = Trajectory(id_=token, fps=25.0, stable_freq=False)
        trajectory.add_state(state)
        return Obstacle(
            id_=token,
            type_=self._TYPE_MAPPING[row["type"]],
            length=row["size"][0],
            width=row["size"][1],
            trajectory=trajectory,
            static_time_range=time_range,
        )

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None
    ) -> TrajectoryParseResult:
        """Read a DLP recording at 25 Hz, retaining its original string tokens.

        Args:
            file: Recording number or the name of a DJI_####_*.json file.
            folder: Directory containing the frames, agents, instances and obstacles files.
            time_range: Inclusive interval in milliseconds, defaulting to the entire recording.

        Returns:
            Participants keyed by the same token as their participant and trajectory IDs,
            and the inclusive range of selected frames in milliseconds. Each static obstacle
            stores one pose and the recording interval in ``static_time_range``.
        """
        if time_range is None:
            time_range = (-np.inf, np.inf)

        file_id = [int(part) for part in str(file).split("_") if part.isdigit()][0]

        def read(name):
            path = Path(folder) / f"DJI_{file_id:04d}_{name}.json"
            return orjson.loads(path.read_bytes())

        frames = []
        for frame in read("frames").values():
            # Decimal seconds may fall just below the exact 40 ms grid after scaling.
            stamp = round(frame["timestamp"] * 1000)
            if time_range[0] <= stamp <= time_range[1]:
                frames.append((stamp, frame["instances"]))
        frames.sort(key=lambda item: item[0])
        self.frame_ids = [stamp for stamp, _ in frames]
        if not frames:
            return TrajectoryParseResult({})
        actual_stamp_range = (frames[0][0], frames[-1][0])

        # DLP stores instances by token. Read only the states referenced by selected frames.
        instances = read("instances")
        agents = read("agents")
        participants = {}
        for stamp, tokens in frames:
            for token in tokens:
                row = instances[token]
                agent_id = row["agent_token"]
                if agent_id not in participants:
                    participants[agent_id] = self._generate_participant(agent_id, agents[agent_id])
                state = State(
                    frame=stamp,
                    x=row["coords"][0],
                    y=row["coords"][1],
                    heading=row["heading"],
                    speed=row["speed"],
                    ax=row["acceleration"][0],
                    ay=row["acceleration"][1],
                )
                participants[agent_id].trajectory.add_state(state)

        # Preserve source order for renderers assigning sequential display IDs.
        participants = {token: participants[token] for token in agents if token in participants}
        for row in read("obstacles").values():
            token = row["obstacle_token"]
            if token in participants:
                raise ValueError(f"Duplicate DLP participant token {token!r}")
            participants[token] = self._generate_obstacle(row, actual_stamp_range)

        return TrajectoryParseResult(participants, actual_stamp_range)
