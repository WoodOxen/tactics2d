# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dragon Lake Parking dataset parser implementation."""


from operator import itemgetter
from pathlib import Path
from typing import Tuple

import numpy as np
import orjson

from tactics2d.participant.element import Cyclist, Obstacle, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.participant.trajectory.state import state_from_observation

from .identifiers import _get_file_id
from .participant_spec import ParticipantSpec
from .trajectory_parse_result import TrajectoryParseResult


def _version(path):
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class DLPParser:
    """Read Dragon Lake Parking (DLP) recordings.

    The first nonempty request indexes the entire recording, even for a short
    window. Reuse the parser to avoid spending time and memory rebuilding the index.
    Switching recordings or changing the frames or instances file invalidates
    the index. Each call creates independent participants and states.

    Attributes:
        frame_ids (list[int]): Recorded timestamps in milliseconds from the last selection,
            including frames with no moving agents.

    !!! quote "Reference"
        Shen, Xu, et al. "Parkpredict: Motion and intent prediction of vehicles in parking lots." 2020 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2020.
    """

    _PARTICIPANT_SPECS = {
        "Car": ParticipantSpec(Vehicle, "car"),
        "Medium Vehicle": ParticipantSpec(Vehicle, "car"),
        "Bus": ParticipantSpec(Vehicle, "bus"),
        "Motorcycle": ParticipantSpec(Cyclist, "motorcycle"),
        "Bicycle": ParticipantSpec(Cyclist, "bicycle"),
        "Pedestrian": ParticipantSpec(Pedestrian, "pedestrian"),
        "Undefined": ParticipantSpec(Other, "other"),
    }

    def __init__(self):
        self.frame_ids = []
        self._index = None

    def _select_frames(self, frame_path, instance_path, time_range):
        """Reuse only the last recording, never mutable participants or decoded JSON."""

        def select(frames):
            rows = [(t, data) for t, data in frames if time_range[0] <= t <= time_range[1]]
            self.frame_ids = [t for t, _ in rows]
            return rows

        frame_key = _version(frame_path)
        if self._index is not None and self._index[0] == frame_key:
            _, instance_key, packed = self._index
            selected = select(packed)
            if not selected or instance_key == _version(instance_path):
                return selected

        self._index = None
        # Round before sorting to preserve input order on the 40 ms grid.
        source = orjson.loads(frame_path.read_bytes())
        frames = sorted(
            ((round(f["timestamp"] * 1000), f) for f in source.values()), key=itemgetter(0)
        )
        selected = select(frames)
        if not selected:
            return []

        instance_key = _version(instance_path)
        instances = orjson.loads(instance_path.read_bytes())
        fields = itemgetter("agent_token", "coords", "heading", "speed", "acceleration")

        def pack(frame):
            rows = map(instances.__getitem__, frame["instances"])
            return orjson.dumps(list(map(fields, rows)))

        # Packed frames retain only the observations consumed by State.
        try:
            packed = tuple((stamp, pack(frame)) for stamp, frame in frames)
        except (KeyError, TypeError):
            # Missing records outside the requested window must not invalidate it.
            return [(stamp, pack(frame)) for stamp, frame in selected]
        self._index = frame_key, instance_key, packed
        return select(packed)

    def _generate_participant(self, token, row):
        return self._PARTICIPANT_SPECS[row["type"]].build(
            Trajectory(id_=token, fps=25.0, stable_freq=False),
            length=row["size"][0],
            width=row["size"][1],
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
            type_=self._PARTICIPANT_SPECS[row["type"]].type_,
            length=row["size"][0],
            width=row["size"][1],
            trajectory=trajectory,
            static_time_range=time_range,
        )

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None
    ) -> TrajectoryParseResult:
        """Read a DLP recording at 25 Hz.

        Each static obstacle stores one pose. Its `static_time_range` runs from
        the first selected timestamp through the last, so the obstacle remains
        visible in later windows within the selection.

        Args:
            file: Recording number or the name of a `DJI_####_*.json` file.
            folder: Directory containing the frames, agents, instances and obstacles files.
            time_range: Inclusive interval in milliseconds, defaulting to the entire recording.

        Returns:
            Participants and the selected time range. The dictionary key, participant
            ID and trajectory ID all use the original string token.

        Raises:
            KeyError: A selected participant or obstacle has an unknown type.
            ValueError: The recording number is ambiguous or missing, or an obstacle
                token duplicates another participant's token.
        """
        if time_range is None:
            time_range = (-np.inf, np.inf)

        file_id = _get_file_id(file)

        def path(name):
            return Path(folder) / f"DJI_{file_id:04d}_{name}.json"

        frames = self._select_frames(path("frames"), path("instances"), time_range)
        if not frames:
            return TrajectoryParseResult({})
        actual_stamp_range = (frames[0][0], frames[-1][0])

        agents = orjson.loads(path("agents").read_bytes())
        participants = {}
        for stamp, payload in frames:
            for agent_id, coords, heading, speed, acceleration in orjson.loads(payload):
                if agent_id not in participants:
                    participants[agent_id] = self._generate_participant(agent_id, agents[agent_id])
                x, y = coords[0], coords[1]
                ax, ay = acceleration[0], acceleration[1]
                # Preserve State's coercions and errors for non-float JSON values.
                typed = tuple(map(type, (x, y, heading, speed, ax, ay))) == (float,) * 6
                build_state = state_from_observation if typed else State
                state = build_state(stamp, x, y, heading, None, None, speed, ax, ay)
                participants[agent_id].trajectory.add_state(state)

        # Preserve source order for renderers assigning sequential display IDs.
        participants = {token: participants[token] for token in agents if token in participants}
        for row in orjson.loads(path("obstacles").read_bytes()).values():
            token = row["obstacle_token"]
            if token in participants:
                raise ValueError(f"Duplicate DLP participant token {token!r}")
            participants[token] = self._generate_obstacle(row, actual_stamp_range)

        return TrajectoryParseResult(participants, actual_stamp_range)
