# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""NGSIM dataset parser implementation."""


from math import isfinite
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory

from .trajectory_parse_result import TrajectoryParseResult


class NGSIMParser:
    """Parse NGSIM traffic recordings with integer vehicle IDs and millisecond timing."""

    _ID_TYPES = {"Vehicle_ID": "int64", "Frame_ID": "int64"}

    def extract_meta_data(self, file: str, folder: str):
        """Write per-vehicle statistics to a sibling CSV, retaining source frame numbers."""
        path = Path(folder) / file
        columns = [
            "Vehicle_ID",
            "Frame_ID",
            "v_Length",
            "v_Width",
            "v_Class",
            "v_Vel",
            "v_Acc",
            "Lane_ID",
        ]
        stats = {}
        last_lane = {}
        for chunk in pd.read_csv(path, usecols=columns, dtype=self._ID_TYPES, chunksize=10000):
            for row in chunk.itertuples(index=False):
                id_ = row.Vehicle_ID
                if id_ not in stats:
                    stats[id_] = {
                        "v_Length": row.v_Length,
                        "v_Width": row.v_Width,
                        "v_Class": row.v_Class,
                        "v_Vel_Max": row.v_Vel,
                        "v_Vel_Min": row.v_Vel,
                        "v_Acc_Max": row.v_Acc,
                        "v_Acc_Min": row.v_Acc,
                        "Start_Frame": row.Frame_ID,
                        "End_Frame": row.Frame_ID,
                        "num_Lane_Change": 0,
                    }
                else:
                    entry = stats[id_]
                    entry["v_Vel_Max"] = max(entry["v_Vel_Max"], row.v_Vel)
                    entry["v_Vel_Min"] = min(entry["v_Vel_Min"], row.v_Vel)
                    entry["v_Acc_Max"] = max(entry["v_Acc_Max"], row.v_Acc)
                    entry["v_Acc_Min"] = min(entry["v_Acc_Min"], row.v_Acc)
                    entry["Start_Frame"] = min(entry["Start_Frame"], row.Frame_ID)
                    entry["End_Frame"] = max(entry["End_Frame"], row.Frame_ID)
                    if last_lane[id_] != row.Lane_ID:
                        entry["num_Lane_Change"] += 1
                last_lane[id_] = row.Lane_ID

        frame = pd.DataFrame.from_dict(stats, orient="index")
        frame.index.name = "Vehicle_ID"
        frame.to_csv(path.with_name(f"{path.stem}-meta{path.suffix}"))

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None, ids: list = None
    ) -> TrajectoryParseResult:
        """Read NGSIM vehicle trajectories sampled at 10 Hz.

        Both the time filter and the returned timestamps use `Frame_ID * 100`
        milliseconds. Frame 1 corresponds to 100 ms.

        Args:
            file: Trajectory CSV file name.
            folder: Directory containing the input file.
            time_range: Inclusive interval in milliseconds on the source frame grid.
            ids: Integer vehicle IDs or their decimal strings.

        Returns:
            Participants keyed by integer vehicle ID and the time range of observations
            retained by both filters.

        Raises:
            ValueError: A vehicle ID is fractional, Boolean or an invalid integer string.
        """
        if time_range is not None:
            # Round the inclusive interval inward without scaling the int64 frame column.
            first_frame, last_frame = time_range
            if isfinite(first_frame):
                first_frame, remainder = divmod(first_frame, 100)
                first_frame += remainder != 0
            if isfinite(last_frame):
                last_frame //= 100
        if ids is not None:
            # Mixed numeric dtypes can round distinct int64 IDs during pandas membership tests.
            selected = set()
            for value in ids:
                key = int(value)
                if isinstance(value, (bool, np.bool_)) or (
                    not isinstance(value, str) and value != key
                ):
                    raise ValueError(f"Expected an integer vehicle ID, got {value!r}")
                selected.add(key)

        participants = {}
        first, last = np.inf, -np.inf
        columns = [
            "Vehicle_ID",
            "Frame_ID",
            "v_Length",
            "v_Width",
            "Global_X",
            "Global_Y",
            "v_Vel",
            "v_Acc",
        ]
        # Keep integer columns separate from the floating-point measurements.
        chunks = pd.read_csv(
            Path(folder) / file, usecols=columns, dtype=self._ID_TYPES, chunksize=10000
        )
        for chunk in chunks:
            if time_range is not None:
                chunk = chunk[chunk["Frame_ID"].between(first_frame, last_frame)]
            if ids is not None:
                chunk = chunk[chunk["Vehicle_ID"].isin(selected)]
            for row in chunk.itertuples(index=False):
                stamp = row.Frame_ID * 100
                first = min(first, stamp)
                last = max(last, stamp)
                id_ = row.Vehicle_ID
                if id_ not in participants:
                    participants[id_] = Vehicle(
                        id_=id_,
                        length=row.v_Length * 0.3048,
                        width=row.v_Width * 0.3048,
                        trajectory=Trajectory(id_=id_, fps=10),
                    )
                participants[id_].trajectory.add_state(
                    State(
                        frame=stamp,
                        x=row.Global_X * 0.3048,
                        y=row.Global_Y * 0.3048,
                        speed=row.v_Vel * 0.3048,
                        accel=row.v_Acc * 0.3048,
                    )
                )

        return TrajectoryParseResult(participants, (first, last))
