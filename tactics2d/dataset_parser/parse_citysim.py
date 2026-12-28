# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CitySim dataset parser implementation."""


import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl

from tactics2d.participant.element import Vehicle

from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult


class CitySimParser:
    """This class implements a parser of the CitySim Dataset.

    !!! quote "Reference"
        Zheng, Ou, et al. "CitySim: A drone-based vehicle trajectory dataset for safety-oriented research and digital twins." Transportation research record 2678.4 (2024): 606-621.
    """

    def get_time_range(self, file: str, folder: str) -> Tuple[int, int]:
        """This function gets the time range of a single trajectory data file.

        Args:
            file (str): The name of the trajectory data file. The file is expected to be a csv file.
            folder (str): The path to the folder containing the trajectory data.

        Returns:
            actual_time_range (Tuple[int, int]): The time range of the trajectory data. The first element is the start time. The second element is the end time. The unit of time stamp is millisecond.
        """
        frames = pl.read_csv(Path(folder) / file, columns=["frameNum"])["frameNum"]
        return observation_range((frames * 1000 / 30).cast(pl.Int64))

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None, ids: list = None
    ) -> TrajectoryParseResult:
        """This function parses the trajectory data of CitySim datasets. The states were collected at 30Hz.

        Args:
            file (str): The name of the trajectory data file. The file is expected to be a csv file.
            folder (str): The path to the folder containing the trajectory data.
            time_range (Tuple[int, int], optional): The time range of the trajectory data to parse. The unit of time stamp is millisecond. If the time range is not given, the parser will parse the whole trajectory data. Defaults to None.
            ids (list, optional): The list of trajectory ids that needs to parse. If this value is not specified, the parser will parse all the trajectories within the time range. Defaults to None.

        Returns:
            participants (dict): A dictionary of participants. The keys are the ids of the participants. The values are the participants.
            time_range: Inclusive bounds in milliseconds or (inf, -inf) for no observations.
        """
        tracks = pl.scan_csv(Path(folder) / file).with_columns(
            (pl.col("frameNum") * 1000 / 30).cast(pl.Int64).alias("frame")
        )
        if ids is not None:
            tracks = tracks.filter(pl.col("carId").is_in([int(key) for key in ids]))
        if time_range is not None:
            tracks = tracks.filter(pl.col("frame").is_between(*time_range))

        corners = [f"boundingBox{i}{axis}ft" for i in range(1, 5) for axis in "XY"]
        rows = tracks.select(
            pl.col("carId").cast(pl.Int64).alias("track_id"),
            "frame",
            (pl.col("carCenterXft") * 0.3048).alias("x"),
            (pl.col("carCenterYft") * 0.3048).alias("y"),
            (pl.col("course") * np.pi / 180).alias("heading"),
            (pl.col("speed") * 0.447).alias("speed"),
            *corners,
        ).collect()
        if rows.is_empty():
            return TrajectoryParseResult({})

        trajectories = assemble_trajectories(rows, fps=30.0, stable_freq=False)
        # Size comes from the first observed box in the requested interval.
        first = rows.unique("track_id", keep="first", maintain_order=True)
        boxes = first.select(corners).to_numpy().reshape(-1, 4, 2) * 0.3048
        edges = np.linalg.norm(np.roll(boxes, -1, axis=1) - boxes, axis=2)
        dimensions = (edges[:, :2] + edges[:, 2:]) / 2
        irregular = (np.abs(edges[:, :2] - edges[:, 2:]) > 0.1).any(axis=1)
        participants = {}
        for track_id, size, warn in zip(first["track_id"], dimensions, irregular):
            if warn:
                logging.warning("The shape of Vehicle %s is not a rectangle.", track_id)
            participants[track_id] = Vehicle(
                id_=track_id, length=max(size), width=min(size), trajectory=trajectories[track_id]
            )
        return TrajectoryParseResult(participants, observation_range(rows["frame"]))
