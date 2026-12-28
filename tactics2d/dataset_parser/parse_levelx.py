# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Levelx datasets parser implementation."""


import re
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
from pyproj import Proj

from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle

from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult


class LevelXParser:
    """This class implements a parser for the series of datasets collected by the Institute for Automotive Engineering (ika) of RWTH Aachen University. Because the commercial version of the datasets are held by LevelXData, we call this series of datasets LevelX-series datasets. The datasets include: highD, inD, rounD, exiD, uniD.

    !!! quote "Reference"
        Krajewski, Robert, et al. "The highd dataset: A drone dataset of naturalistic vehicle trajectories on german highways for validation of highly automated driving systems." 2018 21st international conference on intelligent transportation systems (ITSC). IEEE, 2018.

        Bock, Julian, et al. "The ind dataset: A drone dataset of naturalistic road user trajectories at german intersections." 2020 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2020.

        Krajewski, Robert, et al. "The round dataset: A drone dataset of road user trajectories at roundabouts in germany." 2020 IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC). IEEE, 2020.

        Moers, Tobias, et al. "The exiD dataset: A real-world trajectory dataset of highly interactive highway scenarios in Germany." 2022 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2022.
    """

    _REGISTERED_DATASET = ["highd", "ind", "round", "exid", "unid"]

    _TYPE_MAPPING = {
        "car": "car",
        "Car": "car",
        "van": "van",
        "truck": "truck",
        "Truck": "truck",
        "truck_bus": "bus",
        "bus": "bus",
        "trailer": "trailer",
        "motorcycle": "motorcycle",
        "bicycle": "bicycle",
        "cycle": "bicycle",
        "pedestrian": "pedestrian",
    }

    _CLASS_MAPPING = {
        "car": Vehicle,
        "Car": Vehicle,
        "van": Vehicle,
        "truck": Vehicle,
        "Truck": Vehicle,
        "truck_bus": Vehicle,
        "bus": Vehicle,
        "trailer": Vehicle,
        "motorcycle": Cyclist,
        "bicycle": Cyclist,
        "cycle": Cyclist,
        "pedestrian": Pedestrian,
    }

    _HIGHD_BOUNDS = {
        1: [-0.00025899967, 0],
        2: [-0.00018397412, 0],
        3: [-0.00021942279, 0],
        4: [-0.00024320481, 0],
        5: [-0.00018558951, 0],
        6: [-0.00024051251, 0.0000336538],
    }

    def __init__(self, dataset: str):
        """Initialize the parser.

        Args:
            dataset (str): The dataset you want to parse. The available choices are: highD, inD, rounD, exiD, uniD, ignorant of letter case.
        """
        self.dataset = dataset.lower()

        if self.dataset not in self._REGISTERED_DATASET:
            raise KeyError(
                f"{dataset} is not an available LevelX-series dataset. The available datasets are {self._REGISTERED_DATASET}."
            )

        self.id_key = "id" if self.dataset == "highd" else "trackId"
        self.key_length = "width" if self.dataset == "highd" else "length"
        self.key_width = "height" if self.dataset == "highd" else "width"
        self.highd_projector = Proj(proj="utm", ellps="WGS84", zone=31, datum="WGS84")
        self.highd_origin = [0.01, 0]

    def _get_calibrate_params(self, df_meta: pd.DataFrame):
        location = int(df_meta.iloc[0]["locationId"])
        _, lower_bound = self.highd_projector(0, self._HIGHD_BOUNDS[location][0])
        _, upper_bound = self.highd_projector(0, self._HIGHD_BOUNDS[location][1])
        lower_lane_markings = [float(x) for x in df_meta.iloc[0]["lowerLaneMarkings"].split(";")]
        upper_lane_markings = [float(x) for x in df_meta.iloc[0]["upperLaneMarkings"].split(";")]
        local_lower = lower_lane_markings[-1]
        local_upper = upper_lane_markings[0]

        k = (upper_bound - lower_bound) / (local_upper - local_lower)
        b = upper_bound - k * local_upper

        return k, b

    def _get_file_id(self, file: Union[int, str]):
        if isinstance(file, str):
            file_id = int(re.findall(r"\d+", file)[0])
        elif isinstance(file, int):
            file_id = file
        else:
            raise TypeError("The input file must be an integer or a string.")

        return file_id

    def get_location(self, file: str, folder: str) -> int:
        """This function retrieves the location from which a trajectory data file is obtained.

        Args:
            file (str): The name of the trajectory file or the id as a string. The parser will extract the integer id from the string and parse the trajectory data from the following files: `%02d_recordingMeta.csv % file_id`.
            folder (str): The path to the folder containing the trajectory data.

        Returns:
            location_id (int): The id of the location.
        """
        file_id = self._get_file_id(file)
        df_meta = pd.read_csv(Path(folder) / ("%02d_recordingMeta.csv" % file_id))

        return df_meta.iloc[0]["locationId"]

    def get_time_range(self, file: str, folder: str) -> Tuple[int, int]:
        """This function gets the time range of a single trajectory data file.

        Args:
            file (str): The name of the trajectory file or the id as a string. The parser will extract the integer id from the string and parse the trajectory data from the following files: `%02d_tracksMeta.csv % file_id`.
            folder (str): The path to the folder containing the trajectory data.

        Returns:
            actual_time_range (Tuple[int, int]): The time range of the trajectory data. The first element is the start time. The second element is the end time. The unit of time stamp is millisecond.
        """
        file_id = self._get_file_id(file)
        df_track_meta = pd.read_csv(Path(folder) / ("%02d_tracksMeta.csv" % file_id))
        start_frame = int(min(df_track_meta["initialFrame"]) * 40)
        end_frame = int(max(df_track_meta["finalFrame"]) * 40)

        actual_time_range = (start_frame, end_frame)
        return actual_time_range

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None, ids: list = None
    ) -> TrajectoryParseResult:
        """This function parses the trajectory data of LevelX-series datasets. The states were collected at 25Hz.

        Args:
            file (str): The name of the trajectory file or the id as a string. The parser will extract the integer id from the string and parse the trajectory data from the following files: `%02d_tracks.csv % file_id` and `%02d_tracksMeta.csv % file_id`.
            folder (str): The path to the folder containing the trajectory data.
            time_range (Tuple[int, int], optional): The time range of the trajectory data to parse. The unit of time stamp is millisecond. If the time range is not given, the parser will parse the whole trajectory data. Defaults to None.
            ids (list): The list of trajectory ids that needs to parse. If this value is not specified, the parser will parse all the trajectories within the time range. Defaults to None.

        Returns:
            participants (dict): A dictionary of participants. The keys are the ids of the participants. The values are the participants.
            time_range: Inclusive bounds in milliseconds or (inf, -inf) for no observations.
        """
        file_id = self._get_file_id(file)
        folder = Path(folder)
        metadata = pd.read_csv(folder / f"{file_id:02d}_tracksMeta.csv")
        if ids is not None:
            metadata = metadata[metadata[self.id_key].isin([int(key) for key in ids])]
        if time_range is not None:
            metadata = metadata[
                (metadata["finalFrame"] * 40 >= time_range[0])
                & (metadata["initialFrame"] * 40 <= time_range[1])
            ]

        # Projection avoids decoding unrelated lane-assignment fields, including
        # the list-valued columns in exiD.
        tracks = (
            pl.scan_csv(folder / f"{file_id:02d}_tracks.csv")
            .filter(pl.col(self.id_key).is_in(metadata[self.id_key].tolist()))
            .with_columns((pl.col("frame") * 40).alias("frame"))
        )
        if time_range is not None:
            tracks = tracks.filter(pl.col("frame").is_between(*time_range))

        if self.dataset == "highd":
            recording = pd.read_csv(folder / f"{file_id:02d}_recordingMeta.csv")
            k, b = self._get_calibrate_params(recording)
            # highD uses a downward y-axis and an upper-left box origin.
            vx, vy = pl.col("xVelocity"), pl.col("yVelocity")
            theta = (vy / vx).arctan().round(5)
            length, width = pl.col(self.key_length), pl.col(self.key_width)
            x = pl.col("x") + length * theta.cos() / 2 - width * theta.sin() / 2
            y = (pl.col("y") + length * theta.sin() / 2 + width * theta.cos() / 2) * k + b
            heading = pl.arctan2(-vy, vx).round(5)
        else:
            x, y = pl.col("xCenter"), pl.col("yCenter")
            heading = pl.col("heading") * 2 * np.pi / 360

        rows = tracks.select(
            pl.col(self.id_key).alias("track_id"),
            "frame",
            x.alias("x"),
            y.alias("y"),
            heading.alias("heading"),
            pl.col("xVelocity").alias("vx"),
            pl.col("yVelocity").alias("vy"),
            pl.col("xAcceleration").alias("ax"),
            pl.col("yAcceleration").alias("ay"),
        ).collect()
        trajectories = assemble_trajectories(rows, fps=25.0)
        participants = {}
        fields = [self.id_key, "class", self.key_length, self.key_width]
        for track_id, kind, length, width in metadata[fields].itertuples(index=False, name=None):
            # A metadata interval can straddle a window with no observations.
            if track_id in trajectories:
                participants[track_id] = self._CLASS_MAPPING[kind](
                    id_=track_id,
                    type_=self._TYPE_MAPPING[kind],
                    length=length,
                    width=width,
                    trajectory=trajectories[track_id],
                )
        return TrajectoryParseResult(participants, observation_range(rows["frame"]))

    def parse_map(self, **kwargs):
        """TODO: provide an API similar to other parsers to parse the map data. At present the map data are self-built and can be parsed by the Lanelet2Parser."""
        return
