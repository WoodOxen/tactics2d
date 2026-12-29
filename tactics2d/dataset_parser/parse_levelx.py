# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read LevelX recording metadata and 25 Hz trajectories."""


import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from pyproj import Proj

from tactics2d.map.map_config import _levelx_map_config
from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle

from .participant_spec import ParticipantSpec, is_measured_dimension
from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult

LEVELX_DATASETS = ("highD", "inD", "rounD", "exiD", "uniD")


class LevelXParser:
    """This class implements a parser for the series of datasets collected by the Institute for Automotive Engineering (ika) of RWTH Aachen University. Because the commercial version of the datasets are held by LevelXData, we call this series of datasets LevelX-series datasets. The datasets include: highD, inD, rounD, exiD, uniD.

    Read the accompanying Lanelet2 maps with `OSMParser(lanelet2=True)`.

    !!! quote "Reference"
        Krajewski, Robert, et al. "The highd dataset: A drone dataset of naturalistic vehicle trajectories on german highways for validation of highly automated driving systems." 2018 21st international conference on intelligent transportation systems (ITSC). IEEE, 2018.

        Bock, Julian, et al. "The ind dataset: A drone dataset of naturalistic road user trajectories at german intersections." 2020 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2020.

        Krajewski, Robert, et al. "The round dataset: A drone dataset of road user trajectories at roundabouts in germany." 2020 IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC). IEEE, 2020.

        Moers, Tobias, et al. "The exiD dataset: A real-world trajectory dataset of highly interactive highway scenarios in Germany." 2022 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2022.
    """

    _REGISTERED_DATASET = {name.lower(): name for name in LEVELX_DATASETS}

    _PARTICIPANT_SPECS = {
        "car": ParticipantSpec(Vehicle, "car"),
        "Car": ParticipantSpec(Vehicle, "car"),
        "van": ParticipantSpec(Vehicle, "van"),
        "truck": ParticipantSpec(Vehicle, "truck"),
        "Truck": ParticipantSpec(Vehicle, "truck"),
        "truck_bus": ParticipantSpec(Vehicle, "bus"),
        "bus": ParticipantSpec(Vehicle, "bus"),
        "trailer": ParticipantSpec(Vehicle, "trailer"),
        "motorcycle": ParticipantSpec(Cyclist, "motorcycle"),
        "bicycle": ParticipantSpec(Cyclist, "bicycle"),
        "cycle": ParticipantSpec(Cyclist, "bicycle"),
        "pedestrian": ParticipantSpec(Pedestrian, "pedestrian"),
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
                f"{dataset} is not an available LevelX-series dataset. Choose from {LEVELX_DATASETS}."
            )

        self.id_key = "id" if self.dataset == "highd" else "trackId"
        self.key_length = "width" if self.dataset == "highd" else "length"
        self.key_width = "height" if self.dataset == "highd" else "width"
        self.highd_projector = Proj(proj="utm", ellps="WGS84", zone=31, datum="WGS84")
        self.highd_origin = [0.01, 0]
        self._metadata_cache = None

    def _recording_meta(self, file_id, folder):
        # Location, projection and highD coordinates use the same CSV row.
        path = Path(folder) / f"{file_id:02d}_recordingMeta.csv"
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._metadata_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        row = pd.read_csv(path, nrows=1).iloc[0]
        self._metadata_cache = key, row
        return row

    def _get_calibrate_params(self, recording: pd.Series):
        location = int(recording["locationId"])
        _, lower_bound = self.highd_projector(0, self._HIGHD_BOUNDS[location][0])
        _, upper_bound = self.highd_projector(0, self._HIGHD_BOUNDS[location][1])
        local_upper = float(recording["upperLaneMarkings"].split(";")[0])
        local_lower = float(recording["lowerLaneMarkings"].split(";")[-1])
        if not np.isfinite(local_lower - local_upper) or local_lower <= local_upper:
            raise ValueError(f"Invalid outer markings for highD location {location}")

        k = (upper_bound - lower_bound) / (local_upper - local_lower)
        b = upper_bound - k * local_upper

        return k, b

    def _get_file_id(self, file: int | str) -> int:
        if isinstance(file, str):
            return int(re.findall(r"\d+", file)[0])
        if isinstance(file, int):
            return file
        raise TypeError("The input file must be an integer or a string.")

    def get_location(self, file: int | str, folder: str | Path) -> int:
        """Return the location ID for a recording number or CSV filename."""
        return int(self._recording_meta(self._get_file_id(file), folder)["locationId"])

    def get_time_range(self, file: int | str, folder: str | Path) -> tuple[int, int]:
        """Return the inclusive first and last track timestamps in milliseconds."""
        file_id = self._get_file_id(file)
        tracks = pd.read_csv(Path(folder) / f"{file_id:02d}_tracksMeta.csv")
        return int(tracks["initialFrame"].min() * 40), int(tracks["finalFrame"].max() * 40)

    def parse_recording(self, file: int | str, folder: str | Path) -> dict:
        """Read only the recording metadata for a recording number or CSV filename.

        Returns:
            The location ID (`location`), frame rate in Hz (`fps`), independent
            Lanelet2 `map_config` and `velocity_y_scale`. Multiply recorded y
            velocities by this scale once to use the map axis. For highD it is
            the slope of the same affine transform used for y positions.

        Raises:
            ValueError: Unsupported frame rate, incomplete UTM origin or invalid markings.
            KeyError: The recording location has no registered map.
        """
        file_id = self._get_file_id(file)
        row = self._recording_meta(file_id, folder)
        location, fps = int(row["locationId"]), float(row["frameRate"])
        if fps != 25:
            raise ValueError(f"Expected 25 Hz for recording {file_id}, got {fps} Hz")
        dataset = self._REGISTERED_DATASET[self.dataset]
        scale = 1.0
        origin = None
        if self.dataset == "highd":
            scale, _ = self._get_calibrate_params(row)
        elif "xUtmOrigin" in row or "yUtmOrigin" in row:
            origin = (row.get("xUtmOrigin", np.nan), row.get("yUtmOrigin", np.nan))
        return {
            "location": location,
            "fps": fps,
            "map_config": _levelx_map_config(dataset, location, origin),
            "velocity_y_scale": scale,
        }

    def parse_trajectory(
        self,
        file: int | str,
        folder: str | Path,
        time_range: tuple[int, int] | None = None,
        ids: list | None = None,
    ) -> TrajectoryParseResult:
        """Read measured LevelX trajectories at 25 Hz.

        Args:
            file: Recording number or CSV filename.
            folder: Directory containing the tracks and tracksMeta CSVs. highD
                also requires recordingMeta for the position transform.
            time_range: Optional inclusive observation bounds in milliseconds.
            ids: Optional track IDs to include.

        Returns:
            Participants by integer ID and inclusive millisecond bounds. Each
            participant retains its original `category` and `source_dimensions`
            (length, width in metres, with missing measurements set to None).
            Velocities and accelerations retain the source axes.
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
            k, b = self._get_calibrate_params(self._recording_meta(file_id, folder))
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
                actor = self._PARTICIPANT_SPECS[kind].build(
                    trajectories[track_id], participant_id=track_id, length=length, width=width
                )
                actor.category = kind
                actor.source_dimensions = (
                    float(length) if is_measured_dimension(length) else None,
                    float(width) if is_measured_dimension(width) else None,
                )
                participants[track_id] = actor
        return TrajectoryParseResult(participants, observation_range(rows["frame"]))
