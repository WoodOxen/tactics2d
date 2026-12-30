# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read LevelX recording metadata and 25 Hz trajectories."""


from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from tactics2d.map.map_config import _highd_transform, _levelx_map_config
from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle

from . import LEVELX_DATASETS
from .identifiers import _get_file_id, _integer_ids
from .participant_spec import ParticipantSpec, is_measured_dimension
from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult


class LevelXParser:
    """Read LevelX recordings from highD, inD, rounD, exiD and uniD.

    RWTH Aachen University's Institute for Automotive Engineering (ika) collected
    these datasets. LevelXData distributes the commercial versions.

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

    def __init__(self, dataset: str):
        """Select a LevelX dataset.

        Args:
            dataset: A name from `LEVELX_DATASETS`, ignoring case.

        Raises:
            KeyError: The dataset name is unknown.
        """
        self.dataset = dataset.lower()

        if self.dataset not in self._REGISTERED_DATASET:
            raise KeyError(
                f"{dataset} is not an available LevelX-series dataset. Choose from {LEVELX_DATASETS}."
            )

        self.id_key = "id" if self.dataset == "highd" else "trackId"
        self.key_length = "width" if self.dataset == "highd" else "length"
        self.key_width = "height" if self.dataset == "highd" else "width"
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

    def _timing_metadata(self, file_id, folder, *, required=False):
        # Track-only extracts use the LevelX 40 ms period. A conflicting rate
        # would shift every timestamp, including the endpoints used for filtering.
        try:
            row = self._recording_meta(file_id, folder)
        except FileNotFoundError:
            if required:
                raise
            return None
        if "frameRate" in row and float(row["frameRate"]) != 25:
            raise ValueError(f"Expected 25 Hz for recording {file_id}, got {row['frameRate']} Hz")
        return row

    def get_location(self, file: int | str, folder: str | Path) -> int:
        """Retrieve the location of a LevelX recording.

        Args:
            file: Recording number or CSV filename. The parser extracts the integer ID
                to locate `%02d_recordingMeta.csv`.
            folder: The path to the folder containing the trajectory data.

        Returns:
            The location ID from the recording metadata.

        Raises:
            ValueError: The recording number is ambiguous or missing.
        """
        return int(self._recording_meta(_get_file_id(file), folder)["locationId"])

    def get_time_range(self, file: int | str, folder: str | Path) -> tuple[int, int]:
        """Get the time range of a single trajectory data file.

        Args:
            file: Recording number or CSV filename. The parser extracts the integer ID
                to locate `%02d_tracksMeta.csv`.
            folder: The path to the folder containing the trajectory data.

        Returns:
            Inclusive first and last track timestamps in milliseconds.

        Raises:
            ValueError: Missing or ambiguous recording number, or a declared rate other than 25 Hz.
        """
        file_id = _get_file_id(file)
        self._timing_metadata(file_id, folder)
        tracks = pd.read_csv(Path(folder) / f"{file_id:02d}_tracksMeta.csv")
        return int(tracks["initialFrame"].min() * 40), int(tracks["finalFrame"].max() * 40)

    def parse_recording(self, file: int | str, folder: str | Path) -> dict:
        """Read only the recording metadata for a recording number or CSV filename.

        Returns:
            A dictionary with the location ID (`location`), frame rate in Hz (`fps`)
            and an independent `map_config`. For Lanelet2 maps, initialize `OSMParser`
            with `lanelet2=True` and pass `map_config` as `configs` to `parse()`.

        Raises:
            ValueError: Missing or ambiguous recording number, unsupported frame rate
                or incomplete UTM origin.
            KeyError: The recording location has no registered map.
        """
        file_id = _get_file_id(file)
        row = self._timing_metadata(file_id, folder, required=True)
        location, fps = int(row["locationId"]), float(row["frameRate"])
        dataset = self._REGISTERED_DATASET[self.dataset]
        origin = None
        if self.dataset != "highd" and ("xUtmOrigin" in row or "yUtmOrigin" in row):
            origin = (row.get("xUtmOrigin", np.nan), row.get("yUtmOrigin", np.nan))
        return {
            "location": location,
            "fps": fps,
            "map_config": _levelx_map_config(dataset, location, origin),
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
            file: Recording number or CSV filename. The parser extracts the integer ID
                to locate `%02d_tracks.csv` and `%02d_tracksMeta.csv`.
            folder: Directory containing the trajectory data. highD also requires
                `%02d_recordingMeta.csv` for the position transform.
            time_range: Inclusive bounds in milliseconds. If omitted, parse the whole recording.
            ids: Track IDs to include. If omitted, parse all tracks in the selected time range.

        Returns:
            Participants by integer ID and the selected time range. Each participant
            retains its original `category` and `source_dimensions`
            (length and width in meters, with missing measurements set to `None`).
            Positions, headings and motion vectors use the map axes. For highD,
            `source_vy` (m/s) and `source_ay` (m/s²) retain the original y components.

        Raises:
            KeyError: A selected track has an unknown participant class.
            ValueError: Missing or ambiguous recording number, invalid track ID
                filter or a declared rate other than 25 Hz.
        """
        file_id = _get_file_id(file)
        folder = Path(folder)
        recording = self._timing_metadata(file_id, folder, required=self.dataset == "highd")
        metadata = pd.read_csv(folder / f"{file_id:02d}_tracksMeta.csv")
        if ids is not None:
            metadata = metadata[metadata[self.id_key].isin(_integer_ids(ids))]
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

        y_scale = None
        if self.dataset == "highd":
            y_scale, offset = _highd_transform(
                int(recording["locationId"]),
                float(str(recording["upperLaneMarkings"]).split(";")[0]),
                float(str(recording["lowerLaneMarkings"]).split(";")[-1]),
            )
            # highD measures the box from its upper-left corner with y pointing down.
            # Keep the box tilt theta in [-π/2, π/2] so reversing travel leaves the center fixed.
            # Heading uses the full direction of travel in map coordinates.
            vx, vy = pl.col("xVelocity"), pl.col("yVelocity")
            theta = pl.when((vx == 0) & (vy == 0)).then(0.0).otherwise((vy / vx).arctan().round(5))
            length, width = pl.col(self.key_length), pl.col(self.key_width)
            x = pl.col("x") + length * theta.cos() / 2 - width * theta.sin() / 2
            y = (
                pl.col("y") + length * theta.sin() / 2 + width * theta.cos() / 2
            ) * y_scale + offset
            heading = pl.arctan2(vy * y_scale, vx)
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
        trajectories = assemble_trajectories(rows, fps=25.0, y_scale=y_scale)
        participants = {}
        fields = [self.id_key, "class", self.key_length, self.key_width]
        for track_id, kind, length, width in metadata[fields].itertuples(index=False, name=None):
            # A metadata interval can straddle a window with no observations.
            if track_id in trajectories:
                participant = self._PARTICIPANT_SPECS[kind].build(
                    trajectories[track_id], participant_id=track_id, length=length, width=width
                )
                participant.category = kind
                participant.source_dimensions = (
                    float(length) if is_measured_dimension(length) else None,
                    float(width) if is_measured_dimension(width) else None,
                )
                participants[track_id] = participant
        return TrajectoryParseResult(participants, observation_range(rows["frame"]))
