# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CitySim dataset parser implementation."""


import json
import logging
import math
import re
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl
from defusedxml import ElementTree

from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory


class CitySimParser:
    """This class implements a parser of the CitySim Dataset.

    !!! quote "Reference"
        Zheng, Ou, et al. "CitySim: A drone-based vehicle trajectory dataset for safety-oriented research and digital twins." Transportation research record 2678.4 (2024): 606-621.
    """

    def __init__(
        self,
        *,
        fps: int = 30,
        target_fps: int | None = None,
        xodr_file: str | Path | None = None,
        course_axis_deg: float | None = None,
        offset_m: tuple[float, float] = (0.0, 0.0),
        skip_missing_gps: bool = False,
    ):
        """Configure the source clock and optional GPS-to-OpenDRIVE conversion.

        Args:
            fps: Source frame numbers per second, 30 for raw or 10 for renumbered CSVs.
            target_fps: Output rate. A 30 to 10 Hz conversion keeps multiples of three
                on the original frame grid without interpolation or resetting time.
            xodr_file: Local OpenDRIVE map with a metric horizontal geoReference.
            course_axis_deg: Angle of local course zero in map degrees counterclockwise
                from positive X. Required for projection. Course increases clockwise
                in this map frame, so map yaw is axis minus course.
            offset_m: Fixed XY translation in metres applied to projected positions.
            skip_missing_gps: Warn and omit CitySim (-1, -1) GPS sentinels instead
                of raising. No interpolation is performed.

        Raises:
            ValueError: For unsupported rates or an incomplete map calibration.
        """
        if target_fps is None:
            target_fps = fps
        if fps not in (10, 30) or target_fps not in (10, 30) or target_fps > fps:
            raise ValueError("CitySim requires 10 or 30 Hz and does not upsample")
        self.fps = int(fps)
        self.target_fps = int(target_fps)
        self.xodr_file = Path(xodr_file) if xodr_file is not None else None
        self.course_axis_deg = course_axis_deg
        self.offset_m = tuple(offset_m)
        if not isinstance(skip_missing_gps, bool):
            raise ValueError("skip_missing_gps must be boolean")
        self.skip_missing_gps = skip_missing_gps
        if len(self.offset_m) != 2 or not all(math.isfinite(v) for v in self.offset_m):
            raise ValueError("offset_m must contain two finite offsets in metres")
        if self.xodr_file is None:
            if course_axis_deg is not None or any(self.offset_m) or skip_missing_gps:
                raise ValueError("Map calibration requires xodr_file")
        elif course_axis_deg is None or not math.isfinite(course_axis_deg):
            raise ValueError("GPS projection requires a calibrated course_axis_deg")
        self._projector = None

    @classmethod
    def from_config(cls, path: str | Path) -> "CitySimParser":
        """Read constructor options from a JSON file beside a recording.

        Args:
            path: Path to a CitySim JSON configuration. The optional xodr_file
                must be a file name in the same directory.
        Raises:
            ValueError: For an invalid configuration or map name.
            OSError: If the configuration cannot be read.
        """
        path = Path(path)
        options = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(options, dict) or "fps" not in options:
            raise ValueError("CitySim configuration must specify fps")
        if "xodr_file" in options:
            name = options["xodr_file"]
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".xodr"):
                raise ValueError("xodr_file must be a sibling .xodr file")
            options["xodr_file"] = path.parent / name
        try:
            return cls(**options)
        except TypeError as exc:
            raise ValueError(f"Invalid CitySim configuration in {path}: {exc}") from exc

    def _valid_gps(self, df, path):
        missing = (pl.col("carCenterLon") == -1) & (pl.col("carCenterLat") == -1)
        count = df.select(missing.sum()).item()
        if count:
            if not self.skip_missing_gps:
                raise ValueError(f"{count} missing GPS positions (-1, -1) in {path}")
            logging.warning("Skipping %s missing GPS positions in %s", count, path)
            df = df.filter(~missing.fill_null(False))
        lon = df["carCenterLon"].to_numpy()
        lat = df["carCenterLat"].to_numpy()
        if not (np.all(np.abs(lon) <= 180) and np.all(np.abs(lat) <= 90)):
            raise ValueError(f"Invalid CitySim GPS position in {path}")
        return df

    def _project(self, df):
        from pyproj import Proj

        if self._projector is None:
            header = ElementTree.parse(self.xodr_file).find("header")
            reference = header.findtext("geoReference") if header is not None else None
            if not reference or not reference.strip():
                raise ValueError(f"Missing geoReference in {self.xodr_file}")
            if header.find("offset") is not None:
                raise ValueError("OpenDRIVE header offsets are not supported for CitySim")
            # CitySim uses horizontal GPS positions only, without a vertical datum grid.
            reference = re.sub(r"\+(?:geoidgrids|vunits)=\S+", "", reference)
            if "+units=m" not in reference.split():
                raise ValueError("Expected a metric CitySim geoReference (+units=m)")
            projection = Proj(reference.strip())
            if not projection.crs.is_projected:
                raise ValueError("Expected a projected CitySim geoReference")
            self._projector = projection
        lon = df["carCenterLon"].to_numpy()
        lat = df["carCenterLat"].to_numpy()
        x, y = self._projector(lon, lat, errcheck=True)
        yaw = np.deg2rad(self.course_axis_deg - df["course"].to_numpy())
        return df.with_columns(
            pl.Series("carCenterX (m)", np.asarray(x) + self.offset_m[0]),
            pl.Series("carCenterY (m)", np.asarray(y) + self.offset_m[1]),
            pl.Series("heading (radian)", np.arctan2(np.sin(yaw), np.cos(yaw))),
        )

    def _on_grid(self, df):
        frames = df["frameNum"].to_numpy()
        if not np.isfinite(frames).all() or (frames < 0).any() or (frames % 1 != 0).any():
            raise ValueError("CitySim frameNum must be a nonnegative integer")
        frame = pl.col("frameNum").cast(pl.Int64)
        return df.filter(frame % (self.fps // self.target_fps) == 0).with_columns(
            (frame * 1000 // self.fps).alias("frameNum (ms)")
        )

    def _read_grid(self, path, columns):
        if self.xodr_file is not None:
            columns = [*columns, "carCenterLat", "carCenterLon"]
        try:
            data = pl.read_csv(path, columns=columns, infer_schema_length=2000)
        except pl.exceptions.ColumnNotFoundError as exc:
            raise ValueError(f"Missing CitySim columns in {path}: {exc}") from exc
        return self._on_grid(data)

    def get_time_range(self, file: str, folder: str) -> Tuple[int, int]:
        """Return inclusive first and last millisecond stamps on the configured grid.

        Args:
            file: CitySim CSV file name.
            folder: Directory containing the file.
        Raises:
            ValueError: If the frame numbers are invalid or no frames survive sampling.
        """
        path = Path(folder) / file
        df = self._read_grid(path, ["frameNum"])
        if self.xodr_file is not None:
            df = self._valid_gps(df, path)
        if df.is_empty():
            raise ValueError(f"No CitySim frames on the selected grid in {file}")
        return df["frameNum (ms)"].min(), df["frameNum (ms)"].max()

    def _read_tracks(self, path, time_range=None, ids=None):
        columns = ["carId", "frameNum", "carCenterXft", "carCenterYft", "course", "speed"]
        columns.extend(f"boundingBox{i}{axis}ft" for i in range(1, 5) for axis in "XY")
        df = self._read_grid(path, columns)
        if time_range is not None:
            df = df.filter(pl.col("frameNum (ms)").is_between(*time_range))
        if ids is not None:
            df = df.filter(pl.col("carId").is_in([int(i) for i in ids]))
        keys = ["carId", "frameNum (ms)"]
        values = df["carId"].to_numpy()
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f"Invalid CitySim carId in {path}")
        df = df.sort(keys)
        duplicates = df.select(keys).is_duplicated()
        if duplicates.any():
            extra = df.filter(duplicates).select(keys)
            raise ValueError(
                f"Duplicate CitySim carId/frameNum in {path}: "
                f"{len(extra) - extra.n_unique()} extra observations"
            )
        df = df.with_columns(
            (pl.col("carCenterXft") * 0.3048).alias("carCenterX (m)"),
            (pl.col("carCenterYft") * 0.3048).alias("carCenterY (m)"),
            (pl.col("course") * np.pi / 180).alias("heading (radian)"),
            (pl.col("speed") * 0.44704).alias("speed (m/s)"),
            *[
                (pl.col(f"boundingBox{i}{axis}ft") * 0.3048).alias(f"boundingBox{i}{axis} (m)")
                for i in range(1, 5)
                for axis in "XY"
            ],
        )
        if self.xodr_file is not None:
            df = self._valid_gps(df, path)
            if not df.is_empty():
                df = self._project(df)
        for column in df.columns:
            if (
                column.endswith((" (m)", " (radian)", " (m/s)"))
                and not np.isfinite(df[column].to_numpy()).all()
            ):
                raise ValueError(f"Non-finite CitySim {column} in {path}")
        return df

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None, ids: list = None
    ) -> Tuple[dict, Tuple[int, int]]:
        """Read the selected CitySim tracks in local or calibrated map coordinates.

        Args:
            file: CitySim CSV file name.
            folder: Directory containing the file.
            time_range: Inclusive absolute millisecond bounds, or all observations.
            ids: Vehicle IDs to keep, or all vehicles.

        Returns:
            Participants keyed by integer ID and the actual millisecond bounds.
            An empty selection returns an empty dictionary and (None, None).

        Raises:
            ValueError: For invalid or duplicate observations or missing calibration data.
        """
        data = self._read_tracks(Path(folder) / file, time_range, ids)
        stamps = data["frameNum (ms)"]
        participants = {}
        state_columns = [
            "frameNum (ms)",
            "carCenterX (m)",
            "carCenterY (m)",
            "heading (radian)",
            "speed (m/s)",
        ]
        for (vehicle_id,), group in data.group_by("carId", maintain_order=True):
            vehicle_id = int(vehicle_id)
            # Only side lengths use the local bounding box in projected mode.
            corners = [
                (group[f"boundingBox{i}X (m)"][0], group[f"boundingBox{i}Y (m)"][0])
                for i in range(1, 5)
            ]
            b1, b2, b3, b4 = (math.dist(corners[i - 1], corners[i]) for i in range(4))
            if abs(b3 - b1) > 0.1 or abs(b4 - b2) > 0.1:
                logging.warning("The shape of Vehicle %s is not a rectangle.", vehicle_id)
            a, b = (b1 + b3) / 2, (b2 + b4) / 2
            vehicle = Vehicle(id_=vehicle_id, length=max(a, b), width=min(a, b))
            track = Trajectory(id_=vehicle_id, fps=float(self.target_fps), stable_freq=False)
            for stamp, x, y, heading, speed in group.select(state_columns).iter_rows():
                track.add_state(State(stamp, x=x, y=y, heading=heading, speed=speed))
            vehicle.bind_trajectory(track)
            participants[vehicle_id] = vehicle
        return participants, (stamps.min(), stamps.max())
