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

from .identifiers import _integer_ids
from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult


def _validated_car_ids(df, path):
    values = df["carId"].to_numpy()
    if not np.isfinite(values).all() or (values % 1 != 0).any():
        raise ValueError(f"Invalid CitySim carId in {path}")
    return values


def _gps_flags():
    lon, lat = pl.col("carCenterLon"), pl.col("carCenterLat")
    missing = ((lon == -1) & (lat == -1)).fill_null(False)
    valid = lon.is_between(-180, 180) & lat.is_between(-90, 90)
    return missing, ~valid.fill_null(False)


def _collect_summary(query):
    """Stream scalar reductions across the supported Polars versions."""
    if tuple(map(int, pl.__version__.split(".")[:2])) < (1, 30):
        return query.collect(streaming=True)
    return query.collect(engine="streaming")


class CitySimParser:
    """Read CitySim vehicle trajectories.

    Use `CitySimParser()` for raw 30 Hz recordings and `CitySimParser(fps=10)` for
    recordings renumbered at 10 Hz. To sample raw data at 10 Hz, use
    `CitySimParser(target_fps=10)`. This keeps frame numbers divisible by three
    on the original timeline without filling gaps.

    Local coordinates retain the recording axes. The parser converts feet to metres,
    course from degrees to radians and speed from mph to m/s. Map mode projects
    vehicle centre GPS coordinates using the metric OpenDRIVE geoReference, then
    adds `offset_m`. Map yaw is `course_axis_deg - course` converted to radians,
    counterclockwise from positive X. Calibrate the axis and translation per site.
    Missing GPS pairs `(-1, -1)` raise an error unless `skip_missing_gps=True`,
    which warns and skips those samples.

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
            path: Path to a JSON configuration. The source rate `fps` is required
                even for raw 30 Hz recordings. The optional `xodr_file` must be
                a file name in the same directory.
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

    def _check_gps(self, path, count, invalid):
        if count:
            if not self.skip_missing_gps:
                raise ValueError(f"{count} missing GPS positions (-1, -1) in {path}")
            logging.warning("Skipping %s missing GPS positions in %s", count, path)
        if invalid:
            raise ValueError(f"Invalid CitySim GPS position in {path}")

    def _valid_gps(self, df, path):
        missing, invalid = _gps_flags()
        count, bad = df.select(missing.sum(), invalid.any().alias("invalid")).row(0)
        self._check_gps(path, count, bad)
        return df.filter(~missing) if count else df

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

    def _read_source(self, path, columns, *, predicate=None, summary=None):
        """Apply row selection and optional scalar reductions before collecting."""
        schema = None
        if self.xodr_file is not None:
            # Integer (-1, -1) sentinels can fill the entire inference sample.
            schema = {"carCenterLat": pl.Float64, "carCenterLon": pl.Float64}
            columns = [*columns, *schema]
        try:
            query = pl.scan_csv(
                path, glob=False, schema_overrides=schema, infer_schema_length=2000
            ).select(columns)
            if predicate is not None:
                query = query.filter(predicate)
            if summary is not None:
                return _collect_summary(query.select(**summary))
            return query.collect()
        except pl.exceptions.ColumnNotFoundError as exc:
            # Older Polars can substitute override names for a short CSV header.
            header = pl.scan_csv(path, glob=False, infer_schema_length=0).collect_schema()
            missing = ", ".join(name for name in columns if name not in header)
            raise ValueError(f"Missing CitySim columns in {path}: {missing or exc}") from exc

    def _grid_expressions(self):
        frame = pl.col("frameNum")
        number = frame.cast(pl.Int64, strict=False)
        stamp = number * 1000 // self.fps
        selected = number % (self.fps // self.target_fps) == 0
        invalid = number.is_null() | (number < 0) | (frame != number)
        return stamp, selected, invalid

    def _read_grid(self, path, columns, *, time_range=None, ids=None):
        stamp, selected, invalid = self._grid_expressions()
        if ids is not None:
            selected &= pl.col("carId").is_in(_integer_ids(ids))
        if time_range is not None:
            selected &= stamp.is_between(*time_range)

        # Keep invalid frames visible to validation even outside the requested grid.
        df = self._read_source(path, columns, predicate=selected | invalid)
        if df.select(invalid.any()).item():
            raise ValueError("CitySim frameNum must be a nonnegative integer")
        return df.with_columns(stamp.alias("frameNum (ms)"))

    def get_time_range(self, file: str, folder: str) -> tuple[float, float]:
        """Return inclusive first and last millisecond stamps on the configured grid.

        Args:
            file: CitySim CSV file name.
            folder: Directory containing the file.

        Returns:
            Inclusive millisecond bounds, or `(inf, -inf)` if no samples remain.

        Raises:
            ValueError: If frame numbers or required GPS positions are invalid.
        """
        path = Path(folder) / file
        stamp, selected, invalid = self._grid_expressions()
        summary = {"invalid_frame": invalid.any()}
        if self.xodr_file is not None:
            missing, bad = _gps_flags()
            summary.update(missing=missing.sum(), invalid_gps=bad.any())
            stamp = pl.when(~missing).then(stamp)
        summary.update(first=stamp.min(), last=stamp.max())
        bounds = self._read_source(
            path, ["frameNum"], predicate=selected | invalid, summary=summary
        ).row(0, named=True)
        if bounds["invalid_frame"]:
            raise ValueError("CitySim frameNum must be a nonnegative integer")
        if self.xodr_file is not None:
            self._check_gps(path, bounds["missing"], bounds["invalid_gps"])
        if bounds["first"] is None:
            return math.inf, -math.inf
        return bounds["first"], bounds["last"]

    def _read_tracks(self, path, time_range=None, ids=None):
        columns = ["carId", "frameNum", "carCenterXft", "carCenterYft", "course", "speed"]
        columns.extend(f"boundingBox{i}{axis}ft" for i in range(1, 5) for axis in "XY")
        df = self._read_grid(path, columns, time_range=time_range, ids=ids)
        keys = ["carId", "frameNum (ms)"]
        _validated_car_ids(df, path)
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
            # Local XY uses image axes. The CSV heading column uses geographic north.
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
    ) -> TrajectoryParseResult:
        """Read the selected CitySim tracks in local or calibrated map coordinates.

        The parser converts frame numbers to whole milliseconds before filtering.
        Each vehicle's dimensions come from its first selected bounding box.
        The [CitySim CSV](https://github.com/UCF-SST-Lab/UCF-SST-CitySim1-Dataset/wiki#trajectory)
        uses feet for the `*ft` coordinates and miles per hour for `speed`.
        The returned states use meters and meters per second.

        Args:
            file: CitySim CSV file name.
            folder: Directory containing the file.
            time_range: Inclusive absolute millisecond bounds, or all observations.
            ids: Vehicle IDs to keep, or all vehicles.

        Returns:
            Vehicles keyed by integer `carId` and the actual millisecond bounds.
            An empty selection returns an empty dictionary and `(inf, -inf)`.

        Raises:
            ValueError: A vehicle ID is fractional, Boolean or an invalid integer string,
                an observation is invalid, a vehicle timestamp is duplicated or calibration
                is missing.
        """
        data = self._read_tracks(Path(folder) / file, time_range, ids)
        corners = [f"boundingBox{i}{axis} (m)" for i in range(1, 5) for axis in "XY"]
        rows = data.select(
            pl.col("carId").cast(pl.Int64).alias("track_id"),
            pl.col("frameNum (ms)").alias("frame"),
            pl.col("carCenterX (m)").alias("x"),
            pl.col("carCenterY (m)").alias("y"),
            pl.col("heading (radian)").alias("heading"),
            pl.col("speed (m/s)").alias("speed"),
            *corners,
        )
        if rows.is_empty():
            return TrajectoryParseResult({})

        trajectories = assemble_trajectories(
            rows, fps=float(self.target_fps), stable_freq=False, grid_origin_ms=0
        )
        # Size comes from the first observed box in the requested interval.
        first = rows.unique("track_id", keep="first", maintain_order=True)
        boxes = first.select(corners).to_numpy().reshape(-1, 4, 2)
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
