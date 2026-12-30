# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read SWIFTraj ground coordinates and recording-local map layers."""

import json
import math
import warnings
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from shapely.geometry import shape

from tactics2d.map.element import Area, Map, RoadLine
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory

from .trajectory_parse_result import TrajectoryParseResult

_VEHICLE = ["vehicle_id", "vehicle_class", "vehicle_length", "vehicle_width"]
_SAMPLES = ["frame_index", "ground_x", "ground_y", "is_imputed"]
# Map source labels to vehicle types with participant z-order (6) in renderers.
# Unrecognized labels and "bus" (reserved for bus lanes at z-order 2) fall back to "vehicle".
_VEHICLE_TYPES = {
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "pickup": "car",
    "truck": "truck",
    "semi": "truck",
    "trailer": "truck",
    "motorcycle": "motorcycle",
    "vehicle": "vehicle",
}


def _vehicle_type(label) -> str:
    if isinstance(label, str):
        normalized = label.strip().lower()
        if normalized in _VEHICLE_TYPES:
            return _VEHICLE_TYPES[normalized]
    return "vehicle"


def _member(archive, suffix):
    names = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"Expected one {suffix} in {archive.filename}, found {len(names)}")
    return names[0]


def _read(path, *, pixels=False, ids=None, lanes=False):
    samples = _SAMPLES + (["pixel_x", "pixel_y"] if pixels else [])
    if lanes:
        samples.append("lane_id")
    columns = _VEHICLE + samples
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            member = _member(archive, ".parquet")
            metadata = json.loads(archive.read(member.removesuffix(".parquet") + ".json"))
            recording = Path(member).stem
            data = pl.read_parquet(archive.read(member), columns=columns)
    else:
        if path.suffix not in {".csv", ".parquet"}:
            raise ValueError(f"Expected a SWIFTraj CSV, Parquet or ZIP file: {path}")
        metadata = json.loads(path.with_suffix(".json").read_bytes())
        recording = path.stem
        if path.suffix == ".csv":
            data = pl.read_csv(path, columns=columns, infer_schema_length=4096)
        else:
            data = pl.read_parquet(path, columns=columns)
    # Published JSON names can collide across dates. Keep the actual member identity.
    if recording != metadata["data_file_name"]:
        metadata["declared_recording"] = metadata["data_file_name"]
        metadata["data_file_name"] = recording
    dt = float(metadata["frame_interval"])
    if metadata["spatial_unit"] != "m" or not math.isfinite(dt) or dt < 0.001:
        raise ValueError(f"Expected metre coordinates and a frame interval >= 1 ms in {path}")
    if ids is not None:
        data = data.filter(pl.col("vehicle_id").is_in(list(ids)))
    if isinstance(data.schema["frame_index"], pl.List):
        data = data.explode(samples)
    for key in ("frame_index", "vehicle_id"):
        if not data.schema[key].is_integer() or data[key].null_count():
            raise ValueError(f"Expected integer {key} in {path}")
    if data.height and data["frame_index"].min() < 0:
        raise ValueError(f"Negative frame_index in {path}")
    flags = data["is_imputed"]
    if (
        flags.null_count()
        or not flags.is_in([False, True] if flags.dtype == pl.Boolean else [0, 1]).all()
    ):
        raise ValueError(f"Invalid is_imputed in {path}")
    data = data.filter(~pl.col("is_imputed").cast(pl.Boolean))
    missing = data["ground_x"].is_null() | data["ground_y"].is_null()
    if missing.any():
        warnings.warn(
            f"{path}: skipped {missing.sum()} samples missing ground coordinates", stacklevel=2
        )
        data = data.filter(~missing)
        metadata["missing_coordinates"] = int(missing.sum())
    return metadata, data


def _motion(frames, xy, dt, smooth):
    """Causal constant-velocity alpha-beta filter, restarted after every gap."""
    position = xy.copy()
    velocity = np.zeros_like(xy)
    heading = np.zeros(len(xy))
    for i in range(1, len(xy)):
        if frames[i] != frames[i - 1] + 1:
            continue
        if not smooth or i == 1 or frames[i - 1] != frames[i - 2] + 1:
            velocity[i] = (xy[i] - xy[i - 1]) / dt
        else:
            predicted = position[i - 1] + velocity[i - 1] * dt
            error = xy[i] - predicted
            position[i] = predicted + 0.65 * error
            velocity[i] = velocity[i - 1] + 0.25 * error / dt
        vx, vy = velocity[i]
        heading[i] = math.atan2(vy, vx) if math.hypot(vx, vy) >= 0.5 else heading[i - 1]
    return position, velocity, heading


def _reference_area(element_id, geom, tags):
    """Use shared display types while retaining the recording's lane label."""
    label = tags["swiftraj"]
    subtype = "lane_annotation" if label.startswith("lane_") else label
    color = {"observed_coverage": "light-gray", "workzone": "yellow", "road": "black"}.get(
        subtype, "dark-gray"
    )
    return Area(element_id, geom, subtype=subtype, color=color, custom_tags=tags)


class SWIFTrajParser:
    """Load one recording from flat CSV, nested Parquet or a single-recording ZIP.

    Use the accompanying same-stem JSON. Positions retain the recording's ground
    axes in metres. Frame zero is time zero, independent of the wall clock.
    Imputed samples and null positions are excluded. Filter history never crosses a missing frame.

    Assemble split volumes before reading. Selected columns are loaded into memory.
    The first displacement initializes velocity. Subsequent measurements use
    gains of 0.65 for position and 0.25 for velocity when smoothing is enabled.
    Use `smooth=False` to inspect measured positions around abrupt changes.

    Example:
        >>> parser = SWIFTrajParser()
        >>> bounds = parser.get_time_range("recording.zip")
        >>> vehicles, actual = parser.parse_trajectory("recording.zip", time_range=(0, 10000))

    Args:
        smooth: Apply a causal alpha-beta position/velocity filter before window
            selection. Disable for measured positions and backward differences.
            Velocity and heading start at zero after each break. Heading is the
            motion direction in radians from +X toward +Y, held below 0.5 m/s.
    """

    def __init__(self, *, smooth: bool = True):
        self.smooth = smooth

    def get_time_range(self, file: str | Path, folder: str | Path = ".") -> tuple[float, float]:
        """Return inclusive observed bounds in ms, or (inf, -inf) for no observations."""
        meta, data = _read(Path(folder) / file)
        period = float(meta["frame_interval"]) * 1000
        if not data.height:
            return (math.inf, -math.inf)
        frames = data["frame_index"]
        return round(frames.min() * period), round(frames.max() * period)

    def parse_trajectory(
        self,
        file: str | Path,
        folder: str | Path = ".",
        time_range: tuple[float, float] | None = None,
        ids: Iterable[int] | None = None,
    ) -> TrajectoryParseResult:
        """Return vehicles by integer ID and actual inclusive bounds in milliseconds.

        Args:
            file: Recording filename.
            folder: Directory containing the recording.
            time_range: Optional inclusive (first, last) relative milliseconds.
            ids: Optional iterable of vehicle IDs.

        Returns:
            Participants keyed by integer ID and actual (first, last) bounds,
            or an empty dictionary and (inf, -inf).
            Velocity components are in m/s and use the exact source frame interval.

        Raises:
            ValueError: For reversed bounds, duplicate observations or invalid measurements.
        """
        if time_range is not None and not (time_range[0] <= time_range[1]):
            raise ValueError("Reversed SWIFTraj time range")
        meta, data = _read(Path(folder) / file, ids=ids)
        dt = float(meta["frame_interval"])
        if time_range is not None and math.isfinite(time_range[1]):
            # Keep prior samples for the causal filter, but avoid splitting future tracks.
            data = data.filter(
                pl.col("frame_index") <= math.ceil((time_range[1] + 1) / (dt * 1000))
            )
        participants = {}
        bounds = []
        for group in data.sort(["vehicle_id", "frame_index"]).partition_by("vehicle_id"):
            key, kind, length, width = group.select(_VEHICLE).row(0)
            frames = group["frame_index"].to_numpy()
            times = np.rint(frames * (dt * 1000)).astype(np.int64)
            if np.any(np.diff(times) <= 0):
                raise ValueError(f"Duplicate timestamp for SWIFTraj vehicle {key} in {file}")
            left, right = 0, len(times)
            if time_range is not None:
                left = times.searchsorted(time_range[0])
                right = times.searchsorted(time_range[1], side="right")
            if left >= right:
                continue
            if any(group[column].n_unique() != 1 for column in _VEHICLE[1:]):
                raise ValueError(f"Inconsistent metadata for SWIFTraj vehicle {key} in {file}")
            xy = group.select("ground_x", "ground_y").to_numpy()[:right].astype(float)
            if not np.isfinite(xy).all() or not all(
                v and math.isfinite(v) and v > 0 for v in (width, length)
            ):
                raise ValueError(f"Invalid measurement for SWIFTraj vehicle {key} in {file}")
            pos, vel, heading = _motion(frames[:right], xy, dt, self.smooth)
            trajectory = Trajectory(key, fps=1 / dt, stable_freq=False)
            for i in range(left, right):
                trajectory.add_state(State(int(times[i]), *pos[i], heading[i], *vel[i]))
            participants[key] = Vehicle(
                key, type_=_vehicle_type(kind), trajectory=trajectory, length=length, width=width
            )
            bounds.extend((trajectory.frames[0], trajectory.frames[-1]))
        if not bounds:
            return TrajectoryParseResult({})
        return TrajectoryParseResult(participants, (min(bounds), max(bounds)))

    def parse_map(
        self, file: str | Path, folder: str | Path = ".", *, recording: str | None = None
    ) -> Map:
        """Load a swiftraj-map/1 JSON in local metres, optionally checking its recording.

        From the repository root, run
        `python -m tools.swiftraj.build_map recording.zip reference.json`
        with a new output path, then call `parser.parse_map("reference.json")`.
        For annotated ZIPs, the builder checks the pixel-to-ground transform
        against observed pairs with a maximum error of 5 cm. Invalid shapes
        stop the build unless you pass `--allow-partial`. Check `excluded`
        before using a partial map.

        Without annotations, the builder records occupied 2 m cells and one
        continuous example trace per eligible lane ID (at least five samples
        and 5 m displacement). These layers do not establish lane boundaries,
        drivable extent or routing topology.

        Returns a Map with numeric string IDs for BEVCamera. Original feature IDs
        and labels are retained in `custom_tags["source_id"]` and
        `custom_tags["swiftraj"]`. Observed coverage is not a lane
        network. Raises ValueError for invalid geometry or a mismatched recording.
        """
        obj = json.loads((Path(folder) / file).read_bytes())
        if obj.get("schema") != "swiftraj-map/1" or obj.get("unit") != "m":
            raise ValueError(f"Unexpected SWIFTraj map schema or unit in {file}")
        if recording is not None and obj["recording"] != recording:
            raise ValueError(f"Wrong recording for {file}")
        result = Map(name=obj["recording"])
        seen = set()
        areas = []
        with result.batch_load():
            for number, item in enumerate(obj["features"], start=1):
                key = item["id"]
                geom = shape(item["geometry"])
                if key in seen or geom.is_empty or not geom.is_valid:
                    raise ValueError(f"Duplicate ID or invalid geometry {key} in {file}")
                seen.add(key)
                tags = {"swiftraj": item["label"], "source_id": key}
                element_id = str(number)
                if geom.geom_type == "LineString" and geom.length > 0:
                    trace = item["label"].startswith("observed_trace_")
                    result.add_roadline(
                        RoadLine(
                            element_id,
                            geom,
                            type_="line_thin",
                            subtype="dashed" if trace else "solid",
                            color="orange" if trace else "blue",
                            custom_tags=tags,
                        )
                    )
                elif geom.geom_type == "Polygon" and geom.area > 0:
                    areas.append(_reference_area(element_id, geom, tags))
                else:
                    raise ValueError(f"Unsupported geometry {key} in {file}")
            # Pygame draws areas in insertion order. Keep IDs tied to the input order.
            overlays = {"lane_annotation": 1, "workzone": 2}
            for area in sorted(areas, key=lambda a: overlays.get(a.subtype, 0)):
                result.add_area(area)
        if not seen:
            raise ValueError(f"Empty SWIFTraj map in {file}")
        return result
