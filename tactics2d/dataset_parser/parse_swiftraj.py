# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read SWIFTraj ground coordinates and recording-local map layers."""

import json
import math
import warnings
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import polars as pl
from shapely.geometry import shape

from tactics2d.map.element import Area, Map, RoadLine
from tactics2d.participant.element import Cyclist, Vehicle
from tactics2d.participant.trajectory import Trajectory
from tactics2d.participant.trajectory.state import state_from_observation

from .identifiers import _integer_ids
from .participant_spec import ParticipantSpec, is_measured_dimension
from .trajectory_assembly import observation_range
from .trajectory_parse_result import TrajectoryParseResult

_VEHICLE = ["vehicle_id", "vehicle_class", "vehicle_length", "vehicle_width"]
_SAMPLES = ["frame_index", "ground_x", "ground_y", "is_imputed"]
_PARTICIPANT_SPECS = {
    name: ParticipantSpec(Vehicle, name)
    for name in ("vehicle", "car", "sedan", "suv", "van", "pickup", "bus", "truck", "trailer")
}
_PARTICIPANT_SPECS["semi"] = _PARTICIPANT_SPECS["truck"]
_PARTICIPANT_SPECS["motorcycle"] = ParticipantSpec(Cyclist, "motorcycle")


def _period_s(dt):
    """Use one rational interval for both frame offsets and the track rate."""
    # Recover 1/6 and 1/12 when the JSON float exactly represents that rate.
    # Retain the supplied decimal interval for other recording clocks.
    period = Fraction(dt).limit_denominator(1_000_000)
    return period if float(period) == dt else Fraction(str(dt))


def _timestamps_ms(frames, period_s):
    """Floor cumulative offsets from frame zero, including fractional milliseconds."""
    period = period_s * 1000
    scale, divisor = period.numerator, period.denominator
    return pl.Series("frame", (i * scale // divisor for i in frames), dtype=pl.Int64)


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
            continuous = ["ground_x", "ground_y", "vehicle_length", "vehicle_width"]
            if pixels:
                continuous.extend(["pixel_x", "pixel_y"])
            data = pl.read_csv(
                path, columns=columns, schema_overrides={name: pl.Float64 for name in continuous}
            )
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
        data = data.filter(pl.col("vehicle_id").is_in(_integer_ids(ids)))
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


def _trajectory(group, key, period_s, start_ms, smooth):
    """Estimate motion from earlier observations, restarting after each gap."""
    dt = float(period_s)
    track = Trajectory(key, fps=float(1 / period_s), stable_freq=False, grid_origin_ms=0)
    previous_index = None
    samples = group.select("frame_index", "frame", "ground_x", "ground_y")
    for index, timestamp_ms, x, y in samples.iter_rows():
        if index == previous_index:
            raise ValueError(f"Duplicate timestamp for SWIFTraj vehicle {key}")
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"Invalid measurement for SWIFTraj vehicle {key}")
        if previous_index is None or index != previous_index + 1:
            vx = vy = None
            heading = 0.0
        elif smooth and previous.vx is not None:
            predicted_x = previous.x + previous.vx * dt
            predicted_y = previous.y + previous.vy * dt
            dx, dy = x - predicted_x, y - predicted_y
            x, y = predicted_x + 0.65 * dx, predicted_y + 0.65 * dy
            vx, vy = previous.vx + 0.25 * dx / dt, previous.vy + 0.25 * dy / dt
        else:
            vx, vy = (x - previous.x) / dt, (y - previous.y) / dt
        if vx is not None and math.hypot(vx, vy) >= 0.5:
            heading = math.atan2(vy, vx)
        previous_index = index
        previous = state_from_observation(
            timestamp_ms, float(x), float(y), heading, vx, vy, None, None, None
        )
        if timestamp_ms >= start_ms:
            track.add_state(previous)
    return track


def _reference_area(element_id, geom, tags):
    """Use shared display types while retaining the recording's lane label."""
    label = tags["swiftraj"]
    category = label.partition("_")[0]
    subtype = {"lane": "lane_annotation", "workzone": "workzone", "road": "road"}.get(
        category, label
    )
    color = {"observed_coverage": "light-gray", "workzone": "yellow", "road": "black"}.get(
        subtype, "dark-gray"
    )
    return Area(element_id, geom, subtype=subtype, color=color, custom_tags=tags)


class SWIFTrajParser:
    """Load one recording from flat CSV, nested Parquet or a single-recording ZIP.

    Use the accompanying same-stem JSON. Positions retain the recording's ground
    axes in metres. Frame zero is time zero, independent of the wall clock.
    Timestamps round down from the recording origin to whole milliseconds.
    Participants retain the source label in `category` and use normalized
    `type_` values for selection. Motorcycles are represented by Cyclist.
    Imputed samples and null positions are excluded. Filter history never crosses a missing frame.

    Assemble split volumes before reading. Selected columns are loaded into memory.
    By default, positions are measured and velocities use backward differences.
    With `smooth=True`, the first displacement initializes velocity. Subsequent
    measurements use gains of 0.65 for position and 0.25 for velocity.

    Example:
        >>> parser = SWIFTrajParser()
        >>> bounds = parser.get_time_range("recording.zip")
        >>> vehicles, actual = parser.parse_trajectory("recording.zip", time_range=(0, 10000))

    Args:
        smooth: Apply a causal alpha-beta position/velocity filter before window
            selection. Defaults to False.
            Velocity is unavailable at the first observation after each break.
            Heading is the motion direction in radians from +X toward +Y, held
            below 0.5 m/s. Until motion establishes a direction, heading defaults
            to zero radians and should not be used as a measured orientation.
    """

    def __init__(self, *, smooth: bool = False):
        self.smooth = smooth

    def get_time_range(self, file: str | Path, folder: str | Path = ".") -> tuple[float, float]:
        """Return inclusive observed bounds in ms, or (inf, -inf) for no observations."""
        meta, data = _read(Path(folder) / file)
        period_s = _period_s(float(meta["frame_interval"]))
        indices = data["frame_index"]
        bounds = (indices.min(), indices.max()) if len(indices) else ()
        return observation_range(_timestamps_ms(bounds, period_s))

    def parse_trajectory(
        self,
        file: str | Path,
        folder: str | Path = ".",
        time_range: tuple[float, float] | None = None,
        ids: Iterable[int | str] | None = None,
    ) -> TrajectoryParseResult:
        """Return vehicles by integer ID and actual inclusive bounds in milliseconds.

        Args:
            file: Recording filename.
            folder: Directory containing the recording.
            time_range: Optional inclusive (first, last) relative milliseconds.
            ids: Optional integer vehicle IDs or their decimal strings.

        Returns:
            Participants keyed by integer ID and actual (first, last) bounds,
            or an empty dictionary and (inf, -inf).
            Velocity components are in m/s and use the exact source frame interval.

        Raises:
            ValueError: For invalid IDs, reversed bounds, duplicate observations or invalid measurements.
        """
        start_ms, end_ms = time_range if time_range is not None else (-math.inf, math.inf)
        if not start_ms <= end_ms:
            raise ValueError("Reversed SWIFTraj time range")
        meta, data = _read(Path(folder) / file, ids=ids)
        period_s = _period_s(float(meta["frame_interval"]))
        data = data.with_columns(_timestamps_ms(data["frame_index"], period_s))
        if time_range is not None:
            # Keep the filter history and cut future tracks before grouping.
            data = data.filter(pl.col("frame") <= end_ms)
        participants = {}
        bounds = (math.inf, -math.inf)
        for group in data.sort(["vehicle_id", "frame_index"]).partition_by("vehicle_id"):
            if group["frame"][-1] < start_ms:
                continue
            key, kind, length, width = group.select(_VEHICLE).row(0)
            if any(group[column].n_unique() != 1 for column in _VEHICLE[1:]):
                raise ValueError(f"Inconsistent metadata for SWIFTraj vehicle {key} in {file}")
            if not all(is_measured_dimension(v) for v in (width, length)):
                raise ValueError(f"Invalid measurement for SWIFTraj vehicle {key} in {file}")
            trajectory = _trajectory(group, key, period_s, start_ms, self.smooth)
            label = kind.strip().lower() if isinstance(kind, str) else ""
            spec = _PARTICIPANT_SPECS.get(label, _PARTICIPANT_SPECS["vehicle"])
            participant = spec.build(trajectory, length=length, width=width)
            participant.category = kind
            participants[key] = participant
            bounds = min(bounds[0], trajectory.first_frame), max(bounds[1], trajectory.last_frame)
        return TrajectoryParseResult(participants, bounds)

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

        Returns a Map with numeric string IDs in feature order. Original feature IDs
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
