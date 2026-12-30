# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Waymo Open Motion Dataset parser implementation."""

import os
import pickle
import struct
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple, Union

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from tactics2d.geometry import polyline
from tactics2d.map.element import Area, Lane, LaneRelationship, Map, Regulatory, RoadLine
from tactics2d.participant.element import Cyclist, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

from .boundary_references import resolve_boundary_ids
from .participant_spec import ParticipantSpec, is_measured_dimension
from .trajectory_parse_result import TrajectoryParseResult
from .womd_proto import scenario_pb

# Workers share framing offsets, but decode scenarios independently.
_OFFSET_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "tactics2d", "waymo_offsets")


@dataclass
class _ShardIndex:
    """Track the decoded prefix separately from the framing-only index."""

    size: int
    cache_key: str
    offsets: Optional[list[int]] = None
    by_id: dict[str, int] = field(default_factory=dict)
    next_offset: int = 0


class _BoundaryIndex:
    """Reuse exact point-to-line distance indexes within one WOMD map."""

    def __init__(self, roadlines: dict[str, RoadLine]):
        self._roadlines = roadlines
        self._trees: dict[str, Optional[shapely.STRtree]] = {}

    @staticmethod
    def _build_tree(line: LineString) -> Optional[shapely.STRtree]:
        # On short boundaries a direct scan costs less than building and querying a tree.
        if shapely.get_num_points(line) < 128:
            return None
        xy = np.asarray(line.coords)
        if not np.isfinite(xy).all():
            return None
        # Adjacent blocks share an endpoint. Shift the last block back to cover
        # the tail without padding or dropping any of the original segments.
        block_size = 8
        starts = np.arange(0, len(xy) - 1, block_size)
        starts[-1] = len(xy) - 1 - block_size
        blocks = shapely.linestrings(xy[starts[:, None] + np.arange(block_size + 1)])
        return shapely.STRtree(blocks, node_capacity=2)

    def distances(self, id_: str, points: np.ndarray) -> Optional[np.ndarray]:
        roadline = self._roadlines.get(id_)
        if roadline is None or roadline.geometry is None:
            return None
        if id_ not in self._trees:
            self._trees[id_] = self._build_tree(roadline.geometry)
        tree = self._trees[id_]
        if tree is None:
            return shapely.distance(roadline.geometry, points)

        indices, distances = tree.query_nearest(points, all_matches=False, return_distance=True)
        # Empty query points are omitted by STRtree. Preserve their sample positions.
        result = np.full(len(points), np.nan)
        result[indices[0]] = distances
        return result


class WOMDParser:
    """Read scenarios from the Waymo Open Motion Dataset (WOMD).

    !!! quote "Reference"
        Ettinger, Scott, et al. "Large scale interactive motion forecasting for autonomous driving: The waymo open motion dataset." Proceedings of the IEEE/CVF International Conference on Computer Vision. 2021.

    File lookups share the last decoded scenario between trajectory and map
    parsing. String IDs are indexed as records are visited. A supplied dataset
    iterator is read up to the requested record and is never cached. If both
    sources are supplied, only integer lookups use the indexed file.
    """

    def __init__(self) -> None:
        self._shards: dict[str, _ShardIndex] = {}
        self._last_record = None

    def __getstate__(self):
        """Keep the generated protobuf object local to this worker."""
        return {**vars(self), "_last_record": None}

    def _index_for(self, file_path: str) -> _ShardIndex:
        stat = os.stat(file_path)
        # A replacement or another same-named shard can preserve both size and mtime.
        key = (
            f"{os.path.basename(file_path)}-{stat.st_dev}-{stat.st_ino}-"
            f"{stat.st_size}-{stat.st_mtime_ns}.pkl"
        )
        index = self._shards.get(file_path)
        if index is None or index.cache_key != key:
            index = _ShardIndex(stat.st_size, key)
            self._shards[file_path] = index
        return index

    def _scan_offsets(self, file_path: str) -> List[int]:
        """Byte offset of every record, from the tfrecord framing only.

        Reads the 12-byte header (8-byte length + 4-byte CRC) of each record and
        seeks past the datum, so the scan never parses protobuf payloads.
        """
        offsets = []
        with open(file_path, "rb") as handle:
            while True:
                pos = handle.tell()
                header = handle.read(12)
                if len(header) < 12:
                    break
                (length,) = struct.unpack("<Q", header[:8])
                offsets.append(pos)
                handle.seek(length + 4, 1)  # relative: skip datum + trailing crc
        return offsets

    def _offsets_for(self, file_path: str) -> List[int]:
        """Reuse the shard's record offsets in memory and across workers."""
        index = self._index_for(file_path)
        if index.offsets is not None:
            return index.offsets

        cache_path = Path(_OFFSET_CACHE_DIR) / index.cache_key
        try:
            with cache_path.open("rb") as handle:
                index.offsets = pickle.load(handle)
        except FileNotFoundError:
            offsets = self._scan_offsets(file_path)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a closed, complete file, even if workers scan concurrently.
            with TemporaryDirectory(dir=cache_path.parent) as directory:
                pending = Path(directory) / "offsets"
                with pending.open("wb") as handle:
                    pickle.dump(offsets, handle)
                pending.replace(cache_path)
            index.offsets = offsets
        return index.offsets

    def scenario_count(self, file: str, folder: str) -> int:
        """Return the number of scenarios recorded in one tfrecord file.

        Args:
            file (str): The tfrecord file name.
            folder (str): The folder holding the file.

        Returns:
            The record count. Note that index-based reads wrap around past this
            bound, so callers iterating over a shard should clamp their range.
        """

        return len(self._offsets_for(str(Path(folder) / file)))

    @staticmethod
    def _read_record_at(handle, index: _ShardIndex, offset: int) -> scenario_pb.Scenario:
        """Skip both CRC fields and index only the contiguous prefix, in file order."""
        handle.seek(offset)
        header = handle.read(12)
        if len(header) != 12:
            raise RuntimeError(f"Incomplete TFRecord header at byte {offset}.")
        (length,) = struct.unpack_from("<Q", header)
        if length > index.size - offset - 16:
            raise RuntimeError(f"Incomplete TFRecord at byte {offset}.")
        data = handle.read(length)
        if len(handle.read(4)) != 4:
            raise RuntimeError(f"Incomplete TFRecord at byte {offset}.")
        scenario = scenario_pb.Scenario.FromString(data)
        if offset == index.next_offset:
            index.by_id.setdefault(scenario.scenario_id, offset)
            index.next_offset = handle.tell()
        return scenario

    def _scenario_at(self, file_path: str, index: _ShardIndex, offset: int):
        if self._last_record is not None:
            shard, position, scenario = self._last_record
            if shard is index and position == offset:
                return scenario
        with open(file_path, "rb") as handle:
            scenario = self._read_record_at(handle, index, offset)
        self._last_record = index, offset, scenario
        return scenario

    def _scenario_by_index(self, scenario_id: int, file: str, folder: str):
        """Read a wrapped record index without decoding earlier scenarios."""
        file_path = str(Path(folder) / file)
        offsets = self._offsets_for(file_path)
        if not offsets:
            return None
        offset = offsets[scenario_id % len(offsets)]
        return self._scenario_at(file_path, self._shards[file_path], offset)

    def _scenario_by_id(self, file_path: str, scenario_id: Optional[str]):
        """Decode only unseen records up to the first matching ID."""
        index = self._index_for(file_path)
        if not index.size:
            return None
        offset = 0 if scenario_id is None else index.by_id.get(scenario_id)
        if offset is not None or index.next_offset == index.size:
            return self._scenario_at(file_path, index, offset or 0)

        with open(file_path, "rb") as handle:
            while index.next_offset < index.size:
                offset = index.next_offset
                scenario = self._read_record_at(handle, index, offset)
                if scenario.scenario_id == scenario_id:
                    self._last_record = index, offset, scenario
                    return scenario
        # Unknown IDs fall back to the first record.
        return self._scenario_at(file_path, index, 0)

    _PARTICIPANT_SPECS = {
        0: ParticipantSpec(Other, "unknown"),
        1: ParticipantSpec(Vehicle, "vehicle"),
        2: ParticipantSpec(Pedestrian, "pedestrian"),
        3: ParticipantSpec(Cyclist, "cyclist"),
        4: ParticipantSpec(Other, "other"),
    }

    _ROADLINE_TYPE_MAPPING = {
        0: ["virtual", None, None],
        1: ["line_thin", "dashed", "white"],
        2: ["line_thin", "solid", "white"],
        3: ["line_thin", "solid_solid", "white"],
        4: ["line_thin", "dashed", "yellow"],
        5: ["line_thin", "dashed_dashed", "yellow"],
        6: ["line_thin", "solid", "yellow"],
        7: ["line_thin", "solid_solid", "yellow"],
        8: [None, "dashed", "yellow"],
    }

    _LANE_TYPE_MAPPING = {0: "road", 1: "highway", 2: "road", 3: "bicycle_lane"}

    _DEFAULT_LANE_WIDTH = {"bicycle_lane": 1.8, "road": 3.6, "highway": 3.8}

    _TRAFFIC_SIGNAL_STATE_MAPPING = {
        0: "unknown",
        1: "arrow_stop",
        2: "arrow_caution",
        3: "arrow_go",
        4: "stop",
        5: "caution",
        6: "go",
        7: "flashing_stop",
        8: "flashing_caution",
    }

    @staticmethod
    def _scenario_from_dataset(scenario_id, dataset):
        """Search a caller-owned iterator without reading past a match."""
        if isinstance(scenario_id, (int, np.integer)):
            # A one-shot iterator has no record count. Retain the prefix only
            # for wraparound if the requested index lies outside the dataset.
            records = []
            for i, data in enumerate(dataset):
                if i == scenario_id:
                    return scenario_pb.Scenario.FromString(data.tobytes())
                records.append(data.tobytes())
            if not records:
                return None
            return scenario_pb.Scenario.FromString(records[int(scenario_id) % len(records)])

        first = None
        for data in dataset:
            scenario = scenario_pb.Scenario.FromString(data.tobytes())
            if first is None:
                first = scenario
            if scenario_id is None or scenario.scenario_id == scenario_id:
                return scenario
        return first

    def _resolve_scenario_data(self, scenario_id, **kwargs):
        has_file = "file" in kwargs and "folder" in kwargs
        if has_file and isinstance(scenario_id, (int, np.integer)):
            return self._scenario_by_index(int(scenario_id), kwargs["file"], kwargs["folder"])
        if "dataset" in kwargs:
            return self._scenario_from_dataset(scenario_id, kwargs["dataset"])
        if has_file:
            return self._scenario_by_id(str(Path(kwargs["folder"]) / kwargs["file"]), scenario_id)
        raise KeyError("Either dataset or file and folder should be given as keyword arguments.")

    def get_scenario_ids(
        self, dataset, cache_data=False
    ) -> Union[List[str], Tuple[List[str], List[bytes]]]:
        """Collect scenario IDs and optionally their serialized records in file order.

        Args:
            dataset (tfrecord.tfrecord_iterator): The dataset to parse.
            cache_data (bool): If True, also cache the raw data bytes for each scenario.

        Returns:
            id_list (List[str]): A list of scenario ids looking like ["637f20cafde22ff8", ...].
            If cache_data is True, returns a tuple (id_list, data_list) where data_list contains
            the raw bytes for each scenario.
        """

        id_list = []
        data_list = [] if cache_data else None

        for data in dataset:
            proto_bytes = data.tobytes()
            if data_list is not None:
                data_list.append(proto_bytes)
            id_list.append(scenario_pb.Scenario.FromString(proto_bytes).scenario_id)

        return id_list if data_list is None else (id_list, data_list)

    def _interpolate_heading(self, heading_0: float, heading_1: float, ratio: float) -> float:
        """Interpolate heading on the shortest angular arc."""
        delta = np.arctan2(np.sin(heading_1 - heading_0), np.cos(heading_1 - heading_0))
        return float(heading_0 + ratio * delta)

    def _fill_short_invalid_gaps(
        self, track, timestamps: List[float], max_gap_frames: int
    ) -> List[State]:
        """Fill short internal invalid gaps for visualization-friendly continuity.

        This only interpolates gaps bracketed by valid states on both sides.
        It never extrapolates before the first valid state or after the last valid
        state, so objects that truly enter late or leave early are left unchanged.
        """
        filled_states = []
        if max_gap_frames <= 0:
            return filled_states

        valid_indices = [i for i, state_ in enumerate(track.states) if state_.valid]
        if len(valid_indices) < 2:
            return filled_states

        for start_idx, end_idx in zip(valid_indices, valid_indices[1:]):
            missing = end_idx - start_idx - 1
            if missing <= 0 or missing > max_gap_frames:
                continue

            start_state = track.states[start_idx]
            end_state = track.states[end_idx]
            # WOMD is nominally 10 Hz. Use elapsed time for the interpolation
            # weight, while the gap limit still counts missing observations.
            start_s, end_s = timestamps[start_idx], timestamps[end_idx]
            for gap_idx in range(start_idx + 1, end_idx):
                if not start_s < timestamps[gap_idx] < end_s:
                    raise ValueError(f"Invalid gap timestamps on WOMD track {track.id}")
                ratio = (timestamps[gap_idx] - start_s) / (end_s - start_s)
                frame = int(round(timestamps[gap_idx] * 1000))
                filled_states.append(
                    State(
                        frame=frame,
                        x=(1 - ratio) * start_state.center_x + ratio * end_state.center_x,
                        y=(1 - ratio) * start_state.center_y + ratio * end_state.center_y,
                        heading=self._interpolate_heading(
                            start_state.heading, end_state.heading, ratio
                        ),
                        vx=(1 - ratio) * start_state.velocity_x + ratio * end_state.velocity_x,
                        vy=(1 - ratio) * start_state.velocity_y + ratio * end_state.velocity_y,
                    )
                )

        return filled_states

    def parse_trajectory(
        self, scenario_id: Union[str, int] = None, **kwargs
    ) -> TrajectoryParseResult:
        """Read one complete WOMD scenario at 10 Hz.

        Supply a `dataset` iterator or both `file` and `folder`. For cyclists and
        pedestrians, the parser averages length, width and height independently
        in meters. Only finite, positive measurements from valid states count.
        The participant template supplies any dimension with no usable measurements.

        Args:
            scenario_id: String ID or zero-based record index. Indices wrap around.
                An omitted or unknown ID selects the first scenario.

        Keyword Args:
            dataset (tfrecord.tfrecord_iterator, optional): Iterator over TFRecord entries.
            file (str, optional): Name of the TFRecord file.
            folder (str, optional): Directory containing the TFRecord file.
            fill_invalid_gaps (bool): Interpolate by elapsed time between valid states.
                Defaults to False.
            max_gap_frames (int): Maximum number of consecutive frames to fill. Defaults to 1.

        Returns:
            Participants keyed by track ID and the time range of valid observations
            in milliseconds. Tracks with no valid states are omitted.

        Raises:
            KeyError: Neither a dataset nor a file and folder were provided.
            ValueError: A gap timestamp lies outside its bracketing observations.
        """
        participants = dict()
        timestamps_ms = set()

        scenario = self._resolve_scenario_data(scenario_id, **kwargs)
        fill_invalid_gaps = kwargs.get("fill_invalid_gaps", False)
        max_gap_frames = kwargs.get("max_gap_frames", 1)

        if scenario is None:
            return TrajectoryParseResult(participants)

        timestamps_s = scenario.timestamps_seconds
        self.last_scenario_id = scenario.scenario_id
        objects_of_interest = {int(track_id) for track_id in scenario.objects_of_interest}
        # ``track_index`` is a position in ``scenario.tracks``, not an object id.
        tracks_to_predict = {
            int(scenario.tracks[item.track_index].id) for item in scenario.tracks_to_predict
        }
        for track in scenario.tracks:
            parsed_states = []
            spec = self._PARTICIPANT_SPECS[track.object_type]
            skip_missing = spec.uses_size_template
            length = width = height = 0.0
            n_length = n_width = n_height = 0
            for i, state_ in enumerate(track.states):
                if not state_.valid:
                    continue
                parsed_states.append(
                    State(
                        frame=int(round(timestamps_s[i] * 1000)),
                        x=state_.center_x,
                        y=state_.center_y,
                        heading=state_.heading,
                        vx=state_.velocity_x,
                        vy=state_.velocity_y,
                    )
                )

                # Each axis can be missing independently on an otherwise valid observation.
                if not skip_missing or is_measured_dimension(state_.length):
                    length += state_.length
                    n_length += 1
                if not skip_missing or is_measured_dimension(state_.width):
                    width += state_.width
                    n_width += 1
                if not skip_missing or is_measured_dimension(state_.height):
                    height += state_.height
                    n_height += 1

            if not parsed_states:
                continue

            if fill_invalid_gaps:
                parsed_states.extend(
                    self._fill_short_invalid_gaps(track, timestamps_s, max_gap_frames)
                )

            trajectory = Trajectory(id_=track.id, fps=10, stable_freq=False)
            parsed_states.sort(key=lambda state: state.frame)
            for state in parsed_states:
                timestamps_ms.add(state.frame)
                trajectory.add_state(state)

            participant = spec.build(
                trajectory,
                length=length / n_length if n_length else None,
                width=width / n_width if n_width else None,
                height=height / n_height if n_height else None,
            )
            participant.object_of_interest = track.id in objects_of_interest
            participant.tracks_to_predict = track.id in tracks_to_predict
            participants[track.id] = participant

        if timestamps_ms:
            actual_time_range = (min(timestamps_ms), max(timestamps_ms))
        else:
            actual_time_range = (np.inf, -np.inf)

        return TrajectoryParseResult(participants, actual_time_range)

    @staticmethod
    def _estimate_side_offsets(
        boundaries, points: np.ndarray, cumulative_s: np.ndarray, index: _BoundaryIndex
    ) -> tuple[Optional[np.ndarray], list[str], list[dict]]:
        """Measure one side over inclusive WOMD sample ranges, keeping unresolved references."""
        n_points = len(points)
        offsets = np.full(n_points, np.nan)
        line_ids = []
        segments = []

        for boundary in boundaries:
            id_ = "%05d" % boundary.boundary_feature_id
            line_ids.append(id_)

            start_idx = int(boundary.lane_start_index)
            end_idx = int(boundary.lane_end_index)
            if start_idx > end_idx:
                start_idx, end_idx = end_idx, start_idx

            start_idx = max(0, min(start_idx, n_points - 1))
            end_idx = max(0, min(end_idx, n_points - 1))
            segments.append(
                {
                    "roadline_id": id_,
                    "lane_start_index": start_idx,
                    "lane_end_index": end_idx,
                    "start_s": float(cumulative_s[start_idx]),
                    "end_s": float(cumulative_s[end_idx]),
                }
            )

            span = slice(start_idx, end_idx + 1)
            distances = index.distances(id_, points[span])
            if distances is None:
                continue
            # Overlapping segments contribute the nearest finite boundary at each sample.
            np.fmin(offsets[span], distances, out=offsets[span], where=np.isfinite(distances))

        valid = np.flatnonzero(np.isfinite(offsets))
        if not valid.size:
            return None, line_ids, segments
        if valid.size < n_points:
            # WOMD gaps are filled by sample index, even with uneven arc-length spacing.
            offsets = np.interp(np.arange(n_points), valid, offsets[valid])
        return offsets, line_ids, segments

    def _build_lane_sides(
        self, lane_feature, lane_subtype: str, centerline: np.ndarray, index: _BoundaryIndex
    ) -> Tuple[LineString, LineString, dict, dict]:
        """Construct lane sides from the centerline and segmented boundary metadata."""
        line_ids = {"left": [], "right": []}
        segments = {"left": [], "right": []}
        left_offsets = right_offsets = None
        if lane_feature.left_boundaries or lane_feature.right_boundaries:
            points = shapely.points(centerline)
            cumulative_s = polyline.arc_lengths(centerline)
            left_offsets, line_ids["left"], segments["left"] = self._estimate_side_offsets(
                lane_feature.left_boundaries, points, cumulative_s, index
            )
            right_offsets, line_ids["right"], segments["right"] = self._estimate_side_offsets(
                lane_feature.right_boundaries, points, cumulative_s, index
            )

        if left_offsets is None and right_offsets is None:
            half_width = self._DEFAULT_LANE_WIDTH.get(lane_subtype, 3.6) / 2
            left_offsets = right_offsets = np.full(len(centerline), half_width)
        elif left_offsets is None:
            left_offsets = right_offsets
        elif right_offsets is None:
            right_offsets = left_offsets

        normals = polyline.left_normals(centerline)
        left_side = centerline + normals * left_offsets[:, np.newaxis]
        right_side = centerline - normals * right_offsets[:, np.newaxis]

        return LineString(left_side), LineString(right_side), line_ids, segments

    def _parse_map_features(self, map_feature, map_: Map, index: _BoundaryIndex):
        if map_feature.HasField("lane"):
            lane_feature = map_feature.lane
            lane_subtype = self._LANE_TYPE_MAPPING[lane_feature.type]
            if len(lane_feature.polyline) < 2:
                return
            # Boundary segment indices refer to the original centerline samples.
            centerline = np.array([(p.x, p.y) for p in lane_feature.polyline], dtype=np.float64)
            left_side, right_side, line_ids, boundary_segments = self._build_lane_sides(
                lane_feature, lane_subtype, centerline, index
            )

            tags = {
                "interpolating": lane_feature.interpolating,
                "boundary_segments": boundary_segments,
            }
            resolve_boundary_ids(line_ids, map_.roadlines, tags)
            lane = Lane(
                id_="%05d" % map_feature.id,
                left_side=left_side,
                right_side=right_side,
                centerline=LineString(centerline),
                line_ids=line_ids,
                subtype=lane_subtype,
                speed_limit=lane_feature.speed_limit_mph,
                speed_limit_unit="mi/h",
                custom_tags=tags,
            )

            for entry_lane in lane_feature.entry_lanes:
                lane.add_related_lane("%05d" % entry_lane, LaneRelationship.PREDECESSOR)
            for exit_lane in lane_feature.exit_lanes:
                lane.add_related_lane("%05d" % exit_lane, LaneRelationship.SUCCESSOR)
            for left_neighbor in lane_feature.left_neighbors:
                lane.add_related_lane(
                    "%05d" % left_neighbor.feature_id, LaneRelationship.LEFT_NEIGHBOR
                )
            for right_neighbor in lane_feature.right_neighbors:
                lane.add_related_lane(
                    "%05d" % right_neighbor.feature_id, LaneRelationship.RIGHT_NEIGHBOR
                )

            map_.add_lane(lane)

        elif map_feature.HasField("road_line"):
            type_, subtype, color = self._ROADLINE_TYPE_MAPPING[map_feature.road_line.type]
            points = [[point.x, point.y] for point in map_feature.road_line.polyline]
            if len(points) >= 2:
                roadline = RoadLine(
                    id_="%05d" % map_feature.id,
                    geometry=LineString(points),
                    type_=type_,
                    subtype=subtype,
                    color=color,
                )
                map_.add_roadline(roadline)

        elif map_feature.HasField("road_edge"):
            points = [[point.x, point.y] for point in map_feature.road_edge.polyline]
            if len(points) < 2:
                return
            roadline = RoadLine(
                id_="%05d" % map_feature.id, geometry=LineString(points), type_="road_border"
            )
            map_.add_roadline(roadline)

        elif map_feature.HasField("stop_sign"):
            stop_sign = Regulatory(
                id_="%05d" % map_feature.id,
                ways={"%05d" % way_id: "refers" for way_id in map_feature.stop_sign.lane},
                subtype="stop_sign",
                position=Point(map_feature.stop_sign.position.x, map_feature.stop_sign.position.y),
            )
            map_.add_regulatory(stop_sign)

        elif map_feature.HasField("crosswalk"):
            crosswalk = Area(
                id_="%05d" % map_feature.id,
                geometry=Polygon([[point.x, point.y] for point in map_feature.crosswalk.polygon]),
                subtype="crosswalk",
            )
            map_.add_area(crosswalk)

        elif map_feature.HasField("speed_bump"):
            speed_bump = Area(
                id_="%05d" % map_feature.id,
                geometry=Polygon([[point.x, point.y] for point in map_feature.speed_bump.polygon]),
                subtype="speed_bump",
            )
            map_.add_area(speed_bump)

        elif map_feature.HasField("driveway"):
            area = Area(
                id_="%05d" % map_feature.id,
                geometry=Polygon([[point.x, point.y] for point in map_feature.driveway.polygon]),
                subtype="drivable_area",
            )
            map_.add_area(area)

    def _parse_dynamic_map_features(self, dynamic_map_state, map_: Map, timestamp_ms: int):
        for lane_state in dynamic_map_state.lane_states:
            lane_id = "%05d" % lane_state.lane
            regulatory_id = f"traffic_light_{lane_id}"
            state_name = self._TRAFFIC_SIGNAL_STATE_MAPPING.get(lane_state.state, "unknown")
            regulation = map_.regulations.get(regulatory_id)
            if regulation is None:
                regulation = Regulatory(
                    id_=regulatory_id,
                    ways={lane_id: "refers"},
                    subtype="traffic_light",
                    dynamic=True,
                    custom_tags={"states": [], "lane_id": lane_id},
                )
                map_.add_regulatory(regulation)

            state_record = {"time_ms": timestamp_ms, "state": state_name}
            if lane_state.HasField("stop_point"):
                stop_point = lane_state.stop_point
                state_record["stop_point"] = [stop_point.x, stop_point.y]
                if regulation.position is None:
                    regulation.position = Point(stop_point.x, stop_point.y)
            regulation.custom_tags["states"].append(state_record)

    def parse_map(self, scenario_id=None, **kwargs) -> Map:
        """Parse one WOMD scenario into a map in local XY coordinates (meters).

        Lane boundaries use the original centerline sample indices. Where segments
        overlap, the closest boundary on that side determines the offset. Missing
        samples are interpolated by index. A lane with only one measured side
        mirrors its offsets, and a lane with neither uses its subtype's default width.
        Only resolved roadlines appear in ``lane.line_ids``. Missing IDs are retained
        in ``lane.custom_tags["missing_line_ids"]`` and in the original boundary segments.

        Args:
            scenario_id (str or int, optional): Scenario ID or record index.
                Defaults to the first scenario, also used for an unknown ID.

        Keyword Args:
            dataset (tfrecord.tfrecord_iterator, optional): The dataset to parse.
            file (str, optional): Name of the TFRecord file.
            folder (str, optional): Directory containing the TFRecord file.

        Returns:
            Map: The scenario map, or None for an empty dataset.

        Raises:
            KeyError: Neither a dataset nor a file and folder were provided.
        """

        scenario = self._resolve_scenario_data(scenario_id, **kwargs)
        if scenario is None:
            return None

        map_ = Map(name="womd_" + scenario.scenario_id)
        index = _BoundaryIndex(map_.roadlines)
        with map_.batch_load():
            # Lane segments can reference lines and edges later in the same record.
            for map_feature in scenario.map_features:
                if map_feature.HasField("road_line") or map_feature.HasField("road_edge"):
                    self._parse_map_features(map_feature, map_, index)
            for map_feature in scenario.map_features:
                if not map_feature.HasField("road_line") and not map_feature.HasField("road_edge"):
                    self._parse_map_features(map_feature, map_, index)
            for i, dynamic_map_state in enumerate(scenario.dynamic_map_states):
                timestamp_ms = int(round(scenario.timestamps_seconds[i] * 1000))
                self._parse_dynamic_map_features(dynamic_map_state, map_, timestamp_ms)

        return map_
