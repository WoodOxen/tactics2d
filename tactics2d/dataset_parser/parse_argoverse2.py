# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Argoverse 2 parser implementation."""


from pathlib import Path
from typing import Tuple

import numpy as np
import orjson
import pandas as pd
import shapely
from shapely.geometry import LineString, Polygon

from tactics2d.map.element import Area, Lane, LaneRelationship, Map, RoadLine
from tactics2d.participant.element import Cyclist, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory


class Argoverse2Parser:
    """This class implements a parser for Argoverse 2 dataset. The default size of the participants are referred to the [official visualization toolkit](https://github.com/argoverse/av2-api/blob/main/src/av2/datasets/motion_forecasting/viz/scenario_visualization.py).

    !!! quote "Reference"
        Wilson, Benjamin, et al. "Argoverse 2: Next generation datasets for self-driving perception and forecasting." arXiv preprint arXiv:2301.00493 (2023).
    """

    _TYPE_MAPPING = {
        "vehicle": "car",
        "bus": "bus",
        "motorcyclist": "motorcycle",
        "cyclist": "bicycle",
        "riderless_bicycle": "bicycle",
        "pedestrian": "pedestrian",
        "background": "background",
        "static": "static",
        "construction": "construction",
        "unknown": "unknown",
    }

    _CLASS_MAPPING = {
        "vehicle": Vehicle,
        "bus": Vehicle,
        "motorcyclist": Cyclist,
        "cyclist": Cyclist,
        "riderless_bicycle": Cyclist,
        "pedestrian": Pedestrian,
        "background": Other,
        "static": Other,
        "construction": Other,
        "unknown": Other,
    }

    _DEFAULT_SIZE = {
        "vehicle": (4.0, 2.0),
        "bus": (4.0, 2.0),
        "motorcyclist": (2.0, 0.7),
        "cyclist": (2.0, 0.7),
        "riderless_bicycle": (2.0, 0.7),
        "pedestrian": (0.5, 0.5),
        "background": (None, None),
        "static": (None, None),
        "construction": (None, None),
        "unknown": (None, None),
    }

    _LANE_TYPE_MAPPING = {"VEHICLE": "road", "BIKE": "bicycle_lane"}

    _ROADLINE_TYPE_MAPPING = {
        "SOLID_WHITE": ["line_thin", "solid", "white"],
        "SOLID_YELLOW": ["line_thin", "solid", "yellow"],
        "SOLID_BLUE": ["line_thin", "solid", "blue"],
        "DASHED_WHITE": ["line_thin", "dashed", "white"],
        "DASHED_YELLOW": ["line_thin", "dashed", "yellow"],
        "SOLID_DASH_WHITE": ["line_thin", "solid_dashed", "white"],
        "SOLID_DASH_YELLOW": ["line_thin", "solid_dashed", "yellow"],
        "DASH_SOLID_WHITE": ["line_thin", "dashed_solid", "white"],
        "DASH_SOLID_YELLOW": ["line_thin", "dashed_solid", "yellow"],
        "DOUBLE_SOLID_WHITE": ["line_thick", "solid", "white"],
        "DOUBLE_SOLID_YELLOW": ["line_thick", "solid", "yellow"],
        "DOUBLE_DASH_WHITE": ["line_thick", "dashed", "white"],
        "DOUBLE_DASH_YELLOW": ["line_thick", "dashed", "yellow"],
        "NONE": ["virtual", None, None],
        "UNKNOWN": ["virtual", None, None],
    }

    _REVERSED_MARKINGS = {"solid_dashed": "dashed_solid", "dashed_solid": "solid_dashed"}

    def parse_trajectory(self, file: str, folder: str) -> Tuple[dict, Tuple[int, int]]:
        """This function parses trajectories from a single Argoverse parquet file. Because the duration of the scenario has been well articulated, the parser will not provide an option to select time range within a single scenario. The states were collected at 10Hz.

        Args:
            file (str): The name of the trajectory data file. The file is expected to be a parquet file.
            folder (str): The path to the folder containing the trajectory data.

        Returns:
            participants (dict): A dictionary of participants. The keys are the ids of the participants. The values are the participants.
            actual_stamp_range (Tuple[int, int]): The actual time range of the trajectory data. The first element is the start time. The second element is the end time. The unit of time stamp is millisecond (ms).
        """
        participants = dict()
        actual_stamp_range = (np.inf, -np.inf)

        file_path = Path(folder) / file
        df = pd.read_parquet(file_path, engine="fastparquet")

        for _, state_info in df.iterrows():
            if state_info["track_id"] not in participants:
                object_type = state_info["object_type"]
                # Unseen categories degrade to Other instead of crashing the parse.
                size = self._DEFAULT_SIZE.get(object_type, (None, None))
                participants[state_info["track_id"]] = self._CLASS_MAPPING.get(object_type, Other)(
                    id_=state_info["track_id"],
                    type_=self._TYPE_MAPPING.get(object_type, object_type),
                    trajectory=Trajectory(id_=state_info["track_id"], fps=10.0),
                    length=size[0],
                    width=size[1],
                )

            time_stamp = int(state_info["timestep"] * 100)
            actual_stamp_range = (
                min(actual_stamp_range[0], time_stamp),
                max(actual_stamp_range[1], time_stamp),
            )

            state = State(
                frame=time_stamp,
                x=state_info["position_x"],
                y=state_info["position_y"],
                heading=state_info["heading"],
                vx=state_info["velocity_x"],
                vy=state_info["velocity_y"],
            )

            participants[state_info["track_id"]].trajectory.add_state(state)

        return participants, actual_stamp_range

    @staticmethod
    def _boundary_geometries(segments) -> np.ndarray:
        """Build XY lines in left/right pairs, preserving each boundary's sample count."""
        boundaries = [
            boundary
            for segment in segments
            for boundary in (segment["left_lane_boundary"], segment["right_lane_boundary"])
        ]
        counts = np.fromiter(map(len, boundaries), dtype=np.intp)
        indices = np.repeat(np.arange(len(boundaries)), counts)

        def coordinates(axis):
            # Reject null coordinates as LineString does, before NumPy turns them into NaN.
            return np.fromiter(
                (float(point[axis]) for boundary in boundaries for point in boundary),
                dtype=float,
                count=len(indices),
            )

        # An empty boundary has no indices but must still occupy its original slot.
        lines = np.full(len(boundaries), LineString(), dtype=object)
        shapely.linestrings(coordinates("x"), coordinates("y"), indices=indices, out=lines)
        return lines

    def _parse_boundary(
        self, segment: dict, side: str, line_id: int, geometry: LineString
    ) -> RoadLine:
        type_, subtype, color = self._ROADLINE_TYPE_MAPPING[segment[f"{side}_lane_mark_type"]]
        # AV2 lists the stripe nearest this lane first. RoadLine reads left to right
        # along the direction of travel, so only the left boundary reverses the order.
        if side == "left":
            subtype = self._REVERSED_MARKINGS.get(subtype, subtype)
        return RoadLine(
            id_=f"{line_id:05d}", geometry=geometry, type_=type_, subtype=subtype, color=color
        )

    def _load_lanes(self, map_: Map, segments) -> None:
        geometries = self._boundary_geometries(segments)
        lane_ids = {segment["id"]: str(segment["id"]) for segment in segments}
        for index, segment in enumerate(segments):
            left_id = 2 * index
            right_id = left_id + 1
            left = self._parse_boundary(segment, "left", left_id, geometries[left_id])
            right = self._parse_boundary(segment, "right", right_id, geometries[right_id])
            lane = Lane(
                id_=lane_ids[segment["id"]],
                left_side=left.geometry,
                right_side=right.geometry,
                line_ids={"left": [left.id_], "right": [right.id_]},
                subtype=self._LANE_TYPE_MAPPING[segment["lane_type"]],
                location="urban",
                custom_tags={"is_intersection": segment["is_intersection"]},
            )
            for relation, references in (
                (LaneRelationship.PREDECESSOR, segment["predecessors"]),
                (LaneRelationship.SUCCESSOR, segment["successors"]),
                (LaneRelationship.LEFT_NEIGHBOR, [segment["left_neighbor_id"]]),
                (LaneRelationship.RIGHT_NEIGHBOR, [segment["right_neighbor_id"]]),
            ):
                related_ids = [lane_ids[ref] for ref in references if ref in lane_ids]
                lane.add_related_lane(related_ids, relation)

            map_.add_roadline(left)
            map_.add_roadline(right)
            map_.add_lane(lane)

    def parse_map(self, file: str, folder: str) -> Map:
        """Parse an Argoverse map, keeping only lane references within the local map.

        Left and right boundaries retain their original XY samples in travel order.
        Each lane receives two consecutive roadline IDs in input order.

        Args:
            file (str): The name of the map file. The file is expected to be a json file (.json).
            folder (str): The path to the folder containing the map data.

        Returns:
            map_ (Map): A map object.
        """
        map_data = orjson.loads((Path(folder) / file).read_bytes())
        map_ = Map(name="argoverse_" + file.split(".")[0])
        with map_.batch_load():
            for road_element in map_data.get("drivable_areas", {}).values():
                map_.add_area(
                    Area(
                        id_=str(road_element["id"]),
                        geometry=Polygon(
                            [[point["x"], point["y"]] for point in road_element["area_boundary"]]
                        ),
                        subtype="drivable_area",
                    )
                )

            self._load_lanes(map_, map_data.get("lane_segments", {}).values())

            for road_element in map_data.get("pedestrian_crossings", {}).values():
                edge1 = [[point["x"], point["y"]] for point in road_element["edge1"]]
                edge2 = [[point["x"], point["y"]] for point in road_element["edge2"]]

                polygon = Polygon(edge1 + edge2)
                if not polygon.is_simple:
                    polygon = Polygon(edge1 + list(reversed(edge2)))

                map_.add_area(
                    Area(id_=str(road_element["id"]), geometry=polygon, subtype="crosswalk")
                )

        return map_
