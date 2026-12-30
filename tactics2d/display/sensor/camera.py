# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Camera implementation."""

import time
from numbers import Integral
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from shapely.geometry import Point, Polygon

from tactics2d.map.element import Area, Junction, Lane, Map, RoadLine
from tactics2d.map.element.map import HAS_STRTREE
from tactics2d.participant.element import Cyclist, Other, Pedestrian, Vehicle

from .sensor_base import SensorBase


class BEVCamera(SensorBase):
    """This class defines the render paradigm of a BEV camera.

    Attributes:
        id_ (int): The unique identifier of the sensor. This attribute is read-only once the instance is initialized.
        map_ (Map): The map that the sensor is attached to. This attribute is read-only once the instance is initialized.
        perception_range (Union[float, Tuple[float]]): The distance from the sensor to its maximum detection range in (left, right, front, back). When this value is undefined, the sensor is assumed to detect the whole map. Defaults to None.
        position (Point): The position of the sensor in the global 2D coordinate system.
        bind_id (Any): The unique identifier of object that the sensor is bound to. This attribute is read-only and can only be set using the bind_with method.
        is_bound (bool): Whether the sensor is bound to an object. This attribute is read-only once the instance is initialized.
    """

    def __init__(self, id_: int, map_: Map, perception_range: Union[float, Tuple[float]] = None):
        """Initialize the BEV camera.

        Args:
            id_ (int): The unique identifier of the camera.
            map_ (Map): The map that the camera is attached to.
            perception_range (Union[float, Tuple[float]], optional): The distance from the camera to its maximum detection range in (left, right, front, back). When this value is undefined, the sensor is assumed to detect the whole map. This can be a single float value or a tuple of four values representing the perception range in each direction (left, right, front, back). Defaults to None.
        """
        super().__init__(id_, map_, perception_range)
        self._participant_ids = {}

    def _participant_element_id(self, source_id: Any) -> int:
        """Allocate camera-local IDs that leave half steps free for heading arrows."""
        # Above 2**52 an IEEE 754 double no longer distinguishes id + 0.5 from an integer.
        if isinstance(source_id, Integral) and 0 <= source_id < 2**52:
            return int(source_id)
        return self._participant_ids.setdefault(source_id, -len(self._participant_ids) - 1)

    def _in_perception_range(self, geometry: Any) -> bool:
        """Check if geometry is within sensor's perception range.

        Args:
            geometry: Shapely geometry object to check.

        Returns:
            True if geometry is within perception range or sensor has no position, False otherwise.
        """
        if self._position is None:
            return True

        return geometry.distance(self._position) <= self.max_perception_distance * 1.5

    def _is_pavement_junction(self, junction: Junction) -> bool:
        """Return whether a junction is a generated road-surface fill polygon."""
        return junction.custom_tags.get("type") == "road"

    def _get_type(self, element: Any) -> str:
        """Get the type string for a map or participant element.

        Args:
            element: Map element or participant element.

        Returns:
            String type identifier for the element.
        """
        if isinstance(element, Junction):
            return element.custom_tags.get("type") or "junction"
        if hasattr(element, "subtype") and element.subtype:
            return element.subtype
        elif isinstance(element, Other):
            return "other" if not element.type_ or element.type_ == "unknown" else element.type_
        elif hasattr(element, "type_") and element.type_:
            return element.type_
        elif isinstance(element, Area):
            return "area"
        elif isinstance(element, Lane):
            return "lane"
        elif isinstance(element, RoadLine):
            return "roadline"
        elif isinstance(element, Vehicle):
            return "vehicle"
        elif isinstance(element, Cyclist):
            return "cyclist"
        elif isinstance(element, Pedestrian):
            return "pedestrian"

        return "default"

    @staticmethod
    def _map_element_id(kind: str, source_id: Any, suffix: Optional[int] = None) -> str:
        """Build a renderer-local ID without constraining source map IDs."""
        # Source maps can contain both 7 and "7". Put the type in the kind
        # field so that even a string ID containing colons remains unambiguous.
        if isinstance(source_id, Integral):
            kind += "-int"
        parts = ("map", kind, str(source_id))
        if suffix is not None:
            parts += (str(suffix),)
        return ":".join(parts)

    def _make_junction_element(
        self, junction: Junction
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Convert a Junction into a renderer element."""
        shape_pts = junction.custom_tags.get("shape", [])
        if len(shape_pts) < 3:
            return None, None

        try:
            junction_polygon = Polygon(shape_pts)
        except Exception:
            return None, None

        if not self._in_perception_range(junction_polygon):
            return None, None

        if self._is_pavement_junction(junction):
            buffered_polygon = junction_polygon.buffer(0.05)
            if buffered_polygon.is_empty or buffered_polygon.geom_type != "Polygon":
                buffered_polygon = junction_polygon

            element_color = "road"
            element_type: str | float = 3.1
            element_geometry = list(buffered_polygon.exterior.coords)
        else:
            element_color = self._get_type(junction)
            element_type = element_color
            element_geometry = list(junction_polygon.exterior.coords)

        element_id = self._map_element_id("junction", junction.id_)

        return (
            {
                "id": element_id,
                "shape": "polygon",
                "geometry": element_geometry,
                "color": element_color,
                "type": element_type,
                "line_width": 0,
            },
            element_id,
        )

    def _get_map_elements(self, prev_road_id_set: Set[str]) -> Tuple[Dict, Set[str]]:
        """Get map elements within perception range for rendering.

        Render order is areas, lanes, junctions, then roadlines.
        Ordinary junctions stay below lanes through their z-order.
        Pavement-fill junctions use type 3.1 and are inserted after lanes to cover lane end-cap seams.
        """
        road_id_list = []
        road_element_list = []
        white = "white"

        # Broad-phase: when a position is set and the map has a spatial index,
        # restrict the per-element distance filter to candidates near the camera.
        candidate_ids = None
        if self._position is not None and HAS_STRTREE and self._map._element_geometries:
            candidate_ids = set(
                self._map.query_point(self._position, buffer=self.max_perception_distance * 1.5)
            )

        for area in self._map.areas.values():
            if area.geometry is None:
                continue
            if candidate_ids is not None and area.id_ not in candidate_ids:
                continue
            if not self._in_perception_range(area.geometry):
                continue

            interiors = list(area.geometry.interiors)
            area_id = self._map_element_id("area", area.id_)

            road_element_list.append(
                {
                    "id": area_id,
                    "shape": "polygon",
                    "geometry": list(area.geometry.exterior.coords),
                    "color": area.color,
                    "type": self._get_type(area),
                    "line_width": 0,
                }
            )
            road_id_list.append(area_id)

            for i, interior in enumerate(interiors):
                hole_id = self._map_element_id("area-hole", area.id_, i)

                road_element_list.append(
                    {
                        "id": hole_id,
                        "shape": "polygon",
                        "geometry": list(interior.coords),
                        "color": white,
                        "type": "hole",
                        "line_width": 0,
                    }
                )
                road_id_list.append(hole_id)

        for lane in self._map.lanes.values():
            if lane.geometry is None:
                continue
            if candidate_ids is not None and lane.id_ not in candidate_ids:
                continue
            if not self._in_perception_range(lane.geometry):
                continue

            lane_id = self._map_element_id("lane", lane.id_)

            road_element_list.append(
                {
                    "id": lane_id,
                    "shape": "polygon",
                    "geometry": list(lane.geometry.coords),
                    "color": lane.color,
                    "type": self._get_type(lane),
                    "line_width": 0,
                }
            )
            road_id_list.append(lane_id)

        for junction in self._map.junctions.values():
            junction_element, junction_id = self._make_junction_element(junction)

            if junction_element is None or junction_id is None:
                continue

            road_element_list.append(junction_element)
            road_id_list.append(junction_id)

        for roadline in self._map.roadlines.values():
            if roadline.geometry is None:
                continue
            if candidate_ids is not None and roadline.id_ not in candidate_ids:
                continue
            if roadline.type_ == "virtual" or not self._in_perception_range(roadline.geometry):
                continue

            line_width = 1
            if roadline.type_ in ["line_thin", "curbstone"]:
                line_width = 0.5
            elif roadline.type_ and "thick" in roadline.type_:
                line_width = 2

            line_color = roadline.color or self._get_type(roadline)
            roadline_id = self._map_element_id("roadline", roadline.id_)

            road_element_list.append(
                {
                    "id": roadline_id,
                    "shape": "line",
                    "geometry": list(roadline.geometry.coords),
                    "color": line_color,
                    "type": self._get_type(roadline),
                    "line_style": roadline.subtype if roadline.subtype is not None else "solid",
                    "line_width": line_width,
                }
            )
            road_id_list.append(roadline_id)

        road_id_set = set(road_id_list)
        road_id_to_create = road_id_set - prev_road_id_set
        road_id_to_remove = prev_road_id_set - road_id_set

        road_element_to_create = []
        for road_element in road_element_list:
            if road_element["id"] in road_id_to_create:
                road_element_to_create.append(road_element)

        map_data = {
            "road_id_to_remove": list(road_id_to_remove),
            "road_elements": road_element_to_create,
        }

        return map_data, road_id_set

    def _get_participants(
        self,
        frame: Optional[int],
        participants: Dict,
        participant_ids: List,
        prev_participant_id_set: Set,
    ) -> Tuple[Dict, Set]:
        """Get participant elements within perception range for rendering.

        Args:
            frame: Timestamp in milliseconds, or None for each participant's current state.
            participants: Dictionary of all participants.
            participant_ids: List of participant IDs to consider.
            prev_participant_id_set: Set of participant IDs from previous frame.

        Returns:
            Tuple of participant_data and participant_id_set.
        """
        participant_id_list = []
        participant_list = []
        black = "black"

        for participant_id in participant_ids:
            participant = participants[participant_id]
            if not participant.is_active(frame):
                continue

            if isinstance(participant, Vehicle) and participant.geometry is None:
                # Pose-only tracks (for example a sensor platform) have no footprint.
                # Render a local proxy so the dataset and collision geometry stay unchanged.
                participant = Vehicle(
                    participant.id_,
                    type_=participant.type_,
                    trajectory=participant.trajectory,
                    color=participant.color,
                    length=4.5 if participant.length is None else participant.length,
                    width=1.9 if participant.width is None else participant.width,
                )
            participant_geometry = participant.get_pose(frame)

            if isinstance(participant, Pedestrian):
                participant_radius = participant_geometry[1]
                participant_radius = participant_radius if participant_radius > 0 else 0
                participant_geometry = Point(participant_geometry[0])

            if not self._in_perception_range(participant_geometry):
                continue

            id_ = self._participant_element_id(participant.id_)
            if isinstance(participant, Vehicle) or isinstance(participant, Cyclist):
                points = np.array(participant.geometry.coords)
                triangle = [
                    ((points[0] + points[1]) / 2).tolist(),
                    ((points[1] + points[2]) / 2).tolist(),
                    ((points[3] + points[0]) / 2).tolist(),
                ]
                state = participant.trajectory.get_state(frame)
                position = list(state.location)
                heading = state.heading

                participant_list.append(
                    {
                        "id": id_,
                        "shape": "polygon",
                        "geometry": points.tolist(),
                        "position": position,
                        "rotation": heading,
                        "color": participant.color,
                        "type": self._get_type(participant),
                        "line_width": 1,
                    }
                )
                participant_id_list.append(id_)

                participant_list.append(
                    {
                        "id": id_ + 0.5,
                        "shape": "polygon",
                        "geometry": triangle,
                        "position": position,
                        "rotation": heading,
                        "color": black,
                        "type": "heading_arrow",
                        "line_width": 0,
                    }
                )
                participant_id_list.append(id_ + 0.5)

            elif isinstance(participant, Pedestrian):
                participant_list.append(
                    {
                        "id": id_,
                        "shape": "circle",
                        "position": [float(participant_geometry.x), float(participant_geometry.y)],
                        "radius": float(participant_radius),
                        "color": participant.color,
                        "type": self._get_type(participant),
                        "line_width": 1,
                    }
                )
                participant_id_list.append(id_)

            elif isinstance(participant, Other):
                if isinstance(participant_geometry, Point):
                    participant_list.append(
                        {
                            "id": id_,
                            "shape": "circle",
                            "position": [
                                float(participant_geometry.x),
                                float(participant_geometry.y),
                            ],
                            "radius": 0.5,
                            "color": participant.color,
                            "type": self._get_type(participant),
                            "line_width": 1,
                        }
                    )
                else:
                    state = participant.get_state(frame)
                    participant_list.append(
                        {
                            "id": id_,
                            "shape": "polygon",
                            "geometry": np.array(participant.geometry.coords).tolist(),
                            "position": list(state.location),
                            "rotation": state.heading,
                            "color": participant.color,
                            "type": self._get_type(participant),
                            "line_width": 1,
                        }
                    )
                participant_id_list.append(id_)

        participant_id_set = set(participant_id_list)
        participant_id_to_create = participant_id_set - prev_participant_id_set
        participant_id_to_remove = prev_participant_id_set - participant_id_set

        participant_data = {
            "participant_id_to_create": list(participant_id_to_create),
            "participant_id_to_remove": list(participant_id_to_remove),
            "participants": participant_list,
        }

        return participant_data, participant_id_set

    def update(
        self,
        frame: Optional[int],
        participants: Dict,
        participant_ids: List,
        prev_road_id_set: Set = None,
        prev_participant_id_set: Set = None,
        position: Point = None,
        heading: float = None,
    ) -> Tuple[Dict, Set, Set]:
        """Update the camera and return geometry data.

        Show exact observations and obstacles within their static lifetime (ms).
        Pass `None` to use current states. Empty trajectories are skipped. The camera
        assigns stable negative rendering IDs to string tokens, negative IDs and
        integers too large for the fractional heading-arrow ID. Source IDs are unchanged.
        For vehicles missing a length or width, the display substitutes 4.5 m or
        1.9 m respectively without changing the source measurements.
        """
        self._set_position_heading(position, heading)

        participant_ids, prev_road_id_set, prev_participant_id_set = self._setup_update_parameters(
            participant_ids, prev_road_id_set, prev_participant_id_set
        )

        map_data, road_id_set = self._get_map_elements(prev_road_id_set)
        participant_data, participant_id_set = self._get_participants(
            frame, participants, participant_ids, prev_participant_id_set
        )

        geometry_data = {
            "frame": frame,
            "map_data": map_data,
            "participant_data": participant_data,
            "metadata": {
                "timestamp": time.time(),
                "perception_range": self._perception_range,
                "sensor_type": "camera",
                "sensor_id": self.id_,
                "sensor_position": self._position,
                "sensor_yaw": self._heading,
            },
        }

        return geometry_data, road_id_set, participant_id_set
