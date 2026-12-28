# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lane implementation."""

import logging
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Optional, Tuple, Union

import numpy as np
import shapely
from shapely.geometry import LinearRing, LineString, Point


class LaneRelationship(IntEnum):
    PREDECESSOR = 1
    SUCCESSOR = 2
    LEFT_NEIGHBOR = 3
    RIGHT_NEIGHBOR = 4


@dataclass(frozen=True)
class LaneProjection:
    """Projection of a point onto a lane centerline."""

    s: float
    d: float
    point: Point
    heading: float
    distance: float


class Lane:
    """This class implements the map element *Lane*

    !!! quote "Reference"
        [Lanelet2's description of a lane](https://github.com/fzi-forschungszentrum-informatik/Lanelet2/blob/master/lanelet2_core/doc/LaneletPrimitives.md).

    Attributes:
        id_ (str): The unique identifier of the lane.
        left_side (LineString): The left side of the lane.
        right_side (LineString): The right side of the lane.
        line_ids (dict): The ids of the roadline components. The dictionary has two keys: `left` and `right`. Defaults to dict(left=[], right=[]).
        regulatory_ids (set): The ids of the regulations that apply to the lane. Defaults to set().
        type_ (str): The type of the lane. The default value is `"lanelet"`.
        subtype (str): The subtype of the lane. Defaults to None.
        color (Any): The color of the area. If not specified, the color will be assigned based on the rendering template later. Defaults to None.
        location (str): The location of the lane (urban, nonurban, etc.). Defaults to None.
        inferred_participants (list): he allowing type of traffic participants that can pass the area. If not specified, the area is not restricted to any type of traffic participants. Defaults to None.
        speed_limit (float): The speed limit in this area The unit is `m/s`. Defaults to None.
        speed_limit_mandatory (bool): Whether the speed limit is mandatory or not. Defaults to True.
        explicit_centerline (LineString): The supplied travel-oriented centerline, if any.
        custom_tags (dict): The custom tags of the lane. Defaults to None.
        predecessors (set): The ids of the available lanes before entering the current lane.
        successors (set): The ids of the available lanes after exiting the current lane.
        left_neighbors (set): The ids of the lanes that is adjacent to the left side of the current lane and in the same direction.
        right_neighbors (set): The ids of the lanes that is adjacent to the right side of the current lane and in the same direction.
        starts (list): The start points of the lane.
        ends (list): The end points of the lane.
        geometry (LinearRing): The geometry representation of the lane. This attribute will be automatically obtained during the initialization if there is no None in left_side and right_side.
        shape (list): The shape of the lane. This attribute is **read-only**.
    """

    __slots__ = (
        "id_",
        "left_side",
        "right_side",
        "line_ids",
        "regulatory_ids",
        "type_",
        "subtype",
        "color",
        "location",
        "inferred_participants",
        "speed_limit_mandatory",
        "custom_tags",
        "geometry",
        "speed_limit",
        "predecessors",
        "successors",
        "left_neighbors",
        "right_neighbors",
        "_explicit_centerline",
        "_centerline_cache",
    )

    _speed_units = ["km/h", "mi/h", "m/s", "mph"]
    # A lane may belong to multiple maps. They check this token before refreshing their indexes.
    _centerline_revision = object()

    def __init__(
        self,
        id_: str,
        left_side: LineString = None,
        right_side: LineString = None,
        geometry: LinearRing = None,
        line_ids: set = dict(left=[], right=[]),
        regulatory_ids: set = set(),
        type_: str = "lanelet",
        subtype: str = None,
        color: Any = None,
        location: str = None,
        inferred_participants: list = None,
        speed_limit: float = None,
        speed_limit_unit: str = "km/h",
        speed_limit_mandatory: bool = True,
        custom_tags: dict = None,
        *,
        centerline: Optional[LineString] = None,
    ):
        """Initialize an instance of this class.

        Args:
            id_ (str): The unique identifier of the lane.
            left_side (LineString, optional): The left side of the lane. Defaults to None.
            right_side (LineString, optional): The right side of the lane. Defaults to None.
            geometry (LinearRing, optional): The geometry of the lane. This parameter only takes effect when the `left_side` or `right_side` is None. Defaults to None.
            line_ids (set, optional): The ids of the lines that make up the lane.
            regulatory_ids (set, optional): The ids of the regulations that apply to the lane.
            type_ (str, optional): The type of the lane.
            subtype (str, optional): The subtype of the lane. Defaults to None.
            color (Any, optional): The color of the lane. If not specified, the color will be assigned based on the rendering template later. Defaults to None.
            location (str, optional): The location of the lane (urban, nonurban, etc.). Defaults to None.
            inferred_participants (list, optional): The allowing type of traffic participants that can pass the lane. If not specified, the lane is not restricted to any type of traffic participants. Defaults to None.
            speed_limit (float, optional): The speed limit in this lane. Defaults to None.
            speed_limit_unit (str, optional): The unit of speed limit in this lane. The valid units are `km/h`, `mi/h`, and `m/s`. Defaults to "km/h". The speed limit will be automatically converted to `m/s` when initializing the instance. If the unit is invalid, the speed limit will be set to None.
            speed_limit_mandatory (bool, optional): Whether the speed limit is mandatory or not.
            custom_tags (dict, optional): The custom tags of the lane. Legacy
                `centerline` coordinates are accepted at construction.
            centerline (LineString, optional): Explicit XY centerline in metres,
                ordered along the travel direction. Takes precedence over legacy coordinates.
        """
        self.id_ = id_
        self.left_side = left_side
        self.right_side = right_side
        self.line_ids = line_ids
        self.regulatory_ids = regulatory_ids
        self.type_ = type_
        self.subtype = subtype
        self.color = color
        self.location = location
        self.inferred_participants = inferred_participants
        self.speed_limit_mandatory = speed_limit_mandatory
        self.custom_tags = custom_tags
        self._centerline_cache = {}
        if centerline is not None:
            self.set_centerline(centerline)
        else:
            self._explicit_centerline = self._legacy_centerline()

        if left_side is not None and right_side is not None:
            left = np.asarray(left_side.coords)
            right = np.asarray(right_side.coords)
            self.geometry = LinearRing(np.concatenate((left, right[::-1])))
        else:
            self.geometry = geometry

        self._set_speed_limit_unit(speed_limit, speed_limit_unit)

        self.predecessors = set()
        self.successors = set()
        self.left_neighbors = set()
        self.right_neighbors = set()

    def _legacy_centerline(self) -> Optional[LineString]:
        """Import legacy coordinates without modifying caller-owned metadata."""
        if not self.custom_tags or "centerline" not in self.custom_tags:
            return None
        coords = np.asarray(self.custom_tags["centerline"], dtype=float)
        if coords.ndim == 2 and coords.shape[1] == 2 and len(coords) >= 2:
            return LineString(coords)
        return None

    def __setstate__(self, state):
        """Restore slotted lanes, discarding obsolete samples from older map files."""
        attributes, slots = state
        if attributes:
            self.__dict__.update(attributes)
        for key, value in slots.items():
            if key != "_centerline":
                setattr(self, key, value)
        if "_explicit_centerline" not in slots:
            self._explicit_centerline = self._legacy_centerline()
            self._centerline_cache = {}

    def _set_speed_limit_unit(self, speed_limit: float, speed_limit_unit: str):
        if speed_limit_unit not in self._speed_units:
            logging.warning(
                "Invalid speed limit unit %s. The legal units types are %s"
                % (speed_limit_unit, ", ".join(self._speed_units))
            )
            self.speed_limit = None

        if speed_limit is None:
            self.speed_limit = None
        elif speed_limit_unit == "m/s":
            self.speed_limit = speed_limit
        elif speed_limit_unit == "km/h":
            self.speed_limit = round(speed_limit / 3.6, 3)
        elif speed_limit_unit == "mi/h" or speed_limit_unit == "mph":
            self.speed_limit = round(speed_limit / 2.237, 3)

    @property
    def starts(self) -> list:
        return [self.left_side.coords[0], self.right_side.coords[0]]

    @property
    def ends(self) -> list:
        return [self.left_side.coords[-1], self.right_side.coords[-1]]

    @property
    def shape(self) -> list:
        return list(self.geometry.coords)

    @property
    def length(self) -> float:
        """Return the lane's longitudinal length in metres."""

        centerline = self.centerline()
        if centerline is not None:
            return float(centerline.length)
        if self.geometry is not None:
            return float(self.geometry.length) / 2.0
        return 0.0

    @property
    def explicit_centerline(self) -> Optional[LineString]:
        """Return the supplied centerline without inferring one from the boundaries."""
        return self._explicit_centerline

    def set_centerline(self, centerline: Optional[LineString]) -> None:
        """Replace the travel-oriented XY line in metres, or resume inference with None.

        Raises:
            TypeError: The supplied geometry is not a LineString.
            ValueError: The supplied line is empty or has elevation.
        """
        if centerline is not None:
            if not isinstance(centerline, LineString):
                raise TypeError("centerline must be a LineString or None")
            if centerline.is_empty or centerline.has_z:
                raise ValueError("centerline must be a nonempty XY LineString")
        if self.custom_tags is not None and "centerline" in self.custom_tags:
            self.custom_tags = self.custom_tags.copy()
            del self.custom_tags["centerline"]
        self._explicit_centerline = centerline
        self._centerline_cache.clear()
        # During construction the outline has not been assigned yet.
        if hasattr(self, "geometry") and self.geometry is None:
            Lane._centerline_revision = object()

    def centerline(self, sample_spacing_m: Optional[float] = 10.0) -> Optional[LineString]:
        """Return the travel-oriented centerline, or None without usable geometry.

        An explicit line retains its original samples at every spacing. Otherwise
        pair the two sides at equal fractions of their lengths and average their
        XY coordinates. The result is cached for each spacing and pair of sides.

        Args:
            sample_spacing_m: Maximum boundary sampling interval in metres.
                Use None for exactly ten samples.

        Raises:
            ValueError: The requested interval for boundary sampling is not positive.
        """
        if self._explicit_centerline is not None:
            return self._explicit_centerline

        left, right = self.left_side, self.right_side
        if left is None or right is None:
            return None

        # Shapely geometries are immutable. Replacing either side invalidates this sample.
        cached = self._centerline_cache.get(sample_spacing_m)
        if cached is not None and cached[0] is left and cached[1] is right:
            return cached[2]

        left_length, right_length = left.length, right.length
        if left_length <= 0.0 or right_length <= 0.0:
            return None

        sample_count = 10
        if sample_spacing_m is not None:
            if sample_spacing_m <= 0.0:
                raise ValueError("sample_spacing_m must be positive or None")
            length = max(left_length, right_length)
            sample_count = max(10, int(np.ceil(length / sample_spacing_m)) + 1)

        centerline = interpolate_centerline(left, right, sample_count)
        self._centerline_cache[sample_spacing_m] = (left, right, centerline)
        return centerline

    def get_width(self, samples: int = 5, default: Optional[float] = None) -> Optional[float]:
        """Estimate lane width by sampling distances between left and right boundaries."""

        if self.left_side is None or self.right_side is None:
            return default

        left = LineString(self.left_side)
        right = LineString(self.right_side)
        if left.length <= 0.0 or right.length <= 0.0:
            return default

        sample_count = max(2, int(samples))
        distances = []
        for ratio in np.linspace(0.0, 1.0, num=sample_count):
            left_point = left.interpolate(float(ratio), normalized=True)
            right_point = right.interpolate(float(ratio), normalized=True)
            distances.append(left_point.distance(right_point))
        return float(np.mean(distances)) if distances else default

    def project_point(self, point: Union[Point, Tuple[float, float]]) -> Optional[LaneProjection]:
        """Project a point onto the lane centerline.

        Returns:
            LaneProjection: ``s`` is the distance along the centerline, ``d`` is
            the signed lateral offset, and ``distance`` is ``abs(d)``.
        """

        centerline = self.centerline()
        if centerline is None or centerline.length <= 0.0:
            return None

        query = point if isinstance(point, Point) else Point(point)
        progress = float(centerline.project(query))
        projected = centerline.interpolate(progress)
        ahead = centerline.interpolate(min(progress + 0.5, centerline.length))
        behind = centerline.interpolate(max(progress - 0.5, 0.0))
        heading = float(np.arctan2(ahead.y - behind.y, ahead.x - behind.x))
        query_vec = np.array([query.x - projected.x, query.y - projected.y])
        normal = np.array([-np.sin(heading), np.cos(heading)])
        distance = float(query.distance(projected))
        sign = 1.0 if float(np.dot(normal, query_vec)) >= 0.0 else -1.0
        return LaneProjection(
            s=progress, d=sign * distance, point=projected, heading=heading, distance=distance
        )

    def is_related(self, id_: str) -> LaneRelationship:
        """Check if a given lane is related to the lane

        Args:
            id_ (str): The given lane's id.
        """
        if id_ in self.predecessors:
            return LaneRelationship.PREDECESSOR
        elif id_ in self.successors:
            return LaneRelationship.SUCCESSOR
        elif id_ in self.left_neighbors:
            return LaneRelationship.LEFT_NEIGHBOR
        elif id_ in self.right_neighbors:
            return LaneRelationship.RIGHT_NEIGHBOR

        return False

    def add_related_lane(self, id_: Union[str, int, list], relationship: LaneRelationship):
        """Add a related lane's id to the corresponding list

        Args:
            id_ (str | int | list): The related lane ID or a list of IDs.
            relationship (LaneRelationship): The relationship of the lanes. The possible values are 1/`PREDECESSOR`, 2/`SUCCESSOR`, 3/`LEFT_NEIGHBOR`, and 4/`RIGHT_NEIGHBOR`.
        """
        if id_ is None:
            return

        if isinstance(id_, (str, int)):
            if id_ == self.id_:
                logging.warning(f"Lane {self.id_} cannot be a related lane to itself.")
                return
            if relationship == LaneRelationship.PREDECESSOR or relationship == int(
                LaneRelationship.PREDECESSOR
            ):
                self.predecessors.add(id_)
            elif relationship == LaneRelationship.SUCCESSOR or relationship == int(
                LaneRelationship.SUCCESSOR
            ):
                self.successors.add(id_)
            elif relationship == LaneRelationship.LEFT_NEIGHBOR or relationship == int(
                LaneRelationship.LEFT_NEIGHBOR
            ):
                self.left_neighbors.add(id_)
            elif relationship == LaneRelationship.RIGHT_NEIGHBOR or relationship == int(
                LaneRelationship.RIGHT_NEIGHBOR
            ):
                self.right_neighbors.add(id_)

        elif isinstance(id_, list):
            if self.id_ in id_:
                id_ = [i for i in id_ if i != self.id_]
                logging.warning(f"Lane {self.id_} cannot be a related lane to itself.")

            if relationship == LaneRelationship.PREDECESSOR:
                self.predecessors.update(id_)
            elif relationship == LaneRelationship.SUCCESSOR:
                self.successors.update(id_)
            elif relationship == LaneRelationship.LEFT_NEIGHBOR:
                self.left_neighbors.update(id_)
            elif relationship == LaneRelationship.RIGHT_NEIGHBOR:
                self.right_neighbors.update(id_)


def interpolate_centerline(left: LineString, right: LineString, sample_count: int) -> LineString:
    """Average XY positions at equal fractions along two travel-oriented sides."""
    samples = np.linspace(0.0, 1.0, sample_count)
    points = shapely.line_interpolate_point([left, right], samples[:, None], normalized=True)
    xy = shapely.get_coordinates(points).reshape(sample_count, 2, 2)
    return LineString((xy[:, 0] + xy[:, 1]) * 0.5)


def link_lanes(predecessor: Lane, successor: Lane) -> None:
    """Register travel from the predecessor to the successor on both lanes."""
    predecessor.add_related_lane(successor.id_, LaneRelationship.SUCCESSOR)
    successor.add_related_lane(predecessor.id_, LaneRelationship.PREDECESSOR)
