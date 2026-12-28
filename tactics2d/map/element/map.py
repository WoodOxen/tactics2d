# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Map implementation."""

import enum
import warnings
from collections import defaultdict
from contextlib import contextmanager
from itertools import product
from math import isnan
from typing import Collection, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import shapely

try:
    from shapely.strtree import STRtree

    HAS_STRTREE = True
except ImportError:
    HAS_STRTREE = False
    STRtree = None

from shapely.geometry import Point

from .area import Area
from .junction import Junction
from .lane import Lane
from .node import Node
from .regulatory import Regulatory
from .roadline import RoadLine


class MapElement(enum.Enum):
    NODE = enum.auto()
    LANE = enum.auto()
    AREA = enum.auto()
    ROADLINE = enum.auto()
    REGULATORY = enum.auto()
    JUNCTION = enum.auto()
    CUSTOM = enum.auto()


class Map:
    """Store road elements by ID and query their geometry.

    Attributes:
        name (str): The name of the map. Defaults to None.
        scenario_type (str): The scenario type of the map. Defaults to None.
        country (str): The country that the map is located in. Defaults to None.
        ids (dict): Element types keyed by ID. Different element types cannot share an ID.
        nodes (dict): Nodes registered with [add_node][tactics2d.map.element.Map.add_node].
        lanes (dict): Lanes registered with [add_lane][tactics2d.map.element.Map.add_lane].
        areas (dict): Areas registered with [add_area][tactics2d.map.element.Map.add_area].
        roadlines (dict): Road lines registered with [add_roadline][tactics2d.map.element.Map.add_roadline].
        regulations (dict): Regulations registered with [add_regulatory][tactics2d.map.element.Map.add_regulatory].
        boundary (tuple): The boundary of the map expressed in the form of (min_x, max_x, min_y, max_y). This attribute is **read-only**.
    """

    # Defaults for older serialized maps without these transient attributes.
    _pending_elements = None
    _unindexed_lane_ids = None
    _centerline_revision = None

    def __init__(self, name: str = None, scenario_type: str = None, country: str = None):
        """Initialize the attributes in the class.

        Args:
            name (str, optional): The name of the map. Defaults to None.
            scenario_type (str, optional): The scenario type of the map. Defaults to None.
            country (str, optional): The country that the map is located in. Defaults to None.
        """
        self.name = name
        self.scenario_type = scenario_type
        self.country = country

        self.ids = dict()
        self.nodes = dict()
        self.lanes = dict()
        self.areas = dict()
        self.junctions = dict()
        self.roadlines = dict()
        self.regulations = dict()
        self.customs = dict()

        # Spatial indexing for fast queries
        self._spatial_index = None
        self._spatial_index_dirty = True
        self._element_geometries = {}  # element_id -> geometry
        self._spatial_ids = []

        self._boundary = None
        # For incremental boundary updates
        self._min_x = None
        self._max_x = None
        self._min_y = None
        self._max_y = None

    @contextmanager
    def batch_load(self):
        """Batch spatial updates while adding elements to this map.

        Element lookups and ID checks remain immediate. Reading the boundary or
        querying the map flushes pending updates, as does leaving the outermost
        block. Elements added before an exception remain in the map.
        """
        if self._pending_elements is not None:
            yield self
            return

        self._pending_elements = {}
        try:
            yield self
        finally:
            try:
                self._flush_batch()
            finally:
                self._pending_elements = None

    def _register_element(self, element):
        self._boundary = None
        if self._pending_elements is not None:
            if isinstance(element, Node) or self._get_element_geometry(element) is not None:
                self._pending_elements[element.id_] = element
                return
            # An element losing its geometry also loses its position in the index.
            self._pending_elements.pop(element.id_, None)
        self._add_element_to_spatial_index(element.id_, element)
        self._update_boundary_with_element(element)

    def _flush_batch(self):
        if not self._pending_elements:
            return

        # A replacement invalidates the previous extent, which may shrink.
        recompute = self._min_x is None and bool(self._element_geometries)
        coords = [
            (node.x, node.y) for node in self._pending_elements.values() if isinstance(node, Node)
        ]
        points = shapely.points(coords) if coords else ()
        node_points = iter(points)
        geometries = []
        for key, element in self._pending_elements.items():
            if isinstance(element, Node):
                self._element_geometries[key] = next(node_points)
            else:
                geometry = self._get_element_geometry(element)
                if geometry is None:
                    # The centerline may have been cleared before the batch was flushed.
                    self._element_geometries.pop(key, None)
                    continue
                self._element_geometries[key] = geometry
                geometries.append(geometry)

        self._spatial_index_dirty = True
        self._pending_elements.clear()

        if recompute:
            geometries = list(self._element_geometries.values())
        elif coords:
            self._extend_boundary(*shapely.total_bounds(points))
        if geometries:
            self._extend_boundary(*shapely.total_bounds(geometries))

    def _sync_spatial_data(self):
        """Check for changed centerlines once after edits, including edits to shared lanes."""
        self._flush_batch()
        revision = Lane._centerline_revision
        if self._centerline_revision is revision:
            return
        for key, lane in self.lanes.items():
            if (
                lane.geometry is None
                and self._element_geometries.get(key) is not lane.explicit_centerline
            ):
                self._add_element_to_spatial_index(key, lane)
                self._unindexed_lane_ids = None
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
        self._centerline_revision = revision

    @property
    def boundary(self):
        self._sync_spatial_data()
        if self._boundary is not None:
            return self._boundary

        if self._min_x is None:
            # Some generators populate element dictionaries without building an index.
            if self.nodes:
                xs = [node.x for node in self.nodes.values()]
                ys = [node.y for node in self.nodes.values()]
                self._extend_boundary(min(xs), min(ys), max(xs), max(ys))
            geometries = [
                self._get_element_geometry(element)
                for group in (self.lanes, self.areas, self.roadlines)
                for element in group.values()
            ]
            if geometries:
                self._extend_boundary(*shapely.total_bounds(geometries))

        if self._min_x is None:
            self._boundary = (0.0, 0.0, 0.0, 0.0)
        else:
            self._boundary = (
                np.floor(self._min_x),
                np.ceil(self._max_x),
                np.floor(self._min_y),
                np.ceil(self._max_y),
            )
        return self._boundary

    def _get_element_geometry(self, element):
        """Get geometry object for spatial indexing."""
        if isinstance(element, Node):
            return Point(element.x, element.y)
        if isinstance(element, Lane) and element.geometry is None:
            return element.explicit_centerline
        return getattr(element, "geometry", None)

    def _update_boundary_with_element(self, element):
        """Extend the cached map bounds using one element's XY extent."""
        if self._min_x is None and len(self._element_geometries) > 1:
            # Replacement invalidated the old extent. Leave it unset until
            # boundary can recompute it from all remaining elements.
            return

        if isinstance(element, Node):
            xmin = xmax = element.x
            ymin = ymax = element.y
        else:
            geometry = self._get_element_geometry(element)
            if geometry is None:
                return
            xmin, ymin, xmax, ymax = geometry.bounds
        self._extend_boundary(xmin, ymin, xmax, ymax)

    def _extend_boundary(self, xmin, ymin, xmax, ymax):
        if isnan(xmin):  # Shapely returns four NaNs for an empty geometry.
            return
        if self._min_x is None:
            self._min_x, self._max_x = xmin, xmax
            self._min_y, self._max_y = ymin, ymax
        else:
            self._min_x = min(self._min_x, xmin)
            self._max_x = max(self._max_x, xmax)
            self._min_y = min(self._min_y, ymin)
            self._max_y = max(self._max_y, ymax)

    def _add_element_to_spatial_index(self, element_id, element):
        """Add or update element geometry in spatial index data."""
        geometry = self._get_element_geometry(element)
        if geometry is not None:
            self._element_geometries[element_id] = geometry
            self._spatial_index_dirty = True
        elif element_id in self._element_geometries:
            # Remove element if it no longer has geometry
            del self._element_geometries[element_id]
            self._spatial_index_dirty = True

    def _ensure_spatial_index(self) -> bool:
        """Flush pending changes and report whether an index is available."""
        self._sync_spatial_data()
        if not HAS_STRTREE:
            return False
        if self._spatial_index_dirty:
            # STRtree returns positions, so IDs stay distinct even for shared geometries.
            self._spatial_ids = list(self._element_geometries)
            self._spatial_index = (
                STRtree(list(self._element_geometries.values())) if self._spatial_ids else None
            )
            self._spatial_index_dirty = False
        return self._spatial_index is not None

    def query_point(self, point, buffer=1.0):
        """Find spatial index candidates around a point.

        Args:
            point (tuple[float, float] | Point): Map coordinates `(x, y)` in metres.
            buffer (float): Buffer radius in metres.

        Returns:
            element_ids (list[str | int]): IDs whose bounds intersect the buffer's bounding box.
        """
        if not self._ensure_spatial_index():
            return []
        if not isinstance(point, Point):
            point = Point(point)
        indices = self._spatial_index.query(point.buffer(buffer))
        return [self._spatial_ids[i] for i in indices]

    def query_bbox(self, bbox):
        """Find spatial index candidates in a bounding box.

        Args:
            bbox (tuple[float, float, float, float]): `(min_x, max_x, min_y, max_y)` in metres.

        Returns:
            element_ids (list[str | int]): IDs whose bounds intersect the query box.
        """
        if not self._ensure_spatial_index():
            return []
        query_box = shapely.box(bbox[0], bbox[2], bbox[1], bbox[3])
        return [self._spatial_ids[i] for i in self._spatial_index.query(query_box)]

    def extract(
        self,
        region: Optional[Union[shapely.Polygon, shapely.MultiPolygon]] = None,
        *,
        mode: str = "select",
        topology_depth: int = 0,
        buffer_m: float = 0,
        time_range: Optional[Tuple[int, int]] = None,
    ) -> tuple["Map", dict]:
        """Return an independent map and the lane links excluded by extraction.

        Args:
            region: A polygon in map coordinates, or None for a full copy.
            mode: "select" retains whole features, "clip" cuts simple geometries.
            topology_depth: Number of additional lane hops in selection mode.
            buffer_m: Outward expansion of the polygon in metres.
            time_range: Optional half-open interval of absolute milliseconds for signals.

        Returns:
            The independent map and excluded links grouped by lane ID and relation.

        Raises:
            ValueError: If the region, mode or clipped geometry is unsupported.
        """
        from tactics2d.map.extraction import MapFilter

        return MapFilter(buffer_m=buffer_m, topology_depth=topology_depth, mode=mode).extract(
            self, region, time_range
        )

    def _nearby_lane_ids(self, point, radius):
        """Include lanes with a centerline but no polygon in pose matching."""
        if not HAS_STRTREE:
            return list(self.lanes)
        nearby = [key for key in self.query_point(point, buffer=radius) if key in self.lanes]
        if self._unindexed_lane_ids is None:
            self._unindexed_lane_ids = [
                key for key in self.lanes if key not in self._element_geometries
            ]
        nearby.extend(self._unindexed_lane_ids)
        return nearby

    def find_nearest_lane(
        self,
        point: Sequence[float],
        candidate_lane_ids: Optional[Iterable[Union[str, int]]] = None,
        search_radius: float = 20.0,
        *,
        strict_radius: bool = False,
    ) -> Optional[Union[str, int]]:
        """Return the lane nearest to a world position.

        By default, `search_radius` in metres only narrows the initial spatial
        search when candidates are omitted. Set `strict_radius` to return None
        if the nearest lane exceeds that distance, even with explicit candidates.
        """

        query = Point(point[0], point[1])
        lane_ids = (
            candidate_lane_ids
            if candidate_lane_ids is not None
            else self._nearby_lane_ids(query, search_radius) or self.lanes
        )
        best_id = None
        best_distance = np.inf
        for lane_id in lane_ids:
            lane = self.lanes.get(lane_id)
            if lane is None:
                continue
            centerline = lane.centerline()
            geometry = centerline if centerline is not None else lane.geometry
            if geometry is None:
                continue
            distance = geometry.distance(query)
            if distance < best_distance:
                best_id, best_distance = lane_id, distance
        if strict_radius and best_distance > search_radius:
            return None
        return best_id

    def find_lane_at_pose(
        self,
        x: float,
        y: float,
        heading: float,
        radius: float = 8.0,
        heading_tolerance_deg: float = 60.0,
        *,
        candidate_lane_ids: Optional[Collection[Union[str, int]]] = None,
    ) -> Optional[Tuple[object, float]]:
        """Return the closest candidate agreeing with the pose, and its local s in metres."""

        tolerance = np.radians(heading_tolerance_deg)
        best = None
        best_distance = radius
        # Keep dictionary order for deterministic tie-breaking.
        candidate_ids = set(self._nearby_lane_ids((x, y), radius)) if HAS_STRTREE else None
        for lane_id, lane in self.lanes.items():
            if candidate_ids is not None and lane_id not in candidate_ids:
                continue
            if candidate_lane_ids is not None and lane_id not in candidate_lane_ids:
                continue
            projection = lane.project_point((x, y))
            if projection is None or projection.distance > best_distance:
                continue
            heading_error = np.arctan2(
                np.sin(heading - projection.heading), np.cos(heading - projection.heading)
            )
            if abs(heading_error) > tolerance:
                continue
            best_distance = projection.distance
            best = (lane_id, projection.s)
        return best

    def match_lane(
        self,
        x: float,
        y: float,
        heading: float,
        radius: float = 4.0,
        heading_weight: float = 2.0,
        preferred_lane_ids: Iterable[str] = (),
        off_route_penalty: float = 0.0,
        *,
        candidate_lane_ids: Optional[Collection[Union[str, int]]] = None,
    ) -> Optional[Union[str, int]]:
        """Score eligible lanes by distance, heading, and optional route preference.

        When supplied, `candidate_lane_ids` limits both spatial matches and
        nearby connected lanes, including those on the preferred route.
        """

        if not self.lanes:
            return None
        nearby = self._nearby_lane_ids((x, y), radius)
        if not nearby:
            nearest = self.find_nearest_lane((x, y), candidate_lane_ids, search_radius=radius)
            nearby = [] if nearest is None else [nearest]
        candidate_ids = set(nearby)
        for lane_id in tuple(nearby):
            lane = self.lanes.get(lane_id)
            if lane is not None:
                candidate_ids.update(
                    {
                        *lane.left_neighbors,
                        *lane.right_neighbors,
                        *lane.predecessors,
                        *lane.successors,
                    }
                )
        if candidate_lane_ids is not None:
            candidate_ids.intersection_update(candidate_lane_ids)
        preferred = set(preferred_lane_ids)
        best_id = None
        best_score = np.inf
        query = Point(x, y)
        for lane_id in candidate_ids:
            lane = self.lanes.get(lane_id)
            if lane is None:
                continue
            projection = lane.project_point(query)
            if projection is None:
                if lane.geometry is None:
                    continue
                distance = float(lane.geometry.distance(query))
                heading_error = 0.0
            else:
                distance = float(projection.distance)
                heading_error = abs(
                    np.arctan2(
                        np.sin(heading - projection.heading), np.cos(heading - projection.heading)
                    )
                )
            if distance > radius:
                continue
            score = distance + heading_weight * heading_error
            if preferred and lane_id not in preferred:
                score += off_route_penalty
            if score < best_score:
                best_id, best_score = lane_id, score
        return best_id

    def add_node(self, node: Node):
        """This function adds a node to the map.

        Args:
            node (Node): The node to be added to the map.

        Raises:
            KeyError: If the id of the node is used by any other road element.
        """
        if node.id_ in self.ids:
            if node.id_ in self.nodes:
                warnings.warn(f"Node {node.id_} already exists! Replaced the node with new data.")
                # Reset boundary on replacement since old coordinates may affect min/max
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
            else:
                raise KeyError(f"The id of Node {node.id_} is used by the other road element.")
        self.nodes[node.id_] = node
        self.ids[node.id_] = MapElement.NODE
        self._register_element(node)

    def add_roadline(self, roadline: RoadLine):
        """This function adds a roadline to the map.

        Args:
            roadline (RoadLine): The roadline to be added to the map.

        Raises:
            KeyError: If the id of the roadline is used by any other road element.
        """
        if roadline.id_ in self.ids:
            if roadline.id_ in self.roadlines:
                warnings.warn(
                    f"Roadline {roadline.id_} already exists! Replaced the roadline with new data."
                )
                # Reset boundary on replacement since old coordinates may affect min/max
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
            else:
                raise KeyError(
                    f"The id of Roadline {roadline.id_} is used by the other road element."
                )

        self.roadlines[roadline.id_] = roadline
        self.ids[roadline.id_] = MapElement.ROADLINE
        self._register_element(roadline)

    def add_junction(self, junction: Junction):
        """This function adds a junction to the map.

        Args:
            junction (Junction): The junction to be added to the map.
        """
        if junction.id_ in self.ids:
            if junction.id_ in self.junctions:
                warnings.warn(
                    f"Junction {junction.id_} already exists! Replaced the junction with new data."
                )
                # Reset boundary on replacement since old coordinates may affect min/max
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
            else:
                raise KeyError(
                    f"The id of Junction {junction.id_} is used by the other road element."
                )

        self.junctions[junction.id_] = junction
        self.ids[junction.id_] = MapElement.JUNCTION
        self._register_element(junction)

    def add_lane(self, lane: Lane):
        """This function adds a lane to the map.

        Args:
            lane (Lane): The lane to be added to the map.

        Raises:
            KeyError: If the id of the lane is used by any other road element.
        """
        if lane.id_ in self.ids:
            if lane.id_ in self.lanes:
                warnings.warn(f"Lane {lane.id_} already exists! Replacing the lane with new data.")
                # Reset boundary on replacement since old coordinates may affect min/max
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
            else:
                raise KeyError(f"The id of Lane {lane.id_} is used by the other road element.")

        self._unindexed_lane_ids = None
        self.lanes[lane.id_] = lane
        self.ids[lane.id_] = MapElement.LANE
        self._register_element(lane)

    def build_lane_topology(self) -> None:
        """Add reciprocal lane connections from travel-oriented boundaries in place.

        A successor starts at both ordered endpoints of its predecessor. Neighbors
        share a complete boundary in the same direction, even if sampled differently.
        Matches are exact and confined to the same `layer` and `level` in
        `Lane.custom_tags` (default zero). Lanes with invalid outlines or
        missing or zero-length boundaries are skipped. Lanes with an explicit
        network connection table are excluded from geometry-based inference.

        Existing relations are preserved. Call this after adding lanes to a map.
        Adjacency describes geometry and does not grant permission to change lanes.
        """
        starts = defaultdict(list)
        ends = defaultdict(list)
        left_sides = defaultdict(list)
        right_sides = defaultdict(list)

        lanes = [
            lane
            for lane in self.lanes.values()
            if lane.left_side is not None
            and lane.right_side is not None
            and not (lane.custom_tags or {}).get("explicit_topology")
        ]
        if not lanes:
            return
        sides = np.asarray([(lane.left_side, lane.right_side) for lane in lanes], dtype=object)
        valid = shapely.is_valid([lane.geometry for lane in lanes])
        valid &= (shapely.length(sides) > 0).all(axis=1)
        # Extract only the two endpoints per side, including elevation when present.
        endpoints = shapely.get_point(sides[valid, :, None], [0, -1])
        dimensions = shapely.get_coordinate_dimension(endpoints).reshape(-1, 4).tolist()
        coordinates = shapely.get_coordinates(endpoints, include_z=True).reshape(-1, 4, 3).tolist()
        for index, points, dims in zip(np.flatnonzero(valid), coordinates, dimensions):
            lane = lanes[index]
            tags = lane.custom_tags or {}
            level = (str(tags.get("layer", 0)), str(tags.get("level", 0)))
            left_start, left_end, right_start, right_end = (
                tuple(point[:dim]) for point, dim in zip(points, dims)
            )

            # A tapered tip is a single point, not a shared lane cross section.
            if left_start != right_start:
                starts[level, left_start, right_start].append(lane)
            if left_end != right_end:
                ends[level, left_end, right_end].append(lane)
            left_sides[level, left_start, left_end].append(lane)
            right_sides[level, right_start, right_end].append(lane)

        for key in ends.keys() & starts.keys():
            for lane, successor in product(ends[key], starts[key]):
                if lane is not successor:
                    lane.successors.add(successor.id_)
                    successor.predecessors.add(lane.id_)

        # Ordered endpoints establish direction. Equal endpoints alone can
        # also occur on distinct curves through an intersection.
        for key in right_sides.keys() & left_sides.keys():
            for lane, neighbor in product(right_sides[key], left_sides[key]):
                if lane is not neighbor and lane.right_side.equals(neighbor.left_side):
                    lane.right_neighbors.add(neighbor.id_)
                    neighbor.left_neighbors.add(lane.id_)

    def add_area(self, area: Area):
        """This function adds an area to the map.

        Args:
            area (Area): The area to be added to the map.

        Raises:
            KeyError: If the id of the area is used by any other road element.
        """
        if area.id_ in self.ids:
            if area.id_ in self.areas:
                warnings.warn(f"Area {area.id_} already exists! Replacing the area with new data.")
                # Reset boundary on replacement since old coordinates may affect min/max
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
            else:
                raise KeyError(f"The id of Area {area.id_} is used by the other road element.")

        self.areas[area.id_] = area
        self.ids[area.id_] = MapElement.AREA
        self._register_element(area)

    def add_regulatory(self, regulatory: Regulatory):
        """This function adds a traffic regulation to the map.

        Args:
            regulatory (Regulatory): The regulatory to be added to the map.

        Raises:
            KeyError: If the id of the regulatory is used by any other road element.
        """
        if regulatory.id_ in self.ids:
            if regulatory.id_ in self.regulations:
                warnings.warn(
                    f"Regulatory {regulatory.id_} already exists! Replacing the regulatory with new data."
                )
                # Reset boundary on replacement since old coordinates may affect min/max
                self._boundary = None
                self._min_x = self._max_x = self._min_y = self._max_y = None
            else:
                raise KeyError(
                    f"The id of Regulatory {regulatory.id_} is used by the other road element."
                )

        self.regulations[regulatory.id_] = regulatory
        self.ids[regulatory.id_] = MapElement.REGULATORY
        self._register_element(regulatory)

    def set_boundary(self, boundary: tuple):
        """This function sets the boundary of the map.

        Args:
            boundary (tuple): The boundary of the map expressed in the form of (min_x, max_x, min_y, max_y).
        """
        self._sync_spatial_data()
        self._boundary = boundary
        # Update min/max values from boundary
        if boundary is not None:
            self._min_x = boundary[0]
            self._max_x = boundary[1]
            self._min_y = boundary[2]
            self._max_y = boundary[3]

    def get_by_id(self, id_: str):
        """This function returns the road element with the given id.

        Args:
            id_ (str): The id of the road element.
        """
        if id_ not in self.ids:
            warnings.warn(f"Cannot find element with id {id_}.")
            return None

        if self.ids[id_] == MapElement.NODE:
            return self.nodes[id_]
        elif self.ids[id_] == MapElement.LANE:
            return self.lanes[id_]
        elif self.ids[id_] == MapElement.AREA:
            return self.areas[id_]
        elif self.ids[id_] == MapElement.ROADLINE:
            return self.roadlines[id_]
        elif self.ids[id_] == MapElement.REGULATORY:
            return self.regulations[id_]
        elif self.ids[id_] == MapElement.JUNCTION:
            return self.junctions[id_]
        elif self.ids[id_] == MapElement.CUSTOM:
            return self.customs[id_]

    def get_speed_limit(self, lane_id: str, default=None):
        """Return the speed limit of a lane.

        Args:
            lane_id (str): Lane identifier.
            default (float, optional): Fallback if the lane or its speed limit is missing.

        Returns:
            speed_limit (Optional[float]): Speed limit in m/s or the supplied fallback.
        """

        lane = self.lanes.get(lane_id)
        if lane is None or lane.speed_limit is None:
            return default
        return lane.speed_limit

    def reset(self):
        """This function resets the map by clearing all the road elements."""
        self.ids.clear()
        self.nodes.clear()
        self.lanes.clear()
        self._unindexed_lane_ids = None
        self.areas.clear()
        self.junctions.clear()
        self.roadlines.clear()
        self.regulations.clear()
        self.customs.clear()
        # Clear spatial indexing data
        if self._pending_elements is not None:
            self._pending_elements.clear()
        self._element_geometries.clear()
        self._spatial_ids.clear()
        self._spatial_index = None
        self._spatial_index_dirty = True
        self._boundary = None
        self._min_x = self._max_x = self._min_y = self._max_y = None
