# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extract whole or clipped maps in source coordinates."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from math import isfinite

from shapely import STRtree
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from tactics2d.map.element import Map

from .clipping import boundary_ids, clip_area, clip_lane, clip_line, lane_shape
from .regulations import add_rules, lane_members, local_rule, restriction_members
from .topology import LANE_LISTS, RELATIONS, Movements, road_lane, separate_links


def _extra_geometry(element):
    tags = element.custom_tags or {}
    geometry = tags.get("geometry")
    if isinstance(geometry, BaseGeometry):
        yield geometry
    position = getattr(element, "position", None)
    if isinstance(position, (Point, list, tuple)):
        yield Point(position)
    shape = tags.get("shape")
    if shape is not None and len(shape) >= 3:
        yield Polygon(shape)
    if tags.get("x") not in (None, "") and tags.get("y") not in (None, ""):
        yield Point(float(tags["x"]), float(tags["y"]))


class MapIndex:
    """Build once per batch. Native Map indexes lanes, lines, nodes and areas."""

    def __init__(self, source):
        self.source = source
        groups = (source.lanes, source.areas, source.roadlines, source.nodes)
        self.order = {
            key: i
            for group in (*groups, source.regulations, source.junctions)
            for i, key in enumerate(group)
        }
        # Warm the native tree before starting workers. Some generators populate
        # element dictionaries directly, leaving features outside the tree.
        registered = source._element_geometries if source._ensure_spatial_index() else {}
        extras = []
        for group in groups:
            for key, item in group.items():
                if key not in registered:
                    shape = (
                        lane_shape(item)
                        if group is source.lanes
                        else source._get_element_geometry(item)
                    )
                    extras.append((key, shape))
        self.rules = defaultdict(set)
        self.junctions = defaultdict(set)
        for key, rule in source.regulations.items():
            for member in chain(rule.nodes, lane_members(rule), restriction_members(rule)):
                self.rules[member].add(key)
            extras.extend((key, geom) for geom in _extra_geometry(rule))
        if source.junctions:
            self._index_junctions(source, extras)
        self.extra_ids = [key for key, _ in extras]
        self.extra = STRtree([geom for _, geom in extras]) if extras else None

    def _index_junctions(self, source, extras):
        edges = defaultdict(list)
        for key, lane in source.lanes.items():
            tags = lane.custom_tags or {}
            if "sumo_edge_id" in tags:
                edges[tags["sumo_edge_id"]].append(key)
            road = road_lane(lane)
            if road:
                edges[road].append(key)
        for key, junction in source.junctions.items():
            extras.extend((key, geom) for geom in _extra_geometry(junction))
            self._associate(key, junction, edges)

    def _associate(self, key, junction, edges):
        tags = junction.custom_tags or {}
        for name in LANE_LISTS:
            for lane in tags.get(name, ()):
                self.junctions[lane].add(key)
        if "from_edge" in tags:
            for lane in edges[tags["from_edge"]]:
                self.junctions[lane].add(key)
        for a, _ in junction.lane_links:
            if junction.incoming_road is None:
                self.junctions[a].add(key)
            else:
                for lane in edges[str(junction.incoming_road), str(a)]:
                    self.junctions[lane].add(key)
        for child in junction.connections.values():
            self._associate(key, child, edges)

    def query(self, region):
        """Return candidate IDs for a polygon in map coordinates, including bounding-box hits."""
        xmin, ymin, xmax, ymax = region.bounds
        ids = set(self.source.query_bbox((xmin, xmax, ymin, ymax)))
        if self.extra is not None:
            ids.update(self.extra_ids[i] for i in self.extra.query(region, predicate="intersects"))
        return ids

    def ordered(self, group, ids):
        """Yield retained elements of a map dictionary in their original order."""
        for key in sorted(group.keys() & ids, key=self.order.__getitem__):
            yield key, group[key]


def check_region(region):
    """Require a non-empty polygonal region in map coordinates."""
    if (
        not isinstance(region, (Polygon, MultiPolygon))
        or region.is_empty
        or not region.is_valid
        or region.area <= 0
    ):
        raise ValueError("Expected a non-empty valid polygonal region in map coordinates")
    return region


def _overlaps(region, shape, *, include_touches=False):
    # A complete line on the boundary belongs to the region. A single contact
    # point is not enough to retain a lane or a clipped line.
    return region.intersects(shape) and (
        include_touches or not region.touches(shape) or region.covers(shape)
    )


@dataclass(frozen=True)
class MapFilter:
    """Select whole elements or clip simple contiguous lanes within buffer_m metres.

    topology_depth expands the selection by adjacent hops. Exact clipping requires
    depth zero. Removed relations are recorded separately from navigable links.
    """

    buffer_m: float = 0
    topology_depth: int = 0
    mode: str = "select"

    def extract(
        self,
        source: Map,
        region: Polygon | MultiPolygon | None,
        time_range: tuple[int, int] | None = None,
        *,
        index: MapIndex | None = None,
    ) -> tuple[Map, dict]:
        """Return a new map and external lane links in source coordinates.

        Args:
            source: Map to read without changing its features.
            region: A polygon in metres, or None to copy the entire map.
            time_range: Optional half-open interval of absolute milliseconds for signals.
            index: Optional MapIndex of the unchanged source for repeated queries.

        Returns:
            The independent map and excluded links grouped by lane ID and relation.

        Raises:
            ValueError: For an incompatible index, invalid mode or unsupported clip.
        """
        if index is not None and index.source is not source:
            raise ValueError("The index must belong to the source map")
        if self.mode not in {"select", "clip"} or self.buffer_m < 0 or not isfinite(self.buffer_m):
            raise ValueError("Invalid map mode or buffer")
        if not isinstance(self.topology_depth, int) or self.topology_depth < 0:
            raise ValueError("Invalid topology depth")
        if self.mode == "clip" and self.topology_depth:
            raise ValueError("Use select mode to expand beyond the clipping region")
        if time_range is not None:
            start, end = time_range
            if end < start:
                raise ValueError("Inverted signal time range")
            time_range = start, end
        if region is None:
            if self.buffer_m or self.mode == "clip":
                raise ValueError("Map clipping or buffering requires a region")
            rules = {key: local_rule(rule, time_range) for key, rule in source.regulations.items()}
            result = deepcopy(source, {id(source.regulations): rules})
            return result, separate_links(result, source)
        check_region(region)
        if self.buffer_m:
            region = region.buffer(self.buffer_m)
        return self._select(index or MapIndex(source), region, time_range)

    def _select(self, index, region, time_range):
        source = index.source
        clip = self.mode == "clip"
        candidates = index.query(region)
        lane_ids = {
            key
            for key in candidates & source.lanes.keys()
            if _overlaps(region, lane_shape(source.lanes[key]))
        }
        frontier = lane_ids
        for _ in range(self.topology_depth):
            frontier = {
                n
                for k in frontier
                for rel in RELATIONS
                for n in getattr(source.lanes[k], rel)
                if n in source.lanes and n not in lane_ids
            }
            if not frontier:
                break
            lane_ids.update(frontier)
        result = Map(source.name, source.scenario_type, source.country)
        cuts = set()
        nodes = {
            key
            for key in candidates & source.nodes.keys()
            if region.covers(source.nodes[key].location)
        }
        lines = {
            key
            for key in candidates & source.roadlines.keys()
            if _overlaps(region, source.roadlines[key].geometry, include_touches=not clip)
        }

        with result.batch_load():
            for _, original in index.ordered(source.lanes, lane_ids):
                lane = deepcopy(original)
                if clip:
                    clip_lane(lane, region, cuts)
                result.add_lane(lane)
                lines.update(boundary_ids(lane))
            for _, original in index.ordered(source.areas, candidates):
                if _overlaps(region, original.geometry):
                    area = deepcopy(original)
                    if clip:
                        clip_area(area, region)
                    result.add_area(area)
                    lines.update(boundary_ids(area))

            add_rules(index, result, candidates, lines, nodes, cuts, time_range, clip=clip)
            for key, original in index.ordered(source.roadlines, lines):
                line = deepcopy(original)
                if clip:
                    line.geometry = clip_line(line.geometry, region, key)
                result.add_roadline(line)
            for _, node in index.ordered(source.nodes, nodes):
                result.add_node(deepcopy(node))
            if source.junctions:
                movements = Movements(result.lanes, cuts)
                junctions = candidates & source.junctions.keys()
                for lane in lane_ids:
                    junctions.update(index.junctions.get(lane, ()))
                for key, junction in index.ordered(source.junctions, junctions):
                    local = movements.junction(junction, key in candidates)
                    if local is not None:
                        result.add_junction(local)
        return result, separate_links(result, source, cuts)
