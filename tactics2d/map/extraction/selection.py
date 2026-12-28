# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extract whole or clipped maps in source coordinates."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from shapely.geometry import MultiPolygon, Polygon

from tactics2d.map.element import Map

from .clipping import boundary_ids, clip_line, lane_shape, local_area, local_lane
from .index import MapIndex
from .regulations import add_rules, local_rule
from .topology import RELATIONS, Movements, separate_links

ELEMENTS = {
    "nodes": "node",
    "roadlines": "roadline",
    "lanes": "lane",
    "areas": "area",
    "junctions": "junction",
    "regulations": "regulatory",
}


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


def _overlaps(region, shape):
    # A complete line on the boundary belongs to the region. A single contact
    # point is not enough to retain a lane or a clipped line.
    return region.intersects(shape) and (not region.touches(shape) or region.covers(shape))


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
        region = check_region(region)
        if self.buffer_m:
            region = region.buffer(self.buffer_m)
        return self._select(index or MapIndex(source), region, time_range)

    def _select(self, index, region, time_range):
        source = index.source
        candidates = index.query(region)
        lane_ids = {
            k
            for k, lane in index.ordered(source.lanes, candidates)
            if _overlaps(region, lane_shape(lane))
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
        lines = set()
        rules = set()
        nodes = set()
        cuts = set()
        with result.batch_load():
            for key, original in index.ordered(source.lanes, lane_ids):
                lane = local_lane(original, region, self.mode == "clip", cuts)
                result.add_lane(lane)
                lines.update(boundary_ids(lane))
                rules.update(lane.regulatory_ids)
            for key, original in index.ordered(source.areas, candidates):
                if not _overlaps(region, original.geometry):
                    continue
                area = local_area(original, region, self.mode == "clip")
                result.add_area(area)
                lines.update(boundary_ids(area))
                rules.update(area.regulatory_ids)
            for key in candidates & source.roadlines.keys():
                geometry = source.roadlines[key].geometry
                if self.mode == "select" and region.intersects(geometry):
                    lines.add(key)
                elif self.mode == "clip" and _overlaps(region, geometry):
                    lines.add(key)
            nodes.update(
                key
                for key in candidates & source.nodes.keys()
                if region.covers(source.nodes[key].location)
            )
            add_rules(
                index,
                result,
                candidates,
                rules,
                lines,
                nodes,
                cuts,
                time_range,
                clip=self.mode == "clip",
            )
            for key, original in index.ordered(source.roadlines, lines):
                line = deepcopy(original)
                if self.mode == "clip":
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
