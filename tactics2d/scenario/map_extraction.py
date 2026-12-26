# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extract independent local maps without inventing connections at crop boundaries."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from shapely.geometry import LinearRing, LineString, Point, Polygon

from tactics2d.map.element import Map

from .selection import check_region

RELATIONS = ("predecessors", "successors", "left_neighbors", "right_neighbors")
ELEMENTS = {
    "nodes": "node",
    "roadlines": "roadline",
    "lanes": "lane",
    "areas": "area",
    "junctions": "junction",
    "regulations": "regulatory",
}


def _lines(element):
    return {key for ids in element.line_ids.values() for key in ids}


def _shape(lane):
    return Polygon(lane.geometry) if isinstance(lane.geometry, LinearRing) else lane.geometry


def _clip_line(line, region, key):
    part = line.intersection(region)
    if not isinstance(part, LineString) or part.is_empty or part.length == 0:
        raise ValueError(f"Cannot clip {key!r} to one connected line. Enlarge ROI or use select")
    if line.project(Point(part.coords[0])) > line.project(Point(part.coords[-1])):
        part = part.reverse()
    return part


def _clip_lane(lane, region):
    if not _shape(lane).is_valid:
        raise ValueError(f"Cannot clip invalid outline on lane {lane.id_!r}")
    if region.covers(_shape(lane)):
        return
    if {"access_segments", "boundary_segments"}.intersection(lane.custom_tags or {}):
        raise ValueError(f"Cannot rebase segmented rules on lane {lane.id_!r}. Use select")
    if lane.left_side is None or lane.right_side is None:
        raise ValueError(f"Lane {lane.id_!r} has no paired sides for clipping")
    left = _clip_line(lane.left_side, region, lane.id_)
    right = _clip_line(lane.right_side, region, lane.id_)
    ring = LinearRing([*left.coords, *reversed(right.coords)])
    expected = _shape(lane).intersection(region)
    if (
        not Polygon(ring).is_valid
        or not isinstance(expected, Polygon)
        or Polygon(ring).symmetric_difference(expected).area > 1e-7
        or not region.buffer(1e-7).covers(Polygon(ring))
    ):
        raise ValueError(f"Ambiguous clipped outline for lane {lane.id_!r}")
    lane.geometry = ring
    lane.left_side = left
    lane.right_side = right
    center = lane.explicit_centerline
    lane.set_centerline(_clip_line(center, region, lane.id_) if center is not None else None)


def _endpoints(lanes, cuts):
    # Keep OpenDRIVE road-local IDs separate from native, globally unique lane IDs.
    endpoints = set()
    for key, lane in lanes.items():
        tags = lane.custom_tags or {}
        for end in ("start", "end"):
            if (key, end) in cuts:
                continue
            endpoints.add((None, key, end))
            if "xodr_road_id" in tags and "xodr_lane_id" in tags:
                endpoints.add((str(tags["xodr_road_id"]), str(tags["xodr_lane_id"]), end))
    return endpoints


def _has_link(connection, pair, endpoints):
    a, b = pair
    if connection.incoming_road is None:
        return (None, a, "end") in endpoints and (None, b, "start") in endpoints
    return (str(connection.incoming_road), str(a), "end") in endpoints and (
        str(connection.connecting_road),
        str(b),
        "start",
    ) in endpoints


def _junction(source, endpoints, region):
    local = deepcopy(source)
    local.lane_links = [pair for pair in source.lane_links if _has_link(source, pair, endpoints)]
    local.connections = {}
    for key, connection in source.connections.items():
        child = _junction(connection, endpoints, region)
        if child is not None:
            local.connections[key] = child
    tags = source.custom_tags or {}
    if "x" in tags and "y" in tags and region.covers(Point(float(tags["x"]), float(tags["y"]))):
        return local
    return local if local.connections or local.lane_links else None


def _separate_links(result, cuts=()):
    external = {}
    retained = result.lanes.keys()
    for key, lane in result.lanes.items():
        for rel in RELATIONS:
            values = getattr(lane, rel)
            removed = values - retained
            if rel in ("predecessors", "successors"):
                a, b = ("start", "end") if rel == "predecessors" else ("end", "start")
                removed.update(i for i in values if (key, a) in cuts or (i, b) in cuts)
            if removed:
                external.setdefault(key, {})[rel] = removed
            setattr(lane, rel, values - removed)
    return external


def _time_filter(map_, interval):
    if interval is None:
        return
    for rule in map_.regulations.values():
        tags = rule.custom_tags or {}
        if "states" in tags:
            tags["states"] = [
                s for s in tags["states"] if interval[0] <= s["time_ms"] < interval[1]
            ]


@dataclass(frozen=True)
class MapFilter:
    """Select whole elements or clip simple contiguous lanes within buffer_m metres.

    topology_depth expands the selection by adjacent hops. Exact clipping requires
    depth zero. Removed relations are recorded separately from navigable links.
    """

    buffer_m: float = 0
    topology_depth: int = 0
    mode: str = "select"

    def extract(self, source, region, time_range=None):
        """Return a new Map and external links for a half-open millisecond window.

        Raises ValueError for unsupported split geometries or inconsistent references.
        """
        if self.mode not in {"select", "clip"} or self.buffer_m < 0 or not isfinite(self.buffer_m):
            raise ValueError("Invalid map mode or buffer")
        if not isinstance(self.topology_depth, int) or self.topology_depth < 0:
            raise ValueError("Invalid topology depth")
        if self.mode == "clip" and self.topology_depth:
            raise ValueError("Use select mode to expand beyond the clipping region")
        if region is None:
            if self.buffer_m or self.mode == "clip":
                raise ValueError("Map clipping or buffering requires a region")
            result = deepcopy(source)
            _time_filter(result, time_range)
            return result, _separate_links(result)
        region = check_region(region)
        if self.buffer_m:
            region = region.buffer(self.buffer_m)
        lane_ids = {
            k
            for k, lane in source.lanes.items()
            if lane.geometry is not None
            and region.intersects(_shape(lane))
            and not region.touches(_shape(lane))
        }
        for _ in range(self.topology_depth):
            neighbors = {
                n for k in lane_ids for rel in RELATIONS for n in getattr(source.lanes[k], rel)
            }
            lane_ids.update(neighbors.intersection(source.lanes))
        result = Map(source.name, source.scenario_type, source.country)
        lines = set()
        rules = set()
        nodes = set()
        cuts = set()
        with result.batch_load():
            for key, original in source.lanes.items():
                if key not in lane_ids:
                    continue
                lane = deepcopy(original)
                if self.mode == "clip":
                    _clip_lane(lane, region)
                    for index, end in ((0, "start"), (-1, "end")):
                        if any(
                            getattr(original, side).coords[index]
                            != getattr(lane, side).coords[index]
                            for side in ("left_side", "right_side")
                            if getattr(lane, side) is not None
                        ):
                            cuts.add((key, end))
                result.add_lane(lane)
                lines.update(_lines(lane))
                rules.update(lane.regulatory_ids)
            for key, original in source.areas.items():
                if not region.intersects(original.geometry) or region.touches(original.geometry):
                    continue
                area = deepcopy(original)
                if self.mode == "clip" and not region.covers(area.geometry):
                    part = region.intersection(area.geometry)
                    if not isinstance(part, Polygon) or _lines(area):
                        raise ValueError(
                            f"Cannot safely clip area {key!r} with split or referenced edges"
                        )
                    area.geometry = part
                result.add_area(area)
                lines.update(_lines(area))
                rules.update(area.regulatory_ids)
            for key, original in source.regulations.items():
                tags = original.custom_tags or {}
                associated = (
                    set(tags.get("lane_ids", [])) | set(original.ways) | set(original.relations)
                )
                associated.add(tags.get("lane_id"))
                if key not in rules and not associated.intersection(result.ids):
                    continue
                rule = deepcopy(original)
                if rule.custom_tags:
                    if "lane_ids" in tags:
                        rule.custom_tags["lane_ids"] = [
                            i for i in tags["lane_ids"] if i in lane_ids
                        ]
                    if "lane_id" in tags and tags["lane_id"] not in lane_ids:
                        rule.custom_tags.pop("lane_id")
                nodes.update(rule.nodes)
                lines.update(source.roadlines.keys() & rule.ways.keys())
                for attr in ("ways", "relations"):
                    members = getattr(rule, attr)
                    setattr(
                        rule,
                        attr,
                        {i: v for i, v in members.items() if i in result.ids or i in lines},
                    )
                result.add_regulatory(rule)
            for key, original in source.roadlines.items():
                if key not in lines and not region.intersects(original.geometry):
                    continue
                line = deepcopy(original)
                if self.mode == "clip":
                    if key not in lines and region.touches(line.geometry):
                        continue
                    line.geometry = _clip_line(line.geometry, region, key)
                result.add_roadline(line)
            for key, node in source.nodes.items():
                if key in nodes or region.covers(node.location):
                    result.add_node(deepcopy(node))
            endpoints = _endpoints(result.lanes, cuts)
            for junction in source.junctions.values():
                local = _junction(junction, endpoints, region)
                if local is not None:
                    result.add_junction(local)
        _time_filter(result, time_range)
        return result, _separate_links(result, cuts)


def validate_map(map_, interval):
    """Check references and travel-oriented connections without repairing source data."""
    warnings = []
    for element in [*map_.lanes.values(), *map_.areas.values()]:
        missing = (_lines(element) - map_.roadlines.keys()) | (
            set(element.regulatory_ids) - map_.regulations.keys()
        )
        if missing:
            raise ValueError(f"Element {element.id_!r} references missing map IDs {missing}")
        if element.geometry is None or element.geometry.is_empty:
            raise ValueError(f"Missing geometry on element {element.id_!r}")
        if not _shape(element).is_valid:
            center = getattr(element, "explicit_centerline", None)
            if center is not None and center.is_valid and not center.is_empty:
                warnings.append(
                    f"Invalid outline on lane {element.id_!r}, source geometry retained"
                )
                continue
            raise ValueError(f"Invalid geometry on element {element.id_!r}")
    for key, lane in map_.lanes.items():
        for relation, inverse in zip(
            RELATIONS, ("successors", "predecessors", "right_neighbors", "left_neighbors")
        ):
            for peer in getattr(lane, relation):
                if peer not in map_.lanes:
                    raise ValueError(f"Lane {key!r} references missing lane {peer!r}")
                # Opposite travel directions can put a shared divider on the same side.
                if relation in ("left_neighbors", "right_neighbors") and key in getattr(
                    map_.lanes[peer], relation
                ):
                    continue
                if key not in getattr(map_.lanes[peer], inverse):
                    warnings.append(f"Asymmetric {relation} from {key!r} to {peer!r}")
    for key, rule in map_.regulations.items():
        tags = rule.custom_tags or {}
        missing = (set(rule.nodes) - map_.nodes.keys()) | (
            (set(rule.ways) | set(rule.relations)) - map_.ids.keys()
        )
        lane_refs = set(tags.get("lane_ids", []))
        if "lane_id" in tags:
            lane_refs.add(tags["lane_id"])
        missing.update(lane_refs - map_.lanes.keys())
        if missing:
            raise ValueError(f"Rule {key!r} references missing map IDs {missing}")
        times = [entry["time_ms"] for entry in tags.get("states", [])]
        if any(not interval[0] <= t < interval[1] for t in times):
            raise ValueError(f"Out-of-window state in rule {key!r}")
    endpoints = _endpoints(map_.lanes, ())
    pending = list(map_.junctions.values())
    while pending:
        junction = pending.pop()
        pending.extend(junction.connections.values())
        for pair in junction.lane_links:
            if not _has_link(junction, pair, endpoints):
                raise ValueError(f"Unresolved lane link {pair!r} in junction {junction.id_!r}")
    return warnings
