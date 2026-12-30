# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Recover unambiguous Lanelet2 outlines and preserve unresolved right-of-way rules."""

import warnings
from copy import deepcopy
from itertools import chain

import shapely
from shapely import LinearRing, LineString, Polygon

from .element import Area, Map


def _side(vertices, source):
    # GEOS intersection points can be a few ulps off the source segment.
    # Use the tolerance only for membership, never to move a vertex.
    selected = vertices[shapely.distance(source, vertices) <= 1e-9]
    if len(selected) < 2:
        return None
    order = shapely.line_locate_point(source, selected).argsort()
    return LineString(shapely.get_coordinates(selected[order]))


def _repair_lane(road, lane, outline, namespace):
    if lane.left_side is None or lane.right_side is None:
        raise ValueError(f"Missing paired boundaries for lane {lane.id_!r}")

    repaired = shapely.make_valid(outline)
    # A crossing at an end cap can isolate a second surface on just one side.
    # Only the component supported by both sides can carry the original topology.
    candidates = []
    extras = []
    for part in shapely.get_parts(repaired):
        if not isinstance(part, Polygon):
            if part.area:
                raise ValueError(f"Cannot recover every surface of lane {lane.id_!r}")
            continue
        vertices = shapely.points(part.exterior.coords[:-1])
        left = _side(vertices, lane.left_side)
        right = _side(vertices, lane.right_side)
        if left is None or right is None:
            extras.append(part)
            continue
        # Tactics2D rebuilds this ring from the sides when decoding a .tactics file.
        ring = LinearRing([*left.coords, *reversed(right.coords)])
        if not ring.is_simple or not Polygon(ring).equals(part):
            raise ValueError(f"Cannot reconstruct paired boundaries for lane {lane.id_!r}")
        candidates.append((left, right, ring))
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous paired boundaries for lane {lane.id_!r}")

    area_ids = []
    for index, part in enumerate(sorted(extras, key=lambda p: p.bounds)):
        key = f"{namespace}:lane:{lane.id_}:part:{index}"
        if key in road.ids:
            raise ValueError(f"Duplicate derived map ID {key!r}")
        road.add_area(
            Area(
                key, part, subtype=lane.subtype or "road", custom_tags={"source_lane_id": lane.id_}
            )
        )
        area_ids.append(key)

    change = dict(
        lane_id=lane.id_,
        original_ring=list(outline.exterior.coords),
        left_count=len(lane.left_side.coords),
        right_count=len(lane.right_side.coords),
        reason=shapely.is_valid_reason(outline),
        method="make_valid",
        surface_area_m2=repaired.area,
        area_ids=area_ids,
        extra_area_m2=sum(p.area for p in extras),
    )
    lane.left_side, lane.right_side, lane.geometry = candidates[0]
    # Re-register the replacement so even a previously indexed map queries the new ring.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Lane .* already exists! Replacing the lane")
        road.add_lane(lane)
    return change


def _unresolved_rules(road):
    """Only isolate wholly orphaned right-of-way records with intact reference lines."""
    from .extraction.validation import _missing_rule_relations

    referenced = {
        i for x in chain(road.lanes.values(), road.areas.values()) for i in x.regulatory_ids
    }
    for rule in road.regulations.values():
        referenced.update(rule.relations)
        referenced.update(rule.ways)
        referenced.update((rule.custom_tags or {}).get("traffic_light_ids", ()))
    for key, rule in road.regulations.items():
        missing = _missing_rule_relations(road, rule)
        if not missing:
            continue
        tags = rule.custom_tags or {}
        if (
            rule.type_ != "regulatory_element"
            or rule.subtype != "right_of_way"
            or missing != rule.relations.keys()
            or set(rule.relations.values()) != {"yield", "right_of_way"}
            or key in referenced
            or rule.nodes
            or set(rule.ways.values()) != {"ref_line"}
            or not rule.ways.keys() <= road.roadlines.keys()
            or tags.keys() & {"lane_id", "lane_ids", "lane_connector_ids", "unresolved_relations"}
        ):
            raise ValueError(f"Rule {key!r} has unresolved map relations {missing}")
        yield key


def repair_lanelet_map(road: Map, *, namespace: str = "lanelet") -> tuple[Map, list[dict]]:
    """Return a map for export and a record of repaired boundaries in local metres.

    Only the unique component supported by both oriented boundaries can keep
    a lane's ID and topology. Extra surfaces become areas. Wholly unreferenced
    right-of-way rules with only missing lane members retain those roles in
    ``custom_tags["unresolved_relations"]``, without inferring priority.

    Args:
        road: A Lanelet2 map with planar coordinates in metres.
        namespace: Prefix of generated area IDs, such as ``lanelet:lane:3:part:0``.

    Returns:
        map_: The original map if unchanged, otherwise a repaired copy.
        repairs: Lane repair records with original coordinates, generated area
            IDs and areas in square metres.

    Raises:
        ValueError: A lane cannot be recovered unambiguously, a derived ID
            collides, or references to a missing relation cannot be isolated.
    """
    invalid = {
        key: outline
        for key, lane in road.lanes.items()
        if lane.geometry is not None and not (outline := Polygon(lane.geometry)).is_valid
    }
    orphans = list(_unresolved_rules(road))
    if not invalid and not orphans:
        return road, []
    result = deepcopy(road)
    boundary = result.boundary
    changes = [
        _repair_lane(result, result.lanes[k], outline, namespace) for k, outline in invalid.items()
    ]
    if changes:
        # Replacing a lane invalidates Tactics2D's cached (possibly explicit) extent.
        result.set_boundary(boundary)
    for key in orphans:
        rule = result.regulations[key]
        rule.custom_tags = {**(rule.custom_tags or {}), "unresolved_relations": rule.relations}
        rule.relations = {}
    return result, changes
