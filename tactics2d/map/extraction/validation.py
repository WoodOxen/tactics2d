# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate map references, geometry and movements."""

from itertools import chain

from tactics2d.map.element import Lane

from .clipping import boundary_ids, lane_shape
from .regulations import restriction_members
from .topology import RELATIONS, Movements


def validate_map(map_, interval=None):
    """Check map references, travel-oriented links and optional half-open signal times (ms).

    Return recoverable geometry and topology diagnostics. Raise ValueError on
    broken references, unsafe geometry or signals outside the requested interval.
    """
    warnings = []
    for element in chain(map_.lanes.values(), map_.areas.values()):
        missing = {i for i in boundary_ids(element) if i not in map_.roadlines}
        missing.update(i for i in element.regulatory_ids if i not in map_.regulations)
        if missing:
            raise ValueError(f"Element {element.id_!r} references missing map IDs {missing}")
        missing_lines = (element.custom_tags or {}).get("missing_line_ids")
        if missing_lines:
            warnings.append(
                f"Lane {element.id_!r} uses recovered boundaries for missing source lines {missing_lines}"
            )
        shape = lane_shape(element) if isinstance(element, Lane) else element.geometry
        if shape is None or shape.is_empty:
            raise ValueError(f"Missing geometry on element {element.id_!r}")
        if not shape.is_valid:
            center = getattr(element, "explicit_centerline", None)
            if center is not None and center.is_valid and not center.is_empty:
                warnings.append(
                    f"Invalid outline on lane {element.id_!r}, source geometry retained"
                )
                continue
            raise ValueError(f"Invalid geometry on element {element.id_!r}")
    _validate_relations(map_, warnings)
    _validate_rules(map_, interval)
    _validate_junctions(map_, warnings)
    return warnings


def _validate_relations(map_, warnings):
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


def _missing_rule_relations(map_, rule):
    """Distinguish absent references from lane roles bound to another element kind."""
    if rule.type_ == "regulatory_element" and rule.subtype == "right_of_way":
        for member, role in rule.relations.items():
            if (
                role in ("yield", "right_of_way")
                and member in map_.ids
                and member not in map_.lanes
            ):
                raise ValueError(f"Rule {rule.id_!r} assigns {role} to non-lane {member!r}")
    return rule.relations.keys() - map_.ids.keys()


def _validate_rules(map_, interval):
    for key, rule in map_.regulations.items():
        tags = rule.custom_tags or {}
        missing = _missing_rule_relations(map_, rule)
        missing.update(i for i in chain(rule.ways, restriction_members(rule)) if i not in map_.ids)
        missing.update(i for i in rule.nodes if i not in map_.nodes)
        missing.update(i for i in tags.get("traffic_light_ids", ()) if i not in map_.regulations)
        lane_refs = chain(tags.get("lane_ids", ()), tags.get("lane_connector_ids", ()))
        missing.update(i for i in lane_refs if i not in map_.lanes)
        if "lane_id" in tags and tags["lane_id"] not in map_.lanes:
            missing.add(tags["lane_id"])
        if missing:
            raise ValueError(f"Rule {key!r} references missing map IDs {missing}")
        if interval is not None and any(
            not interval[0] <= entry["time_ms"] < interval[1] for entry in tags.get("states", ())
        ):
            raise ValueError(f"Out-of-window state in rule {key!r}")


def _validate_junctions(map_, warnings):
    if not map_.junctions:
        return
    movements = Movements(map_.lanes)
    pending = list(map_.junctions.values())
    while pending:
        junction = pending.pop()
        pending.extend(junction.connections.values())
        tags = junction.custom_tags or {}
        if tags.get("unresolved_lane_links"):
            warnings.append(
                f"OpenDRIVE junction {tags.get('xodr_junction_id', junction.id_)!r} excluded unresolved "
                f"lane links (road, lane, road, lane, contact): {tags['unresolved_lane_links']}"
            )
        if "from_edge" in tags and not movements.has_sumo(tags):
            # Full NetXML maps retain the source records for U-turns whose
            # high-curvature internal lanes the parser intentionally omits.
            via = tags.get("via")
            if not (tags.get("dir") == "T" and via and via not in movements.via):
                raise ValueError(
                    f"Unresolved SUMO connection {junction.id_!r} from {tags['from_edge']!r} "
                    f"to {tags.get('to_edge')!r} via {via!r}"
                )
        for pair in junction.lane_links:
            if not movements.has_link(junction, pair):
                raise ValueError(f"Unresolved lane link {pair!r} in junction {junction.id_!r}")
