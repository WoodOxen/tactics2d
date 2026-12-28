# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve OpenDRIVE lane links in travel direction."""

from __future__ import annotations

from collections.abc import Iterable
from xml.etree.ElementTree import Element

from tactics2d.map.element import Junction, Lane
from tactics2d.map.element.lane import link_lanes

# Road, lane section, signed lane ID, travel along increasing road s.
_LaneKey = tuple[str, int, int, bool]


def _connect(index, source, source_end, target, target_end) -> bool:
    """Connect only a departure from one lane to an entrance on the other."""
    # Predecessor and successor are defined in road coordinates. A reference
    # link can carry either travel direction, or both on a two-way lane.
    connected = False
    for first, last in (
        ((*source, source_end), (*target, not target_end)),
        ((*target, target_end), (*source, not source_end)),
    ):
        if first in index and last in index:
            link_lanes(index[first], index[last])
            connected = True
    return connected


def _lane_index(lanes: Iterable[Lane]) -> dict[_LaneKey, Lane]:
    index = {}
    for lane in lanes:
        tags = lane.custom_tags
        key = (
            tags["xodr_road_id"],
            tags["xodr_section_index"],
            tags["xodr_lane_id"],
            tags["xodr_forward"],
        )
        index[key] = lane
    return index


def link_road_lanes(road: Element, lanes: list[Lane]) -> None:
    """Link adjacent lanes and sections within one road."""
    road_id = road.get("id", "")
    index = _lane_index(lanes)
    for (_, section, number, forward), lane in index.items():
        # Signed numbers increase to the reference line's left. Lane zero
        # represents the center marking, not a strip of pavement.
        adjacent = 1 if number == -1 else number + 1
        other = index.get((road_id, section, adjacent, forward))
        if other is not None:
            left, right = (other, lane) if forward else (lane, other)
            left.right_neighbors.add(right.id_)
            right.left_neighbors.add(left.id_)

    sections = road.findall("lanes/laneSection")
    for i, section in enumerate(sections):
        for relation, adjacent in (("predecessor", i - 1), ("successor", i + 1)):
            if 0 <= adjacent < len(sections):
                _link_sections(
                    index, section, relation, (road_id, i), (road_id, adjacent), adjacent < i
                )


def _link_sections(index, section, relation, source, target, target_end):
    """Resolve all links at one boundary, including merges and splits."""
    for lane in section.iter("lane"):
        for link in lane.findall(f"link/{relation}"):
            _connect(
                index,
                (*source, int(lane.attrib["id"])),
                relation == "successor",
                (*target, int(link.attrib["id"])),
                target_end,
            )


def _link_turn(index, sections, ends, connection, pair) -> bool:
    """Resolve the junction contact at the declared lane sections in both directions."""
    source_id, target_id = connection.incoming_road, connection.connecting_road
    if not sections.get(source_id) or not sections.get(target_id):
        return False
    target_end = connection.contact_point == "end"
    j = len(sections[target_id]) - 1 if target_end else 0
    target = target_id, j, int(pair[1])
    connected = False
    # With no road-level junction link, only the incoming lane's exit can
    # supply the missing contact point.
    for source_end in ends or (False, True):
        i = len(sections[source_id]) - 1 if source_end else 0
        source = source_id, i, int(pair[0])
        if ends or (*source, source_end) in index:
            connected |= _connect(index, source, source_end, target, target_end)
    return connected


def link_roads(roads: list[Element], junctions: Iterable[Junction], lanes: Iterable[Lane]) -> None:
    """Resolve road contacts and junction lane links after all roads are loaded."""
    index = _lane_index(lanes)
    by_id = {j.custom_tags["xodr_junction_id"]: j for j in junctions}
    for lane in index.values():
        junction_id = lane.custom_tags.get("junction")
        if junction_id in by_id:
            by_id[junction_id].custom_tags.setdefault("lane_ids", []).append(lane.id_)
    sections = {road.get("id", ""): road.findall("lanes/laneSection") for road in roads}
    junction_ends = {}
    for road in roads:
        source_id = road.get("id", "")
        for relation in ("predecessor", "successor"):
            link = road.find(f"link/{relation}")
            if link is None or not sections[source_id]:
                continue
            target_id = link.get("elementId")
            source_end = relation == "successor"
            if link.get("elementType") == "junction":
                junction_ends.setdefault((source_id, target_id), []).append(source_end)
                continue
            if not sections.get(target_id) or link.get("contactPoint") not in ("start", "end"):
                continue
            target_end = link.get("contactPoint") == "end"
            i = len(sections[source_id]) - 1 if source_end else 0
            j = len(sections[target_id]) - 1 if target_end else 0
            _link_sections(
                index, sections[source_id][i], relation, (source_id, i), (target_id, j), target_end
            )

    for junction_id, junction in by_id.items():
        for key, connection in list(junction.connections.items()):
            source_id, target_id = connection.incoming_road, connection.connecting_road
            ends = junction_ends.get((source_id, junction_id))
            resolved = []
            for pair in connection.lane_links:
                if _link_turn(index, sections, ends, connection, pair):
                    resolved.append(pair)
                else:
                    # Preserve source declarations that cannot represent a directed
                    # movement, e.g. two shoulder lanes both pointing at the contact.
                    junction.custom_tags.setdefault("unresolved_lane_links", []).append(
                        (source_id, pair[0], target_id, pair[1], connection.contact_point)
                    )
            if connection.lane_links and not resolved:
                del junction.connections[key]
            else:
                connection.lane_links = resolved
