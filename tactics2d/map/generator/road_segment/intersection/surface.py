# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Construct intersections inside a supplied road region."""

from collections import defaultdict
from itertools import product

import numpy as np
from shapely.geometry import LineString

from tactics2d.geometry import polyline, spatial
from tactics2d.interpolator import Bezier
from tactics2d.map import DraftMap
from tactics2d.map.element import Area, Junction
from tactics2d.map.element.lane import link_lanes

from ..elements import (
    add_ordered_lane_neighbors,
    build_lane_with_virtual_boundaries,
    select_movement_geometry,
)
from ..interface import build_region_interfaces
from ..junction_layout import reverse_arm_section
from ..lane_geometry import lane_polygons
from .connector_validation import MAX_OUTSIDE_AREA_M2, MIN_CURVATURE_SPACING_M, curvature_limit
from .construction_cache import construction_cache


class IntersectionMovementError(RuntimeError):
    """Identify exterior arms without a valid connecting lane bundle."""

    def __init__(self, incoming_arm, outgoing_arm, detail):
        self.incoming_arm = incoming_arm
        self.outgoing_arm = outgoing_arm
        super().__init__(
            f"intersection movement {incoming_arm}->{outgoing_arm} cannot be constructed: {detail}"
        )


def movement_pavement(pavement):
    """Apply the 2 cm allowance once per request and pavement."""
    state = construction_cache()
    if state is None:
        return pavement.buffer(0.02)
    if state.get("pavement") is not pavement:
        state["allowed"] = pavement.buffer(0.02)
        state["pavement"] = pavement
    return state["allowed"]


def guided_movement_geometries(incoming, outgoing, groups, *, pavement, model, radius):
    """Follow travel-oriented guide sections after direct construction fails.

    Each group supplies intermediate arms and full slot sequences. Radius and
    coordinates are in metres. Discontinuous, invalid or overly curved joins
    raise ValueError. Return center and boundary arrays keyed by endpoint slots.
    """
    result = {}
    for guides, slots in groups:
        if any(len(slot) != len(guides) + 2 for slot in slots):
            raise ValueError("each guided route requires one slot per section")
        sections = [incoming, *(reverse_arm_section(g) for g in guides)]
        pieces = [[] for _ in slots]
        for k, (start, end) in enumerate(zip(sections, [*guides, outgoing])):
            pairs = [(slot[k], slot[k + 1]) for slot in slots]
            geometries = model.build_movement_geometries(
                start, end, sorted(set(pairs)), pavement=pavement, min_radius_m=radius
            )
            for parts, pair in zip(pieces, pairs):
                parts.append(geometries[pair])

        for slot, segments in zip(slots, pieces):
            for first, second in zip(segments, segments[1:]):
                if any(np.linalg.norm(a[-1] - b[0]) > 1e-6 for a, b in zip(first, second)):
                    raise ValueError("guided connector has a discontinuous internal join")
            center, left, right = (
                np.vstack([segments[0][side]] + [part[side][1:] for part in segments[1:]])
                for side in range(3)
            )
            line = LineString(center)
            polygon = lane_polygons(left, right)
            if (
                not line.is_simple
                or not polygon.is_valid
                or not polygon.buffer(1e-6).covers(line)
                or polygon.difference(movement_pavement(pavement)).area > MAX_OUTSIDE_AREA_M2
            ):
                raise ValueError("guided connector violates lane geometry")
            lengths, turns = polyline.segment_lengths_and_turns(center)
            curvature = np.abs(turns) / np.maximum(
                0.5 * (lengths[:-1] + lengths[1:]), MIN_CURVATURE_SPACING_M
            )
            if np.any(lengths <= 1e-9) or np.max(curvature, initial=0) > curvature_limit(radius):
                raise ValueError("guided connector exceeds curvature limit at a join")
            result[slot[0], slot[-1]] = center, left, right
    return result


def _guide_groups(routes, pairs):
    """Read optional intermediate sections only after a failed direct fit."""
    groups = {}
    for (i, j), route in zip(pairs, routes):
        guides = route["guides"]
        signature = tuple(g["key"] for g in guides)
        if signature not in groups:
            groups[signature] = [g["arm"] for g in guides], []
        groups[signature][1].append((i, *(g["lane"] for g in guides), j))
    yield from groups.values()


def _group_routes(movements):
    """Translate explicit per-lane requests once at the public API boundary."""
    bundles = defaultdict(list)
    for route in movements:
        bundles[route["from_arm"], route["to_arm"]].append(route)
    for key, routes in bundles.items():
        pairs = [(r["incoming_lane_index"], r["outgoing_lane_index"]) for r in routes]
        yield key, dict(
            pairs=pairs,
            min_radius_m=max(r["min_radius_m"] for r in routes),
            guide_groups=(
                _guide_groups(routes, pairs) if all(r.get("guides") for r in routes) else ()
            ),
        )


def _solve_region_movements(pavement, arms, plans, model):
    state = construction_cache()
    topology = tuple((key, tuple(p["pairs"])) for key, p in plans.items() if p["pairs"])
    for (a, b), _ in topology:
        if not (0 <= a < len(arms) and 0 <= b < len(arms)) or a == b:
            raise ValueError(f"invalid intersection movement arms: {a}, {b}")
    priority = state["failures"].get(topology) if state else None
    solved = {}
    for key, slots in sorted(topology, key=lambda item: item[0] != priority):
        a, b = key
        radius = plans[key]["min_radius_m"]
        pairs = sorted(set(slots))
        try:
            curves = model.build_movement_geometries(
                arms[a], arms[b], pairs, pavement=pavement, min_radius_m=radius
            )
        except ValueError as direct:
            groups = plans[key].get("guide_groups")
            try:
                if not groups:
                    raise
                curves = guided_movement_geometries(
                    arms[a], arms[b], groups, pavement=pavement, model=model, radius=radius
                )
            except ValueError as error:
                if state:
                    state["failures"][topology] = key
                detail = f"{direct}; {error}" if groups else str(direct)
                raise IntersectionMovementError(a, b, detail) from error
        solved[key] = pairs, curves

    # Assign IDs in request order, independent of failure priority.
    for (a, b), _ in topology:
        pairs, curves = solved[a, b]
        for i, j in pairs:
            yield (a, b, i, j), curves[i, j], plans[a, b]["min_radius_m"]


def plan_region_movements(pavement, arms, plans, *, model, id_offset=0):
    """Solve directed slot pairs and return checked lanes with their virtual markings.

    Each arm pair maps to pairs, min_radius_m in metres and optional guide_groups
    of (travel-oriented sections, slot sequences). Keys of the result contain
    both arm indices and both slot indices. Invalid arm indices raise ValueError.
    IntersectionMovementError identifies a group that cannot fit. Boundary and
    centerline repair can raise RuntimeError after all groups have been fitted.
    """
    movements = _solve_region_movements(pavement, arms, plans, model)
    return {
        key: build_movement_lane(id_offset + 3 * index, curve, arms, key, radius)
        for index, (key, curve, radius) in enumerate(movements)
    }


def build_movement_lane(first_id, geometry, arms, key, radius, *, module="region_intersection"):
    """Build one directed slot movement with its original markings, in metres.

    Geometry contains the travel-oriented center, left and right coordinates.
    The key contains both arm indices, then both slot indices. Return the
    checked lane and two roadlines. Unrepairable boundaries raise RuntimeError.
    """
    center, left, right = geometry
    a, b, i, j = key
    return build_lane_with_virtual_boundaries(
        first_id,
        left,
        right,
        centerline=center,
        speed_limit=min(arms[a]["speed_limit"], arms[b]["speed_limit"]),
        custom_tags=dict(
            module=module,
            from_arm=a,
            to_arm=b,
            incoming_lane_index=i,
            outgoing_lane_index=j,
            min_turn_radius_m=radius,
        ),
        boundary_tags=({"module": module},) * 2,
    )


def build_region_movement_geometries(pavement, arms, movements, *, model):
    """Return checked center and boundary arrays in travel order, in metres.

    Keys contain both arm indices and both slot indices. Raises
    IntersectionMovementError when a requested movement cannot be constructed.
    """
    curves = _solve_region_movements(pavement, arms, dict(_group_routes(movements)), model)
    return {
        key: select_movement_geometry(3 * index + 2, *curve)
        for index, (key, curve, _) in enumerate(curves)
    }


def build_intersection_in_region(
    pavement, arms, movements, *, model, id_offset=0, include_surface=True
):
    """Build authorized lane movements inside a polygonal road region.

    Arms use canonical directional section mappings. Each movement supplies
    arm and slot indices, minimum radius in metres and optional guide sections.
    Raises IntersectionMovementError if a movement cannot be constructed.
    """
    selected = plan_region_movements(
        pavement, arms, dict(_group_routes(movements)), model=model, id_offset=id_offset
    )
    paths = (("", ((a, "in"), (b, "out")), (item,)) for (a, b, _, _), item in selected.items())
    entrances = [[(i, "in")] for i in range(len(arms))]
    exits = [[(i, "out")] for i in range(len(arms))]
    end = id_offset + 3 * len(selected)
    surfaces = [("", end, "region_intersection")] if include_surface else []
    return assemble_lane_paths(
        pavement, arms, entrances, exits, paths, surfaces, next_id=end + 2 * len(surfaces)
    )


def assemble_lane_paths(
    pavement, arms, entrances, exits, paths, surfaces, *, next_id, neighbors=()
):
    """Consume checked paths and return one connected draft with only outer interfaces.

    Each path owns a prefix, a sequence of state keys and one (lane, markings)
    pair per step. Ownership transfers to the draft, which assigns namespaced
    IDs and links. Entrances and exits list states per arm in physical order.
    Neighbors lists parallel states left to right. Surfaces are (prefix, ID,
    module) triples on the shared pavement. Independent fits must meet within
    1 mm or ValueError is raised. Cuts on one curve share their end sample.
    """
    starts, ends = defaultdict(list), defaultdict(list)
    lanes, roadlines, areas, junctions = [], [], [], []
    paths = list(paths)
    for prefix, states, pieces in paths:
        if len(pieces) != len(states) - 1:
            raise ValueError("each path step requires one lane")
        for source, target, (lane, _) in zip(states, states[1:], pieces):
            starts[source].append(lane)
            ends[target].append(lane)
    links = [pair for s in ends.keys() & starts.keys() for pair in product(ends[s], starts[s])]
    incoming = [a.centerline().coords[-1] for a, _ in links]
    outgoing = [b.centerline().coords[0] for _, b in links]
    if not np.allclose(incoming, outgoing, atol=1e-3, rtol=0.0):
        raise ValueError("Interface lane centers differ; insert a connecting road segment")
    for prefix, _, pieces in paths:
        for lane, lines in pieces:
            if prefix:
                for element in (*lines, lane):
                    element.id_ = prefix + element.id_
                lane.line_ids = {"left": [lines[0].id_], "right": [lines[1].id_]}
            lanes.append(lane)
            roadlines.extend(lines)
    for source, target in links:
        link_lanes(source, target)
    for slots in neighbors:
        for left, right in zip(slots, slots[1:]):
            for pair in product(starts[left], starts[right]):
                add_ordered_lane_neighbors(pair)
    for prefix, index, module in surfaces:
        areas.append(
            Area(f"{prefix}{index}", pavement, subtype="road", custom_tags=dict(module=module))
        )
        junctions.append(
            Junction(f"{prefix}{index + 1}", custom_tags=dict(module=module, junction_type=module))
        )
    entering = [[l.id_ for state in group for l in starts[state]] for group in entrances]
    exiting = [[l.id_ for state in group for l in ends[state]] for group in exits]
    return DraftMap.from_elements(
        lanes=lanes,
        roadlines=roadlines,
        areas=areas,
        junctions=junctions,
        interfaces=build_region_interfaces(arms, entering, exiting, lanes),
        next_id=next_id,
    )


def _corner_boundary_geometry(p0, h0, p3, h3, radius, step_size):
    """Join metre-valued curb endpoints with tangent straights and a circular fillet.

    Headings are travel tangents in radians. The radius is limited by the
    available tangent lengths; parallel edges use a straight/offset transition.
    """
    u0, u3 = spatial.heading_unit(h0), spatial.heading_unit(h3)
    chord = p3 - p0
    turn = float(spatial.normalize_angle(h3 - h0))
    matrix = np.column_stack([u0, u3])
    if abs(np.linalg.det(matrix)) > 1e-8:
        distances = np.linalg.solve(matrix, chord)
        if np.all(distances > 1e-6):
            tangent_factor = np.tan(abs(turn) / 2.0)
            effective_radius = min(radius, 0.95 * float(min(distances)) / tangent_factor)
            setback = effective_radius * tangent_factor
            intersection = p0 + distances[0] * u0
            start = intersection - setback * u0
            end = intersection + setback * u3
            center = start + np.sign(turn) * effective_radius * spatial.left_normal(h0)
            start_angle = np.arctan2(*(start - center)[::-1])
            # Sample finely enough to resolve tight curbs as well as long arcs.
            count = max(
                3,
                int(np.ceil(abs(turn) / np.deg2rad(3))) + 1,
                int(np.ceil(effective_radius * abs(turn) / step_size)) + 1,
            )
            angles = np.linspace(start_angle, start_angle + turn, count)
            arc = center + effective_radius * np.column_stack([np.cos(angles), np.sin(angles)])
            arc[0], arc[-1] = start, end
            return np.vstack([p0, arc, p3]), {
                "corner_model": "tangent_circular_fillet",
                "curb_radius_m": effective_radius,
                "arc_center": center.tolist(),
                "arc_start_index": 1,
                "arc_end_index": len(arc),
            }
    # A T-junction can have parallel outer edges, or a reflex unoccupied sector.
    # Such a pair has no forward tangent-ray intersection and is not a fillet.
    length = np.linalg.norm(chord)
    handle = length / 3.0
    points = Bezier.get_curve(
        control_points=np.array([p0, p0 + handle * u0, p3 - handle * u3, p3]),
        n_interpolation=max(8, int(np.ceil(length / step_size)) + 1),
        order=3,
    )
    return points, {"corner_model": "boundary_transition"}


def junction_boundary(arms, edges, step_size, radius_scale):
    """Return one closed pavement outline and its unregistered corners in metres."""
    ordered = sorted(zip(arms, edges), key=lambda item: item[0]["heading_inward"])
    outline, corners = [], []
    for i, (arm, boundary) in enumerate(ordered):
        j = (i + 1) % len(ordered)
        following, other = ordered[j]
        radius = radius_scale * 1.5 * max(arm["lane_width"], following["lane_width"])
        points, tags = _corner_boundary_geometry(
            boundary[-1],
            arm["heading_inward"],
            other[0],
            following["heading_inward"] + np.pi,
            radius,
            step_size,
        )
        outline.extend((boundary, points[1:-1]))
        corners.append((points, dict(from_arm=i, to_arm=j, **tags)))
    outline.append(outline[0][0])
    return np.vstack(outline), corners
