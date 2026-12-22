# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""OpenDRIVE (.xodr) map parser implementation."""


from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import NamedTuple

import numpy as np
from pyproj import CRS
from shapely.affinity import affine_transform, rotate
from shapely.geometry import LineString, Polygon
from shapely.validation import make_valid

from tactics2d.geometry import circle, polyline
from tactics2d.interpolator import ParamPoly3, Spiral
from tactics2d.map.element import Area, Junction, Lane, Map, RoadLine

from .xodr_topology import link_road_lanes, link_roads


def _eval_cubic_poly(records: list, s_arr, s_key: str = "s") -> np.ndarray:
    """Evaluate piecewise cubic records at each arc-length sample.

    The piecewise segments must be sorted ascending by ``s_key`` (as produced
    by the XODR parsers). Returns an array of evaluated polynomial values, one
    per element of ``s_arr``.

    Args:
        records (list): List of dicts with keys s_key, a, b, c, d.
        s_arr (Sequence[float]): Arc-length values at which to evaluate.
        s_key (str): Key for the segment start value. Defaults to "s".

    Returns:
        np.ndarray: Evaluated polynomial values.
    """
    s_arr = np.asarray(s_arr, dtype=float)
    if not records or len(s_arr) == 0:
        return np.zeros(len(s_arr), dtype=float)
    if len(records) == 1:
        rec = records[0]
        a, b, c, d = rec["a"], rec["b"], rec["c"], rec["d"]
        if b == c == d == 0.0:
            return np.full(len(s_arr), a, dtype=float)
        ds = s_arr - rec[s_key]
    else:
        s_start = np.array([rec[s_key] for rec in records], dtype=float)
        coeff = np.array([[rec["a"], rec["b"], rec["c"], rec["d"]] for rec in records], dtype=float)
        idx = np.searchsorted(s_start, s_arr, side="right") - 1
        idx = np.clip(idx, 0, len(records) - 1)
        ds = s_arr - s_start[idx]
        a, b, c, d = coeff[idx].T
    return a + b * ds + c * ds**2 + d * ds**3


def _build_offset_polyline(
    ref_pts: np.ndarray, ref_normals: np.ndarray, t_vals: np.ndarray, kappa: np.ndarray
) -> np.ndarray:
    """Build an offset polyline with curvature-aware clamping.

    Clamp offsets where the arc-length scale (1 - kappa * t) would become
    nonpositive, leaving one percent of the original scale at those samples.
    Normals and analytic curvature follow increasing road station.
    """
    correction = 1.0 - kappa * t_vals
    collapsed = correction <= 0.0

    if np.any(collapsed):
        with np.errstate(divide="ignore", invalid="ignore"):
            t_limit = np.where(np.abs(kappa) > 1e-6, 0.99 / kappa, t_vals)
        t_effective = np.where(collapsed, t_limit, t_vals)
    else:
        t_effective = t_vals

    return ref_pts + t_effective[:, np.newaxis] * ref_normals


def _sanitise_linestring(pts: np.ndarray, dedup_tolerance: float = 0.02) -> LineString:
    """Remove near-duplicate points and sharp reversals before validating a boundary.

    Args:
        pts (np.ndarray): Input polyline points. Shape is (N, 2).
        dedup_tolerance (float): Minimum chord length in metres to retain an interior point.

    Returns:
        LineString: Cleaned boundary in increasing road station order.
    """
    if len(pts) >= 3:
        vecs = pts[1:] - pts[:-1]
        # Keep both endpoints even for a sub-centimetre connector with a lane link.
        lengths = np.sqrt(np.einsum("ij,ij->i", vecs, vecs))
        keep = lengths[:-1] > dedup_tolerance
        if not keep.all():
            pts = pts[np.concatenate(([True], keep, [True]))]
            vecs = pts[1:] - pts[:-1]
            lengths = np.sqrt(np.einsum("ij,ij->i", vecs, vecs))

        # Normalize before testing the sign to keep the same rounding at right angles.
        lengths[lengths < 1e-12] = 1.0
        vecs /= lengths[:, None]
        keep = np.einsum("ij,ij->i", vecs[:-1], vecs[1:]) > 0.0
        if not keep.all():
            pts = pts[np.concatenate(([True], keep, [True]))]

    line = LineString(pts)
    if line.is_valid:
        return line
    fixed = make_valid(line)
    if fixed.geom_type == "LineString":
        return fixed
    if fixed.geom_type == "MultiLineString":
        longest = max(fixed.geoms, key=lambda g: g.length)
        if longest.length >= 0.8 * line.length:
            return longest
    return line


_ROAD_USERS = {
    "passengerCar": "car",
    "bus": "bus",
    "emergency": "emergency",
    "bicycle": "bicycle",
    "pedestrian": "pedestrian",
}


class _Boundary(NamedTuple):
    geometry: LineString
    markings: dict[float, RoadLine]


def _travel_directions(node: ET.Element, left_hand: bool) -> tuple[bool, ...]:
    """Return whether each directed lane follows increasing reference s."""
    direction = node.get("direction")
    if direction == "both" or (direction is None and node.get("type") == "bidirectional"):
        return True, False
    forward = (int(node.attrib["id"]) > 0) == left_hand
    return (not forward if direction == "reversed" else forward,)


def _access_rules(node: ET.Element) -> dict[float, list[str] | None]:
    """Group pre-1.8 and nested OpenDRIVE restrictions by section offset."""
    groups = {}
    for access in node.findall("access"):
        offset = float(access.get("sOffset", 0))
        rule = access.get("rule", "allow")
        previous, users = groups.setdefault(offset, (rule, set()))
        if rule not in ("allow", "deny") or rule != previous:
            raise ValueError(
                f"Expected one access rule at sOffset={offset}, got {previous} and {rule}."
            )
        if "restriction" in access.attrib:
            users.add(access.attrib["restriction"])
        users.update(item.attrib["type"] for item in access.findall("restriction"))

    result = {}
    for offset, (rule, users) in groups.items():
        if rule == "deny" and users == {"none"}:
            result[offset] = None
        else:
            result[offset] = [
                participant
                for name, participant in _ROAD_USERS.items()
                if (name in users) == (rule == "allow")
            ]
    return result


def _segments(records: dict, offsets: np.ndarray, distances: np.ndarray, key: str) -> list[dict]:
    """Map section offsets to metres along the lane, retaining reference order."""
    starts = sorted(records)
    local = np.interp(starts + [offsets[-1]], offsets, distances)
    segments = []
    for start, a, b in zip(starts, local, local[1:]):
        if a == b:
            continue
        segment = {"start_s": min(a, b), "end_s": max(a, b), key: records[start]}
        # The next record owns the transition point, even in reverse travel.
        if b != local[-1]:
            segment["exclusive_s"] = b
        segments.append(segment)
    return segments


def _section_samples(points, s, curvature, starts):
    """Keep exact section endpoints, including sections shorter than the sample step."""
    grid = np.union1d(s, starts)
    if np.array_equal(grid, s):
        return points, s, curvature
    points = np.column_stack([np.interp(grid, s, values) for values in points.T])
    return points, grid, np.interp(grid, s, curvature)


class XODRParser:
    """Parser for the OpenDRIVE (.xodr) map format.

    Converts an OpenDRIVE file into a Tactics2D Map object containing lanes,
    road-mark lines, junctions, and optional area objects (crosswalks, etc.).
    Each lane follows travel direction, with separate directed lanes for
    two-way traffic. Lane links, road contacts and junction connections
    determine topology. Positions for access and lane-change queries are
    distances in metres from the directed lane's start.

    The parser follows the canonical offset-curve approach used by libopendrive
    and esmini:

        P_border(s, t) = P_ref(s) + t * n_ref(s)

    where s is the arc-length along the reference line, t is the signed lateral
    distance, and n_ref(s) is the unit left-pointing normal. Lane widths are
    accumulated outward from the centre lane so that all boundaries share the
    same s-sample array. Analytic curvature is computed directly from geometry
    coefficients (paramPoly3, arc, spiral, poly3) and passed to the offset
    builder, eliminating the numerical noise introduced by finite-difference
    curvature estimation on sampled polylines.

    Example:
    ```python
    from tactics2d.map.parser import XODRParser

    parser = XODRParser()
    map_ = parser.parse("path/to/map.xodr")
    ```
    """

    _ROADMARK_SUBTYPE: dict = {
        "botts dots": "",
        "broken broken": "dashed_dashed",
        "broken solid": "dashed_solid",
        "broken": "dashed",
        "solid broken": "solid_dashed",
        "solid solid": "solid_solid",
        "solid": "solid",
    }

    def __init__(self) -> None:
        self._id_counter = 0

    def _next_id(self) -> int:
        uid = self._id_counter
        self._id_counter += 1
        return uid

    def _sample_line(self, node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Sample a straight-line geometry at 0.1 m intervals.

        Args:
            node (ET.Element): A ``<geometry>`` element whose child is ``<line>``.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-coordinate samples and zero curvature.
        """
        x0 = float(node.attrib["x"])
        y0 = float(node.attrib["y"])
        hdg = float(node.attrib["hdg"])
        L = float(node.attrib["length"])

        if L <= 0.0:
            return np.array([[x0, y0]]), np.zeros(1)

        n = max(2, int(L / 0.1) + 1)
        s_arr = np.linspace(0.0, L, n)
        cos_hdg, sin_hdg = np.cos(hdg), np.sin(hdg)
        pts = np.column_stack((x0 + s_arr * cos_hdg, y0 + s_arr * sin_hdg))
        return pts, np.zeros(n)

    def _sample_spiral(self, node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Sample an Euler spiral geometry using the Spiral integrator.

        Curvature varies linearly from curvStart to curvEnd along the arc.

        Args:
            node (ET.Element): A ``<geometry>`` element whose child is ``<spiral>``.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-coordinate samples and analytic curvature.
        """
        x0 = float(node.attrib["x"])
        y0 = float(node.attrib["y"])
        hdg = float(node.attrib["hdg"])
        L = float(node.attrib["length"])
        k0 = float(node.find("spiral").attrib["curvStart"])
        k1 = float(node.find("spiral").attrib["curvEnd"])

        if L < 1e-6:
            return np.array([[x0, y0]]), np.array([k0])

        gamma = (k1 - k0) / L
        pts = Spiral.get_curve(
            L, [x0, y0], hdg, k0, gamma, n_interpolation=max(2, int(np.ceil(L / 0.1)) + 1)
        )
        return pts, np.linspace(k0, k1, len(pts))

    def _sample_arc(self, node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Sample a constant-curvature arc geometry at 0.1 m intervals.

        Falls back to straight-line sampling when curvature is negligible.

        Args:
            node (ET.Element): A ``<geometry>`` element whose child is ``<arc>``.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-coordinate samples and constant curvature.
        """
        x0 = float(node.attrib["x"])
        y0 = float(node.attrib["y"])
        hdg = float(node.attrib["hdg"])
        L = float(node.attrib["length"])
        k = float(node.find("arc").attrib["curvature"])

        if abs(k) < 1e-9:
            return self._sample_line(node)

        r = abs(1.0 / k)
        center, radius = circle.Circle.get_circle(
            tangent_point=np.array([x0, y0]),
            tangent_heading=hdg,
            radius=r,
            side="L" if k > 0 else "R",
        )
        arc_angle = L / radius
        start_angle = hdg - np.pi / 2.0 * np.sign(k)
        clockwise = k < 0

        pts = circle.Circle.get_arc(
            center_point=center,
            radius=radius,
            delta_angle=arc_angle,
            start_angle=start_angle,
            clockwise=clockwise,
            step_size=0.1,
        )
        return pts, np.full(len(pts), k)

    def _sample_poly3(self, node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Sample a cubic polynomial geometry (local u/v frame) at 0.1 m intervals.

        Analytic curvature is computed from the polynomial coefficients using
        the Frenet-Serret formula in the local frame where U is the arc-length
        parameter (U'=1, U''=0).

        Args:
            node (ET.Element): A ``<geometry>`` element whose child is ``<poly3>``.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-coordinate samples and analytic curvature.
        """
        x0 = float(node.attrib["x"])
        y0 = float(node.attrib["y"])
        hdg = float(node.attrib["hdg"])
        L = float(node.attrib["length"])
        p = node.find("poly3")
        a, b, c, d = (float(p.attrib[k]) for k in ("a", "b", "c", "d"))

        n = max(2, int(L / 0.1) + 1)
        u = np.linspace(0.0, L, n)
        v = a + b * u + c * u**2 + d * u**3

        cos_h, sin_h = np.cos(hdg), np.sin(hdg)
        xs = x0 + u * cos_h - v * sin_h
        ys = y0 + u * sin_h + v * cos_h
        pts = np.column_stack((xs, ys))

        # In local frame: U'=1, U''=0, V'=dv/du, V''=d²v/du²
        dv = b + 2 * c * u + 3 * d * u**2
        d2v = 2 * c + 6 * d * u
        speed_sq = np.maximum(1.0 + dv**2, 1e-12)
        return pts, d2v / speed_sq**1.5

    def _sample_param_poly3(self, node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Sample a parametric cubic polynomial geometry.

        Analytic curvature is computed directly from the polynomial
        coefficients using the Frenet-Serret formula:

            kappa(p) = (U'V'' - V'U'') / (U'² + V'²)^(3/2)

        where U', V' are first derivatives and U'', V'' are second derivatives
        of the U and V polynomials with respect to the parameter p. This
        avoids the numerical noise introduced by finite-difference estimation
        on sampled polylines, especially at segment boundaries.

        Args:
            node (ET.Element): A ``<geometry>`` element whose child is
                ``<paramPoly3>``.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-coordinate samples and analytic curvature.
        """
        x0 = float(node.attrib["x"])
        y0 = float(node.attrib["y"])
        hdg = float(node.attrib["hdg"])
        L = float(node.attrib["length"])
        p = node.find("paramPoly3")
        p_range = p.attrib.get("pRange", "normalized")
        c = {k: float(p.attrib[k]) for k in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")}

        pts = ParamPoly3.get_curve(
            L,
            (x0, y0),
            hdg,
            c["aU"],
            c["bU"],
            c["cU"],
            c["dU"],
            c["aV"],
            c["bV"],
            c["cV"],
            c["dV"],
            p_range,
            n_interpolation=max(2, int(np.ceil(L / 0.1)) + 1),
        )

        p_max = L if p_range == "arcLength" else 1.0
        n = len(pts)
        p_vals = np.linspace(0.0, p_max, n)

        # Analytic first and second derivatives of U(p) and V(p)
        dU = c["bU"] + 2 * c["cU"] * p_vals + 3 * c["dU"] * p_vals**2
        dV = c["bV"] + 2 * c["cV"] * p_vals + 3 * c["dV"] * p_vals**2
        d2U = 2 * c["cU"] + 6 * c["dU"] * p_vals
        d2V = 2 * c["cV"] + 6 * c["dV"] * p_vals

        speed_sq = np.maximum(dU**2 + dV**2, 1e-12)
        # Curvature in local (U, V) frame; rotation to world frame preserves
        # curvature magnitude and sign.
        return pts, (dU * d2V - dV * d2U) / speed_sq**1.5

    def _sample_geometry(self, node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Dispatch to the appropriate sampler and remove trailing duplicate.

        Args:
            node (ET.Element): A ``<geometry>`` element from ``<planView>``.

        Returns:
            tuple[np.ndarray, np.ndarray]: World coordinates in metres (N, 2) and signed
                curvature in inverse metres (N,). Unknown geometries have no samples.
        """
        if node.find("line") is not None:
            pts, kappas = self._sample_line(node)
        elif node.find("spiral") is not None:
            pts, kappas = self._sample_spiral(node)
        elif node.find("arc") is not None:
            pts, kappas = self._sample_arc(node)
        elif node.find("poly3") is not None:
            pts, kappas = self._sample_poly3(node)
        elif node.find("paramPoly3") is not None:
            pts, kappas = self._sample_param_poly3(node)
        else:
            logging.warning("Unknown geometry type in planView; skipping.")
            return np.empty((0, 2)), np.empty(0)

        if len(pts) >= 2 and np.array_equal(pts[-1], pts[-2]):
            return pts[:-1], kappas[:-1]
        return pts, kappas

    def load_header(self, node: ET.Element) -> tuple:
        """Parse the ``<header>`` element of an OpenDRIVE file.

        Args:
            node (ET.Element): The ``<header>`` XML element.

        Returns:
            tuple:
                info (dict): Header attributes including name, version, date,
                    and geographic bounding box.
                projector (CRS or None): A pyproj CRS object parsed from the
                    ``<geoReference>`` child element, or None if absent.
        """
        attrs = (
            "revMajor",
            "revMinor",
            "name",
            "version",
            "date",
            "north",
            "south",
            "east",
            "west",
            "vendor",
        )
        info = {a: node.get(a) for a in attrs}

        projector = None
        geo = node.find("geoReference")
        if geo is not None and geo.text:
            try:
                projector = CRS.from_proj4(geo.text)
            except Exception:
                logging.warning("Could not parse geoReference CRS.")

        return info, projector

    def _make_roadline(
        self, geometry: np.ndarray | LineString, rm_node: ET.Element | None
    ) -> RoadLine:
        """Construct a RoadLine from coordinate geometry and a ``<roadMark>`` node.

        Args:
            geometry (np.ndarray or LineString): Coordinate sequence for the line.
            rm_node (ET.Element or None): The ``<roadMark>`` XML element.

        Returns:
            RoadLine: A fully initialised RoadLine object.
        """
        rm = rm_node

        rm_type = rm.attrib.get("type", "none") if rm is not None else "none"

        if rm_type == "none":
            line_type = "virtual"
            subtype = None
        elif rm_type == "curb":
            line_type = "curbstone"
            subtype = None
        elif rm_type == "edge":
            line_type = "road_border"
            subtype = None
        elif rm_type == "grass":
            line_type = "grass"
            subtype = None
        else:
            width_val = float(rm.attrib.get("width", "0.15")) if rm is not None else 0.15
            line_type = "line_thin" if width_val <= 0.15 else "line_thick"
            subtype = self._ROADMARK_SUBTYPE.get(rm_type)

        color_raw = rm.attrib.get("color") if rm is not None else None
        color_map = {"standard": "white", "violet": "purple"}
        color = color_map.get(color_raw, color_raw)

        lc_str = rm.attrib.get("laneChange", "both") if rm is not None else "both"
        lc_map = {
            # Signed lane IDs increase to the left of the road reference line.
            "none": (False, False),
            "both": (True, True),
            "increase": (False, True),
            "decrease": (True, False),
        }
        lane_change = lc_map.get(lc_str, (True, True))

        geom = geometry if isinstance(geometry, LineString) else LineString(geometry)

        return RoadLine(
            id_=self._next_id(),
            geometry=geom,
            type_=line_type,
            subtype=subtype,
            color=color,
            width=rm.attrib.get("width") if rm is not None else None,
            height=rm.attrib.get("height") if rm is not None else None,
            lane_change=lane_change,
            temporary=False,
            custom_tags={"weight": rm.attrib.get("weight") if rm is not None else None},
        )

    def _parse_width_records(self, lane_node: ET.Element) -> list:
        """Return width-polynomial records sorted by sOffset."""
        records = []
        for w in lane_node.findall("width"):
            try:
                records.append(
                    {
                        "sOffset": float(w.attrib.get("sOffset", 0.0)),
                        "a": float(w.attrib["a"]),
                        "b": float(w.attrib["b"]),
                        "c": float(w.attrib["c"]),
                        "d": float(w.attrib["d"]),
                    }
                )
            except KeyError:
                pass
        records.sort(key=lambda r: r["sOffset"])
        return records

    def _boundary(
        self, node: ET.Element | None, points: np.ndarray, offsets: np.ndarray
    ) -> _Boundary:
        """Build one shared boundary and split its markings at their exact offsets."""
        geometry = _sanitise_linestring(points)
        marks = {0.0: None}
        if node is not None:
            for mark in node.findall("roadMark"):
                offset = float(mark.get("sOffset", 0))
                if offset < offsets[-1]:
                    marks[offset] = mark
        if len(marks) == 1:
            return _Boundary(geometry, {0.0: self._make_roadline(geometry, marks[0.0])})

        starts = sorted(marks)
        cuts = np.array(
            [np.interp(starts + [offsets[-1]], offsets, column) for column in points.T]
        ).T
        lines = {}
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else offsets[-1]
            first = np.searchsorted(offsets, start, side="right")
            last = np.searchsorted(offsets, end)
            coords = np.vstack((cuts[i], points[first:last], cuts[i + 1]))
            lines[start] = self._make_roadline(coords, marks[start])
        return _Boundary(geometry, lines)

    def _directed_lane(self, node, forward, inner, outer, centers, offsets, tags, location):
        """Orient boundaries and local permissions along the direction of travel."""
        if tags["xodr_lane_id"] > 0:
            left, right = outer, inner
        else:
            left, right = inner, outer
        if not forward:
            left, right = right, left
        tags = dict(tags, xodr_forward=forward)
        line_ids = {}
        access = _access_rules(node)
        if access or len(left.markings) > 1 or len(right.markings) > 1:
            distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
            if not forward:
                distances = distances[-1] - distances
            if access:
                access.setdefault(0.0, None)
                tags["access_segments"] = _segments(access, offsets, distances, "participants")

        for side, boundary in (("left", left), ("right", right)):
            ids = {s: line.id_ for s, line in boundary.markings.items()}
            ordered = [ids[s] for s in sorted(ids, reverse=not forward)]
            line_ids[side] = ordered
            if len(ids) > 1:
                tags.setdefault("boundary_segments", {})[side] = _segments(
                    ids, offsets, distances, "roadline_id"
                )
        # RoadLine geometry remains in increasing road s so it can be shared.
        if not forward:
            tags["reversed_roadline_ids"] = line_ids["left"] + line_ids["right"]

        speed = node.find("speed")
        return Lane(
            id_=self._next_id(),
            left_side=left.geometry if forward else left.geometry.reverse(),
            right_side=right.geometry if forward else right.geometry.reverse(),
            centerline=LineString(centers if forward else centers[::-1]),
            subtype=node.get("type"),
            line_ids=line_ids,
            speed_limit=(
                float(speed.attrib["max"]) if speed is not None and "max" in speed.attrib else None
            ),
            speed_limit_unit=speed.get("unit", "m/s") if speed is not None else "m/s",
            location=location,
            custom_tags=tags,
        )

    def _load_section(self, road, section, section_index, points, s, normals, kappa, lane_offset):
        """Build each physical boundary once, from the center outwards."""
        lanes = []
        offsets = s - s[0]
        center_pts = _build_offset_polyline(points, normals, lane_offset, kappa)
        center = self._boundary(section.find("center/lane"), center_pts, offsets)
        roadlines = list(center.markings.values())
        left_hand = road.get("rule") == "LHT"
        type_node = road.find("type")
        location = type_node.get("type") if type_node is not None else None
        tags = {
            "xodr_road_id": road.get("id", ""),
            "xodr_section_index": section_index,
            "explicit_topology": True,
        }
        if road.get("junction", "-1") != "-1":
            tags["junction"] = road.get("junction")

        for side, sign in (("left", 1), ("right", -1)):
            inner_t, inner_pts, inner = lane_offset, center_pts, center
            for node in sorted(
                section.findall(f"{side}/lane"), key=lambda n: abs(int(n.attrib["id"]))
            ):
                lane_id = int(node.attrib["id"])
                if lane_id * sign <= 0:
                    raise ValueError(
                        f"Invalid OpenDRIVE {side} lane ID {lane_id} on road {road.get('id')}."
                    )
                tags["xodr_lane_id"] = lane_id
                widths = _eval_cubic_poly(self._parse_width_records(node), offsets, "sOffset")
                outer_t = inner_t + sign * widths
                outer_pts = _build_offset_polyline(points, normals, outer_t, kappa)
                outer = self._boundary(node, outer_pts, offsets)
                roadlines.extend(outer.markings.values())
                centers = (inner_pts + outer_pts) * 0.5
                directed = [
                    self._directed_lane(
                        node, forward, inner, outer, centers, offsets, tags, location
                    )
                    for forward in _travel_directions(node, left_hand)
                ]
                if len(directed) == 2:
                    a, b = directed
                    a.custom_tags["opposite_lane_id"] = b.id_
                    b.custom_tags["opposite_lane_id"] = a.id_
                lanes.extend(directed)
                inner_t, inner_pts, inner = outer_t, outer_pts, outer
        return lanes, roadlines

    def _load_object(
        self, ref_pts: np.ndarray, s_vals: np.ndarray, headings: list, obj_node: ET.Element
    ):
        """Parse a <object> element and return an Area, or None if skipped."""
        obj_type = obj_node.attrib.get("type", "none").lower()
        allowed_types = {"crosswalk", "stopline", "parkingspace", "pedestriancrossing"}
        if obj_type not in allowed_types:
            return None

        s = float(obj_node.attrib["s"])
        t = float(obj_node.attrib["t"])

        idx = int(np.argmin(np.abs(s_vals - s)))
        heading = headings[idx]
        x, y = ref_pts[idx]
        x_origin = x - t * np.sin(heading)
        y_origin = y + t * np.cos(heading)
        rel_hdg = float(obj_node.attrib.get("hdg", 0.0))

        shape = None

        outline = obj_node.find("outline")
        if outline is not None:
            global_corners = outline.findall("cornerGlobal")
            local_corners = outline.findall("cornerLocal")

            if global_corners:
                poly_pts = [[float(c.attrib["x"]), float(c.attrib["y"])] for c in global_corners]
                if len(poly_pts) >= 3:
                    raw = Polygon(poly_pts)
                    shape = make_valid(raw) if not raw.is_valid else raw
                    if shape.geom_type == "MultiPolygon":
                        shape = max(shape.geoms, key=lambda g: g.area)
                    return Area(id_=self._next_id(), geometry=shape, subtype=obj_type)

            elif local_corners:
                poly_pts = [[float(c.attrib["u"]), float(c.attrib["v"])] for c in local_corners]
                if len(poly_pts) >= 3:
                    raw = Polygon(poly_pts)
                    shape = make_valid(raw) if not raw.is_valid else raw
                    if shape.geom_type == "MultiPolygon":
                        shape = max(shape.geoms, key=lambda g: g.area)

        if shape is None:
            w_str = obj_node.attrib.get("width")
            l_str = obj_node.attrib.get("length")
            if w_str is not None and l_str is not None:
                w, l = float(w_str), float(l_str)
                shape = Polygon(
                    [
                        [0.5 * l, -0.5 * w],
                        [0.5 * l, 0.5 * w],
                        [-0.5 * l, 0.5 * w],
                        [-0.5 * l, -0.5 * w],
                    ]
                )

        if shape is None:
            return None

        shape = rotate(shape, rel_hdg, use_radians=True, origin=(0, 0))
        shape = rotate(shape, heading, use_radians=True, origin=(0, 0))
        shape = affine_transform(shape, [1, 0, 0, 1, x_origin, y_origin])

        return Area(id_=self._next_id(), geometry=shape, subtype=obj_type)

    def load_road(self, road_node: ET.Element) -> tuple:
        """Parse a <road> element.

        Args:
            road_node (ET.Element): The ``<road>`` XML element to parse.

        Returns:
            tuple:
                lanes (list[Lane]): List of parsed Lane objects.
                roadlines (list[RoadLine]): List of parsed RoadLine objects.
                objects (list[Area]): List of parsed Area objects.
        """
        lanes, roadlines, objects = [], [], []

        raw_pts: list[np.ndarray] = []
        raw_s: list[np.ndarray] = []
        raw_kappas: list[np.ndarray] = []

        for geom_node in road_node.find("planView").findall("geometry"):
            new_pts, new_kappas = self._sample_geometry(geom_node)
            if len(new_pts) == 0:
                continue

            s0 = float(geom_node.attrib["s"])
            sL = float(geom_node.attrib["length"])
            if raw_pts:
                gap = np.linalg.norm(new_pts[0] - raw_pts[-1][-1])
                if gap > 0.1:
                    logging.warning("planView discontinuity of %.3f m at s=%.3f.", gap, s0)

            raw_pts.append(new_pts)
            raw_s.append(np.linspace(s0, s0 + sL, len(new_pts)))
            raw_kappas.append(new_kappas)

        if not raw_pts:
            return lanes, roadlines, objects

        pts_arr = np.concatenate(raw_pts)
        s_arr = np.concatenate(raw_s)
        kappa_arr = np.concatenate(raw_kappas)

        dists = np.linalg.norm(np.diff(pts_arr, axis=0), axis=1)
        keep = np.concatenate([[True], (dists > 0) & (np.diff(s_arr) > 0)])
        if not keep.all():
            pts_arr = pts_arr[keep]
            s_arr = s_arr[keep]
            kappa_arr = kappa_arr[keep]

        if len(pts_arr) < 2:
            return lanes, roadlines, objects

        lanes_node = road_node.find("lanes")
        if lanes_node is None:
            raise ValueError("<road> element has no <lanes> child.")

        lane_offset_records = sorted(
            [
                {
                    "s": float(lo.attrib["s"]),
                    "a": float(lo.attrib["a"]),
                    "b": float(lo.attrib["b"]),
                    "c": float(lo.attrib["c"]),
                    "d": float(lo.attrib["d"]),
                }
                for lo in lanes_node.findall("laneOffset")
            ],
            key=lambda r: r["s"],
        )

        sections = lanes_node.findall("laneSection")
        starts = [float(section.attrib["s"]) for section in sections]
        pts_arr, s_arr, kappa_arr = _section_samples(pts_arr, s_arr, kappa_arr, starts)
        ref_normals = polyline.left_normals(pts_arr)
        lane_offset_t = _eval_cubic_poly(lane_offset_records, s_arr)
        # A section change can renumber lanes and shift the reference offset
        # at the same station. Finish the old section with its own polynomial.
        end_offsets = {}
        for previous, new in zip(lane_offset_records, lane_offset_records[1:]):
            ds = new["s"] - previous["s"]
            end_offsets[new["s"]] = (
                previous["a"] + previous["b"] * ds + previous["c"] * ds**2 + previous["d"] * ds**3
            )
        cuts = np.searchsorted(s_arr, starts + [s_arr[-1]])

        for i, section in enumerate(sections):
            interval = slice(cuts[i], cuts[i + 1] + 1)
            if cuts[i] == cuts[i + 1]:
                continue
            offsets = lane_offset_t[interval].copy()
            end = s_arr[cuts[i + 1]]
            offsets[-1] = end_offsets.get(end, offsets[-1])
            section_lanes, lines = self._load_section(
                road_node,
                section,
                i,
                pts_arr[interval],
                s_arr[interval],
                ref_normals[interval],
                kappa_arr[interval],
                offsets,
            )
            lanes.extend(section_lanes)
            roadlines.extend(lines)

        link_road_lanes(road_node, lanes)
        objects_node = road_node.find("objects")
        if objects_node is not None:
            headings = self._compute_headings(pts_arr)
            for obj_node in objects_node.findall("object"):
                area = self._load_object(pts_arr, s_arr, headings, obj_node)
                if area is not None:
                    objects.append(area)

        return lanes, roadlines, objects

    @staticmethod
    def _compute_headings(points: np.ndarray) -> list:
        """Return the forward heading (radians) at each point of a polyline."""
        diff = np.diff(points, axis=0)
        hdgs = np.arctan2(diff[:, 1], diff[:, 0]).tolist()
        hdgs.append(hdgs[-1])
        return hdgs

    def load_junction(self, junction_node: ET.Element) -> Junction:
        """Parse a ``<junction>`` element and return a Junction object.

        Args:
            junction_node (ET.Element): The ``<junction>`` XML element to parse.

        Returns:
            Junction: A Junction populated with all ``<connection>`` child elements.

        Example:
        ```python
        import xml.etree.ElementTree as ET

        from tactics2d.map.parser import XODRParser

        parser = XODRParser()
        tree = ET.parse("path/to/map.xodr")
        junction_node = tree.getroot().find("junction")
        junction = parser.load_junction(junction_node)
        ```
        """
        junction = Junction(
            id_=self._next_id(), custom_tags={"xodr_junction_id": junction_node.get("id")}
        )

        for conn_node in junction_node.findall("connection"):
            connection = Junction(
                id_=self._next_id(),
                incoming_road=conn_node.attrib["incomingRoad"],
                connecting_road=conn_node.get("connectingRoad", conn_node.get("linkedRoad")),
                contact_point=conn_node.attrib["contactPoint"],
            )
            for ll in conn_node.findall("laneLink"):
                connection.add_lane_link((ll.attrib["from"], ll.attrib["to"]))
            junction.add_connection(connection)

        return junction

    def parse(self, file_path: str) -> Map:
        """Parse an OpenDRIVE file and return a Tactics2D Map object.

        Args:
            file_path (str): Absolute or relative path to the .xodr file.

        Returns:
            Map: A Tactics2D Map populated with lanes, roadlines, junctions,
                and area objects parsed from the OpenDRIVE file.
        """
        xml_root = ET.parse(file_path).getroot()

        header_info: dict = {}
        header_node = xml_root.find("header")
        if header_node is not None:
            header_info, _ = self.load_header(header_node)

        map_ = Map(header_info.get("name") or None)

        roads = xml_root.findall("road")
        with map_.batch_load():
            for road_node in roads:
                lanes, roadlines, objects = self.load_road(road_node)
                for lane in lanes:
                    map_.add_lane(lane)
                for roadline in roadlines:
                    map_.add_roadline(roadline)
                for obj in objects:
                    map_.add_area(obj)

            for junction_node in xml_root.findall("junction"):
                map_.add_junction(self.load_junction(junction_node))

        link_roads(roads, map_.junctions.values(), map_.lanes.values())
        self._id_counter = 0
        return map_
