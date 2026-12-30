# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Road transition generator implementation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring

from tactics2d.geometry import polyline
from tactics2d.geometry.polyline import endpoint_heading, heading_at_point
from tactics2d.geometry.spatial import normalize_angle
from tactics2d.interpolator import Dubins
from tactics2d.map import DraftMap
from tactics2d.map.element import Lane, RoadLine
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    one_way_boundary_token,
)

from ..boundary import apply_lane_side_shift
from ..elements import (
    add_ordered_lane_neighbors,
    build_lane_from_boundaries,
    build_roadline_from_points,
)
from ..interface import build_lane_interface, iter_approach_segments
from ..lane_geometry import build_lane_surface
from ..lane_selection import classify_lane_role, is_valid_lane_surface, validate_lane_candidates
from ..reference_curve import fit_reference_line
from .boundary import build_transition_boundaries, compute_transition_offsets

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TransitionSearchResult:
    """Store a bounded transition search result.

    Attributes:
        modules: Ordered transition drafts from incoming to outgoing road.
        spans_m: Selected incoming and outgoing reference spans in metres.
        attempts: Rejected span pairs and their geometry errors.
    """

    modules: tuple[DraftMap, ...]
    spans_m: np.ndarray
    attempts: tuple[dict, ...]


class TransitionSearchError(RuntimeError):
    """Report exhausted transition geometry candidates."""

    def __init__(self, attempts, maximum_spans_m):
        super().__init__("No valid road transition fits within the supplied reference bounds.")
        self.attempts = tuple(attempts)
        self.maximum_spans_m = np.asarray(maximum_spans_m, dtype=float)


class RoadTransition:
    """Generate a transition between two road cross-sections.

    The outermost ``|N-M|`` lane slots taper from full width to zero, or open
    from zero, using smoothstep interpolation. The transition may use endpoint
    poses or a caller-provided reference line.

    Attributes:
        step_size: Reference-line sampling interval in metres.
        change_side: Which side lane-count changes happen on.
        lane_side: Which side of the centerline the start lane group
            occupies.  ``"center"`` (default) places lanes symmetrically;
            ``"right"`` pins the leftmost boundary to the centerline (Road
            forward convention); ``"left"`` pins the rightmost boundary
            (Road backward convention). The end boundary positions are
            controlled by ``end_boundary_offsets``.
        min_taper_length: Minimum centerline length for the taper transition in
            metres.  When the provided centerline is shorter a warning is emitted
            but generation continues.
    """

    def __init__(
        self,
        step_size: float = 0.1,
        change_side: str = "both",
        lane_side: str = "center",
        min_taper_length: float | None = None,
    ) -> None:
        """Initialise the generator.

        Args:
            step_size: Reference-line sampling interval in metres.
            change_side: Which side lane-count changes happen on.
                ``"left"`` — extra lane(s) on the left. ``"right"`` — extra lane(s) on the right
                (outermost side).  ``"both"`` — symmetric padding.
            lane_side: Which side of the centerline the start lane group
                occupies.  ``"center"`` (default), ``"left"``, or ``"right"``.
            min_taper_length: Minimum centerline length in metres for smooth
                width transitions.  When ``None``, the minimum is computed
                automatically as ``max(lane_width * |Δlane| * 3, 10)``.
        Raises:
            ValueError: If ``step_size <= 0``, ``change_side`` is invalid, or
                ``lane_side`` is invalid.
        """
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        if change_side not in ("left", "right", "both"):
            raise ValueError("change_side must be 'left', 'right', or 'both'.")
        if lane_side not in ("center", "left", "right"):
            raise ValueError("lane_side must be 'center', 'left', or 'right'.")
        self.step_size = step_size
        self.change_side = change_side
        self.lane_side = lane_side
        self.min_taper_length = min_taper_length

    def build_phases_on_reference(
        self,
        reference,
        start_heading,
        end_heading,
        start_lane_count,
        end_lane_count,
        taper_step_m,
        lane_width=3.5,
        speed_limit=50.0,
    ) -> tuple[DraftMap, ...]:
        """Build validated bend and taper phases along a reference in metres.

        Lane-count changes use one ``taper_step_m`` interval per lane. Curved
        changes keep the bend and taper in separate drafts so each phase can be
        connected through its named interfaces.

        Returns:
            Ordered transition drafts from the start to the end cross-section.

        Raises:
            RuntimeError: If no phase layout preserves the required taper span.
            ValueError: If a generated transition has invalid lane geometry.
        """
        path = reference if isinstance(reference, LineString) else LineString(reference)
        start_count, end_count = int(start_lane_count), int(end_lane_count)
        delta = end_count - start_count
        steps = max(1, abs(delta))
        turn = abs(normalize_angle(float(end_heading) - float(start_heading)))
        phased = bool(delta and turn > np.radians(5.0))
        taper_length = abs(delta) * float(taper_step_m)
        if phased and path.length <= taper_length + 1e-6:
            raise RuntimeError("curved lane transition has no separately reserved bend interval")
        if not phased:
            layouts = [
                (
                    np.linspace(0.0, path.length, steps + 1),
                    [start_count + int(np.sign(delta)) * index for index in range(steps + 1)],
                )
            ]
        elif delta < 0:
            layouts = [
                (
                    [*np.linspace(0.0, taper_length, steps + 1), path.length],
                    [start_count - index for index in range(steps + 1)] + [end_count],
                ),
                (
                    [0.0, *np.linspace(path.length - taper_length, path.length, steps + 1)],
                    [start_count] + [start_count - index for index in range(steps + 1)],
                ),
            ]
        else:
            layouts = [
                (
                    [0.0, *np.linspace(path.length - taper_length, path.length, steps + 1)],
                    [start_count] + [start_count + index for index in range(steps + 1)],
                ),
                (
                    [*np.linspace(0.0, taper_length, steps + 1), path.length],
                    [start_count + index for index in range(steps + 1)] + [end_count],
                ),
            ]
        points_source = np.asarray(path.coords)
        last_error = None
        for stations, counts in layouts:
            points = [
                np.asarray(path.interpolate(float(station)).coords[0]) for station in stations
            ]
            if points_source.shape[1] != 2:
                raise ValueError(f"pts must have shape (N, 2), got {points_source.shape}.")
            headings = [float(start_heading)]
            headings.extend(
                polyline.heading_at_arc_length(points_source, s) for s in stations[1:-1]
            )
            headings.append(float(end_heading))
            modules = []
            try:
                for index, (source_count, target_count) in enumerate(zip(counts, counts[1:])):
                    result = self.build(
                        points[index],
                        headings[index],
                        points[index + 1],
                        headings[index + 1],
                        source_count,
                        target_count,
                        lane_width,
                        speed_limit,
                    )
                    lanes = list(result.lanes.values())
                    validate_lane_candidates(lanes)
                    if source_count != target_count:
                        phase = substring(path, float(stations[index]), float(stations[index + 1]))
                        reach = (max(source_count, target_count) + 0.5) * lane_width
                        phase_start, phase_end = Point(phase.coords[0]), Point(phase.coords[-1])
                        spans = []
                        for lane in lanes:
                            centerline = lane.centerline()
                            lane_start, lane_end = Point(centerline.coords[0]), Point(
                                centerline.coords[-1]
                            )
                            start_station = float(phase.project(lane_start))
                            end_station = float(phase.project(lane_end))
                            if lane_start.distance(phase_start) <= reach:
                                start_station = 0.0
                            if lane_end.distance(phase_end) <= reach:
                                end_station = float(phase.length)
                            spans.append(abs(end_station - start_station))
                        if not spans or min(spans) + 0.1 < taper_step_m:
                            raise RuntimeError(
                                f"constructed lane taper does not cover {taper_step_m:.3f}m "
                                f"longitudinally: {spans}"
                            )
                    modules.append(result)
            except (RuntimeError, ValueError) as error:
                last_error = error
                continue
            return tuple(modules)
        if last_error is None:
            raise RuntimeError("road transition phase search produced no candidate layout")
        raise last_error

    def search_within_reference_bounds(
        self,
        incoming_reference,
        outgoing_reference,
        interface_point,
        initial_spans_m,
        maximum_spans_m,
        start_lane_count,
        end_lane_count,
        taper_step_m,
        lane_width=3.5,
        speed_limit=50.0,
    ) -> TransitionSearchResult:
        """Find transition phases within two allocated road-reference spans.

        The two span arrays contain incoming and outgoing lengths in metres.
        Search candidates grow deterministically from ``initial_spans_m`` to
        ``maximum_spans_m`` and never exceed the supplied bounds.

        Returns:
            Generated phases, selected spans, and rejected candidates.

        Raises:
            ValueError: If span arrays violate the two-element bounds contract.
            TransitionSearchError: If no candidate produces valid geometry.
        """
        incoming = np.asarray(incoming_reference, dtype=float)
        outgoing = np.asarray(outgoing_reference, dtype=float)
        initial = np.asarray(initial_spans_m, dtype=float)
        maximum = np.asarray(maximum_spans_m, dtype=float)
        if initial.shape != (2,) or maximum.shape != (2,) or np.any(initial < 0.0):
            raise ValueError("transition spans must be nonnegative two-element arrays")
        if np.any(initial > maximum):
            raise ValueError("initial transition spans exceed their maximum bounds")
        attempts = []
        last_error = None
        fractions = np.array([0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0])
        span_pairs = initial + fractions[:, None] * (maximum - initial)
        incoming_tails = iter_approach_segments(
            incoming, interface_point, span_pairs[:, 0], at_end=True
        )
        outgoing_tails = iter_approach_segments(
            outgoing, interface_point, span_pairs[:, 1], at_end=False
        )
        for spans, incoming_tail, outgoing_tail in zip(span_pairs, incoming_tails, outgoing_tails):
            path = LineString(np.vstack([incoming_tail, outgoing_tail[1:]]))
            start_heading = heading_at_point(incoming, incoming_tail[0])
            end_heading = heading_at_point(outgoing, outgoing_tail[-1])
            try:
                modules = self.build_phases_on_reference(
                    path,
                    start_heading,
                    end_heading,
                    start_lane_count,
                    end_lane_count,
                    taper_step_m,
                    lane_width,
                    speed_limit,
                )
            except (RuntimeError, ValueError) as error:
                last_error = error
                attempts.append({"spans_m": spans.tolist(), "error": str(error)})
                continue
            return TransitionSearchResult(modules, spans.copy(), tuple(attempts))
        error = TransitionSearchError(attempts, maximum)
        if last_error is not None:
            raise error from last_error
        raise error

    def build(
        self,
        start_point: np.ndarray,
        start_heading: float,
        end_point: np.ndarray,
        end_heading: float,
        start_lane_count: int,
        end_lane_count: int,
        lane_width: float = 3.5,
        speed_limit: float = 50.0,
    ) -> DraftMap:
        """Build a road transition between two endpoint sections."""
        centerline = fit_reference_line(
            np.asarray(start_point, dtype=float),
            float(start_heading),
            np.asarray(end_point, dtype=float),
            float(end_heading),
            self.step_size,
        )
        half_width = 0.5 * end_lane_count * lane_width
        end_offsets = np.asarray(
            apply_lane_side_shift(
                np.linspace(half_width, -half_width, end_lane_count + 1).tolist(), self.lane_side
            ),
            dtype=float,
        )
        return self.build_on_reference(
            centerline,
            start_lane_count,
            end_lane_count,
            end_offsets,
            lane_width,
            speed_limit,
            start_heading=start_heading,
            end_heading=end_heading,
        )

    def build_on_reference(
        self,
        centerline: np.ndarray,
        start_lane_count: int,
        end_lane_count: int,
        end_boundary_offsets: np.ndarray,
        lane_width: float = 3.5,
        speed_limit: float = 50.0,
        start_boundary_points: np.ndarray | None = None,
        end_boundary_points: np.ndarray | None = None,
        start_heading: float | None = None,
        end_heading: float | None = None,
    ) -> DraftMap:
        """Build a road transition segment.

        Args:
            centerline: Reference points from the start to the end cross-section,
                shape ``(K, 2)``, in travel direction.
            start_lane_count: Number of lanes at the start cross-section.
            end_lane_count: Number of lanes at the end cross-section.
            end_boundary_offsets: Lateral offsets of the interface's lane boundaries
                (leftmost to rightmost in travel direction), shape ``(M + 1,)``.
            lane_width: Uniform lane width in metres at the road side.
            speed_limit: Speed limit in km/h for the approach lanes.
        Returns:
            Draft with ``"in"`` and ``"out"`` interfaces.

        Raises:
            ValueError: If either lane count is less than 1, ``lane_width <= 0``,
                ``end_boundary_offsets`` does not have ``end_lane_count + 1``
                elements, or the centerline has fewer than 2 points.
        """
        start_n = int(start_lane_count)
        end_n = int(end_lane_count)
        lane_w = float(lane_width)
        speed = float(speed_limit)

        if start_n < 1:
            raise ValueError("start_lane_count must be >= 1.")
        if end_n < 1:
            raise ValueError("end_lane_count must be >= 1.")
        if lane_w <= 0.0:
            raise ValueError("lane_width must be positive.")

        end_offs_arr = np.asarray(end_boundary_offsets, dtype=float)
        if end_offs_arr.ndim != 1 or len(end_offs_arr) != end_n + 1:
            raise ValueError(
                f"end_boundary_offsets must have end_lane_count + 1 = {end_n + 1} "
                f"elements, got {len(end_offs_arr)}."
            )
        if not np.all(np.isfinite(end_offs_arr)):
            raise ValueError("end_boundary_offsets must contain only finite values.")
        if np.any(np.diff(end_offs_arr) >= -1e-6):
            raise ValueError(
                "end_boundary_offsets must be strictly decreasing from leftmost to rightmost."
            )

        center_pts = np.asarray(centerline, dtype=float)
        if center_pts.ndim != 2 or center_pts.shape[1] != 2:
            raise ValueError(f"centerline must have shape (N, 2), got {center_pts.shape}.")
        if len(center_pts) < 2:
            raise ValueError("centerline must have at least 2 points.")
        if not np.all(np.isfinite(center_pts)):
            raise ValueError("centerline must contain only finite values.")

        side = self.change_side
        road_side = self.lane_side

        # ---- minimum taper length check --------------------------------
        lane_delta = abs(end_n - start_n)
        min_len = self.min_taper_length
        if min_len is None:
            min_len = max(lane_w * lane_delta * 3, 10.0)

        center_len = float(polyline.arc_lengths(center_pts)[-1])
        if lane_delta > 0 and center_len + 1e-3 < min_len:
            if self.min_taper_length is not None:
                raise ValueError(
                    f"Taper centerline length {center_len:.1f} m is shorter than "
                    f"the required {min_len:.1f} m for {start_n}->{end_n} lanes."
                )
            logger.warning(
                "Taper centerline length %.1f m is shorter than recommended "
                "minimum %.1f m for a %d→%d lane transition (Δ=%d×%.1f m). "
                "The resulting boundaries may be noticeably stiff.",
                center_len,
                min_len,
                start_n,
                end_n,
                lane_delta,
                lane_w,
            )

        # ---- boundary offsets ------------------------------------------
        raw_start_offsets, end_offsets = compute_transition_offsets(
            start_lane_count=start_n,
            end_lane_count=end_n,
            lane_width=lane_w,
            end_boundary_offsets=end_offs_arr,
            change_side=side,
        )

        # ---- apply lane-side shift to road end only --------------------
        start_offsets = np.asarray(
            apply_lane_side_shift(raw_start_offsets.tolist(), road_side), dtype=float
        )

        max_n = max(start_n, end_n)
        boundary_count = max_n + 1

        # ---- resample centerline to uniform step size ------------------
        total_len = polyline.arc_length(center_pts)
        if total_len > self.step_size:
            n_steps = max(2, int(total_len / self.step_size) + 1)
            center_pts = polyline.resample(center_pts, n_steps)

        # ---- generate boundaries and roadlines -------------------------
        boundary_points: list[np.ndarray] = []
        roadlines: list[RoadLine] = []
        lanes: list[Lane] = []
        id_counter = 0
        extra_left = {"left": lane_delta, "right": 0}.get(side, lane_delta // 2)

        def _exact_points(values: np.ndarray | None, lane_count: int) -> np.ndarray | None:
            if values is None:
                return None
            points = np.asarray(values, dtype=float)
            if points.shape != (lane_count + 1, 2):
                raise ValueError(
                    f"exact boundary points must have shape {(lane_count + 1, 2)}, "
                    f"got {points.shape}."
                )
            if lane_count == max_n:
                return points
            return np.pad(points, ((extra_left, lane_delta - extra_left), (0, 0)), mode="edge")

        exact_start = _exact_points(start_boundary_points, start_n)
        exact_end = _exact_points(end_boundary_points, end_n)

        def _pin_tangent(
            points: np.ndarray, *, at_start: bool, target: np.ndarray, port_heading: float | None
        ) -> None:
            target_index = 0 if at_start else -1
            neighbor_index = 1 if at_start else -2
            previous = np.asarray(points[target_index], dtype=float).copy()
            points[target_index] = target
            if port_heading is None or len(points) < 3:
                return
            distance = max(float(np.linalg.norm(points[neighbor_index] - previous)), 1e-3)
            direction = np.array([np.cos(port_heading), np.sin(port_heading)], dtype=float)
            points[neighbor_index] = target + (distance if at_start else -distance) * direction

        def _boundary_points(reference: np.ndarray) -> list[np.ndarray]:
            batch = build_transition_boundaries(reference, start_offsets, end_offsets)
            result = []
            for b_idx in range(boundary_count):
                points = batch[b_idx]
                if exact_start is not None:
                    _pin_tangent(
                        points, at_start=True, target=exact_start[b_idx], port_heading=start_heading
                    )
                if exact_end is not None:
                    _pin_tangent(
                        points, at_start=False, target=exact_end[b_idx], port_heading=end_heading
                    )
                result.append(points)
            return result

        def _valid_boundaries(points: list[np.ndarray]) -> bool:
            for left, right in zip(points, points[1:]):
                left_line, right_line, surface = build_lane_surface(left, right)
                if not is_valid_lane_surface(left_line, right_line, surface):
                    return False
            return True

        boundary_points = _boundary_points(center_pts)
        boundaries_valid = _valid_boundaries(boundary_points)
        if not boundaries_valid:
            # An inside offset folds whenever the reference radius is smaller
            # than the full cross-section reach. Refit the same oriented interfaces
            # at that physical radius, then re-run every ordinary boundary
            # check. Reject long loop solutions that no longer represent this
            # local approach.
            start_angle = (
                float(start_heading)
                if start_heading is not None
                else endpoint_heading(center_pts, at_end=False)
            )
            end_angle = (
                float(end_heading)
                if end_heading is not None
                else endpoint_heading(center_pts, at_end=True)
            )
            minimum_radius = max(np.max(np.abs(start_offsets)), np.max(np.abs(end_offsets))) + 0.1
            candidate = None
            for radius in (
                minimum_radius,
                minimum_radius + 0.5 * lane_w,
                minimum_radius + lane_w,
                minimum_radius + 2.0 * lane_w,
            ):
                interpolator = Dubins(float(radius))
                paths = sorted(
                    (
                        path
                        for path in interpolator.get_all_paths(
                            center_pts[0], start_angle, center_pts[-1], end_angle
                        )
                        if path is not None
                    ),
                    key=lambda path: path.length,
                )
                for path in paths:
                    path.sample(center_pts[0], start_angle, step_size=self.step_size)
                    trial = polyline.remove_repeated_vertices(path.curve)
                    trial[0], trial[-1] = center_pts[0], center_pts[-1]
                    if LineString(trial).length > 1.5 * total_len:
                        continue
                    trial_boundaries = _boundary_points(trial)
                    if _valid_boundaries(trial_boundaries):
                        candidate = trial
                        boundary_points = trial_boundaries
                        boundaries_valid = True
                        break
                if candidate is not None:
                    center_pts = candidate
                    break
            if (
                not boundaries_valid
                and start_n == end_n
                and (exact_start is not None or exact_end is not None)
            ):
                # A short, equal-width interface does not need an offset of a
                # tightly curved reference.  Bridge corresponding cross-section
                # points directly with cubic Hermite curves.  This preserves
                # both endpoint tangents and avoids the inside-offset fold that
                # can occur even when the two interfaces are nearly collinear.
                heading_delta = abs(
                    float(
                        np.arctan2(np.sin(end_angle - start_angle), np.cos(end_angle - start_angle))
                    )
                )
                if heading_delta <= np.deg2rad(15.0):
                    start_points = (
                        exact_start
                        if exact_start is not None
                        else np.asarray([points[0] for points in boundary_points])
                    )
                    end_points = (
                        exact_end
                        if exact_end is not None
                        else np.asarray([points[-1] for points in boundary_points])
                    )
                    direct_count = max(
                        4,
                        int(
                            np.ceil(
                                max(
                                    float(np.linalg.norm(end_point - start_point))
                                    for start_point, end_point in zip(start_points, end_points)
                                )
                                / self.step_size
                            )
                        )
                        + 1,
                    )
                    parameter = np.linspace(0.0, 1.0, direct_count)[:, None]
                    direct_boundaries = []
                    for start_point, end_point in zip(start_points, end_points):
                        chord = float(np.linalg.norm(end_point - start_point))
                        start_tangent = chord * np.array([np.cos(start_angle), np.sin(start_angle)])
                        end_tangent = chord * np.array([np.cos(end_angle), np.sin(end_angle)])
                        direct_boundaries.append(
                            (2 * parameter**3 - 3 * parameter**2 + 1) * start_point
                            + (parameter**3 - 2 * parameter**2 + parameter) * start_tangent
                            + (-2 * parameter**3 + 3 * parameter**2) * end_point
                            + (parameter**3 - parameter**2) * end_tangent
                        )
                    if _valid_boundaries(direct_boundaries):
                        boundary_points = direct_boundaries
                        boundaries_valid = True
            if not boundaries_valid and lane_delta and len(center_pts) > 3:
                # Pinning both sides of a zero-width tip to the same tangent
                # overlaps their first segment. Keep the through lane pinned
                # and restore only the taper width at the adjacent sample.
                exact, angle, neighbor = (
                    (exact_start, start_heading, 1)
                    if start_n < end_n
                    else (exact_end, end_heading, -2)
                )
                if exact is not None and angle is not None:
                    raw = build_transition_boundaries(center_pts, start_offsets, end_offsets)
                    normal = np.array([-np.sin(angle), np.cos(angle)])
                    last = extra_left + min(start_n, end_n)
                    for i, boundary in enumerate(boundary_points):
                        anchor = min(max(i, extra_left), last)
                        if i != anchor:
                            width = np.linalg.norm(raw[i, neighbor] - raw[anchor, neighbor])
                            boundary[neighbor] = (
                                boundary_points[anchor][neighbor]
                                + (width if i < anchor else -width) * normal
                            )
                    boundaries_valid = _valid_boundaries(boundary_points)
            if not boundaries_valid:
                raise ValueError("road transition cannot preserve a valid road cross-section")

        for b_idx, pts in enumerate(boundary_points):

            marking_token = one_way_boundary_token(b_idx, boundary_count)

            roadline = build_roadline_from_points(
                id_=id_counter,
                points=pts,
                marking_kwargs=get_roadline_render_kwargs(
                    marking_token,
                    {
                        "module": "road_transition",
                        "boundary_index": b_idx,
                        "start_offset": float(start_offsets[b_idx]),
                        "end_offset": float(end_offsets[b_idx]),
                    },
                ),
            )
            id_counter += 1
            roadlines.append(roadline)

        # ---- build lanes from adjacent boundaries ----------------------
        for lane_idx in range(max_n):
            left_pts = boundary_points[lane_idx]
            right_pts = boundary_points[lane_idx + 1]
            role = classify_lane_role(
                abs(start_offsets[lane_idx] - start_offsets[lane_idx + 1]),
                abs(end_offsets[lane_idx] - end_offsets[lane_idx + 1]),
            )

            lane = build_lane_from_boundaries(
                id_=id_counter,
                left_points=left_pts,
                right_points=right_pts,
                left_roadline_ids=roadlines[lane_idx].id_,
                right_roadline_ids=roadlines[lane_idx + 1].id_,
                speed_limit=speed,
                centerline=0.5 * (left_pts + right_pts),
                custom_tags={
                    "module": "road_transition",
                    "lane_index": lane_idx,
                    "lane_role": role,
                },
            )
            id_counter += 1
            lanes.append(lane)

        add_ordered_lane_neighbors(lanes)

        # ---- determine which lane slots are active at each end ---------
        start_widths = np.abs(np.diff(start_offsets))
        end_widths = np.abs(np.diff(end_offsets))

        active_start = np.where(start_widths > 1e-3)[0].tolist()
        active_end = np.where(end_widths > 1e-3)[0].tolist()

        in_lane_ids: tuple[str, ...] = tuple(lanes[i].id_ for i in active_start)
        out_lane_ids: tuple[str, ...] = tuple(lanes[i].id_ for i in active_end)

        # ---- build entry / exit interfaces ---------------------------------
        start_pt = center_pts[0]
        end_pt = center_pts[-1]
        in_heading = (
            float(start_heading)
            if start_heading is not None
            else endpoint_heading(center_pts, at_end=False)
        )
        out_heading = (
            float(end_heading)
            if end_heading is not None
            else endpoint_heading(center_pts, at_end=True)
        )

        interfaces = {
            "in": build_lane_interface(
                start_pt, in_heading, start_n, lane_w, speed, "in", in_lane_ids
            ),
            "out": build_lane_interface(
                end_pt, out_heading, end_n, lane_w, speed, "out", out_lane_ids
            ),
        }

        return DraftMap.from_elements(
            lanes=lanes, roadlines=roadlines, interfaces=interfaces, next_id=id_counter
        )
