# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fork and merge road segment generators."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point

from tactics2d.geometry import polyline
from tactics2d.map import DraftMap
from tactics2d.map.element import Lane, RoadLine
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    one_way_boundary_token,
    ramp_marking_token,
)

from ..boundary import boundary_offset
from ..elements import (
    add_ordered_lane_neighbors,
    build_lane_from_boundaries,
    build_optional_roadline_from_points,
    link_lanes,
)
from ..interface import build_lane_interface
from ..reference_curve import fit_reference_line
from .layout import FORK, MERGE, BranchConfig, branch_outer_point, branch_side_indices


def _branch_boundary_token(boundary_index: int, boundary_num: int) -> str:
    """Return the marking token for one branch boundary."""
    if boundary_index == 0:
        return ramp_marking_token("left_edge")
    if boundary_index == boundary_num - 1:
        return ramp_marking_token("right_edge")
    return ramp_marking_token("interior")


def _build_main_road_section(
    *,
    main_n: int,
    main_boundaries: list[np.ndarray],
    outside_boundary_idx: int,
    before_pts: np.ndarray,
    after_pts: np.ndarray,
    speed: float,
    module: str,
    side_key: str,
    side_value: str,
    id_counter: int,
) -> tuple[list[Lane], list[RoadLine], list[list[str]], int]:
    """Build main-road boundary roadlines and lanes for a fork or merge module.

    The outer boundary adjacent to the branch opening is split into a
    ``before`` segment and an ``after`` segment around the gap; all other
    boundaries are kept as continuous polylines.

    Args:
        main_n: Number of main-road lanes.
        main_boundaries: Full-length offset boundary polylines (length
            ``main_n + 1``, indexed left to right).
        outside_boundary_idx: Index of the boundary adjacent to the branch side.
        before_pts: Points of the outer boundary segment before the branch gap.
        after_pts: Points of the outer boundary segment after the branch gap.
        speed: Speed limit in km/h applied to all generated lanes.
        module: Module tag written into ``custom_tags`` (``"fork"`` or
            ``"merge"``).
        side_key: Custom-tag key for the branch side (``"fork_side"`` or
            ``"merge_side"``).
        side_value: Value for ``side_key`` (``"left"`` or ``"right"``).
        id_counter: Starting id counter.

    Returns:
        Tuple ``(main_lanes, roadlines, boundary_line_ids, updated_id_counter)``.
    """
    main_boundary_line_ids: list[list[str]] = []
    roadlines: list[RoadLine] = []

    for boundary_idx, boundary_pts in enumerate(main_boundaries):
        token = one_way_boundary_token(boundary_idx, main_n + 1)
        ids: list[str] = []

        if boundary_idx == outside_boundary_idx:
            before_rl, id_counter = build_optional_roadline_from_points(
                id_counter,
                before_pts,
                marking_kwargs=get_roadline_render_kwargs(
                    token,
                    {
                        "module": module,
                        "submodule": "main",
                        "boundary_index": boundary_idx,
                        side_key: side_value,
                        "segment": "before_branch_opening",
                        "opening_hidden": True,
                    },
                ),
            )
            if before_rl is not None:
                ids.append(before_rl.id_)
                roadlines.append(before_rl)

            after_rl, id_counter = build_optional_roadline_from_points(
                id_counter,
                after_pts,
                marking_kwargs=get_roadline_render_kwargs(
                    token,
                    {
                        "module": module,
                        "submodule": "main",
                        "boundary_index": boundary_idx,
                        side_key: side_value,
                        "segment": "after_branch_opening",
                        "opening_hidden": True,
                    },
                ),
            )
            if after_rl is not None:
                ids.append(after_rl.id_)
                roadlines.append(after_rl)
        else:
            rl, id_counter = build_optional_roadline_from_points(
                id_counter,
                boundary_pts,
                marking_kwargs=get_roadline_render_kwargs(
                    token,
                    {
                        "module": module,
                        "submodule": "main",
                        "boundary_index": boundary_idx,
                        side_key: side_value,
                        "kept_on_main": True,
                    },
                ),
            )
            if rl is not None:
                ids.append(rl.id_)
                roadlines.append(rl)

        main_boundary_line_ids.append(ids)

    main_lanes: list[Lane] = []
    for lane_idx in range(main_n):
        lane = build_lane_from_boundaries(
            id_=id_counter,
            left_points=main_boundaries[lane_idx],
            right_points=main_boundaries[lane_idx + 1],
            left_roadline_ids=main_boundary_line_ids[lane_idx],
            right_roadline_ids=main_boundary_line_ids[lane_idx + 1],
            speed_limit=speed,
            custom_tags={
                "module": module,
                "submodule": "main",
                "lane_index": lane_idx,
                side_key: side_value,
            },
        )
        id_counter += 1
        main_lanes.append(lane)

    add_ordered_lane_neighbors(main_lanes)
    return main_lanes, roadlines, main_boundary_line_ids, id_counter


def _build_branch_segment(
    cfg: BranchConfig,
    main_start_point: np.ndarray,
    main_start_heading: float,
    main_end_point: np.ndarray,
    main_end_heading: float,
    branch_point: np.ndarray,
    branch_heading: float,
) -> DraftMap:
    """Build the shared geometry for fork (diverge) and merge (converge) modules.

    Args:
        cfg: Resolved branch parameters (kind, side, lane geometry, sampling).
        main_start_point: Upstream main-road point.
        main_start_heading: Upstream main-road heading.
        main_end_point: Downstream main-road point.
        main_end_heading: Downstream main-road heading.
        branch_point: Branch endpoint.
        branch_heading: Branch endpoint heading.

    Returns:
        Draft containing all lanes, roadlines, and named interfaces.
    """
    bk = cfg.bk
    side = cfg.side
    main_n = cfg.main_n
    branch_n = cfg.branch_n
    lane_w = cfg.lane_w
    speed = cfg.speed
    taper_length = cfg.taper_length
    branch_length = cfg.branch_length
    step_size = cfg.step_size
    s_ratio = cfg.s_ratio

    main_center = fit_reference_line(
        main_start_point, main_start_heading, main_end_point, main_end_heading, step_size
    )
    main_length = polyline.arc_length(main_center)

    if s_ratio is not None:
        s_on_main = float(np.clip(s_ratio, 0.0, 1.0)) * main_length
    else:
        s_on_main = bk.choose_s(
            main_center, np.asarray(branch_point, dtype=float), taper_length, branch_length
        )
    junction_heading = polyline.heading_at_arc_length(main_center, s_on_main)

    main_boundaries: list[np.ndarray] = [
        polyline.offset(main_center, boundary_offset(i, main_n, lane_w)) for i in range(main_n + 1)
    ]

    side_lanes, side_boundaries = branch_side_indices(main_n, branch_n, side)

    branch_anchor = branch_outer_point(
        main_boundaries=main_boundaries,
        side_boundaries=side_boundaries,
        s_on_main=s_on_main,
        main_length=main_length,
        side=side,
        branch_n=branch_n,
        lane_w=lane_w,
        heading=junction_heading,
    )

    if bk.diverges:
        branch_center = fit_reference_line(
            branch_anchor,
            float(junction_heading),
            np.asarray(branch_point, dtype=float),
            float(branch_heading),
            step_size,
        )
    else:
        branch_chord = branch_anchor - np.asarray(branch_point, dtype=float)
        branch_chord_len = float(np.linalg.norm(branch_chord))
        if branch_chord_len > 1e-6:
            branch_depart_heading = float(np.arctan2(branch_chord[1], branch_chord[0]))
        else:
            branch_depart_heading = float(branch_heading)
        branch_center = fit_reference_line(
            np.asarray(branch_point, dtype=float),
            branch_depart_heading,
            branch_anchor,
            junction_heading,
            step_size,
        )

    branch_boundaries: list[np.ndarray] = [
        polyline.offset(branch_center, boundary_offset(i, branch_n, lane_w))
        for i in range(branch_n + 1)
    ]

    if side == "right":
        main_outside_boundary_idx = main_n
        branch_outside_boundary_idx = branch_n
        branch_inside_boundary_idx = 0
    else:
        main_outside_boundary_idx = 0
        branch_outside_boundary_idx = 0
        branch_inside_boundary_idx = branch_n

    main_outside_boundary = main_boundaries[main_outside_boundary_idx]
    main_out_line = LineString(main_outside_boundary)

    branch_cut_lines: list[np.ndarray] = []
    nose_pt: Point | None = None
    junction_pt: Point | None = None

    for local_idx, b_pts in enumerate(branch_boundaries):
        b_line = LineString(b_pts)
        intersect = polyline.find_intersection_point(b_line, main_out_line, pick=bk.pick)
        if intersect is None:
            branch_cut_lines.append(b_pts)
        else:
            branch_cut_lines.append(polyline.cut(b_line, intersect, bk.cut_dir))
            if local_idx == branch_inside_boundary_idx:
                nose_pt = intersect
            if local_idx == branch_outside_boundary_idx:
                junction_pt = intersect

    main_before_pts = main_outside_boundary
    main_after_pts = np.empty((0, 2), dtype=float)

    if nose_pt is not None and junction_pt is not None:
        s_nose = float(main_out_line.project(nose_pt))
        s_junction = float(main_out_line.project(junction_pt))
        if s_junction < s_nose:
            pt_first, pt_second = junction_pt, nose_pt
        else:
            pt_first, pt_second = nose_pt, junction_pt
        main_before_pts = polyline.cut(main_out_line, pt_first, "before")
        main_rest = polyline.cut(main_out_line, pt_first, "after")
        main_after_pts = polyline.cut(LineString(main_rest), pt_second, "after")

    marking_s = 0.0
    if nose_pt is not None:
        marking_s = float(
            LineString(branch_boundaries[branch_inside_boundary_idx]).project(nose_pt)
        )

    lanes: list[Lane] = []
    roadlines: list[RoadLine] = []
    id_counter = 0

    main_lanes, main_roadlines, _, id_counter = _build_main_road_section(
        main_n=main_n,
        main_boundaries=main_boundaries,
        outside_boundary_idx=main_outside_boundary_idx,
        before_pts=main_before_pts,
        after_pts=main_after_pts,
        speed=speed,
        module=bk.name,
        side_key=bk.side_key,
        side_value=side,
        id_counter=id_counter,
    )
    lanes.extend(main_lanes)
    roadlines.extend(main_roadlines)

    branch_boundary_line_ids: list[list[str]] = []

    for local_idx, _ in enumerate(branch_boundaries):
        token = _branch_boundary_token(local_idx, branch_n + 1)
        if local_idx == branch_outside_boundary_idx:
            visibility_rule = f"outside_edge_{bk.edge_suffix}"
        elif local_idx == branch_inside_boundary_idx:
            visibility_rule = f"inside_edge_{bk.edge_suffix}"
        else:
            visibility_rule = f"interior_divider_{bk.interior_suffix}"

        roadline, id_counter = build_optional_roadline_from_points(
            id_counter,
            branch_cut_lines[local_idx],
            marking_kwargs=get_roadline_render_kwargs(
                token,
                {
                    "module": bk.name,
                    "submodule": "branch",
                    "boundary_index": local_idx,
                    bk.side_key: side,
                    f"{bk.meta_prefix}main_boundary_index": side_boundaries[local_idx],
                    "visibility_rule": visibility_rule,
                    bk.marking_s_key: float(marking_s),
                },
            ),
        )
        ids = []
        if roadline is not None:
            ids.append(roadline.id_)
            roadlines.append(roadline)
        branch_boundary_line_ids.append(ids)

    branch_lanes: list[Lane] = []

    for lane_idx in range(branch_n):
        side_lane_idx = side_lanes[lane_idx]
        lane = build_lane_from_boundaries(
            id_=id_counter,
            left_points=branch_boundaries[lane_idx],
            right_points=branch_boundaries[lane_idx + 1],
            left_roadline_ids=branch_boundary_line_ids[lane_idx],
            right_roadline_ids=branch_boundary_line_ids[lane_idx + 1],
            speed_limit=speed,
            custom_tags={
                "module": bk.name,
                "submodule": "branch",
                "lane_index": lane_idx,
                f"{bk.meta_prefix}main_lane_index": side_lane_idx,
                f"{bk.meta_prefix}main_lane_id": main_lanes[side_lane_idx].id_,
                bk.side_key: side,
            },
        )
        id_counter += 1
        lanes.append(lane)
        branch_lanes.append(lane)

    add_ordered_lane_neighbors(branch_lanes)

    for local_idx, branch_lane in enumerate(branch_lanes):
        if bk.diverges:
            link_lanes(main_lanes[side_lanes[local_idx]], branch_lane)
        else:
            link_lanes(branch_lane, main_lanes[side_lanes[local_idx]])

    main_lane_ids = tuple(lane.id_ for lane in main_lanes)
    branch_lane_ids = tuple(lane.id_ for lane in branch_lanes)
    interfaces = {
        "main_in": build_lane_interface(
            main_start_point, main_start_heading, main_n, lane_w, speed, "in", main_lane_ids
        ),
        "main_out": build_lane_interface(
            main_end_point, main_end_heading, main_n, lane_w, speed, "out", main_lane_ids
        ),
        bk.port_name_branch: build_lane_interface(
            branch_point,
            branch_heading,
            branch_n,
            lane_w,
            speed,
            "out" if bk.diverges else "in",
            branch_lane_ids,
        ),
    }

    return DraftMap.from_elements(
        lanes=lanes, roadlines=roadlines, interfaces=interfaces, next_id=id_counter
    )


class Fork:
    """One-way lane-level fork generator where traffic diverges from the main road.

    The branch geometry is computed by intersecting offset boundary polylines
    with the main road's outer edge, producing a nose point (where the branch
    inside boundary meets the main outer boundary) and a junction point (where
    the branch outside boundary meets the main outer boundary).  The main road's
    outer boundary is split around the opening; the branch lane runs from the
    junction anchor to ``branch_out``.

    Attributes:
        fork_side: Side of the main road where the branch leaves.
        taper_length: Minimum longitudinal distance reserved for the fork
            opening in metres.
        branch_length: Nominal branch length used for diverge-point inference
            in metres.
        step_size: Reference-line sampling interval in metres.
    """

    def __init__(
        self,
        fork_side: str = "right",
        taper_length: float = 65.0,
        branch_length: float = 85.0,
        step_size: float = 0.1,
    ) -> None:
        """Initialise the generator.

        Args:
            fork_side: Side where the branch leaves. Must be ``"left"`` or ``"right"``.
            taper_length: Minimum longitudinal distance reserved for the fork opening.
            branch_length: Nominal branch length for diverge-point inference.
            step_size: Reference-line sampling interval in metres.

        Raises:
            ValueError: If ``fork_side`` is not ``"left"`` or ``"right"``, or
                any length/interval parameter is non-positive.
        """
        if fork_side not in ("left", "right"):
            raise ValueError("fork_side must be 'left' or 'right'.")
        if taper_length <= 0.0:
            raise ValueError("taper_length must be positive.")
        if branch_length <= 0.0:
            raise ValueError("branch_length must be positive.")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        self.fork_side = fork_side
        self.taper_length = taper_length
        self.branch_length = branch_length
        self.step_size = step_size

    def build(
        self,
        main_start_point: np.ndarray,
        main_start_heading: float,
        main_end_point: np.ndarray,
        main_end_heading: float,
        branch_end_point: np.ndarray,
        branch_end_heading: float,
        main_lane_count: int,
        branch_lane_count: int,
        lane_width: float = 3.5,
        speed_limit: float = 50.0,
        *,
        diverge_s_ratio: float | None = None,
    ) -> DraftMap:
        """Build a fork from explicit main and branch endpoint poses."""
        main_n = int(main_lane_count)
        branch_n = int(branch_lane_count)
        lane_w = float(lane_width)
        speed = float(speed_limit)

        if main_n < 1:
            raise ValueError("main_lane_count must be >= 1.")
        if branch_n < 1:
            raise ValueError("branch_lane_count must be >= 1.")
        if branch_n > main_n:
            raise ValueError("fork requires branch_lane_count <= main_lane_count.")
        if lane_w <= 0.0:
            raise ValueError("lane_width must be positive.")

        return _build_branch_segment(
            BranchConfig(
                bk=FORK,
                side=self.fork_side,
                main_n=main_n,
                branch_n=branch_n,
                lane_w=lane_w,
                speed=speed,
                taper_length=self.taper_length,
                branch_length=self.branch_length,
                step_size=self.step_size,
                s_ratio=diverge_s_ratio,
            ),
            np.asarray(main_start_point, dtype=float),
            float(main_start_heading),
            np.asarray(main_end_point, dtype=float),
            float(main_end_heading),
            np.asarray(branch_end_point, dtype=float),
            float(branch_end_heading),
        )


class Merge:
    """One-way lane-level merge generator where traffic converges onto the main road.

    The branch geometry mirrors :class:`Fork`: branch boundaries are intersected
    with the main outer edge to find the nose and junction points, the main
    outer boundary is split, and the branch lane runs from ``branch_in`` to the
    junction anchor.

    Attributes:
        merge_side: Side of the main road where the branch enters.
        taper_length: Minimum longitudinal distance reserved for the merge
            opening in metres.
        branch_length: Nominal branch length used for merge-point inference
            in metres.
        step_size: Reference-line sampling interval in metres.
    """

    def __init__(
        self,
        merge_side: str = "right",
        taper_length: float = 65.0,
        branch_length: float = 85.0,
        step_size: float = 0.1,
    ) -> None:
        """Initialise the generator.

        Args:
            merge_side: Side where the branch enters. Must be ``"left"`` or ``"right"``.
            taper_length: Minimum longitudinal distance reserved for the merge opening.
            branch_length: Nominal branch length for merge-point inference.
            step_size: Reference-line sampling interval in metres.

        Raises:
            ValueError: If ``merge_side`` is not ``"left"`` or ``"right"``, or
                any length/interval parameter is non-positive.
        """
        if merge_side not in ("left", "right"):
            raise ValueError("merge_side must be 'left' or 'right'.")
        if taper_length <= 0.0:
            raise ValueError("taper_length must be positive.")
        if branch_length <= 0.0:
            raise ValueError("branch_length must be positive.")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        self.merge_side = merge_side
        self.taper_length = taper_length
        self.branch_length = branch_length
        self.step_size = step_size

    def build(
        self,
        main_start_point: np.ndarray,
        main_start_heading: float,
        branch_start_point: np.ndarray,
        branch_start_heading: float,
        main_end_point: np.ndarray,
        main_end_heading: float,
        main_lane_count: int,
        branch_lane_count: int,
        lane_width: float = 3.5,
        speed_limit: float = 50.0,
        *,
        merge_s_ratio: float | None = None,
    ) -> DraftMap:
        """Build a merge from explicit main and branch endpoint poses."""
        main_n = int(main_lane_count)
        branch_n = int(branch_lane_count)
        lane_w = float(lane_width)
        speed = float(speed_limit)

        if main_n < 1:
            raise ValueError("main_lane_count must be >= 1.")
        if branch_n < 1:
            raise ValueError("branch_lane_count must be >= 1.")
        if branch_n > main_n:
            raise ValueError("merge requires branch_lane_count <= main_lane_count.")
        if lane_w <= 0.0:
            raise ValueError("lane_width must be positive.")

        return _build_branch_segment(
            BranchConfig(
                bk=MERGE,
                side=self.merge_side,
                main_n=main_n,
                branch_n=branch_n,
                lane_w=lane_w,
                speed=speed,
                taper_length=self.taper_length,
                branch_length=self.branch_length,
                step_size=self.step_size,
                s_ratio=merge_s_ratio,
            ),
            np.asarray(main_start_point, dtype=float),
            float(main_start_heading),
            np.asarray(main_end_point, dtype=float),
            float(main_end_heading),
            np.asarray(branch_start_point, dtype=float),
            float(branch_start_heading),
        )
