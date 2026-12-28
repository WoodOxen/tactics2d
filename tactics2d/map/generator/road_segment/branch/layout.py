# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build shared fork and merge branch geometry."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, NamedTuple

import numpy as np

from tactics2d.geometry import polyline, spatial

_DIVERGE_LOWER: float = 0.15
_DIVERGE_UPPER: float = 0.82
_MERGE_LOWER: float = 0.18
_MERGE_UPPER: float = 0.85
_BRANCH_OFFSET_FACTOR: float = 0.45


class _BranchKind(NamedTuple):
    """Static configuration that distinguishes fork from merge geometry.

    Attributes:
        name: Module name (``"fork"`` or ``"merge"``), used in tags and errors.
        cut_dir: Polyline cut direction after the intersection point.
        pick: Which intersection to use when a branch boundary crosses the main
            outer boundary (``"first_on_line1"`` for fork, ``"last_on_line1"``
            for merge).
        meta_prefix: Prefix for cross-reference custom-tag keys
            (``"source_"`` or ``"target_"``).
        side_key: Custom-tag key for the branch side (``"fork_side"`` or
            ``"merge_side"``).
        marking_s_key: Custom-tag key for the branch-opening arc-length
            annotation.
        edge_suffix: Suffix appended to ``"outside_edge_"`` and
            ``"inside_edge_"`` visibility-rule tags.
        interior_suffix: Suffix appended to ``"interior_divider_"`` tags.
        port_name_branch: Name of the branch interface.
        diverges: ``True`` for fork (traffic splits off); ``False`` for merge
            (traffic joins).
        choose_s: Function that picks the branch-opening arc-length position.
    """

    name: str
    cut_dir: str
    pick: str
    meta_prefix: str
    side_key: str
    marking_s_key: str
    edge_suffix: str
    interior_suffix: str
    port_name_branch: str
    diverges: bool
    choose_s: Callable


def _choose_branch_s(
    diverges: bool,
    main_center: np.ndarray,
    branch_point: np.ndarray,
    taper_length: float,
    branch_length: float,
) -> float:
    """Choose the branch diverge or merge arc-length position on the main reference line.

    For diverge (fork), backs off from the nearest point; for converge (merge),
    advances past it.  The result is clamped to the corresponding safe interval.

    Args:
        diverges: ``True`` for fork (back off), ``False`` for merge (advance).
        main_center: Sampled main-road centerline points.
        branch_point: Nominal branch-socket position in world coordinates.
        taper_length: Minimum longitudinal taper length reserved for the opening.
        branch_length: Nominal branch length used to estimate the offset distance.

    Returns:
        Arc-length position on the main centerline in metres.

    Note:
        The valid s-range is controlled by four module-level fraction constants
        (expressed as a proportion of the total main-road length):

        * ``_DIVERGE_LOWER`` = 0.15, ``_DIVERGE_UPPER`` = 0.82 — for fork, the
          diverge point is constrained to the middle 67 % of the main road.
          The 15 % head room prevents the opening from starting at the very
          beginning of the segment; the 18 % tail room keeps the branch nose
          visible before the exit socket.
        * ``_MERGE_LOWER`` = 0.18, ``_MERGE_UPPER`` = 0.85 — the symmetric bounds
          for merge; slightly tighter at the head end so the branch has room to
          approach from upstream.
        * ``_BRANCH_OFFSET_FACTOR`` = 0.45 — scales ``branch_length`` into a
          longitudinal upstream/downstream offset so the inferred s-position
          lands upstream (fork) or downstream (merge) of the branch socket's
          nearest point on the main centerline, rather than right at it.
    """
    total = polyline.arc_length(main_center)
    offset = max(float(taper_length), float(branch_length) * _BRANCH_OFFSET_FACTOR)
    if diverges:
        lower, upper = total * _DIVERGE_LOWER, total * _DIVERGE_UPPER
        s = polyline.project_arc_length(main_center, branch_point) - offset
    else:
        lower, upper = total * _MERGE_LOWER, total * _MERGE_UPPER
        s = polyline.project_arc_length(main_center, branch_point) + offset
    if upper <= lower:
        return total * 0.5
    return float(np.clip(s, lower, upper))


FORK = _BranchKind(
    name="fork",
    cut_dir="after",
    pick="first_on_line1",
    meta_prefix="source_",
    side_key="fork_side",
    marking_s_key="branch_marking_start_s",
    edge_suffix="from_origin",
    interior_suffix="from_midpoint",
    port_name_branch="branch_out",
    diverges=True,
    choose_s=partial(_choose_branch_s, True),
)

MERGE = _BranchKind(
    name="merge",
    cut_dir="before",
    pick="last_on_line1",
    meta_prefix="target_",
    side_key="merge_side",
    marking_s_key="branch_marking_end_s",
    edge_suffix="until_merge",
    interior_suffix="until_midpoint",
    port_name_branch="branch_in",
    diverges=False,
    choose_s=partial(_choose_branch_s, False),
)


@dataclass
class BranchConfig:
    """Resolved runtime parameters for a fork or merge branch segment.

    Bundles all non-interface, non-id arguments so :func:`build_branch_segment`
    has a single config argument instead of a flat list of scalars.

    Attributes:
        bk: Structural configuration distinguishing fork from merge.
        side: Side of the main road where the branch connects
            (``"left"`` or ``"right"``).
        main_n: Resolved main-road lane count.
        branch_n: Resolved branch lane count.
        lane_w: Resolved lane width in metres.
        speed: Resolved main-road speed limit in km/h.
        taper_length: Minimum longitudinal distance reserved for the opening.
        branch_length: Nominal branch length for s-position inference in metres.
        step_size: Reference-line sampling interval in metres.
        s_ratio: Optional normalised branch position in ``[0, 1]``.
    """

    bk: _BranchKind
    side: str
    main_n: int
    branch_n: int
    lane_w: float
    speed: float
    taper_length: float
    branch_length: float
    step_size: float
    s_ratio: float | None = None


def branch_side_indices(
    main_lane_count: int, branch_lane_count: int, side: str
) -> tuple[list[int], list[int]]:
    """Return lane and boundary indices for the side branch on the main road.

    Args:
        main_lane_count: Number of lanes on the main road.
        branch_lane_count: Number of lanes on the branch.
        side: ``"left"`` or ``"right"``.

    Returns:
        A tuple ``(lane_indices, boundary_indices)`` where boundary indices
        include one extra entry on the far side of the branch lanes.

    """
    if side == "right":
        start = main_lane_count - branch_lane_count
        lane_idxs = list(range(start, main_lane_count))
    else:
        lane_idxs = list(range(branch_lane_count))
    return lane_idxs, lane_idxs + [lane_idxs[-1] + 1]


def branch_outer_point(
    main_boundaries: list[np.ndarray],
    side_boundaries: list[int],
    s_on_main: float,
    main_length: float,
    side: str,
    branch_n: int,
    lane_w: float,
    heading: float,
) -> np.ndarray:
    """Return the branch reference-line anchor on the outer main boundary.

    Projects ``s_on_main`` proportionally onto the outer boundary polyline,
    then offsets inward by half the branch-road width so the branch centre
    line starts at the correct lateral position.

    Args:
        main_boundaries: Offset boundary polylines indexed 0 (left) to
            ``lane_count`` (right).
        side_boundaries: Boundary indices belonging to the branch side,
            as returned by :func:`_side_indices`.
        s_on_main: Diverge/merge arc-length position on the main centerline.
        main_length: Total arc length of the main centerline in metres.
        side: ``"right"`` or ``"left"``.
        branch_n: Number of branch lanes.
        lane_w: Lane width in metres.
        heading: Main-road heading at the diverge/merge point in radians.

    Returns:
        Anchor point ``(x, y)`` for the branch centerline.
    """
    outer_idx = side_boundaries[-1] if side == "right" else side_boundaries[0]
    boundary = main_boundaries[outer_idx]
    boundary_total = polyline.arc_length(boundary)
    boundary_s = 0.0 if main_length < 1e-9 else s_on_main / main_length * boundary_total
    outer_pt = polyline.point_at_arc_length(boundary, boundary_s)

    if side == "right":
        inward_normal = spatial.left_normal(heading)
    else:
        inward_normal = np.array([np.sin(heading), -np.cos(heading)], dtype=float)

    return outer_pt + inward_normal * (branch_n * lane_w / 2.0)
