# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build road transition boundaries."""

from __future__ import annotations

import numpy as np

from tactics2d.geometry import polyline


def compute_transition_offsets(
    start_lane_count: int,
    end_lane_count: int,
    lane_width: float,
    end_boundary_offsets: np.ndarray,
    change_side: str = "both",
) -> tuple[np.ndarray, np.ndarray]:
    """Align the boundary offsets of two road cross-sections."""
    maximum_lane_count = max(start_lane_count, end_lane_count)
    end_offsets = np.asarray(end_boundary_offsets, dtype=float)
    half_width = start_lane_count * lane_width / 2.0
    start_offsets = np.array(
        [half_width - index * lane_width for index in range(start_lane_count + 1)], dtype=float
    )

    def padding(extra: int) -> tuple[int, int]:
        if change_side == "left":
            return extra, 0
        if change_side == "right":
            return 0, extra
        left = extra // 2
        return left, extra - left

    def pad(offsets: np.ndarray, lane_count: int) -> np.ndarray:
        if len(offsets) == maximum_lane_count + 1:
            return offsets
        left, right = padding(maximum_lane_count - lane_count)
        result = np.empty(maximum_lane_count + 1, dtype=float)
        result[left : left + len(offsets)] = offsets
        result[:left] = offsets[0]
        result[left + len(offsets) :] = offsets[-1]
        return result

    return pad(start_offsets, start_lane_count), pad(end_offsets, end_lane_count)


def build_transition_boundaries(
    reference: np.ndarray, start_offsets: np.ndarray, end_offsets: np.ndarray
) -> np.ndarray:
    """Interpolate aligned boundary offsets along one reference line."""
    cumulative = polyline.arc_lengths(reference)
    total = cumulative[-1]
    stations = np.zeros(len(reference)) if total < 1e-9 else cumulative / total
    blend = stations**3 * (6.0 * stations**2 - 15.0 * stations + 10.0)
    normals = polyline.left_normals(reference)
    offsets = start_offsets[:, None] + (end_offsets - start_offsets)[:, None] * blend
    return reference[None, :, :] + offsets[:, :, None] * normals[None, :, :]
