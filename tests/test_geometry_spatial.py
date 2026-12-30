# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the spatial geometry utilities."""

import numpy as np
import pytest

from tactics2d.geometry.spatial import (
    as_point,
    central_diff,
    central_logical_and,
    oriented_box_corners,
    rounded_box_distance,
)

PARKED = (0.0, 0.0, 0.0, 4.0, 2.0)


@pytest.mark.math
@pytest.mark.parametrize("bad", [[1.0], [1.0, 2.0, 3.0], 1.0])
def test_as_point_rejects_input_that_is_not_a_pair(bad):
    """Inputs that are not two-element vectors are rejected by name."""
    with pytest.raises(ValueError, match="origin must have shape"):
        as_point(bad, name="origin")


@pytest.mark.math
def test_central_diff_pads_both_ends():
    differences = central_diff(np.array([1.0, 2.0, 4.0, 7.0, 11.0]))
    np.testing.assert_allclose(differences, [np.nan, 1.5, 2.5, 3.5, np.nan])
    np.testing.assert_allclose(
        central_diff(np.array([[0.0, 1.0, 3.0]]), pad_value=0.0), [[0.0, 1.5, 0.0]]
    )


@pytest.mark.math
def test_central_logical_and_requires_both_neighbors():
    """A flag survives only when the samples on either side of it are set."""
    combined = central_logical_and(np.array([True, True, False, True, True]))

    np.testing.assert_array_equal(combined, [False, False, True, False, False])
    assert combined.dtype == np.bool_


@pytest.mark.math
def test_oriented_box_corner_order():
    """Corners run counterclockwise from the front right in each pose."""
    east = [[2, -1], [2, 1], [-2, 1], [-2, -1]]
    north = [[11, 2], [9, 2], [9, -2], [11, -2]]
    np.testing.assert_allclose(oriented_box_corners(*PARKED), east)

    corners = oriented_box_corners([0, 10], [0, 0], [0, np.pi / 2], 4, 2)
    np.testing.assert_allclose(corners, [east, north])


@pytest.mark.math
def test_rounded_box_signed_distances():
    ahead = (10.0, 0.0, 0.0, 4.0, 2.0)
    intruding = (1.0, 0.0, 0.0, 4.0, 2.0)
    touching = (4.0, 2.0, 0.0, 4.0, 2.0)

    assert rounded_box_distance(PARKED, touching, rounding=0) == pytest.approx(0)
    distances = rounded_box_distance(PARKED, [ahead, intruding, touching])

    # The two 0.7 m corner arcs have centers 1.4 m apart on each axis.
    corner_gap = 1.4 * (np.sqrt(2) - 1)
    np.testing.assert_allclose(distances, [6.0, -2.0, corner_gap])
