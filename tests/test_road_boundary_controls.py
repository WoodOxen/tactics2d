# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for road boundary repair controls."""

import json
from pathlib import Path

import numpy as np
import pytest

from tactics2d.geometry.polyline import chaikin
from tactics2d.map.generator.road_segment.boundary import (
    build_road_boundaries,
    build_road_boundaries_with_controls,
)


@pytest.mark.parametrize(
    ("points", "strategy", "controls"),
    [
        ([[0, 0], [30, 0]], None, None),
        ([[0, 0], [5, 0], [5, 1], [8, 0], [18, 7]], "simplify_1m", [[0, 0], [8, 0], [18, 7]]),
        ([[0, 0], [80, 80], [0, 80], [80, 0]], "linearized_reference", [[0, 0], [80, 0]]),
    ],
)
def test_selected_road_controls(points, strategy, controls):
    source = np.array(points, dtype=float)
    reference, boundaries, repair, selected = build_road_boundaries_with_controls(source, 1, 1)
    regular, regular_boundaries, regular_repair = build_road_boundaries(source, 1, 1)
    assert regular_repair == repair == strategy
    np.testing.assert_array_equal(reference, regular)
    assert len(boundaries) == len(regular_boundaries)
    for actual, expected in zip(boundaries, regular_boundaries):
        np.testing.assert_array_equal(actual, expected)
    if controls is None:
        assert selected is None
    else:
        np.testing.assert_array_equal(selected, controls)
        np.testing.assert_array_equal(reference, chaikin(selected))
        assert not np.shares_memory(selected, reference)
        assert not np.shares_memory(selected, source)


def test_repaired_retained_interval_has_no_whole_road_controls():
    fixture = Path(__file__).parent / "fixtures/retained_road_interface.json"
    data = json.loads(fixture.read_text())
    _, _, strategy, selected = build_road_boundaries_with_controls(
        np.array(data["reference"]), *data["counts"], retained_interval=data["interval"]
    )
    assert strategy == "retained_simplify_0.25m"
    assert selected is None
