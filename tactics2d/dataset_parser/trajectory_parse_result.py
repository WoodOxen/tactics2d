# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Represent participants and their recorded time range."""

from math import inf
from typing import NamedTuple


class TrajectoryParseResult(NamedTuple):
    """Result of `parse_trajectory()` for one recording or scenario.

    Read the fields by name or unpack the pair in the order shown below.
    When no frames match, the result is `({}, (inf, -inf))`. Check that
    `participants` is nonempty before building a scenario.

    Attributes:
        participants: Dictionary keyed by each participant's `id_`.
        time_range: First and last selected timestamps in milliseconds, both inclusive.
    """

    participants: dict
    time_range: tuple[float, float] = (inf, -inf)
