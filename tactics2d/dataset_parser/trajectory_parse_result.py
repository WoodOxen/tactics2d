# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Represent participants and their recorded time range."""

from math import inf
from typing import NamedTuple


class TrajectoryParseResult(NamedTuple):
    """Return a recording selection as a pair of named fields.

    Attributes:
        participants: Participants keyed by the dataset-specific participant ID.
        time_range: Inclusive first and last selected timestamps in milliseconds,
            or ``(inf, -inf)`` when the selection contains no frames.
    """

    participants: dict
    time_range: tuple[float, float] = (inf, -inf)
