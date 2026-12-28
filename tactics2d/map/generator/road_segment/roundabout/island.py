# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build roundabout splitter islands."""

from typing import Any

import numpy as np
from shapely.geometry import Polygon

from tactics2d.geometry import spatial
from tactics2d.map.element import Area


def build_splitter_islands(
    *, center: np.ndarray, arms: list[dict[str, Any]], outer_ring_radius: float, id_counter: int
) -> tuple[list[Area], int]:
    """Build one median island between each arm's entry and exit lanes."""
    islands = []
    for arm_index, arm in enumerate(arms):
        direction = spatial.heading_unit(float(arm["heading_outward"]))
        tip = np.asarray(center, dtype=float) + outer_ring_radius * direction
        incoming_side = np.asarray(arm["in_point"], dtype=float)
        outgoing_side = np.asarray(arm["out_point"], dtype=float)
        shape = Polygon([tip, incoming_side, outgoing_side])
        islands.append(
            Area(
                id_=str(id_counter),
                geometry=shape,
                subtype="traffic_island",
                color="#A8B5A2",
                inferred_participants=[],
                custom_tags={"module": "roundabout", "role": "splitter_island", "arm": arm_index},
            )
        )
        id_counter += 1
    return islands, id_counter
