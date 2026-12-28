# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convert map speed limits to metres per second."""

import logging
from typing import Optional

_SPEED_UNITS = ("km/h", "mi/h", "m/s", "mph")


def speed_limit_mps(speed_limit: Optional[float], unit: str) -> Optional[float]:
    """Keep SI values, round converted limits to 0.001 m/s and warn on unknown units."""
    if unit not in _SPEED_UNITS:
        logging.warning(
            "Invalid speed limit unit %s. The legal units types are %s",
            unit,
            ", ".join(_SPEED_UNITS),
        )
        return None
    if speed_limit is None or unit == "m/s":
        return speed_limit
    return round(speed_limit / (3.6 if unit == "km/h" else 2.237), 3)
