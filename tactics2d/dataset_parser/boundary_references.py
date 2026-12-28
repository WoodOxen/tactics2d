# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve lane boundaries while retaining missing source identifiers."""


def resolve_boundary_ids(line_ids, roadlines, tags):
    """Keep live references in line_ids and record unavailable source IDs by side."""
    for side, ids in line_ids.items():
        missing = [key for key in ids if key not in roadlines]
        if missing:
            tags.setdefault("missing_line_ids", {})[side] = missing
            line_ids[side] = [key for key in ids if key in roadlines]
