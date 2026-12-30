# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Browser frame handling without a WebGL context or network access."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.display
def test_web_frames():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the browser frame tests")
    script = Path(__file__).with_name("web_frames.mjs")
    subprocess.run([node, "--experimental-vm-modules", script], check=True, timeout=30)
