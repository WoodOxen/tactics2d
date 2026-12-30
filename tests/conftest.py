# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Conftest implementation."""

import gc
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from tactics2d.dataset_parser import DLPParser, WOMDParser
from tactics2d.participant.element import Vehicle

# Set environment variables before test modules import model and rendering code.
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHON_SKIP_TKINTER"] = "1"
# Pygame probes audio devices on every initialization, even for headless rendering.
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
# The default test suite is device-independent and must exercise the CPU path
# even on developer machines or self-hosted runners that expose a GPU.  Tests
# that explicitly validate CUDA can opt in from a separate process.
os.environ["CUDA_VISIBLE_DEVICES"] = ""


@pytest.fixture(scope="session")
def trajectory_root():
    """Return the directory containing the installed trajectory samples."""
    default = Path(__file__).resolve().parents[1] / "tactics2d/data/trajectory_sample"
    return Path(os.environ.get("TACTICS2D_DATA_ROOT", default)).absolute()


@pytest.fixture(scope="session")
def sample_path(trajectory_root):
    """Locate optional local samples. Full CI requires the configured data checkout."""

    def locate(name):
        path = trajectory_root / name
        if not path.exists():
            if os.environ.get("TEST_SUITE") == "full":
                pytest.fail(f"Required sample missing: {path}")
            pytest.skip(f"Local sample not installed: {path}")
        return path

    return locate


@pytest.fixture
def bulk_recording():
    """Reduce cyclic scans while millions of recorded states are still live."""
    original = gc.get_threshold()
    if 0 < original[0] < 100_000:
        gc.set_threshold(100_000, *original[1:])
    try:
        yield
    finally:
        gc.set_threshold(*original)


@pytest.fixture
def roundtrip_map():
    """Save and reload a parsed map in a one-frame scenario with an ego vehicle."""
    from tactics2d.participant.trajectory import State
    from tactics2d.scenario import Scenario, ScenarioBuilder

    def _roundtrip_map(map_, path):
        vehicle = Vehicle("AV", length=4, width=2)
        vehicle.add_state(State(frame=0, x=5, y=0, heading=0))
        scene = ScenarioBuilder({"AV": vehicle}, map_).build(
            start_time_ms=0, duration_s=0.1, fps=10, ego_id="AV"
        )
        scene.save(path)
        return Scenario.load(path).map_

    return _roundtrip_map


@pytest.fixture(scope="session")
def dlp_recording(trajectory_root, sample_path, tmp_path_factory):
    """Share the recording index across full and windowed reads."""
    folder = trajectory_root / "DLP"
    if not (folder / "DJI_0012_frames.json").is_file():
        target = tmp_path_factory.mktemp("dlp")
        with ZipFile(sample_path("DLP.zip")) as archive:
            archive.extractall(target)
        folder = target / "DLP"
    return DLPParser(), folder


@pytest.fixture(scope="session")
def womd_behavior_scene(trajectory_root):
    """Load a small shared vehicle scene from the WOMD parser fixture."""

    sample_root = trajectory_root / "WOMD"
    shard = "uncompressed_scenario_validation_validation.tfrecord-00001-of-00150"
    if not (sample_root / shard).is_file():
        pytest.skip(f"WOMD behavior sample is not present under {sample_root}.")

    parser = WOMDParser()
    participants, _ = parser.parse_trajectory(0, file=shard, folder=str(sample_root))
    map_ = parser.parse_map(0, file=shard, folder=str(sample_root))
    controlled_ids = [
        agent_id
        for agent_id, participant in participants.items()
        if isinstance(participant, Vehicle)
        and participant.tracks_to_predict
        and len(participant.trajectory.frames) >= 91
    ][:3]
    if len(controlled_ids) < 3:
        pytest.fail("The WOMD behavior sample must contain three complete target vehicles.")

    return ({agent_id: participants[agent_id] for agent_id in controlled_ids}, map_, controlled_ids)


def pytest_addoption(parser):
    """Register optional local test-suite switches."""

    parser.addoption(
        "--run-bits-workflow",
        action="store_true",
        default=False,
        help="run BITS training/evaluation workflow tests",
    )


def pytest_configure(config):
    """Configure matplotlib backend before any tests run."""

    try:
        import matplotlib

        # Force Agg backend even if matplotlib was already imported
        matplotlib.use("Agg", force=True)
        # Also set rcParams to ensure no GUI backend is used
        matplotlib.rcParams["backend"] = "Agg"
    except ImportError:
        pass


def pytest_collection_modifyitems(config, items):
    """Skip resource-dependent BITS workflow tests unless explicitly requested."""

    if config.getoption("--run-bits-workflow"):
        return
    skip_workflow = pytest.mark.skip(reason="BITS workflow tests require --run-bits-workflow")
    for item in items:
        if "bits_workflow" in item.keywords:
            item.add_marker(skip_workflow)
