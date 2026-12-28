#!/usr/bin/env bash
# Run only inside the disposable offline test container.
set -euo pipefail

mkdir -p "$HOME"
cd "$(mktemp -d)"
tar -xzf /source.tar.gz --strip-components=1 --no-same-owner
# Extract the private samples into the disposable working tree.
mkdir tactics2d/data
tar -xf /samples.tar --no-same-owner -C tactics2d/data
python -m pip install --user --no-build-isolation --no-deps -e .
mkdir -p tests/runtime
TEST_SUITE=full python -m pytest tests
