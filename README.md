![Tactics2D LOGO](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/Tactics_LOGO_long.jpg)

# Tactics2D: A Reinforcement Learning Environment Library for Driving Decision-making

[![Codacy](https://app.codacy.com/project/badge/Grade/2bb48186b56d4e3ab963121a5923d6b5)](https://app.codacy.com/gh/WoodOxen/tactics2d/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Codecov](https://codecov.io/gh/WoodOxen/tactics2d/graph/badge.svg?token=X81Z6AOIMV)](https://codecov.io/gh/WoodOxen/tactics2d)
![Test Modules](https://github.com/WoodOxen/tactics2d/actions/workflows/test_modules.yml/badge.svg?)
[![Read the Docs](https://img.shields.io/readthedocs/tactics2d)](https://tactics2d.readthedocs.io/en/latest/)

[![Downloads](https://img.shields.io/pypi/dm/tactics2d)](https://pypi.org/project/tactics2d/)
[![Discord](https://img.shields.io/discord/1209363816912126003)](https://discordapp.com/widget?id=1209363816912126003&theme=system)

[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Github license](https://img.shields.io/github/license/WoodOxen/tactics2d)](https://github.com/WoodOxen/tactics2d/blob/master/LICENSE)

EN | [CN](README.CN.md)

## About

Tactics2D is an open-source Python library for building traffic scenarios, replaying recorded trajectories and evaluating driving policies.

- [Read a dataset](https://tactics2d.readthedocs.io/en/latest/api/dataset_parser/), [import or convert a map](https://tactics2d.readthedocs.io/en/latest/api/map/), or generate a road network.
- Choose motion and behavior models for [traffic participants](https://tactics2d.readthedocs.io/en/latest/api/participant/), then [view and record a simulation](https://tactics2d.readthedocs.io/en/latest/tutorial/browser_frontend/).
- Test parking, racing and ego control in recorded scenarios with [Gymnasium environments](https://tactics2d.readthedocs.io/en/latest/api/envs/).

Students in Shanghai Jiao Tong University's AU7043 course use the [AU7043 branch](https://github.com/WoodOxen/tactics2d/tree/AU7043).

## Community

[Documentation](https://tactics2d.readthedocs.io/en/latest/) · [Discuss on Discord](https://discordapp.com/widget?id=1209363816912126003&theme=system) · [Report an issue](https://github.com/WoodOxen/tactics2d/issues)

## Installation

### 1. Choose an installation method

<!-- --8<-- [start:installation] -->
Use [Python 3.10–3.13](https://github.com/WoodOxen/tactics2d/blob/master/pyproject.toml) in an isolated environment.
The [CI workflow](https://github.com/WoodOxen/tactics2d/blob/master/.github/workflows/test_modules.yml) lists the tested Linux, macOS and Windows configurations.
With Conda, run `conda create -n tactics2d python=3.13` and then `conda activate tactics2d`.

**For the published release**, install from PyPI.

```bash
python -m pip install tactics2d
```

**For development or repository examples**, install from source. Building the extensions requires a C++ compiler such as GCC, Clang or Microsoft C++ Build Tools.

```bash
git clone https://github.com/WoodOxen/tactics2d.git
cd tactics2d
python -m pip install -e .
```

The `-e` flag makes Python edits take effect without reinstalling. With uv, use `uv pip install -e .`.
Check the installed version with `python -m pip show tactics2d`.
<!-- --8<-- [end:installation] -->

### 2. Dataset Preparation

Datasets are distributed separately under their own licenses. Follow the official download links on the [dataset page](docs/dataset_support/index.md) and pass the local path to the parser.

### 3. Run a tutorial

Open the [tutorials](docs/tutorial) in Jupyter. The [parking training example](docs/tutorial/train_parking_demo.ipynb) based on [HOPE](https://github.com/jiamiya/HOPE) also needs PyTorch, TensorBoard and the `rllib` submodule. Fetch it from the repository root using the configured SSH remote.

```bash
git submodule update --init --recursive docs/tutorial/rllib
```

### 4. Running tests

From the source checkout, install the test dependencies and run the suite that needs no private data.

```bash
python -m pip install -r tests/requirements.txt
python -m pytest tests -q -m "not private_data"
```

CI installs the test extra, including PyTorch, with `python -m pip install -e ".[test]"`. See the [test guide](tests/README.md#what-to-run) for module, smoke, full and parallel runs and coverage options.

For the full suite, install the samples under `tactics2d/data/` or set `TACTICS2D_DATA_ROOT` to the `trajectory_sample` directory with `map` alongside it. The WOMD integration tests use the training, validation and interactive validation shards. Tests do not download data.

Local tests skip uninstalled datasets. Set `TEST_SUITE=full` to require the sample directories used by the parser tests, as in CI. If the WOMD directory exists, a missing shard fails its test in either mode.

#### Testing pull requests from forks

Applying `safe to test` lets the current fork commit read private map and trajectory samples. Only maintainers with write access or higher should apply it, after reviewing the entire commit, including build scripts, tests and workflows. A push or a reopened PR requires another review. Remove and reapply the label to authorize the new run.

[Test reviewed fork](.github/workflows/test_fork.yml) runs from the default branch and requires [Actions policies](https://docs.github.com/en/actions/concepts/about-actions-policies) to allow `pull_request_target`. Only the sample checkout uses `TRAJ_DATA_SCP`. The fork runs offline on Ubuntu with Python 3.11, CPU dependencies from the default branch and no credentials. Tests that require unavailable model checkpoints are skipped. The workflow publishes the result without test logs, artifacts or coverage. Timing and pass/fail are observable, so review the code before granting access.

Check the commit SHA and result in **Test reviewed fork** before merging. The **Test Modules (pull_request)** check waits for that result, but the fork can change its own PR workflow.

## Demo

| Argoverse 2 intersection | INTERACTION roundabout |
| --- | --- |
| ![Intersection replay](docs/assets/replay_dataset/argoverse_sample.gif) | ![Roundabout replay](docs/assets/replay_dataset/DR_DEU_Roundabout_OF.gif) |

[More dataset replays](docs/dataset_support/index.md) · [Racing with a pure pursuit controller](docs/tutorial/racing_pure_pursuit_demo.ipynb)

## Citation

If you find `tactics2d` useful, please cite this in your publication.

<!-- --8<-- [start:citation] -->
```bibtex
@article{li2024tactics2d,
  title={Tactics2D: A Highly Modular and Extensible Simulator for Driving Decision-Making},
  author={Li, Yueyuan and Zhang, Songan and Jiang, Mingyang and Chen, Xingyuan and Yang, Jing and Qian, Yeqiang and Wang, Chunxiang and Yang, Ming},
  journal={IEEE Transactions on Intelligent Vehicles},
  year={2024},
  publisher={IEEE}
}
```
<!-- --8<-- [end:citation] -->

## Works Based on Tactics2D

<!-- --8<-- [start:hope] -->
Jiang, Mingyang\*, Li, Yueyuan\*, Zhang, Songan, et al. "[HOPE: A Reinforcement Learning-based Hybrid Policy Path Planner for Diverse Parking Scenarios](https://arxiv.org/abs/2405.20579)." *IEEE Transactions on Intelligent Transportation Systems* (2025). (\*Co-first author) | [Code](https://github.com/jiamiya/HOPE) | [Demo](https://www.youtube.com/watch?v=62w9qhjIuRI)
<!-- --8<-- [end:hope] -->
