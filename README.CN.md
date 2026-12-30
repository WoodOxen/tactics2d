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

[EN](README.md) | CN

## 关于

Tactics2D 是一个用于构建交通场景、回放实测轨迹和评估驾驶策略的开源 Python 库。

- [解析数据集](https://tactics2d.readthedocs.io/en/latest/zh/api/dataset_parser/)，[导入和转换地图](https://tactics2d.readthedocs.io/en/latest/zh/api/map/)，或自己生成路网。
- 为[交通参与者](https://tactics2d.readthedocs.io/en/latest/zh/api/participant/)选择运动模型和行为模型，在[浏览器](https://tactics2d.readthedocs.io/en/latest/zh/tutorial/browser_frontend/)中观察和录制仿真。
- 在 [Gymnasium 环境](https://tactics2d.readthedocs.io/en/latest/zh/api/envs/)中控制车辆完成泊车、赛车或实测场景回放任务。

上海交通大学 AU7043 课程使用 [AU7043 分支](https://github.com/WoodOxen/tactics2d/tree/AU7043)。

## 社区

[中文文档](https://tactics2d.readthedocs.io/en/latest/zh/) · [Discord 讨论](https://discordapp.com/widget?id=1209363816912126003&theme=system) · [反馈问题](https://github.com/WoodOxen/tactics2d/issues)

## 安装

### 1. 选择安装方式

<!-- --8<-- [start:installation] -->
在独立环境中使用 [Python 3.10–3.13](https://github.com/WoodOxen/tactics2d/blob/master/pyproject.toml)。
Linux、macOS 和 Windows 的测试组合见 [CI 配置](https://github.com/WoodOxen/tactics2d/blob/master/.github/workflows/test_modules.yml)。
例如，可运行 `conda create -n tactics2d python=3.13`，再用 `conda activate tactics2d` 激活环境。

**使用发布版**时从 PyPI 安装。

```bash
python -m pip install tactics2d
```

**开发或运行仓库示例**时从源码安装。构建扩展需要 C++ 编译器，如 GCC、Clang 或 Microsoft C++ Build Tools。

```bash
git clone https://github.com/WoodOxen/tactics2d.git
cd tactics2d
python -m pip install -e .
```

加上 `-e` 后，修改 Python 源码无需重新安装。使用 uv 时可运行 `uv pip install -e .`。
安装完成后，用 `python -m pip show tactics2d` 检查版本。
<!-- --8<-- [end:installation] -->

### 2. 准备数据集

原始数据按各自的许可协议单独分发。请从[数据集页面](docs/dataset_support/index.md)找到官方下载链接，将本地路径传给解析器，或在 `tactics2d/data` 下建立软链接。

申请 highD、inD、rounD、exiD 或 INTERACTION 数据集时如需帮助，可以在 QQ 群交流。

### 3. 运行教程

用 Jupyter 打开[教程](docs/tutorial)。[泊车训练示例](docs/tutorial/train_parking_demo.ipynb)基于 [HOPE](https://github.com/jiamiya/HOPE)，额外需要 PyTorch、TensorBoard 和 `rllib` 子模块。在仓库根目录运行以下命令拉取子模块，默认远程地址使用 SSH。

```bash
git submodule update --init --recursive docs/tutorial/rllib
```

### 4. 运行测试

在源码目录安装测试依赖。以下命令运行无需私有数据的测试。

```bash
python -m pip install -r tests/requirements.txt
python -m pytest tests -q -m "not private_data"
```

CI 使用 `python -m pip install -e ".[test]"` 安装含 PyTorch 的测试依赖。按模块、冒烟、全量或并行运行的命令及覆盖率选项见[测试指南](tests/README.md#what-to-run)。

运行完整测试时，将样本放在 `tactics2d/data/` 下，或将 `TACTICS2D_DATA_ROOT` 指向 `trajectory_sample` 目录。`map` 目录与它同级。WOMD 集成测试需要训练、验证和交互验证三个分片。测试不会自动下载数据。

本地测试会跳过未安装的数据集。设置 `TEST_SUITE=full` 可沿用完整 CI 对解析器样本目录的检查。若 WOMD 目录存在但缺少分片，两种模式下对应的测试都会失败。

#### 测试来自 Fork 的 PR

添加 `safe to test` 标签会允许当前提交的代码读取私有地图和轨迹样本。只有具备写入或更高权限的维护者才能授权。添加前请审核完整改动，包括构建脚本、测试和工作流。推送新提交或重新打开 PR 后，需要重新审核，移除并重新添加标签。

[Test reviewed fork](.github/workflows/test_fork.yml) 使用默认分支的工作流，仓库的 [Actions 策略](https://docs.github.com/en/actions/concepts/about-actions-policies)需允许 `pull_request_target`。只有拉取样本的步骤使用 `TRAJ_DATA_SCP`。Ubuntu 运行器在断网容器中执行外部代码，使用 Python 3.11 和默认分支指定的 CPU 依赖。容器不接收密钥。缺少模型权重时，依赖这些权重的测试会跳过。工作流公开测试结果，不发布测试日志、产物或覆盖率。运行时长和成败仍然可见，授权前务必审核代码。

合并前请在 **Test reviewed fork** 中核对提交 SHA 和测试结果。**Test Modules (pull_request)** 会等待该结果，但外部 PR 可以修改自己的工作流。

## Demo

| Argoverse 2 路口 | INTERACTION 环岛 |
| --- | --- |
| ![路口回放](docs/assets/replay_dataset/argoverse_sample.gif) | ![环岛回放](docs/assets/replay_dataset/DR_DEU_Roundabout_OF.gif) |

[更多数据集回放](docs/dataset_support/index.md) · [纯追踪控制器赛车示例](docs/tutorial/racing_pure_pursuit_demo.ipynb)

## 引用

如在研究中使用 Tactics2D，请引用[正式论文（BibTeX）](README.md#citation)。相关研究见[基于 Tactics2D 的工作](README.md#works-based-on-tactics2d)。
