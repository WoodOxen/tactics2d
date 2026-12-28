![Tactics2D LOGO](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/Tactics_LOGO_long.jpg)

# Tactics2D: A Reinforcement Learning Environment Library for Driving Decision-making

[![Codacy](https://app.codacy.com/project/badge/Grade/2bb48186b56d4e3ab963121a5923d6b5)](https://app.codacy.com/gh/WoodOxen/tactics2d/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Codecov](https://codecov.io/gh/WoodOxen/tactics2d/graph/badge.svg?token=X81Z6AOIMV)](https://codecov.io/gh/WoodOxen/tactics2d)
![Test Modules](https://github.com/WoodOxen/tactics2d/actions/workflows/test_modules.yml/badge.svg?)
[![Read the Docs](https://img.shields.io/readthedocs/tactics2d)](https://tactics2d.readthedocs.io/en/latest/)

[![Downloads](https://img.shields.io/pypi/dm/tactics2d)](https://pypi.org/project/tactics2d/)
[![Discord](https://img.shields.io/discord/1209363816912126003)](https://discordapp.com/widget?id=1209363816912126003&theme=system)

![python-version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Github license](https://img.shields.io/github/license/WoodOxen/tactics2d)](https://github.com/WoodOxen/tactics2d/blob/master/LICENSE)

[EN](README.md) | CN

## 关于

> [!note]
> 这个仓库为上海交通大学研究生课程AU7043提供了支持。
>
> **请各位同学切换到AU7043分支。使用`git clone`指令安装Tactics2D。在上课期间，仓库可能更新！**

`tactics2d` 是一个开源的 Python 库，专为自动驾驶中的强化学习决策模型开发与评估提供多样且具有挑战性的交通场景。tactics2d 具备以下核心特性：

- **兼容性**
  - 📦 轨迹数据集：支持无缝导入多种真实世界轨迹数据集，包括 Argoverse、Dragon Lake Parking (DLP)、INTERACTION、LevelX 系列（HighD、InD、RounD、ExiD）、NuPlan 以及 Waymo Open Motion Dataset (WOMD)，涵盖轨迹解析和地图信息。
  - 📄 地图格式：支持解析和转换常用的开放地图格式，如 OpenDRIVE、Lanelet2 风格的 OpenStreetMap (OSM)，以及 SUMO roadnet。
- **可定制性**
  - 🚗 交通参与者：支持创建新的交通参与者类别，可自定义物理属性、动力学/运动学模型及行为模型。
  - 🚧 道路元素：支持定义新的道路元素，重点支持各类交通规则相关设置。
- **多样性**
  - 🛣️ 交通场景：内置大量遵循 `gym` 架构的交通场景仿真环境，包括高速公路、并线、无信号/有信号路口、环形交叉口、停车场以及赛车道等。
  - 🚲 交通参与者：提供多种内置交通参与者，具备真实的物理参数，详细说明可参考[此处](https://tactics2d.readthedocs.io/en/latest/api/participant/#templates-for-traffic-participants)。
  - 📷 传感器：提供鸟瞰图（BEV）语义分割 RGB 图像和单线激光雷达点云作为模型输入。
- **可视化**：提供用户友好的可视化工具，可实时渲染交通场景及参与者，并支持录制与回放交通过程。
- **可靠性**：单元测试与集成测试检查轨迹解析、地图几何和仿真行为，详见[测试选择指南](tests/README.md)。

如需进一步了解 `tactics2d`，请参考我们的完整[文档](https://tactics2d.readthedocs.io/en/latest/)，并可在[这里](https://tactics2d.readthedocs.io/en/latest/#why-tactics2d)查看与其他同类库的详细对比。

## 社区

我们有一个 [Discord 社区](https://discordapp.com/widget?id=1209363816912126003&theme=system) 用于交流与支持，欢迎随时提问。你也可以通过 [Github Issues](https://github.com/WoodOxen/tactics2d/issues) 和 PR 参与讨论与贡献。

## 安装

### 0. 系统要求

我们在以下系统版本和Python版本上进行了测试：

> 说明：下表与 `test_modules` CI 工作流的覆盖版本保持一致。

| System | 3.10 | 3.11 | 3.12 | 3.13 |
| --- | --- | --- | --- | --- |
| Ubuntu 22.04 | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| Ubuntu 24.04 | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| Windows | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| macOS | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |

#### Python 支持策略

Tactics2D 支持仍处于 CPython 上游支持周期内的 Python 版本。我们通常支持最新的四个 Python 小版本。当某个 Python 版本达到上游 EOL 后，我们可能移除对其的支持。

**当前支持的 Python 版本：3.10–3.13**：暂时不支持 Python 3.14，因为核心依赖 `pygame` 和 `polars-runtime-32` 尚未发布 cp314 wheel；待其发布后我们会重新启用。

### 1. 安装

我们强烈推荐使用 `conda` 管理 Python 环境。如果你尚未安装 `conda`，可从[这里](https://docs.conda.io/en/latest/miniconda.html)下载安装。

```bash
# 创建一个新的conda环境
conda create -n tactics2d python=3.10
conda activate tactics2d
```

#### 1.1 通过 PyPI 安装

如果你只是想使用稳定版本，可以通过 `pip` 安装：

```bash
pip install tactics2d
```

#### 1.2 通过源码安装

你也可以从 GitHub 源码安装 `tactics2d`。如果你想运行示例代码或参与开发，推荐使用这种方式。请注意，在安装前需要确保系统已安装 GCC。

```bash
# 克隆仓库时会递归子模块，但会跳过大文件（主要是 NuPlan 的地图数据）
# 请从 NuPlan 官网下载地图数据，并放置到 `tactics2d/data/map/NuPlan` 目录
git clone --recurse-submodules git@github.com:WoodOxen/tactics2d.git
cd tactics2d
pip install -v .
```

如果没有报错，即表示 `tactics2d` 已安装成功。

### 2. 准备数据集

根据各轨迹数据集的许可协议，我们无法随 `tactics2d` 一起分发原始数据。你需要从各自官网下载相应数据集。目前 `tactics2d` 支持以下数据集：

- [Argoverse 2](https://www.argoverse.org/av2.html)
- [Dragon Lake Parking (DLP)](https://sites.google.com/berkeley.edu/dlp-dataset)
- [HighD](https://www.highd-dataset.com/)
- [InD](https://www.ind-dataset.com/)
- [RounD](https://www.round-dataset.com/)
- [ExiD](https://www.exid-dataset.com/)
- [INTERACTION](http://interaction-dataset.com/)
- [NuPlan](https://www.nuscenes.org/nuplan)
- [Waymo Open Motion Dataset v1.2 (WOMD)](https://waymo.com/open/about/)

对于HighD, InD, RounD, ExiD, INTERACTION，如果申请数据集所需时间过长，可以考虑加入QQ群互帮互助。

你可以将数据集放在任意位置，然后通过软链接的方式将数据集链接到`tactics2d`的数据目录下，或者修改数据集解析函数的路径。

安装完成后，你可以运行 [tutorial jupyter notebooks](docs/tutorial) 来快速上手 `tactics2d`。

如果要运行 [train_parking_demo.ipynb](docs/tutorial/train_parking_demo.ipynb)（这是我们在这篇 [paper](https://github.com/jiamiya/HOPE) 中工作的简化版本），你需要额外拉取 `rllib` 子模块：

```bash
git submodule update --init --recursive
```

### 4. 运行测试

先测改动模块，再按需要运行快速检查或完整测试。每个参数都应覆盖独立行为、边界或历史缺陷。
同一行为的等价样本只留代表值。详见[测试取舍标准](tests/README.md)。

```bash
python -m pip install -r tests/requirements.txt
python -m pytest tests/test_participant.py -q
python -m pytest tests -q -m smoke
python -m pytest tests -q -m "not (private_data or integration or slow)"
python -m pytest tests -q
```

用 `python .github/scripts/run_module_tests.py` 可分两组并行运行完整测试。加上 `--cov` 可按 Ubuntu 模块测试的方式将两组覆盖率合并为 `coverage.xml`。

没有私有样本仓库时，安装测试依赖后可运行 `python -m pytest tests -m "not private_data"`。Dependabot 在与完整测试相同的操作系统和 Python 版本组合上运行这条命令。

运行完整测试时，将样本放在 `tactics2d/data/` 下，或将 `TACTICS2D_DATA_ROOT` 指向 `trajectory_sample` 目录。`map` 目录与它同级。WOMD 集成测试需要训练、验证和交互验证三个分片。测试不会自动下载数据。

本地测试会跳过未安装的数据集。设置 `TEST_SUITE=full` 可沿用完整 CI 对解析器样本目录的检查。若 WOMD 目录存在但缺少分片，两种模式下对应的测试都会失败。

#### 测试来自 Fork 的 PR

添加 `safe to test` 标签会允许当前提交的代码读取私有地图和轨迹样本。只有具备写入或更高权限的维护者才能授权。添加前请审核完整改动，包括构建脚本、测试和工作流。推送新提交或重新打开 PR 后，需要重新审核，移除并重新添加标签。

[Test reviewed fork](.github/workflows/test_fork.yml) 使用默认分支的工作流，仓库的 [Actions 策略](https://docs.github.com/en/actions/concepts/about-actions-policies)需允许 `pull_request_target`。只有拉取样本的步骤使用 `TRAJ_DATA_SCP`。Ubuntu 运行器在断网容器中执行外部代码，使用 Python 3.11 和默认分支指定的 CPU 依赖。容器不接收密钥。缺少模型权重时，依赖这些权重的测试会跳过。工作流公开测试结果，不发布测试日志、产物或覆盖率。运行时长和成败仍然可见，授权前务必审核代码。

合并前请在 **Test reviewed fork** 中核对提交 SHA 和测试结果。**Test Modules (pull_request)** 会等待该结果，但外部 PR 可以修改自己的工作流。

## Demo

`tactics2d` 支持解析多种真实世界轨迹数据集，包括 Argoverse、Dragon Lake Parking (DLP)、INTERACTION、LevelX 系列（highD、inD、rounD、ExiD）、NuPlan 以及 Waymo Open Motion Dataset (WOMD)。更多演示请参考[文档](https://tactics2d.readthedocs.io/en/latest/dataset-support/)。

### 高速场景

<table>
  <tr>
    <th>HighD (Location 3)</th>
    <th>ExiD (Location 6)</th>
  </tr>
  <tr>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/highD_loc_3.gif" align="left" style="width: 100%" />
    </td>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/exiD_loc_6.gif" align="left" style="width: 100%" />
    </td>
  </tr>
</table>

### 路口场景

<table>
  <tr>
    <th>InD (Location 4)</th>
    <th>Argoverse</th>
  </tr>
  <tr>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/inD_loc_4.gif" align="left" style="width: 95%" />
    </td>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/argoverse_sample.gif" align="left" style="width: 100%" />
    </td>
  </tr>
</table>

<table>
  <tr>
    <th>INTERACTION</th>
    <th>WOMD</th>
  </tr>
  <tr>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/DR_USA_Intersection_GL.gif" align="left" style="width: 100%" />
    </td>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/womd_sample.gif" align="left" style="width: 70%" />
    </td>
  </tr>
</table>

### 环岛场景

<table>
  <tr>
    <th>RounD (Location 0)</th>
    <th>INTERACTION</th>
  </tr>
  <tr>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/rounD_loc_0.gif" align="left" style="width: 100%" />
    </td>
    <td valign="top" width="50%">
    <img src="docs/assets/replay_dataset/DR_DEU_Roundabout_OF.gif" align="left" style="width: 100%" />
    </td>
  </tr>
</table>

### 泊车场景

<table>
  <tr>
    <th>DLP</th>
    <th>Self-generated</th>
  </tr>
  <tr>
    <td valign="top" width="70%">
    <img src="docs/assets/replay_dataset/dlp_sample.gif" align="left" style="width: 100%" />
    </td>
    <td valign="top" width="20%">
    <p><em>Coming soon</em></p>
    </td>
  </tr>
</table>

### 赛车场景

## 引用

如果`tactics2d`对你的研究有所帮助，请在你的论文中引用我们。

```bibtex
@article{li2024tactics2d,
  title={Tactics2D: A Highly Modular and Extensible Simulator for Driving Decision-Making},
  author={Li, Yueyuan and Zhang, Songan and Jiang, Mingyang and Chen, Xingyuan and Yang, Jing and Qian, Yeqiang and Wang, Chunxiang and Yang, Ming},
  journal={IEEE Transactions on Intelligent Vehicles},
  year={2024},
  publisher={IEEE}
}
```

## 基于`tactics2d`的工作

欢迎大家提交 Pull Request，更新基于`tactics2d`的工作。

Jiang, Mingyang\*, Li, Yueyuan\*, Zhang, Songan, et al. "[HOPE: A Reinforcement Learning-based Hybrid Policy Path Planner for Diverse Parking Scenarios](https://arxiv.org/abs/2405.20579)." *IEEE Transactions on Intelligent Transportation Systems* (2025). (\*Co-first author) | [Code](https://github.com/jiamiya/HOPE) | [Demo](https://www.youtube.com/watch?v=62w9qhjIuRI)
