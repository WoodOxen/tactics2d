<div class="page-path">Python API <span>/</span> tactics2d.participant</div>

# 交通参与者 {#tactics2d.participant}

`State` 记录一个时刻的运动状态，`Trajectory` 按时间保存这些状态。
把轨迹绑定到 `Vehicle`、`Cyclist` 或 `Pedestrian`，就能在指定时刻查询交通参与者的位置和轮廓。

## 记录和查询状态 {#record-states}

车辆以 5 m/s 沿 x 轴正方向行驶。记录起点和 100 毫秒后的位置，再检查两次采样之间是否有记录。

```python
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory

track = Trajectory(id_=7)
track.add_state(State(frame=0, x=0.0, y=0, heading=0, speed=5.0))
track.add_state(State(frame=100, x=0.5, y=0, heading=0, speed=5.0))
car = Vehicle(id_=7, trajectory=track)

print(track.frames)
print(car.is_active(50))
print(car.get_state(100).location)
```

<div class="output-caption">运行结果</div>

```text
[0, 100]
False
(0.5, 0.0)
```

`frame` 是毫秒时间戳。示例中只有 0 和 100 毫秒两条记录，
调用 `car.get_state(50)` 会抛出 `KeyError`。数据可能缺帧时，先用 `car.is_active(frame)` 或 `track.has_state(frame)` 检查。

追加状态时，按时间递增的顺序为每个时间戳写入一条记录。
如果已有以时间戳为键的状态字典，可用 `track.replace_states(states)` 排序并替换整条轨迹。字典的键必须与对应的 `State.frame` 相等。

## 获取车辆轮廓 {#vehicle-pose}

沿用上例的 `car`。加载中型车模板后，读取车长、车宽和轴距（米），再求出车辆在 100 毫秒时的轮廓中心。

```python
car.load_from_template("medium_car")
pose = car.get_pose(100)

print(car.length, car.width, car.wheel_base)
print(f"center ({pose.centroid.x:.1f}, {pose.centroid.y:.1f})")
```

<div class="output-caption">运行结果</div>

```text
4.284 1.799 2.637
center (0.5, 0.0)
```

`car.geometry` 是车辆自身坐标系中的矩形边界。`car.get_pose(frame)` 按航向角（弧度）旋转边界，再将其平移到地图上的车辆位置。
要继续推算运动，可用 `car.build_physics_model()` 从模板创建[车辆模型](physics.zh.md#vehicle-step)。

## 交通参与者模板 <span id="_1"></span> {#templates-for-traffic-participants}

调用 `load_from_template()` 会覆盖模板中列出的属性。若要保留已有的实测值，传入 `overwrite=False`。
展开下表可对比各类参与者的尺寸和运动参数。

<span id="four-wheel-vehicle-models"></span><span id="_2"></span>

??? example "四轮车辆模型"

    车辆模板按[欧洲车型级别](https://en.wikipedia.org/wiki/Vehicle_size_class#EEC)分组，每一级别选取一款代表车型。
    可以按级别代号加载模板，如 `car.load_from_template("C")` 选中 `medium_car`。
    `Vehicle` 的默认最大转向角约为 π/6 弧度。
    用 [`list_vehicle_templates()`](#tactics2d.participant.element.list_vehicle_templates) 打印模板。

    | 车型级别 | 原型 | 长度 (m) | 宽度 (m) | 高度 (m) | 轴距 (m) | 前悬 (m) | 后悬 (m) | 整备质量 (kg) | 最高速度 (m/s) | 0-100 km/h (s) | 驱动模式 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | A: 微型车 | [Volkswagen Up](https://en.wikipedia.org/wiki/Volkswagen_Up) | 3.540 | 1.641 | 1.489 | 2.420 | 0.585 | 0.535 | 1070 | 44.44 | 14.4 | FWD |
    | B: 小型车 | [Volkswagen Polo](https://en.wikipedia.org/wiki/Volkswagen_Polo) | 4.053 | 1.751 | 1.461 | 2.548 | 0.824 | 0.681 | 1565 | 52.78 | 11.2 | FWD |
    | C: 中型车 | [Volkswagen Golf](https://en.wikipedia.org/wiki/Volkswagen_Golf_Mk8) | 4.284 | 1.799 | 1.452 | 2.637 | 0.880 | 0.767 | 1620 | 69.44 | 8.9 | FWD |
    | D: 大型车 | [Volkswagen Passat](https://en.wikipedia.org/wiki/Volkswagen_Passat_(B8)) | 4.866 | 1.832 | 1.477 | 2.871 | 0.955 | 1.040 | 1735 | 58.33 | 8.4 | FWD |
    | E: 行政级车 | [Audi A6](https://en.wikipedia.org/wiki/Audi_A6) | 5.050 | 1.886 | 1.475 | 3.024 | 0.921 | 1.105 | 2175 | 63.89 | 8.1 | FWD |
    | F: 豪华车 | [Audi A8](https://en.wikipedia.org/wiki/Audi_A8#Fourth_generation_(D5;_2018%E2%80%93present)) | 5.302 | 1.945 | 1.488 | 3.128 | 0.989 | 1.185 | 2520 | 69.44 | 6.7 | AWD |
    | S: 运动轿跑 | [Ford Mustang](https://en.wikipedia.org/wiki/Ford_Mustang) | 4.788 | 1.916 | 1.381 | 2.720 | 0.830 | 1.238 | 1740 | 63.89 | 5.3 | AWD |
    | M: MPV | [Kia Carnival](https://en.wikipedia.org/wiki/Kia_Carnival) | 5.155 | 1.995 | 1.740 | 3.090 | 0.935 | 1.130 | 2095 | 66.67 | 9.4 | 4WD |
    | J: SUV | [Jeep Grand Cherokee](https://en.wikipedia.org/wiki/Jeep_Grand_Cherokee) | 4.828 | 1.943 | 1.792 | 2.915 | 0.959 | 0.954 | 2200 | 88.89 | 3.8 | 4WD |

<span id="cyclist-models"></span><span id="_3"></span>

??? example "骑行者模型"

    可用的模板名称为 `cyclist`、`moped` 和 `motorcycle`。
    用 [`list_cyclist_templates()`](#tactics2d.participant.element.list_cyclist_templates) 打印模板。

    | 名称 | 长度 (m) | 宽度 (m) | 高度 (m) | 最大转向 (rad) | 最高速度 (m/s) | 最大加速度 (m/s²) | 最大减速度 (m/s²) |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | 骑行者 | 1.80 | 0.65 | 1.70 | 1.05 | 22.78 | 5.8 | 7.8 |
    | 轻便摩托车 | 2.00 | 0.70 | 1.70 | 0.35 | 13.89 | 3.5 | 7.0 |
    | 摩托车 | 2.40 | 0.80 | 1.70 | 0.44 | 75.00 | 5.0 | 10.0 |

<span id="pedestrian-models"></span><span id="_4"></span>

??? example "行人模型"

    可用的模板名称为 `adult_male`、`adult_female`、`children_six_year_old` 和 `children_ten_year_old`。
    用 [`list_pedestrian_templates()`](#tactics2d.participant.element.list_pedestrian_templates) 打印模板。

    | 名称 | 长度 (m) | 宽度 (m) | 高度 (m) | 最高速度 (m/s) | 最大加速度 (m/s²) |
    | --- | --- | --- | --- | --- | --- |
    | 成人/男性 | 0.24 | 0.40 | 1.75 | 7.0 | 1.5 |
    | 成人/女性 | 0.22 | 0.37 | 1.65 | 6.0 | 1.5 |
    | 儿童 (六岁) | 0.18 | 0.25 | 1.16 | 3.5 | 1.0 |
    | 儿童 (十岁) | 0.20 | 0.35 | 1.42 | 4.5 | 1.0 |

::: tactics2d.participant.trajectory
    options:
        heading_level: 2
        toc_label: 状态与轨迹 API
        members_order: [__all__, source]
        separate_signature: true

::: tactics2d.participant.element
    options:
        heading_level: 2
        toc_label: 交通参与者 API
        members_order: [__all__, source]
        separate_signature: true
