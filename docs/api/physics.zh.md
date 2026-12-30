<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# 运动模型 {#motion-models}

使用质点模型或单轨模型，根据控制输入更新[交通参与者的状态](participant.zh.md#tactics2d.participant.trajectory.State)。

[泊车环境中的车辆模型](../tutorial/train_parking_demo.ipynb)

默认的 `verify_states()` 按相邻两条观测之间的实际毫秒差检查动力学约束，适用于有缺帧或采样间隔不均匀的轨迹。

`PhysicsModelBase` 定义单步运动接口和轨迹检查流程，`PointMass` 直接继承它。
质点模型的两种积分方法均沿指令方向限制加速度大小，零指令表示匀速滑行。
运动学、动力学和漂移三个单轨模型通过 `SingleTrackModelBase` 共用转向、速度、加速度限制，积分时间设置和可达性检查。
只配置速度范围时，仍会检查速度上限与下限。
运动学模型用与积分相同的车身中心曲率检查航向。转角相同时，倒车和前进的航向变化方向相反。
考虑轮胎侧滑时，可达性检查是近似的。动力学模型从上一帧的横摆角速度和侧偏角出发，
用左右转向极限估计航向变化范围。倒车时轮胎侧向力随行驶方向反向，仍然抑制侧滑。
漂移模型把加速度指令换算为车轮扭矩，速度与航向的变化范围还取决于轮胎力。

## 复核行驶过程 {#inspect-a-drive}

在 Tactics2D 仓库根目录运行[诊断示例](../tutorial/physics_diagnostics.py)。
图中标出校验未通过的位置，并对照输入和实际执行的控制量。
例如在第 20 秒，请求转角为 0.600 rad，前轮按车辆模板的上限转到 0.524 rad。
图中的左右轮间距仅作示意。

```bash
python -m docs.tutorial.physics_diagnostics --frame-ms 20000 --out physics.png
```

## 单步输入和结果

单轨模型接收控制器返回的 `VehicleControl(steering, acceleration)`，转向角用弧度，纵向加速度用米每二次方秒。
可用关键字 `interval` 指定步长（毫秒）。`result.next_state` 是下一状态，`result.control` 是限幅后的实际控制量。

| 模型 | 调用方式 | 返回值 |
|---|---|---|
| `PointMass` | `step(state, accel=(ax, ay))` | `State` |
| `SingleTrackKinematics`、`SingleTrackDynamics` | `step(state, control)` | `SingleTrackStep` |
| `SingleTrackDrift` | `step(state, control, omega_wf=front, omega_wr=rear)` | `DriftStep` |

漂移模型用 `result.next_omega_wf` 和 `result.next_omega_wr` 作为下一步的前、后轮角速度（弧度每秒）。

::: tactics2d.physics
    options: {toc_label: 动力学 API}
