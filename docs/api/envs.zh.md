<div class="page-path">Python API <span>/</span> tactics2d.envs</div>

# 仿真环境 {#simulation-environments}

通过 Gymnasium 接口控制车辆泊入车位或沿赛道行驶。

两个环境都通过 `info["scenario_status"]` 报告 `ScenarioStatus.NO_ACTION`、
`OUT_BOUND` 和 `TIME_EXCEEDED`。三者都会截断回合，此时
`info["traffic_status"]` 保持 `TrafficStatus.NORMAL`。碰撞和驶离车道各有对应的交通状态。
两种枚举有相同的整数值，请用对应的枚举判断各字段。重置会清空上一回合的静止检测记录。

[训练泊车智能体](../tutorial/train_parking_demo.ipynb) · [控制赛车](../tutorial/racing_pure_pursuit_demo.ipynb)

## 跟踪录制车辆

```python
import numpy as np
from tactics2d.envs import ScenarioEnv

env = ScenarioEnv(scene, render_mode="rgb_array")
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
env.close()
```

选择尺寸、初始航向和速度已知的车辆作为主车，首条观测后至少还需一个网格点。
仿真从主车首次出现持续到场景最后一个网格点，动作依次是转向角（弧度）和加速度（米每二次方秒）。背景交通按录制回放。
`ego` 按 `[x, y, heading, speed]` 排列，单位依次为米、米、弧度、米每秒。
`positions` 每行对应 `info["participant_ids"]` 中的一个 ID，需用 `active` 排除缺帧行。

奖励为主车位置误差（米）的相反数。缺少参考观测时，奖励为零，`info["position_error_m"]` 为 `None`。
该跟踪任务没有碰撞或离道惩罚。

::: tactics2d.envs
    options: {toc_label: 仿真环境 API}
