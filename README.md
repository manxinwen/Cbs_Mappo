# 仓储多智能体路径规划环境

基于 POGEMA 的仓储物流多智能体路径规划研究框架。

## 项目结构

```
warehouse_marl/
├── configs/                    # 配置文件
│   ├── warehouse_config.py     # 环境配置类
│   └── __init__.py
├── envs/                       # 环境模块
│   ├── warehouse_grid.py       # 核心网格环境（一段式/两段式）
│   ├── permanent_obstacle.py   # 永久障碍物管理（可开关）
│   └── __init__.py
├── utils/                      # 工具函数
│   ├── grid_utils.py           # 网格解析、局部观测、距离计算
│   └── __init__.py
├── algorithms/                 # 算法模块（后续添加）
│   └── __init__.py
├── experiments/                # 实验脚本（后续添加）
│   └── __init__.py
└── main.py                     # 测试入口
```

## 快速开始

### 1. 安装依赖

```bash
# 安装 POGEMA（必须从 GitHub 安装最新版）
pip install git+https://github.com/Cognitive-AI-Systems/pogema.git

# 其他依赖
pip install numpy
```

### 2. 运行测试

```bash
python main.py
```

### 3. 使用环境

```python
from configs.warehouse_config import WarehouseConfig
from envs.warehouse_grid import WarehouseGridEnv

# 创建配置
config = WarehouseConfig(
    num_agents=8,              # 8 个 AGV
    obs_radius=3,              # 观测半径 3（泡泡圈）
    max_episode_steps=128,
    enable_permanent_obstacles=False,  # 关闭永久障碍
    task_type="single"         # 一段式任务
)

# 创建环境
env = WarehouseGridEnv(config)

# 重置
obs = env.reset()

# 运行
for _ in range(100):
    actions = env.sample_actions()  # 随机策略
    obs, rewards, done, info = env.step(actions)
    if done:
        break
```

## 配置说明

### WarehouseConfig 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `map_str` | str | None | 自定义 ASCII 地图 |
| `size` | int | 16 | 随机地图尺寸 |
| `density` | float | 0.3 | 障碍密度 |
| `num_agents` | int | 8 | AGV 数量 |
| `obs_radius` | int | 3 | 观测半径（泡泡圈） |
| `max_episode_steps` | int | 128 | 最大步数 |
| `collision_system` | str | "soft" | 碰撞系统 |
| `task_type` | str | "single" | 任务类型 |
| `enable_permanent_obstacles` | bool | **False** | 是否启用永久障碍 |
| `permanent_obs_spawn_prob` | float | 0.02 | 每步生成概率 |
| `permanent_obs_density` | float | 0.05 | 初始密度 |
| `permanent_obs_on_path_prob` | float | 0.8 | 障碍在 CBS 路径上的概率 |

### 永久障碍物开关

**关闭（默认）**：
```python
config = WarehouseConfig(enable_permanent_obstacles=False)
```

**开启**：
```python
config = WarehouseConfig(
    enable_permanent_obstacles=True,
    permanent_obs_spawn_prob=0.05,      # 每步 5% 概率生成新障碍
    permanent_obs_initial_density=0.02,   # 初始 2% 格子有障碍
    permanent_obs_on_path_prob=0.8      # 80% 障碍出现在 CBS 路径上
)
```

## 观测空间

每个智能体的观测是一个字典：

```python
{
    "agent_id": int,                    # 智能体 ID
    "local_grid": np.ndarray,           # 局部网格 (2r+1, 2r+1)
    "position": (row, col),             # 当前位置
    "target": (row, col),               # 目标位置
    "target_distance": int,             # 曼哈顿距离
    "target_direction": (di, dj),       # 方向向量
    "target_in_obs": bool,              # 目标是否在观测范围内
    "target_rel_pos": (ri, rj),         # 目标相对位置（观测坐标系）
    "done": bool,                       # 是否完成
    "phase": int                        # 任务阶段（两段式用）
}
```

## 动作空间

| 动作 | 值 | 说明 |
|------|-----|------|
| UP | 0 | 向上移动 |
| DOWN | 1 | 向下移动 |
| LEFT | 2 | 向左移动 |
| RIGHT | 3 | 向右移动 |
| STAY | 4 | 停留 |

## 奖励函数

当前一段式任务奖励：
- 到达目标: **+20**
- 靠近目标: **+0.5**
- 远离目标: **-0.3**
- 每步惩罚: **-0.1**

## 后续计划

- [x] Week 1: 基础环境搭建
- [ ] Week 2: CBS 规划器集成
- [ ] Week 3: 局部 A* 预计算
- [ ] Week 4: MAPPO 基线
- [ ] Week 5: 完整方法（CBS + MAPPO）
- [ ] Week 6: 对比实验
- [ ] Week 7: 消融实验
- [ ] Week 8: 论文写作

## 引用

POGEMA: [ICLR 2025] POGEMA: A Benchmark Platform for Cooperative Multi-Agent Pathfinding
