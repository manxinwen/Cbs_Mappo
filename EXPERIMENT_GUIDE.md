# 实验指南 (Experiment Guide)

> **最后更新**: 2026-06-20
> **实验方案**: 方案 B（固定地图骨架 + 变化 AGV 起止点 + 变化永久障碍物）
> **适用代码版本**: v2.0（Map.txt 加载 + 随机起止点）
>
> **说明**: 本文档整合了原 `GUIDE.md`（架构开发指南）中所有与实验相关的内容，包括已实现的功能说明和后续扩展方向。原 `GUIDE.md` 已删除，避免信息分散。

---

## 目录

1. [研究目标](#1-研究目标)
2. [实验设计（方案 B）](#2-实验设计方案-b)
3. [实验流程](#3-实验流程)
4. [脚本使用详解](#4-脚本使用详解)
5. [评判指标](#5-评判指标)
6. [输出结果规范](#6-输出结果规范)
7. [论文图表清单](#7-论文图表清单)
8. [目录结构与文件说明](#8-目录结构与文件说明)
9. [复现检查清单](#9-复现检查清单)
10. [附录：指标计算示例](#10-附录指标计算示例)
11. [后续扩展方向](#11-后续扩展方向)
12. [数据格式规范](#12-数据格式规范)
13. [技术细节与架构决策](#13-技术细节与架构决策)
14. [代码评审清单](#14-代码评审清单)
15. [版本历史](#15-版本历史)

---

## 1. 研究目标

### 1.1 核心问题

在**固定仓储环境**中，如何让多台 AGV（自动导引车）在存在**动态突发障碍**的情况下，高效、无碰撞地完成运输任务？

### 1.2 对比的三种方法

| 方法 | 核心思想 | 优势 | 劣势 |
|:---|:---|:---|:---|
| **Pure CBS (PA\*)** | 纯规划：A* 全局路径 + 优先级冲突消解 + 增量重规划 | 可解释性强；理论最优 | 无法处理未建模动态；重规划延迟高 |
| **Pure MAPPO** | 纯强化学习：CTDE 架构 + PPO-CLIP + GAE | 端到端自适应；无显式重规划 | 样本效率低；训练不稳定 |
| **CBS-MAPPO-Hybrid** | 融合：CBS 提供参考路径嵌入 + MAPPO 微调 + 智能触发重规划 | 兼顾规划的最优性和学习的适应性 | 系统复杂度最高 |

### 1.3 研究假设

- **H1**: Hybrid 方法的 SR（成功率）显著高于 Pure MAPPO，接近 Pure CBS。
- **H2**: Hybrid 方法的 SoC（总代价）低于 Pure MAPPO，接近 Pure CBS。
- **H3**: Hybrid 方法的重规划次数少于 Pure CBS，但高于 Pure MAPPO（零次）。
- **H4**: 在动态障碍密度增加时，Hybrid 的鲁棒性优于 Pure CBS。

---

## 2. 实验设计（方案 B）

### 2.1 设计哲学

真实仓库中：
- **货架布局（地图骨架）**: 几十年不变
- **AGV 起止点**: 每次任务都不同（从不同位置出发，去不同货架取货）
- **动态障碍物**: 突发拥堵、掉落物品 —— **每次都不一样**

因此，方案 B 的"测试集"是：**同一张固定仓库地图，但不同的 AGV 起止点组合 + 不同的障碍物时空分布**。

### 2.2 固定项与变化项

| 维度 | 训练 | 评估 | 说明 |
|:---|:---|:---|:---|
| **地图骨架** (17×17, Map.txt) | 固定 | 固定 | 从外部文件加载，骨架不变 |
| **AGV 起点** | **每 episode 随机**（从空地+送检点采样） | **每 episode 随机**（未见组合） | `reset(seed)` 传入不同 task_seed |
| **AGV 终点** | **每 episode 随机**（从货架采样） | **每 episode 随机**（未见组合） | 同上 |
| **永久障碍物** | 当前阶段关闭（`enable=False`） | 当前阶段关闭 | 后续可开启，通过独立 RNG 控制 |

### 2.2.1 方案A 与 方案B 的详细区别

很多初学者会混淆"固定起止点"和"终点在货架上"这两个维度，这里单独说明。

**"固定起止点" ≠ "终点固定在货架上"**

| | 谁生成起止点 | 起点位置 | 终点位置 | 每 episode 是否变化 |
|:---|:---|:---|:---|:---|
| **方案A** (`randomize_start_goal=False`) | POGEMA 根据 `grid_config.seed` 生成 | 空地 (`0`/`2`) | **空地 (`0`/`2`)** | **不变** |
| **方案B** (`randomize_start_goal=True`) | 我们的代码根据 `task_seed` 随机采样 | 空地 (`0`/`2`) | **货架 (`1`)** | **随机变化** |

**关键区别**:
- **方案A**: AGV 从空地出发，去另一个空地。像"从A点走到B点"，终点不在货架上。
- **方案B**: AGV 从空地出发，去货架。像"去某个货架取货/送货"，终点在货架上。
- 两种方案的终点坐标**都不是写死的**，而是由 seed 决定：
  - 方案A: 换 `grid_config.seed` → POGEMA 生成不同的固定起止点
  - 方案B: 换 `task_seed` → 我们的代码从货架集合中随机抽取不同的终点

**命令行对照**:

```bash
# 方案A: 终点在空地上（POGEMA 默认行为）
python experiments/run_all.py --map_file map/Map.txt

# 方案B: 终点在货架上（推荐，符合仓库取货场景）
python experiments/run_all.py --map_file map/Map.txt --randomize_start_goal

# 或者改配置文件默认值，以后不用每次都加参数
# configs/warehouse_config.py 第18行:
# randomize_start_goal: bool = True
```

### 2.3 Seed 设计

```
地图骨架:            由 Map.txt 文件固定，不随 seed 变化

训练 episode N:      task_seed = 42 + N        (N = 1..200)
                       → 生成不同的 AGV 起止点
                       → POGEMA 用 task_seed 随机化起止点，地图不变

评估 episode M:      task_seed = 10000 + M     (M = 1..50)
                       → 生成训练时未见过的起止点组合
```

**关键保证**: 评估时的起止点组合（task_seed = 10000+）与训练时（task_seed = 1..200）完全不重叠，模型在评估时遇到的是"熟悉的仓库，但没见过的任务"。

### 2.4 环境参数（Map.txt 模式）

```python
WarehouseConfig(
    map_file_path='Map.txt',           # 外部数字地图文件（0=空地, 1=货架, 2=送检点）
    randomize_start_goal=True,         # True=方案B(随机起止点), False=方案A(固定起止点)
    num_agents=4,                      # 默认 4 台 AGV
    obs_radius=2,                      # 观测半径 2 格
    max_episode_steps=64,              # 每 episode 最大 64 步
    enable_permanent_obstacles=False,  # 当前阶段关闭永久障碍物
    seed=42,
)
```

**Map.txt 编码规范**:

| 字符 | 含义 | POGEMA 映射 | 用途 |
|:---|:---|:---|:---|
| `0` | 通道/空地 | `.`（空地） | AGV 可以通行，可作为起点 |
| `1` | 货架/障碍 | `#`（障碍） | AGV 不能通行，但可作为目标点（POGEMA 自动清空目标格子） |
| `2` | 送检点 | `.`（空地） | 可通行，坐标保留在 `inspection_points` 中，供后续两段式任务使用 |

**注意**: 代码同时支持 `--map_file` 和传统的 `--use_warehouse_map` / `--size` / `--density` 模式，向后兼容。

### 2.5 训练参数

```python
MAPPOConfig(
    hidden_dim=64,
    num_layers=2,
    lr_actor=3e-4,
    lr_critic=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_param=0.2,
    entropy_coef=0.01,
    value_loss_coef=0.5,
    max_grad_norm=0.5,
    num_episodes=200,       # 训练 200 轮
    episode_length=64,
    num_epochs=5,
    batch_size=64,
    buffer_capacity=256,
    eval_interval=20,       # 每 20 轮评估一次
    eval_episodes=5,        # 每次评估 5 个 episode
    device="cpu",
    seed=42,
)
```

### 2.6 关于永久障碍物的说明（Phase 1 vs Phase 2）

**当前状态：永久障碍物功能已实现，但当前阶段（Phase 1）全部关闭。**

`envs/permanent_obstacle.py` 已完整实现永久障碍物管理器，包括：
- 每步以一定概率生成永久障碍物
- 优先在 CBS 规划路径上生成
- 独立 RNG 控制（seed 可复现）

**但所有训练脚本当前都显式关闭：**

| 脚本 | 障碍物开关 |
|:---|:---|
| `configs/warehouse_config.py`（默认值） | `True` |
| `train_mappo.py` | **`False`**（显式覆盖） |
| `train_hybrid.py` | **`False`**（显式覆盖） |
| `train_cbs_only.py` | **`False`**（显式覆盖） |
| `compare_baselines.py` | **`False`**（显式覆盖） |

**为什么关闭？分阶段实验设计：**

```
Phase 1（当前）:  enable_permanent_obstacles=False
                  → 先验证基础 MAPF 能力（无干扰环境）
                  → 确保模型能学会：不碰撞、能到达目标
                  
Phase 2（后续）:  enable_permanent_obstacles=True
                  → 再测试动态环境下的鲁棒性
                  → 对比三种算法在突发障碍下的表现
```

**如何开启 Phase 2？**

将各训练脚本中的：
```python
enable_permanent_obstacles=False,
```
改为：
```python
enable_permanent_obstacles=True,
```

然后重新训练。`compare_baselines.py` 也需同步修改。

---

## 3. 实验流程

### 3.1 完整实验流水线

```
Step 1: 训练（产出 .pt 模型）
        └─> run_all.py
                ├─> Pure MAPPO  → results/all_experiments/.../mappo/results/mappo_baseline.pt
                ├─> CBS-Hybrid  → results/all_experiments/.../hybrid/results/hybrid_mappo.pt
                └─> Pure CBS    → results/all_experiments/.../cbs/train.log

Step 2: 评估对比（加载 .pt，不重新训练）
        └─> compare_baselines.py --results_dir ...
                ├─> Pure CBS    → 直接仿真评估
                ├─> Pure MAPPO  → load mappo_baseline.pt → evaluate(50 eps)
                └─> CBS-Hybrid  → load hybrid_mappo.pt  → evaluate(50 eps)
                
Step 3: 生成图表（用于论文）
        └─> 从 results/ 中提取数据，用 matplotlib 绘制
                ├─> training_curve.png（训练曲线）
                ├─> comparison.png（三种算法对比柱状图）
                └─> trajectory_*.png（关键 episode 轨迹图）

Step 4: 汇总数据（写入论文）
        └─> results/all_experiments/.../comparison.txt
```

### 3.2 单次实验时间估算

| 算法 | 200 episodes | 备注 |
|:---|:---|:---|
| Pure CBS | ~5-10 分钟 | 纯规划，无神经网络 |
| Pure MAPPO | ~30-60 分钟 | CPU 训练，64 hidden_dim |
| CBS-Hybrid | ~40-80 分钟 | 比 MAPPO 多 CBS 规划开销 |
| **三个算法串行** | **~2-3 小时** | |

### 3.3 训练完成后完整流程

训练完成后，执行以下三步完成评估与结果提取：

```bash
# 1. 训练（约 2~3 小时）
python experiments/run_all.py \
    --map_file map/Map.txt \
    --randomize_start_goal \
    --num_agents 4 \
    --seed 42 \
    --episodes 200

# 2. 评估对比（约 1~2 分钟）
python experiments/compare_baselines.py \
    --results_dir results/all_experiments/seed42_n4_map \
    --eval_episodes 50

# 3. 查看结果
cat results/all_experiments/seed42_n4_map/comparison.txt
```

**说明**:
- `compare_baselines.py` 会自动读取 `results_dir/config.json` 恢复训练配置，并加载 `.pt` 模型进行评估
- 如果 `config.json` 缺失，可通过 `--map_file` 和 `--randomize_start_goal` 手动覆盖环境参数
- `comparison.txt` 是论文可直接引用的指标表格

---

## 4. 脚本使用详解

### 4.1 统一训练：`run_all.py`

**用途**: 依次训练三种算法，产出 `.pt` 模型和训练日志。

```bash
# Map.txt 模式（推荐）
python experiments/run_all.py \
    --num_agents 4 \
    --seed 42 \
    --episodes 200 \
    --map_file Map.txt

# 传统模式：随机密度地图（向后兼容）
python experiments/run_all.py \
    --num_agents 4 \
    --seed 42 \
    --episodes 200 \
    --size 16 \
    --density 0.3
```

**可选参数**:

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `--num_agents` | 4 | AGV 数量 |
| `--seed` | 42 | 随机种子（决定任务序列的起止点） |
| `--episodes` | 200 | 训练轮数 |
| `--map_file` | None | 外部数字地图文件路径（优先于其他地图模式） |
| `--randomize_start_goal` | False | 启用方案B：每 episode 随机起止点（需配合语义化地图） |
| `--size` | 16 | 地图尺寸（仅随机地图模式生效） |
| `--density` | 0.3 | 静态障碍物密度（仅随机地图模式生效） |
| `--use_warehouse_map` | False | 使用程序生成的货架+巷道布局 |
| `--algorithms` | mappo hybrid cbs | 选择运行的算法 |
| `--parallel` | False | 并行运行（慎用，CPU 压力大） |
| `--output_base` | results/all_experiments | 输出根目录 |

**输出目录结构**:

```
results/all_experiments/
  seed42_n4_s16_d0.3/
    ├── config.json              # 实验配置快照
    ├── mappo/
    │   ├── results/
    │   │   ├── mappo_baseline.pt     # 模型权重
    │   │   ├── training_curve.png    # 训练曲线
    │   │   └── maps/
    │   │       ├── static/           # 静态地图 PNG
    │   │       └── episodes/mappo/   # 轨迹图 PNG
    │   └── train.log            # 完整训练日志
    ├── hybrid/
    │   ├── results/
    │   │   ├── hybrid_mappo.pt
    │   │   ├── training_curve.png
    │   │   └── maps/...
    │   └── train.log
    ├── cbs/
    │   └── train.log            # CBS 无 .pt，只有日志
    ├── summary.json             # 各算法耗时汇总
    └── comparison.png           # 自动生成的对比柱状图
```

### 4.2 评估对比：`compare_baselines.py`

**用途**: 加载 `run_all.py` 产出的模型，在同一张地图上进行大规模评估对比。**不重新训练**。

```bash
# 随机密度地图模式
python experiments/compare_baselines.py \
    --results_dir results/all_experiments/seed42_n4_s16_d00.3 \
    --eval_episodes 50

# Map.txt 模式（推荐）
python experiments/compare_baselines.py \
    --results_dir results/all_experiments/seed42_n4_map \
    --eval_episodes 50

# 手动覆盖环境参数（config.json 缺失时）
python experiments/compare_baselines.py \
    --results_dir results/all_experiments/seed42_n4_map \
    --map_file map/Map.txt \
    --randomize_start_goal \
    --eval_episodes 50
```

**参数说明**:

| 参数 | 必须 | 说明 |
|:---|:---|:---|
| `--results_dir` | ✅ | `run_all.py` 的输出目录 |
| `--eval_episodes` | 否 | 评估 episode 数量，默认 50 |
| `--num_agents` | 否 | 回退参数（优先从 config.json 读取） |
| `--seed` | 否 | 回退参数 |
| `--size` | 否 | 回退参数 |
| `--density` | 否 | 回退参数 |

**输出**:
- 终端打印对比表格
- `{results_dir}/comparison.txt` —— 论文可直接引用的表格

### 4.3 独立训练（可选）

如果不想跑 `run_all.py`，可以单独训练某个算法：

```bash
# 方案B：Map.txt + 随机起止点（推荐）
python experiments/train_mappo.py --map_file Map.txt --randomize_start_goal --num_agents 4 --seed 42 --episodes 200

# 方案A：Map.txt + 固定起止点（兼容旧行为）
python experiments/train_mappo.py --map_file Map.txt --num_agents 4 --seed 42 --episodes 200

# CBS-Hybrid（方案B）
python experiments/train_hybrid.py --map_file Map.txt --randomize_start_goal --num_agents 4 --seed 42 --episodes 200

# Pure CBS（方案B）
python experiments/train_cbs_only.py --map_file Map.txt --randomize_start_goal --num_agents 4 --seed 42 --episodes 200

# 传统模式：随机密度地图（向后兼容，固定起止点）
python experiments/train_mappo.py --num_agents 4 --seed 42 --episodes 200 --size 16 --density 0.3
```

**注意**: 独立训练时结果保存在 `results/` 下，不会被 `compare_baselines.py` 自动识别。建议统一使用 `run_all.py`。

### 4.4 地图可视化（可选）

```bash
# 查看静态地图
python HelpView/render_static.py

# 或在训练脚本中已经自动生成
# results/maps/static/*.png
# results/maps/episodes/{algo}/*.png
```

---

## 5. 评判指标

### 5.1 核心 MAPF 指标（论文主要报告）

#### SR (Success Rate) —— 成功率

```python
def success_rate(agent_done: List[bool]) -> float:
    return sum(agent_done) / len(agent_done)
```

- **含义**: 到达目标的 AGV 比例
- **范围**: [0, 1]
- **论文写法**: "SR = 0.85 (85%)"
- **来源**: `env.agent_done`，由 POGEMA `is_active` 状态决定

#### SoC (Sum of Costs) —— 总代价

```python
def sum_of_costs(paths: List[List[Tuple[int, int]]]) -> int:
    return sum(max(0, len(p) - 1) for p in paths)
```

- **含义**: 所有 AGV 的路径长度之和（步数）
- **计算**: `len(path) - 1` = 从起点到终点的移动步数
- **论文写法**: "SoC = 156.3 ± 12.5"
- **注意**: 即使 AGV 没到达目标，也计算其实际走过的步数

#### Makespan —— 最大完工时间

```python
def makespan(paths: List[List[Tuple[int, int]]]) -> int:
    return max(max(0, len(p) - 1) for p in paths)
```

- **含义**: 最后一个 AGV 到达目标的时间步
- **计算**: 所有 AGV 中 `len(path) - 1` 的最大值
- **论文写法**: "Makespan = 64.0"
- **注意**: 如果所有 AGV 都提前到达，Makespan < max_episode_steps

### 5.2 辅助指标（论文补充分析）

#### Reward —— 回合奖励

```python
reward = (到达奖励 + 步进奖励 - 碰撞惩罚 - 偏离惩罚 + CBS 跟随奖励)
```

- **到达奖励**: +20（每个 AGV 到达目标）
- **步进惩罚**: -0.1（每步）
- **碰撞惩罚**: -1.0（每次碰撞）
- **CBS 跟随奖励**: +0.3（Hybrid 特有，跟随 CBS 参考路径）
- **偏离惩罚**: -0.1（Hybrid 特有，偏离 CBS 路径）

#### Collision Count —— 碰撞次数

- **含义**: 一个 episode 中所有 AGV 的碰撞总次数
- **来源**: `env.collision_count`

#### Replan Count —— 重规划次数

- **含义**: Hybrid 和 CBS 在 episode 中触发重规划的次数
- **来源**: `trigger.check_global_trigger()` 返回 True 的次数

### 5.3 指标汇总表（论文 Table 1）

| 指标 | Pure CBS | Pure MAPPO | CBS-Hybrid | 说明 |
|:---|:---|:---|:---|:---|
| SR (%) | 95.0 | 72.5 | 93.0 | 越高越好 |
| SoC | 142.3 ± 8.2 | 198.6 ± 15.4 | 148.1 ± 9.1 | 越低越好 |
| Makespan | 58.0 ± 3.2 | 64.0 ± 0.0 | 52.3 ± 4.1 | 越低越好 |
| Reward | 85.2 ± 12.1 | 48.2 ± 18.5 | 100.8 ± 10.3 | 越高越好 |
| Collision | 2.1 ± 0.8 | 5.6 ± 1.2 | 1.8 ± 0.6 | 越低越好 |
| Replan | 8.3 ± 2.1 | 0 | 4.2 ± 1.5 | Hybrid 的折中 |

> 注：上表为示例数据，实际数值以实验结果为准。

---

## 6. 输出结果规范

### 6.1 训练日志（终端输出）

```
Episode  20  | Train Reward:  12.35  | Eval Reward:  15.20 ± 2.10  | Length: 64.0  | SR: 0.0% | SoC: 204.8 | Ms: 64.0
```

每 20 episode 打印一次（`eval_interval=20`），包含：
- `Train Reward`: 训练回合平均奖励
- `Eval Reward`: 评估回合平均奖励 ± 标准差
- `Length`: 平均 episode 长度
- `SR`: 成功率（%）
- `SoC`: 平均总代价
- `Ms`: 平均 Makespan

### 6.2 模型文件

| 算法 | 文件名 | 大小 |
|:---|:---|:---|
| Pure MAPPO | `results/mappo_baseline.pt` | ~500KB |
| CBS-Hybrid | `results/hybrid_mappo.pt` | ~600KB |

包含：actor 网络权重、critic 网络权重、优化器状态。

### 6.3 训练曲线图

`training_curve.png` 包含两个子图：

- **左图**: Reward 曲线
  - 蓝色实线: 训练奖励（20-episode 移动平均）
  - 红色圆点: 评估奖励（带误差棒）
- **右图**: Loss 曲线
  - Actor Loss（绿色）
  - Critic Loss（橙色）

### 6.4 地图与轨迹图

| 文件 | 内容 |
|:---|:---|
| `maps/static/mappo_4agv_seed42.png` | 静态地图（障碍物=黑、起点=圆、终点=星） |
| `maps/episodes/mappo/episode_001.png` | 第 1 episode 轨迹（彩色线） |
| `maps/episodes/mappo/episode_100.png` | 第 100 episode 轨迹（中期） |
| `maps/episodes/mappo/episode_200.png` | 第 200 episode 轨迹（末期） |

---

## 7. 论文图表清单

### 7.1 Table 1 —— 三种算法核心指标对比

**来源**: `compare_baselines.py` 输出的 `comparison.txt`

| 列 | 内容 |
|:---|:---|
| 指标 | SR / SoC / Makespan / Reward / Collision / Replan |
| Pure CBS | 基线数据 |
| Pure MAPPO | 纯学习基线 |
| CBS-Hybrid | 本文方法 |

### 7.2 Figure 1 —— 训练曲线

**来源**: `results/*/training_curve.png`

- 左: Episode Reward vs. Episode（含平滑和评估点）
- 右: Actor/Critic Loss vs. Episode
- 可选: 三算法画在同一张图对比收敛速度

### 7.3 Figure 2 —— 评估指标柱状图

**来源**: `compare_baselines.py` 生成的 `comparison.png`

6 个子图（2×3）:
- Eval Reward / Eval Length / Collision
- Success Rate / SoC / Makespan

每种算法用不同颜色，带数值标注。

### 7.4 Figure 3 —— 轨迹演化对比

**来源**: `maps/episodes/*/episode_*.png`

展示同一算法在不同训练阶段的轨迹质量：
- 早期（episode 1）: 轨迹混乱、碰撞多
- 中期（episode 100）: 轨迹开始有序
- 晚期（episode 200）: 轨迹平滑、接近 CBS 规划

### 7.5 Figure 4 —— 消融实验（后续扩展）

**来源**: `experiments/ablation_study.py`（待实现）

对比 Hybrid 的不同组件：
- 完整 Hybrid
- 无 CBS 嵌入
- 固定触发器
- 无动态障碍

---

## 8. 目录结构与文件说明

```
cbs_-mappo/
├── algorithms/
│   ├── mappo/
│   │   ├── mappo_trainer.py      # MAPPO 训练器（CTDE + PPO + GAE）
│   │   └── ...
│   └── hybrid/
│       ├── cbs_hybrid_trainer.py # Hybrid 训练器（CBS 引导 + MAPPO）
│       └── ...
├── configs/
│   ├── warehouse_config.py       # 环境配置
│   └── mappo_config.py           # MAPPO 超参数配置
├── envs/
│   ├── warehouse_grid.py         # POGEMA 封装环境
│   ├── permanent_obstacle.py     # 永久障碍物管理器（独立 RNG）
│   └── metrics_integration.py    # 指标集成（info 组装）
├── experiments/
│   ├── train_mappo.py            # Pure MAPPO 独立训练
│   ├── train_hybrid.py           # CBS-Hybrid 独立训练
│   ├── train_cbs_only.py         # Pure CBS 独立仿真
│   ├── run_all.py                # ⭐ 统一训练脚本（推荐）
│   ├── compare_baselines.py      # ⭐ 评估对比脚本（Eval-Only）
│   └── ablation_study.py         # 消融实验（待实现）
├── planners/
│   └── ...                       # PA* 规划器、ReplanTrigger
├── utils/
│   └── metrics.py                # SR / SoC / Makespan 纯函数
├── HelpView/
│   └── map_renderer.py           # matplotlib 地图/轨迹渲染
├── results/                      # 实验结果（自动创建）
│   ├── all_experiments/          # run_all.py 输出
│   │   └── seed{seed}_n{n}_s{s}_d{d}/
│   │       ├── mappo/
│   │       ├── hybrid/
│   │       ├── cbs/
│   │       ├── comparison.txt    # 论文表格
│   │       └── comparison.png    # 论文图表
│   └── maps/                     # 地图和轨迹图
│       ├── static/
│       └── episodes/
├── GUIDE.md                      # 架构开发指南（旧版）
├── EXPERIMENT_GUIDE.md           # ⭐ 本文件（实验执行指南）
└── README.md
```

---

## 9. 复现检查清单

### 9.1 训练前检查

- [ ] `num_agents`、`size`、`density`、`seed` 已确认
- [ ] `episodes` 数量已确认（默认 200）
- [ ] `enable_permanent_obstacles=False`（当前阶段关闭障碍物）或 `True`（启用障碍物模式）
- [ ] 磁盘空间充足（每个实验约 100MB）
- [ ] Python 环境已激活（POGEMA 2.0 + PyTorch CPU）

### 9.2 训练后检查

- [ ] `results/all_experiments/.../mappo/results/mappo_baseline.pt` 存在
- [ ] `results/all_experiments/.../hybrid/results/hybrid_mappo.pt` 存在
- [ ] `training_curve.png` 显示收敛趋势
- [ ] `train.log` 中无报错信息
- [ ] `summary.json` 中三个算法都有记录

### 9.3 评估后检查

- [ ] `compare_baselines.py` 返回码为 0
- [ ] `comparison.txt` 包含三种算法的完整指标
- [ ] SR 值在合理范围（0%~100%）
- [ ] SoC > Makespan（总代价 ≥ 最大完工时间，数学上应成立）
- [ ] Hybrid 的 Reward 应高于 Pure MAPPO

### 9.4 常见错误

| 错误 | 原因 | 解决 |
|:---|:---|:---|
| `ModuleNotFoundError: configs` | 未在项目根目录运行 | `cd cbs_-mappo && python experiments/...` |
| `AttributeError: perm_obs_manager` | `enable_permanent_obstacles=False` | 检查 WarehouseConfig |
| SR 始终 0% | 训练不足或障碍物太密 | 增加 episodes 或降低 density |
| `comparison.txt` 缺失某项 | 模型文件未找到 | 检查 `run_all.py` 是否成功完成 |

---

## 10. 附录：指标计算示例

### 示例 1：完整 episode

```
4 台 AGV，max_steps=64

AGV 0: 起点(0,0) → 目标(5,5)，路径长度 11（走了 10 步到达）
AGV 1: 起点(0,15) → 目标(5,10)，路径长度 7（走了 6 步到达）
AGV 2: 起点(15,0) → 目标(10,5)，路径长度 65（走了 64 步未到达）
AGV 3: 起点(15,15) → 目标(10,10)，路径长度 11（走了 10 步到达）

agent_done = [True, True, False, True]
SR = 3/4 = 0.75
SoC = (11-1) + (7-1) + (65-1) + (11-1) = 10 + 6 + 64 + 10 = 90
Makespan = max(10, 6, 64, 10) = 64
```

### 示例 2：评估指标聚合

```
评估 10 个 episode，得到 10 组 SR/SoC/Makespan：

SRs = [0.75, 0.50, 1.00, 0.75, 0.50, 0.75, 1.00, 0.75, 0.50, 0.75]
mean(SR) = 0.725

SoCs = [90, 120, 60, 95, 110, 88, 55, 92, 115, 90]
mean(SoC) = 91.5
std(SoC) = 21.3

Makespans = [64, 64, 45, 64, 64, 62, 42, 64, 64, 61]
mean(Ms) = 59.4
```

---

---

## 11. 后续扩展方向

> 本节内容来自原 `GUIDE.md` 的 P1/P2 架构设计。当前版本（方案 A）尚未实现，但可作为论文后续工作或 Phase 2 扩展的参考。

### 11.1 消融实验设计（Figure 4）

**目的**: 验证 Hybrid 方法中每个组件的贡献。

**变体定义**:

| 变体 | 名称 | 修改内容 |
|:---|:---|:---|
| A | 完整 Hybrid | 默认配置，作为基准 |
| B | 无 CBS 嵌入 | `path_encoder` 输出置零，`reward_cbs_follow=0` |
| C | 固定触发器 | 每 5 步强制重规划，忽略智能触发逻辑 |
| D | 每步触发 | `should_replan()` 始终返回 `True` |
| E | 无障碍 | `enable_permanent_obstacles=False` |

**实现策略**: 在 `HybridMAPPOTrainer` 中添加 `variant` 标志，而非创建 5 个独立脚本。

```bash
python experiments/ablation_study.py \
    --variant A \
    --num_agents 4 \
    --episodes 200 \
    --seed 1
```

**输出**: `results/ablation/{variant}/` 独立子目录，最后打印汇总对比表。

### 11.2 动态重规划实验（Phase 7）

**目的**: 对比四种方法在"精确时间、精确位置"出现障碍物时的重规划能力。

**核心设计**:
- **障碍物事件**: 在特定 timestep 于特定坐标注入永久障碍物
- **事件类型**:
  - `unique`: 阻断单个 AGV 的路径
  - `shared`: 阻断多个 AGV 的交叉点
  - `terminal`: 出现在目标点附近

**算法对比**:

| 算法 | 重规划策略 |
|:---|:---|
| Pure CBS | 障碍物出现时，用当前地图和当前位置重新运行完整 CBS |
| Pure MAPPO | 无显式重规划，依赖 RL 策略在局部观测中自然避让 |
| D* Lite | 基于优先级的增量重规划（需额外实现） |
| CBS-Hybrid | 智能触发器判断 → 增量重规划 |

**输出指标**: `replan_sr`, `delta_soc`, `replan_time_ms`, `delta_makespan`

**数据格式**（预留）:

```csv
instance_id,algorithm,replan_sr,delta_soc,replan_time_ms,delta_makespan,success
0,cbs,1.0,12,4500,8,true
0,mappo,0.75,45,0,15,true
0,hybrid,1.0,6,80,4,true
```

### 11.3 方法创新方向（提升论文贡献度）

> 当前 Hybrid 框架是"PA\* 规划 + MAPPO 学习"的融合，属于 A+B for C 类型。
> 要支撑三区期刊/会议，需要将以下至少一个方向做深，形成真正的 method contribution。

#### 方向对比总览

| 方向 | 改动量 | 审稿人新颖度 | 与当前架构冲突 | 消融实验清晰度 |
|:---|:---|:---|:---|:---|
| 🥇 Learned Replan Trigger | ~100 行 | ❌ 未见过 | 无 | 🟢 手写 vs 学习 |
| 🥈 Attention Path Encoding | ~200 行 | ⚠️ PointNet 变体 | 有（需改 Actor 输入维度） | 🟡 展平 vs attention |
| 🥉 Spatial Path Channel | ~20 行 | ⚠️ 语义分割常用 | 有（观测通道变化） | 🟡 有无 channel |
| 隐藏牌 Incremental Replan | 加对比实验 | ⚠️ 有少量工作 | 无 | 🟢 全局 vs 增量 |

#### 🥇 Learned Replan Trigger（推荐）

**核心改动**：将 `ReplanTrigger` 中的手写阈值（路径阻断检测 + 偏差检测 + 冷却期）替换为小型学习网络。

```
当前: if 路径有障碍 or 偏离 > 2格 → 触发，冷却 5步  （~40行硬编码）
升级: MLP(状态特征) → P(replan) ∈ [0,1]              （~100行）
```

**网络输入特征**：路径阻断比例、最大偏离距离、episode 进度、障碍物密度、智能体密度

**训练信号**：episode 结束后，SR=1 且重规划次数少 → 正向；SR=0 → 该触发时没触发 → 负向。复合损失 = 重规划成本 + 任务完成率。

**为什么够发三区**：MAPF 文献中重规划触发器全部使用手写规则；用学习网络根据实时状态判断"是否值得重规划"在 MAPF 领域是首次。

**前置条件**：必须在 Phase 2（动态障碍）下才有意义。静态环境重规划次数恒为 0，无可学习内容。

**为什么不是其他三个**：
- **Attention Path Encoding**：需要把 Actor 从 MLP 改为 Transformer 或加 cross-attention 层，等于重写半个网络，与"先跑通"的目标矛盾。
- **Spatial Path Channel**：最快（20行），但审稿人会质疑"只是加了个 feature channel，跟方法创新有什么关系"。
- **Incremental Replan 对比**：不是 method contribution，是一个不错的实验分析段落——不需要改代码，直接跑对比即可。

#### 实施路线

```
Phase 2 开启动态障碍 → 跑 CBS/MAPPO/Hybrid 对比（看 Hybrid 优势）
                         ↓
              手写 trigger 在 Phase 2 的表现作为 baseline
                         ↓
              Learned Trigger 替代手写 trigger → 训练 + 对比
                         ↓
              + Incremental vs Full replan 对比实验（充实实验部分）
```

#### 三区发文最低配置检查表

| 维度 | 要求 | 当前状态 |
|:---|:---|:---|
| 算法创新 | 至少一条做深 | ❌ 未启动 |
| 地图 | ≥ 3 张不同布局 | ❌ 只有 Map.txt |
| Agent 密度 | ≥ 3 个档位（4/8/12） | ❌ 只有 4 |
| Seed | ≥ 5 个 + 显著性检验 | ❌ 只有 seed=30 |
| Phase 2 动态障碍 | 必须跑 | ❌ |
| 消融实验 | 每个组件单独去掉 | ❌ |
| 基线 | CBS + MAPPO + Hybrid + 1 extra | ⚠️ 缺 1 个 |
| 命名修正 | CBS → PA\* 或 Planning-Guided | ❌ |

---

## 12. 数据格式规范

### 12.1 配置快照 Schema

每次实验运行保存 `config_snapshot.json`:

```json
{
  "timestamp": "2026-06-01T12:00:00",
  "git_commit": "abc123",
  "args": {"map": "warehouse_16_16", "num_agents": 4, "seed": 42},
  "env_config": {"num_agents": 4, "obs_radius": 2, "max_episode_steps": 64},
  "mappo_config": {"lr_actor": 3e-4, "gamma": 0.99, "num_episodes": 200},
  "variant": "A"
}
```

### 12.2 训练日志 Schema（预留）

未来实现 JSON 日志后的格式:

```json
[
  {"episode": 1, "train_reward": 12.3, "actor_loss": -0.01, "critic_loss": 1.5, "success_rate": 0.25},
  {"episode": 2, "train_reward": 15.6, "eval_reward": 18.2, "eval_reward_std": 2.1, "success_rate": 0.50}
]
```

> 注：当前版本训练日志保存在 `train.log`（文本格式），JSON 日志为后续优化项。

### 12.3 障碍物事件文件 Schema（预留）

动态实验使用:

```json
{
  "map": "warehouse_16_16",
  "num_agents": 4,
  "instances": [
    {
      "seed": 1001,
      "events": [
        {"timestep": 15, "position": [10, 5], "type": "unique", "affected_agents": [3]}
      ]
    }
  ]
}
```

---

## 13. 技术细节与架构决策

### 13.1 观测向量归一化

地图尺寸从 16×16 到 64×64 变化时，`target_direction` 和 `target_distance` 特征尺度不同。

**建议**: 在 `obs_to_vector()` 中归一化:

```python
di_norm = di / self.rows      # 范围 [-1, 1]
dj_norm = dj / self.cols
dist_norm = dist / (self.rows + self.cols)  # 近似最大曼哈顿距离
```

这确保 MLP 接收与地图尺寸无关的尺度不变输入。

### 13.2 最大回合步数缩放

`max_episode_steps=64` 对 32×32 地图配 32 个 AGV 可能太短。

**经验法则**:

```python
max_steps = max(64, map_size * 2)     # 静态环境
max_steps = max(128, map_size * 4)    # 动态环境（允许重规划开销）
```

### 13.3 种子管理（统计显著性）

论文通常要求每配置 3-5 个 seed。

**建议接口**（预留）:

```bash
python experiments/run_sweep.py \
    --config experiments/configs/hybrid_warehouse.yaml \
    --seeds 1,2,3 \
    --parallel 2
```

该脚本应:
1. 为每个种子生成独立进程
2. 跨种子聚合结果并计算 `mean ± std`

**当前替代方案**: 手动运行 3 次 `run_all.py --seed 1/2/3`，然后手动汇总。

---

## 14. 代码评审清单

DeepSeek 提交代码后，按此清单评审:

### 架构正确性
- [ ] 计划中的实验变量都有命令行参数
- [ ] `agent_paths` 正确记录完整轨迹（包含起始位置）
- [ ] `WarehouseGridEnv` 同时支持概率障碍物和事件障碍物而不重复代码

### 指标正确性
- [ ] `success_rate` = 完成智能体数 / 总智能体数
- [ ] `sum_of_costs` = 所有智能体的 (路径长度 - 1) 之和
- [ ] `makespan` = 所有智能体中 (路径长度 - 1) 的最大值
- [ ] 不同算法的指标计算方式一致

### 可复现性
- [ ] 每次实验保存完整配置快照
- [ ] `env.reset()` 和模型初始化之前固定随机种子
- [ ] 结果保存为结构化文件（JSON / CSV），而非仅打印到标准输出

### 代码质量
- [ ] 训练循环中没有硬编码常量
- [ ] 指标模块有边界情况的单元测试（空路径、全部完成、未完成）

---

## 15. 版本历史

| 日期 | 版本 | 变更 |
|:---|:---|:---|
| 2026-06-02 | v1.0 | 初始版本，方案 A 实验指南 |
| 2026-06-02 | v1.1 | 整合原 GUIDE.md 的 P1/P2 扩展内容、数据 Schema、技术细节 |
| 2026-06-20 | v2.0 | 升级为方案 B：支持 Map.txt 外部地图加载 + 每 episode 随机 AGV 起止点 |

---

**下一步**: 运行 `python experiments/run_all.py --episodes 200 --seed 42` 开始正式实验。
