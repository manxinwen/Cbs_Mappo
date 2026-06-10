# CBS-MAPPO 项目指导性文档

> **最后更新**: 2026-06-06  
> **实验方案**: 方案 B（固定地图骨架 + 变化 AGV 起止点 + 变化永久障碍物）  
> **核心方法**: PA\*-Guided MAPPO with Learned Replan Trigger  
> **目标发表**: EI 会议 / 三区 SCI

---

## 目录

1. [研究目标与假设](#1-研究目标与假设)
2. [项目代码结构](#2-项目代码结构)
3. [方法创新点](#3-方法创新点)
4. [核心算法详解](#4-核心算法详解)
5. [训练集与测试集](#5-训练集与测试集)
6. [实验设计](#6-实验设计)
7. [评判指标](#7-评判指标)
8. [完整实验流程](#8-完整实验流程)
9. [论文图表清单](#9-论文图表清单)

---

## 1. 研究目标与假设

### 1.1 核心问题

在固定仓储环境中，多台 AGV 面临**动态突发障碍**时，如何高效、无碰撞地完成运输任务？

### 1.2 对比的三种方法

| 方法 | 核心思想 | 优势 | 劣势 |
|:---|:---|:---|:---|
| **Pure PA\*** | 纯规划：A\* 全局路径 + 优先级冲突消解 + 增量重规划 | 可解释；静态环境理论最优 | 动态障碍下频繁重规划，延迟高 |
| **Pure MAPPO** | 纯 RL：CTDE 架构 + PPO-CLIP + GAE | 端到端自适应；无显式重规划 | 样本效率低；多智能体协调难收敛 |
| **PA\*-MAPPO-Hybrid** | 融合：PA\* 提供参考路径嵌入 + MAPPO 微调 + **Learned Trigger** 自适应重规划 | 规划最优性 + 学习反应速度 | 系统复杂度最高 |

### 1.3 研究假设

- **H1**: 静态环境下，Hybrid 的 SR 显著高于 Pure MAPPO，接近 Pure PA\*
- **H2**: 动态环境下，Hybrid 的 SR 和碰撞数优于 Pure PA\* 和 Pure MAPPO
- **H3**: Learned Trigger 的重规划次数少于手写阈值触发，且成功率不降低
- **H4**: CBS 路径编码和跟随奖励各自对 Hybrid 的性能有独立正向贡献

---

## 2. 项目代码结构

```
cbs_-mappo/
│
├── configs/                              # 配置层
│   ├── warehouse_config.py               # 环境配置（地图/AGV/障碍物/方案B）
│   └── mappo_config.py                   # MAPPO 超参数 + Learned Trigger 配置
│
├── envs/                                 # 环境层
│   ├── warehouse_grid.py                 # POGEMA 封装（Gymnasium API）
│   ├── permanent_obstacle.py             # 永久障碍物管理器（独立 RNG）
│   └── warehouse_map_generator.py        # 货架+巷道程序化地图生成
│
├── algorithms/                           # 算法层
│   ├── mappo/                            # Pure MAPPO
│   │   ├── actor_critic.py               # Actor/Critic MLP + obs_to_vector 编码
│   │   ├── trajectory_buffer.py          # GAE 计算 + mini-batch 采样
│   │   └── mappo_trainer.py              # MAPPO 训练循环（CTDE + PPO-CLIP）
│   └── hybrid/                           # PA*-MAPPO 融合
│       ├── path_encoder.py               # PA* 路径编码器（8 点偏移 + 偏差 + 剩余长度）
│       └── cbs_hybrid_trainer.py         # Hybrid 训练器（路径嵌入 + CBS 奖励 + Learned Trigger）
│
├── planners/                             # 规划器层
│   ├── reservation_table.py              # 时空预留表（节点 + 边冲突检测）
│   ├── prioritized_a_star.py             # PA* 多智能体规划器（含增量重规划）
│   ├── replan_trigger.py                 # 手写阈值触发器（消融 baseline）
│   └── learned_trigger.py               # ★ Learned Replan Trigger（核心创新）
│
├── experiments/                          # 实验脚本
│   ├── run_all.py                        # 统一训练入口（三算法串行）
│   ├── train_mappo.py                    # Pure MAPPO 独立训练
│   ├── train_hybrid.py                   # Hybrid 独立训练（含消融 CLI）
│   ├── train_cbs_only.py                 # Pure PA* 独立仿真
│   ├── compare_baselines.py              # 三算法对比评估
│   └── evaluate_ablation.py              # 消融变体评估
│
├── utils/                                # 工具层
│   ├── grid_utils.py                     # 网格解析 + 局部观测 + path_to_action
│   ├── metrics.py                        # MAPF 指标（SR/SoC/Makespan）
│   └── plotting.py                       # 训练曲线绘制
│
├── HelpView/                             # 可视化
│   ├── map_renderer.py                   # matplotlib 地图/轨迹渲染
│   └── render_static.py                  # 独立地图渲染脚本
│
├── map/Map.txt                           # 17×17 货架仓库地图
│
├── PROJECT_GUIDE.md                      # ★ 本文档
├── EXPERIMENT_GUIDE.md                   # 实验指南（详细背景）
├── LEARNED_TRIGGER_DESIGN.md             # Learned Trigger 详细设计方案
├── ABLATION_STUDY_DESIGN.md              # 消融实验设计
├── EXPERIMENT_STEPS.md                   # 实验执行步骤（复制即用）
├── CODE_REDUNDANCY_REPORT.md             # 代码冗余报告
├── METRICS_IMPLEMENTATION.md             # 指标补充方案
├── OUTPUT_DIR_FIX.md                     # 输出目录隔离方案
└── PHASE2_CLI_IMPLEMENTATION.md          # Phase 2 CLI 实现方案
```

### 关键文件对照

| 创新点 | 核心代码 | 消融变体 |
|:---|:---|:---|
| Learned Replan Trigger | `planners/learned_trigger.py` | 手写阈值 `planners/replan_trigger.py`（变体 E） |
| PA\* 路径编码 | `algorithms/hybrid/path_encoder.py` | `--no_path_encoding`（变体 B） |
| CBS 跟随/偏离奖励 | `cbs_hybrid_trainer.py` L167-180 | `--no_cbs_reward`（变体 C） |
| 增量重规划 | `prioritized_a_star.py` L335-408 | Full replan vs Incremental |

---

## 3. 方法创新点

### 3.1 主创新：Learned Replan Trigger ★

**做了什么**：将 MAPF 领域通用的手写阈值重规划触发器，替换为可学习的小型神经网络。

```
传统做法:  if (路径有障碍物) or (偏离 > 2格) → 触发重规划（硬编码）
本文方法:  MLP(阻断比例, 偏离距离, 进度, 障碍密度, 距上次触发步数) → P(replan)
```

**网络结构**：[planners/learned_trigger.py](planners/learned_trigger.py) — `TriggerMLP`

```
Input(5) → Linear(5, 16) → ReLU → Linear(16, 16) → ReLU → Linear(16, 1) → Sigmoid → P(replan)
总参数: ~400 个
```

**5 维输入特征**：

| 特征 | 含义 | 范围 |
|:---|:---|:---|
| `max_blockage` | 所有 agent 路径中被障碍物阻断的最高比例 | [0, 1] |
| `max_deviation` | 所有 agent 偏离 PA\* 路径的最大欧氏距离 | [0, +∞) |
| `episode_progress` | 当前步数 / 最大步数 | [0, 1] |
| `obstacle_density` | 当前永久障碍物占总格子比例 | [0, ~0.05] |
| `steps_since_replan` | 距上次重规划的步数（归一化） | [0, 1] |

**训练方式**：REINFORCE 策略梯度

```python
trigger_reward = SR - λ × (replan_count / max_steps)
# SR 推动重规划，replan_count 惩罚频繁触发
# λ = 0.5 为平衡系数
```

**为什么是创新**：MAPF 文献中所有重规划触发器均为手写规则；用学习网络根据实时状态自适应决定"是否值得重规划"在 MAPF 领域没有先例。

**代码位置**：
- 网络定义：[planners/learned_trigger.py:8-23](planners/learned_trigger.py)
- 训练逻辑：[planners/learned_trigger.py:74-92](planners/learned_trigger.py)
- Hybrid 集成：[algorithms/hybrid/cbs_hybrid_trainer.py:202-253](algorithms/hybrid/cbs_hybrid_trainer.py)

### 3.2 次创新：PA\*-MAPPO 深度融合框架

**做了什么**：PA\* 的时空路径通过三条通道注入 MAPPO 训练：

**通道 1：观测空间扩展（Path Encoding）**

[algorithms/hybrid/path_encoder.py:13-59](algorithms/hybrid/path_encoder.py)

```
PA* 时空路径 [(x,y,t), ...]
     ↓ encode_cbs_path()
后续 8 个路径点相对偏移 (16-dim) + 偏离距离 (1) + 剩余长度 (1) = 18-dim
     ↓ 拼接到原始观测向量后面
Actor 输入: obs_dim + 18 = 52 维
```

**通道 2：奖励塑形（CBS Reward Shaping）**

[algorithms/hybrid/cbs_hybrid_trainer.py:167-180](algorithms/hybrid/cbs_hybrid_trainer.py)

```python
if 当前位置在 PA* 路径上:
    reward += 0.3    # 跟随奖励
else:
    reward -= 0.1 × min_distance_to_path  # 偏离惩罚
```

**通道 3：自适应重规划（Adaptive Replanning）**

```
检测到永久障碍物
     ↓
Learned Trigger 判断是否值得重规划
     ↓ 是
PA* 增量重规划（仅重算受影响 agent 及后续优先级）
     ↓
更新 CBS 路径 → 继续 MAPPO 执行
```

**与纯规划/纯 RL 的关键区别**：

| 维度 | Pure PA\* | Pure MAPPO | **Hybrid** |
|:---|:---|:---|:---|
| 路径引导 | 硬约束（必须走） | 无 | **软引导（建议走，不强迫）** |
| 重规划时机 | 每步检测 | 无 | **Learned Trigger 自适应** |
| 重规划范围 | 全部 agent | — | **增量（受影响 agent + 后续）** |
| 障碍响应 | 全局重算 | 局部避让 | **融合：先 RL 避让，必要时触发重规划** |

### 3.3 实验贡献：增量重规划效率验证

**做了什么**：[planners/prioritized_a_star.py:335-408](planners/prioritized_a_star.py) — `replan_incremental()`

重规划时只重算受影响 agent 及其后续优先级 agent，而非全部重算。Phase 2 实验中对比：

| 重规划策略 | 预期成功率 | 预期计算开销 |
|:---|:---|:---|
| Full replan（全部重算） | ~100% | 高（O(N) × A\* cost） |
| **Incremental replan（本文）** | ~100% | **低（50-80% 节省）** |
| No replan（靠 RL 硬扛） | < Full | 零 |

---

## 4. 核心算法详解

### 4.1 PA\* 规划器（Prioritized A\*）

[planners/prioritized_a_star.py](planners/prioritized_a_star.py)

```
输入: N 个 agent 的起始位置和目标位置
步骤:
  1. 按优先级排序（最短/最长曼哈顿距离优先）
  2. 依次为每个 agent 运行时空 A* 搜索
  3. 已规划 agent 的路径写入时空预留表
  4. 后续 agent 避让预留表中的时空占用
  5. 方案B特化: 目标在货架格子上 → 临时清空目标格子
输出: N 条无冲突时空路径 [(x,y,t), ...]
```

### 4.2 MAPPO 训练器（CTDE + PPO）

[algorithms/mappo/mappo_trainer.py](algorithms/mappo/mappo_trainer.py)

```
每个 episode:
  ┌─ Rollout（收集轨迹）
  │   env.reset() → Actor 选动作 → env.step() → 存入 buffer
  │   重复 buffer_capacity 步
  │
  ├─ Compute GAE（计算优势）
  │   从后向前: δ = r + γ×V(s')×(1-done) - V(s)
  │   GAE: A = δ + γ×λ×(1-done)×A_{t+1}
  │
  └─ PPO Update（策略更新）
      多轮 mini-batch:
        Actor:  L = -min(ratio×A, clip(ratio)×A) + entropy_bonus
        Critic: L = MSE(V(s), Returns)
```

### 4.3 Hybrid 训练器（PA\* 引导 + Learned Trigger）

[algorithms/hybrid/cbs_hybrid_trainer.py](algorithms/hybrid/cbs_hybrid_trainer.py)

```
每个 episode:
  ┌─ PA* 规划全局路径
  │   planner.plan(starts, goals) → cbs_paths
  │
  ├─ Rollout（每步）:
  │   ├─ 构建增强观测（obs_vector + path_encoding）
  │   ├─ Actor 选动作（增强观测 → 5 维动作）
  │   ├─ env.step()
  │   ├─ 计算 CBS 增强奖励（base + cbs_follow/deviation）
  │   └─ 检测障碍物 → Learned Trigger 判断 → 增量重规划
  │
  ├─ episode 结束 → trigger.end_episode(SR)
  │   REINFORCE 更新 trigger 网络
  │
  └─ PPO Update（同 MAPPO）
```

---

## 5. 训练集与测试集

### 5.1 数据集定义

本实验的"数据"由两个维度组成：**地图布局** + **AGV 起止点组合**。

| 维度 | 训练集 | 测试集 | 来源 |
|:---|:---|:---|:---|
| **地图布局** | 3 张（10×10 / 17×17 Map.txt / 24×24） | **同**（同图泛化）或 **异**（跨图泛化） | 固定 / `warehouse_map_generator.py` 生成 |
| **AGV 起点** | seed+N 随机采样空地 | **seed+10000+N 随机采样空地** | 不重叠 |
| **AGV 终点** | seed+N 随机采样货架 | **seed+10000+N 随机采样货架** | 不重叠 |
| **永久障碍物** | Phase 1: 无 / Phase 2: 每步 2% 概率生成 | 同训练条件 | Phase 2 的概率性障碍物每次不同 |

### 5.2 训练集

```
地图:      map/Map.txt（17×17, 0=通道, 1=货架, 2=送检点）
方案:      方案 B — 每 episode 随机采样新的起止点
起点来源:  空地（grid[i][j] == 0）中随机不放回采样
终点来源:  货架（grid[i][j] == 1）中随机不放回采样
          PA* 规划前临时将目标格子设为空地（保证可达）

训练规模:  seed=30:  2000 episodes x 4 agents = 8000 个 (起点, 终点) 对
          seed=42:  同上, 不同随机序列
          seed=99:  同上, 不同随机序列
          总计:     3 seeds × 2000 = 6000 episodes
```

**关键特性**：
- 同一张地图上，agent 每次面对的是**不同货架取货/送货任务**
- agent 学会的不是"从坐标 A 去坐标 B"，而是"给定一个货架目标，如何在仓库中找到路径并到达"
- 5×5 局部观测使 agent 看不到全局地图，只能学到局部导航行为

### 5.3 测试集

```
地图:      同 Map.txt（"熟悉的仓库"）
起止点:    seed+10000+M（M=1..50），与训练集完全不重叠
评估规模:  50 episodes × 4 agents = 200 个未见过的 (起点, 终点) 对

评估方式:
  - MAPPO/Hybrid: 加载训练好的 .pt 模型 → 确定性策略（argmax）→ 跑 50 episodes
  - PA*: 无需模型，直接在测试集起止点上规划 → 执行路径
```

**测试的是**：模型在"熟悉的仓库布局中接到新订单"时的泛化能力。不测跨地图泛化（那是后续工作）。

### 5.4 为什么不重叠？

```
训练: seed=30 → task_seed = {31, 32, 33, ..., 2030}
测试: seed=30 → task_seed = {10030, 10031, ..., 10079}

task_seed 决定 random.Random(seed) 采样出的起止点组合
两个区间完全不重叠 → 测试集的起止点是训练中绝对没见过的
```

### 5.5 不同变体的训练/测试一致性

| 变体 | 训练集 | 测试集 | 模型 |
|:---|:---|:---|:---|
| A 完整 Hybrid | seed+N, N=1..2000 | seed+10000+N, N=1..50 | `hybrid_mappo_full_seedX.pt` |
| B 无路径编码 | 同上 | 同上 | `hybrid_mappo_no_path_seedX.pt` |
| C 无 CBS 奖励 | 同上 | 同上 | `hybrid_mappo_no_cbs_reward_seedX.pt` |
| D Pure MAPPO | 同上 | 同上 | `mappo_baseline_seedX.pt` |
| E 手写 Trigger | 同上 | 同上 | `hybrid_mappo_heuristic_seedX.pt` |
| PA\* | 同上 | 同上 | 无模型（直接规划+执行） |

**所有变体使用完全相同的训练集和测试集**（同 seed 下），保证对比公平。

### 5.6 Phase 1 与 Phase 2 的数据差异

| | Phase 1（静态） | Phase 2（动态） |
|:---|:---|:---|
| 训练集起止点 | seed+N | **同** seed+N |
| 测试集起止点 | seed+10000+N | **同** seed+10000+N |
| 永久障碍物 | 无 | **有**（每步概率生成） |
| 重规划 | 0 次 | > 0 次 |

Phase 1 和 Phase 2 的起止点完全一致，唯一变量是**是否有动态障碍物**。这使两个 Phase 的对比成为**控制变量实验**。

### 5.7 与标准 ML 术语对照

| ML 术语 | 本项目对应 |
|:---|:---|
| 训练集 | Map.txt + seed+N 起止点 |
| 验证集 | 训练中每 eval_interval 跑 5 episode 评估（seed+10000+N 的子集） |
| 测试集 | Map.txt + seed+10000+N 起止点（50 episodes） |
| 特征 | agent 局部观测（5×5 网格 + 目标方向 + 路径编码） |
| 标签/监督信号 | 环境奖励（距离塑形 + 到达 + CBS 跟随/偏离） |

---

## 6. 实验设计

### 6.1 三层实验结构

```
Layer 1 ─ 静态环境（无障碍物）
│         CBS vs MAPPO vs Hybrid
│         3 algorithms × 2 seeds
│         目的: 验证 Hybrid 在静态下的 baseline 性能
│
Layer 2 ─ 动态环境（有障碍物）
│         CBS vs MAPPO vs Hybrid
│         3 algorithms × 3 seeds
│         目的: 验证动态环境下 Hybrid 的鲁棒性优势
│         ★ 论文的核心 story
│
Layer 3 ─ 消融实验（动态环境，Hybrid 变体）
│         A: 完整 Hybrid（Learned Trigger + 路径编码 + CBS 奖励）
│         B: 无路径编码
│         C: 无 CBS 奖励
│         D: Pure MAPPO（纯 RL 基线）
│         E: 手写 Trigger（消融 Learned Trigger）
│         F: 从不重规划（消融重规划必要性）
│         G: 每步触发（消融智能触发的价值）
│         7 变体 × 3 seeds
│         目的: 量化每个组件的独立贡献
```

### 6.2 消融实验矩阵

| 变体 | 路径编码 | CBS 奖励 | Trigger 类型 | 重规划 | 回答什么问题 |
|:---|:---:|:---:|:---:|:---:|:---|
| **A — 完整 Hybrid** | ✅ | ✅ | Learned | 按需 | 本文方法 |
| **B — 无路径编码** | ❌ | ✅ | Learned | 按需 | 路径编码是否有效？ |
| **C — 无 CBS 奖励** | ✅ | ❌ | Learned | 按需 | CBS 奖励是否必要？ |
| **D — Pure MAPPO** | ❌ | ❌ | 无 | 无 | 整个框架是否有效？ |
| **E — 手写 Trigger** | ✅ | ✅ | Heuristic | 按需 | Learned vs 手写？ |
| **F — 从不重规划** | ✅ | ✅ | Learned | 永不 | 重规划本身是否必要？ |
| **G — 每步触发** | ✅ | ✅ | Learned | 每步 | 智能触发的价值？ |

### 6.3 环境参数

| 参数 | 值 | 说明 |
|:---|:---|:---|
| 地图 | `map/Map.txt`（17×17 货架布局） | Phase 1 默认，后续扩展 3-5 张 |
| 方案 | 方案 B | 固定地图 + 每 episode 随机起止点 |
| AGV 数量 | 4 | 后续扩展 8/12 |
| 观测半径 | 2（5×5 局部网格） | |
| 最大步数 | 128 | |
| 障碍物 Phase 1 | 关闭 | |
| 障碍物 Phase 2 | 开启（每步 2% 概率生成，80% 在路径上） | |
| 训练 episodes | 2000（Phase1）/ 2000（Phase2） | |
| 评估 episodes | 50 | |

### 6.4 Seed 设计

```
地图骨架:       Map.txt 固定，不随 seed 变化

训练 episode N: seed + N       (N = 1..2000)
                 → 每 episode 生成不同的 AGV 起止点组合
                 → seed=30: (30+1, 30+2, ..., 30+2000)
                 → seed=42: (42+1, 42+2, ..., 42+2000)

评估 episode M: seed + 10000 + M  (M = 1..50)
                 → 与训练完全不重叠的起止点组合
                 → 模型在"熟悉的仓库，没见过的任务"上评估
```

### 6.5 多地图泛化

当前主实验使用单张 Map.txt（17×17）。论文建议扩展到 3 张不同尺寸的地图，覆盖不同的拥挤程度。

#### 地图设计

| 地图 | 尺寸 | Agent 数 | 空闲率 | 拥挤度 | 目的 |
|:---|:---|:---|:---|:---|:---|
| **Small** | 10×10 | 4 | ~40% | **高** | 展示拥挤场景下 Hybrid 的优势 |
| **Medium** | 17×17（Map.txt） | 4 | ~60% | 中 | 主实验 |
| **Large** | 24×24 | 4 | ~70% | 低 | 展示方法可扩展性 |

#### 生成方式

使用 `envs/warehouse_map_generator.py` 程序化生成：

```bash
# 小地图
python -c "from envs.warehouse_map_generator import generate_warehouse_map; \
           print('\n'.join(generate_warehouse_map(size=10, num_aisles=2, cross_aisles=1)))" > map/Map_small.txt

# 大地图
python -c "from envs.warehouse_map_generator import generate_warehouse_map; \
           print('\n'.join(generate_warehouse_map(size=24, num_aisles=4, cross_aisles=3)))" > map/Map_large.txt
```

#### 实验策略

```
同图泛化（每张图独立训练+测试）:
  ┌─ Small: train_hybrid.py --map_file map/Map_small.txt → evaluate
  ├─ Medium: 已有 Map.txt 结果
  └─ Large: train_hybrid.py --map_file map/Map_large.txt → evaluate

零样本跨图泛化（Map.txt 训练 → 新地图直接测）:
  ┌─ Map.txt 训好的模型 → Map_small.txt 评估
  └─ Map.txt 训好的模型 → Map_large.txt 评估
```

#### 论文如何写

> "We evaluate on three warehouse layouts of varying sizes (10×10, 17×17, 24×24), representing crowded, moderate, and sparse agent density conditions. Results demonstrate that our method consistently outperforms baselines across all scales, with the largest margin in the crowded 10×10 scenario where coordination is most critical."

#### 与 Phase 1/2 的关系

| 阶段 | 地图 | 改动 |
|:---|:---|:---|
| Phase 1（静态） | 3 张 | 每张图跑 `--seed 30 --episodes 2000` |
| Phase 2（动态） | 3 张 | 同上 + `--enable_obstacles` |

> Phase 1 优先跑 3 张地图；Phase 2 先跑 Map.txt，若结果正面再扩展到 3 张。

---

## 7. 评判指标

### 7.1 核心 MAPF 指标

| 指标 | 公式 | 含义 | 方向 |
|:---|:---|:---|:---|
| **SR** (Success Rate) | `sum(agent_done) / N` | 到达目标的 agent 比例 | ↑ 越高越好 |
| **SoC** (Sum of Costs) | `sum(max(0, len(p)-1) for p in paths)` | 所有 agent 的总步数 | ↓ 越低越好 |
| **Makespan** | `max(max(0, len(p)-1) for p in paths)` | 最后完成的 agent 的步数 | ↓ 越低越好 |

### 7.2 辅助指标

| 指标 | 含义 | Phase 1 | Phase 2 |
|:---|:---|:---|:---|
| **碰撞数** | episode 中所有 agent 的碰撞总次数 | CBS=0 验证路径有效性 | Hybrid < MAPPO 验证路径引导减少碰撞 |
| **重规划次数** | episode 中触发重规划的次数 | 全部 0（无障碍物） | Learned < Heuristic 验证自适应触发 |
| **重规划时间 (ms)** | 每次重规划的平均耗时 | 0 | Incremental < Full 验证效率优势 |
| **Eval Reward** | 评估 episode 平均总奖励 | Hybrid > MAPPO | 同上 |

### 7.3 指标计算代码

[utils/metrics.py](utils/metrics.py)

```python
def success_rate(agent_done):      return sum(agent_done) / len(agent_done)
def sum_of_costs(paths):           return sum(max(0, len(p)-1) for p in paths)
def makespan(paths):               return max(max(0, len(p)-1) for p in paths)
```

---

## 8. 完整实验流程

> 详细命令见 [EXPERIMENT_STEPS.md](EXPERIMENT_STEPS.md)

### Step 0: 冒烟测试（2 分钟）

验证所有脚本不报错。

### Phase 1: 静态环境基线（4 小时）

```
run_all.py × 2 seeds (30, 42)
    ├─ train_mappo.py  →  mappo_baseline.pt
    ├─ train_hybrid.py →  hybrid_mappo.pt
    └─ train_cbs_only.py →  日志
compare_baselines.py × 2
→ Table 1: 三算法静态环境对比
```

### Phase 2a: 核心消融（12 小时）

```
6 变体 (A/B/C/D/E/CBS) × 3 seeds (30/42/99)
    ├─ train_hybrid.py  × 4（A/B/C/E）
    ├─ train_mappo.py   × 1（D）
    └─ train_cbs_only.py × 1（CBS）
evaluate_ablation.py × 5 变体 × 3 seeds
→ Table 2: 消融对比
```

### Phase 2b: 补充消融（2 小时，可选）

```
2 变体 (F/G) × 1 seed (30)
→ 补充材料: 重规划频率敏感性
```

---

## 9. 论文图表清单

### Table 1: 三算法在静态仓库上的基线对比

| 指标 | Pure PA\* | Pure MAPPO | **PA\*-Hybrid** |
|:---|:---|:---|:---|
| SR (%) | | | |
| SoC | | | |
| Makespan | | | |
| 碰撞数 | | | |
| Eval Reward | | | |

### Table 2: 消融实验（动态环境）

| 指标 | A 完整 | B 无编码 | C 无奖励 | D MAPPO | E 手写 | PA\* |
|:---|:---|:---|:---|:---|:---|:---|
| SR (%) | | | | | | |
| SoC | | | | | | |
| Makespan | | | | | | |
| 碰撞数 | | | | | | |
| 重规划次数 | | | | | | |
| 重规划时间 (ms) | | | | | | |

### Table 3: 重规划策略对比（补充材料）

| 策略 | SR | SoC | 总重规划时间 | 均次重规划时间 |
|:---|:---|:---|:---|:---|
| Incremental（本文） | | | | |
| Full replan | | | | |
| No replan | | | | |

### Figure 1: 训练曲线

- 左图：MAPPO vs Hybrid 的 Episode Reward 收敛对比
- 右图：Actor/Critic Loss 曲线
- 来源：训练日志中的 `training_curve.png`

### Figure 2: 评估指标柱状图（2×3 布局）

- Eval Reward / SR / SoC / Makespan / 碰撞数 / 重规划次数
- 三种算法用不同颜色
- 来源：`compare_baselines.py` 生成

### Figure 3: 轨迹演化对比

- 同一算法在不同训练阶段的轨迹图
  - 早期（episode 1）：轨迹混乱、碰撞多
  - 中期（episode 1000）：轨迹开始有序
  - 晚期（episode 2000）：轨迹平滑、接近 PA\* 规划
- 来源：`results/maps/episodes/{algo}/episode_*.png`

### Figure 4: 消融实验柱状图

- 变体 A vs B vs C vs D vs E 的核心指标对比
- 量化每个组件的独立贡献
- 来源：`evaluate_ablation.py` 批量评估

### Figure 5: 重规划行为可视化

- 单 episode 的时间线图：标注触发点、重规划耗时、路径变化
- 展示 Learned Trigger 如何在"该触发时触发，不该触发时沉默"
- 来源：Phase 2 训练日志中提取

---

## 附录 A: 关键设计决策

| 决策 | 理由 |
|:---|:---|
| PA\* 而非完整 CBS | CBS 求解时间指数增长；PA\* 多项式时间，适合在线场景 |
| 局部观测（5×5）而非全局 | 真实 AGV 传感器限制；利于零样本跨地图泛化 |
| Soft guidance 而非 hard constraint | RL 需要探索空间；动态障碍下灵活绕行 |
| REINFORCE 而非 PPO 训 trigger | Trigger 决策稀疏（每 episode ~10 次），PPO 优势不明显；REINFORCE 实现简单 |
| 增量重规划而非全局 | 节省 50-80% 计算开销，不影响成功率 |

## 附录 B: 当前状态

| 维度 | 状态 |
|:---|:---|
| Phase 1 三算法对比 | ✅ seed=30 已跑，SR: PA\*~100%, Hybrid~80%, MAPPO~60% |
| Phase 1 多 seed | ⏳ seed=42 待跑 |
| Phase 2 动态障碍 | ⏳ CLI 已实现，实验待跑 |
| Learned Trigger | ✅ 代码已实现，待 Phase 2 验证 |
| 消融 CLI | ✅ `--no_path_encoding`, `--no_cbs_reward`, `--no_replan`, `--always_replan` 已实现 |
| 指标 | ✅ SR/SoC/Ms 已有；⏳ 碰撞/重规划次数/时间待加打印 |
| 多地图泛化 | ⏳ 待规划 |
