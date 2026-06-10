# 消融实验设计

> **前提**: 开启动态障碍（`enable_permanent_obstacles=True`）  
> **对比基线**: A（完整 Hybrid）vs D（Pure MAPPO）—— Phase 1 已完成

---

## 1. 实验矩阵

| 变体 | 路径编码 | CBS 跟随奖励 | 重规划 | 说明 |
|:---|:---:|:---:|:---:|:---|
| **A — 完整 Hybrid** | ✅ | ✅ | Learned Trigger | 本文方法 |
| **B — 无路径编码** | ❌ | ✅ | Learned Trigger | 消融路径编码 |
| **C — 无 CBS 奖励** | ✅ | ❌ | Learned Trigger | 消融跟随/偏离奖励 |
| **D — Pure MAPPO** | ❌ | ❌ | 无 | 纯 RL 基线 |
| **E — 手写 Trigger** | ✅ | ✅ | Heuristic Trigger | 消融 learned trigger |
| **F — 无 Trigger** | ✅ | ✅ | 从不重规划 | 消融重规划本身的必要性 |
| **G — 每步触发** | ✅ | ✅ | 每步都重规划 | 消融智能触发的价值（上界） |

---

## 2. 论文必须做的（4 组对比）

| 优先级 | 对比 | 回答什么问题 |
|:---|:---|:---|
| 🔴 | **A vs D** | 整个 Hybrid 框架是否有效？（Phase 1 已跑） |
| 🔴 | **A vs B** | 路径编码是摆设还是真有用？ |
| 🔴 | **A vs C** | CBS 跟随/偏离奖励是否必要？ |
| 🔴 | **A vs E** | Learned Trigger 比手写阈值好多少？ |

## 3. 论文可选做的（1-2 组）

| 优先级 | 对比 | 回答什么问题 |
|:---|:---|:---|
| 🟡 | **E vs F vs G** | 重规划频率对性能的影响曲线 |
| 🟡 | **A + Incremental vs Full replan** | 增量重规划省了多少计算？ |

---

## 4. 实现方式

不需要建多个脚本。在 `train_hybrid.py` 中通过 CLI 参数控制变体：

### 4.1 路径编码消融

```bash
# A: 完整 Hybrid（默认，路径编码开启）
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000

# B: 无路径编码
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000 --no_path_encoding
```

实现方式：`--no_path_encoding` 时 `PathEncoder.encode()` 返回零向量，观测维度保持原样。

### 4.2 CBS 奖励消融

```bash
# C: 无 CBS 奖励
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000 --no_cbs_reward
```

实现方式：`--no_cbs_reward` 时 `reward_cbs_follow=0, penalty_deviation=0`。

### 4.3 Trigger 消融

```bash
# E: 手写阈值 trigger
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000 --heuristic_trigger

# A: Learned trigger（默认，不加 --heuristic_trigger）
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000 --learned_trigger

# F: 从不重规划
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000 --no_replan

# G: 每步触发
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --seed 30 --episodes 2000 --always_replan
```

实现方式：
- `--heuristic_trigger`：使用 `ReplanTrigger`（手写阈值）
- `--learned_trigger`：使用 `LearnedReplanTrigger`（默认行为）
- `--no_replan`：跳过 trigger 检查，永不触发重规划
- `--always_replan`：`should_replan()` 始终返回 True

---

## 5. 代码改动点

| 改动 | 文件 | 说明 |
|:---|:---|:---|
| 新增 CLI 参数 | `experiments/train_hybrid.py` | `--no_path_encoding`, `--no_cbs_reward`, `--heuristic_trigger`, `--no_replan`, `--always_replan` |
| 路径编码跳过 | `algorithms/hybrid/cbs_hybrid_trainer.py` | `merge_obs_with_path()` 在 `--no_path_encoding` 时返回原始观测 |
| CBS 奖励跳过 | `algorithms/hybrid/cbs_hybrid_trainer.py` | `collect_rollout()` 中 CBS 跟随/偏离奖励分支 |
| Trigger 切换 | `algorithms/hybrid/cbs_hybrid_trainer.py` | 不变——已支持 `isinstance(trigger, LearnedReplanTrigger)` 分支 |
| 无重规划 | `algorithms/hybrid/cbs_hybrid_trainer.py` | `--no_replan` 时跳过障碍检测 + trigger 检查 |
| 每步重规划 | `algorithms/hybrid/cbs_hybrid_trainer.py` | `--always_replan` 时 `should_replan` 跳过，直接触发 |

---

## 6. 预期结果

| 变体 | 预期 SR |
|:---|:---|
| A — 完整 Hybrid | 最高 |
| B — 无路径编码 | 低于 A，路径编码的贡献量 = A - B |
| C — 无 CBS 奖励 | 低于 A，CBS 奖励的贡献量 = A - C |
| D — Pure MAPPO | 最低 |
| E — 手写 Trigger | 接近 A，但重规划次数可能更多 |
| F — 无 Trigger | 低于 E，证明重规划的必要性 |
| G — 每步触发 | 接近 A，但计算开销远大于 A |

---

## 7. 实验执行计划

### Phase 2a: 核心消融（必须）

```bash
# 4 个变体，每个 2000 episodes × 3 seeds = 24 次训练
# 开启动态障碍

# A: 完整 Hybrid × 3 seeds
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --learned_trigger --seed 30 --episodes 2000 --enable_obstacles
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --learned_trigger --seed 42 --episodes 2000 --enable_obstacles
python experiments/train_hybrid.py --map_file map/Map.txt --randomize_start_goal --learned_trigger --seed 99 --episodes 2000 --enable_obstacles

# B: 无路径编码 × 3 seeds
# C: 无 CBS 奖励 × 3 seeds
# E: 手写 Trigger × 3 seeds
# D: Pure MAPPO（已跑过 Phase 1，Phase 2 重新跑一次）
# Pure CBS（已跑过 Phase 1，Phase 2 重新跑一次）
```

### Phase 2b: 补充消融（可选）

```bash
# F: 无 Trigger × 1 seed（验证重规划必要性）
# G: 每步触发 × 1 seed（验证智能触发的价值）
```
