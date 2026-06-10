# Learned Replan Trigger — 详细设计方案

> **状态**: 待实现  
> **目标**: 将手写阈值触发器替换为可学习的小型网络，作为论文核心 method contribution  
> **改动范围**: `planners/replan_trigger.py` 新增类 + `algorithms/hybrid/cbs_hybrid_trainer.py` 集成

---

## 1. 当前状态（手写 Trigger）

`ReplanTrigger` 位于 [planners/replan_trigger.py](planners/replan_trigger.py)，基于两个硬编码条件 + 冷却期：

| 条件 | 逻辑 | 参数 |
|:---|:---|:---|
| 路径阻断 | CBS 路径上出现永久障碍物 | `blockage_threshold=1.0` |
| 执行偏差 | agent 偏离 CBS 路径超过 N 格 | `deviation_threshold=2.0` |
| 冷却期 | 两次触发之间至少间隔 N 步 | `cooldown_steps=5` |

触发后调用 `PrioritizedAStarPlanner.replan_incremental()` 做增量重规划。

**问题**: 阈值为人工设定，无法根据环境动态调整。

---

## 2. 升级目标

新增 `LearnedReplanTrigger` 类，替代手写 `ReplanTrigger`。核心变化：

```
之前: if 路径有障碍 or 偏离 > 2格 → 触发
之后: MLP(状态特征) → P(replan) → 采样决定是否触发
```

---

## 3. 网络设计

### 3.1 输入特征（5 维，全局聚合）

每个时间步，从所有 agent 的状态中提取全局特征：

| 特征 | 类型 | 含义 | 范围 |
|:---|:---|:---|:---|
| `max_blockage` | float | 所有 agent 路径中，被障碍物阻断的最高比例 | [0, 1] |
| `max_deviation` | float | 所有 agent 离各自 CBS 路径的最大欧氏距离 | [0, +∞) |
| `episode_progress` | float | 当前步 / max_episode_steps | [0, 1] |
| `obstacle_density` | float | 当前永久障碍物占地图总格子比例 | [0, ~0.05] |
| `steps_since_replan` | float | 距上次重规划已过步数（归一化 = count / max_steps） | [0, 1] |

**聚合方式**: 对所有 agent 取 max 或 mean。设计文档建议用 max（保守策略：只要有一个 agent 路径严重受阻就该关注）。

### 3.2 网络结构

```
Input(5) → Linear(5, 16) → ReLU → Linear(16, 16) → ReLU → Linear(16, 1) → Sigmoid → P(replan)
```

- 总参数量 ≈ 5×16 + 16 + 16×16 + 16 + 16×1 + 1 ≈ 400 个参数
- 保留在 CPU 上运行，不依赖 GPU

### 3.3 输出

`P(replan) ∈ [0, 1]`，表示当前步触发重规划的概率。调用方用 `random.random() < P(replan)` 采样决定是否触发。

---

## 4. 训练信号设计

### 4.1 Episode 级回报

每个 episode 结束后计算 trigger 的回报：

```python
trigger_reward = SR - λ * (replan_count / max_episode_steps)
```

| 项 | 含义 | 推动方向 |
|:---|:---|:---|
| `SR` | 成功率，0~1 | 鼓励重规划（提高成功率） |
| `λ * replan_count/max_steps` | 重规划成本惩罚 | 抑制频繁重规划 |

`λ` 建议初始值 = 0.5，可调。

### 4.2 REINFORCE 更新

使用最简单的策略梯度方法训练 trigger 网络。每步的决策 `a_t ∈ {0, 1}`（不触发/触发），episode 结束后用同一回报更新所有步：

```python
# episode 结束后
G = SR - lambda_val * replan_count / max_steps  # episode 级回报
loss = 0
for (features, action, prob) in episode_log:
    # REINFORCE: -log P(action) * G  （G 作为 baseline）
    log_prob = action * log(prob) + (1 - action) * log(1 - prob)
    loss += -log_prob * G
loss.backward()
optimizer.step()
```

> 可选增强：使用 baseline（移动平均的 G）减小方差：
> ```python
> advantage = G - baseline
> baseline = 0.9 * baseline + 0.1 * G
> ```

### 4.3 优化器配置

```python
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
```

trigger 网络很小（~400 参数），用较高学习率快速收敛。

---

## 5. 类接口设计

### 5.1 新增类 `LearnedReplanTrigger`

```python
class LearnedReplanTrigger:
    """可学习的重规划触发器"""
    
    def __init__(self, max_steps=128, penalty_lambda=0.5, lr=1e-3):
        self.net = TriggerMLP()              # 5→16→16→1 网络
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.max_steps = max_steps
        self.penalty_lambda = penalty_lambda
        self.baseline = 0.0                  # REINFORCE baseline
        self.steps_since_replan = 0
        self.episode_log = []                # 存储本 episode 的决策记录
        self.replan_count = 0
    
    def should_replan(self, blockage_ratio, max_deviation, 
                      episode_step, obstacle_density) -> bool:
        """根据当前状态采样决定是否重规划"""
        # 1. 构造特征向量
        prog = episode_step / self.max_steps
        since = self.steps_since_replan / self.max_steps
        features = torch.FloatTensor([blockage_ratio, max_deviation, 
                                       prog, obstacle_density, since])
        # 2. 前向传播
        with torch.no_grad():
            p = self.net(features).item()
        # 3. 采样
        action = random.random() < p
        # 4. 记录
        self.episode_log.append((features, action, p))
        if action:
            self.steps_since_replan = 0
            self.replan_count += 1
        else:
            self.steps_since_replan += 1
        return action
    
    def end_episode(self, success_rate: float):
        """episode 结束，计算回报并更新网络"""
        G = success_rate - self.penalty_lambda * self.replan_count / self.max_steps
        advantage = G - self.baseline
        self.baseline = 0.9 * self.baseline + 0.1 * G
        
        self.optimizer.zero_grad()
        loss = torch.tensor(0.0)
        for features, action, prob in self.episode_log:
            log_prob = action * torch.log(prob) + (1 - action) * torch.log(1 - prob)
            loss += -log_prob * advantage
        loss.backward()
        self.optimizer.step()
        
        # 重置 episode 状态
        self.episode_log = []
        self.replan_count = 0
        self.steps_since_replan = 0
    
    def save(self, path): ...
    def load(self, path): ...
```

### 5.2 保留旧的 `ReplanTrigger`

旧的 `ReplanTrigger` 类**保留不动**，作为消融实验的 baseline（"手写阈值"变体）。两个类共享相同的外部调用接口，训练脚本通过配置切换。

---

## 6. Hybrid Trainer 集成改动

### 6.1 需要修改的代码位置

文件: [algorithms/hybrid/cbs_hybrid_trainer.py](algorithms/hybrid/cbs_hybrid_trainer.py)  
方法: `collect_rollout()` — 重规划触发段落（当前约 L197-L231）

### 6.2 改动逻辑（伪代码）

```python
# === 每个 step 末尾，检测障碍物 ===
if self.env.perm_obs_manager:
    perm_obs = self.env.perm_obs_manager.obstacles
    
    if isinstance(self.trigger, LearnedReplanTrigger):
        # 使用 learned trigger
        blockage_ratio, max_deviation = self._compute_trigger_features(
            current_positions, spatial_paths, perm_obs)
        should_replan = self.trigger.should_replan(
            blockage_ratio, max_deviation, self.env.episode_step,
            len(perm_obs) / (self.grid_size[0] * self.grid_size[1]))
    else:
        # 使用手写 trigger（原有逻辑）
        should_trigger, triggered = self.trigger.check_global_trigger(
            current_positions, spatial_paths, perm_obs, self.env.episode_step)
        should_replan = should_trigger
    
    if should_replan:
        episode_replan += 1
        # ... 重规划逻辑保持不变 ...
```

### 6.3 新增辅助方法

```python
def _compute_trigger_features(self, positions, spatial_paths, obstacles):
    """计算 learned trigger 需要的输入特征"""
    blockage_ratios = []
    deviations = []
    for i, path in enumerate(spatial_paths):
        if not path:
            continue
        # 路径阻断比例
        blocked = sum(1 for p in path if p in obstacles)
        blockage_ratios.append(blocked / len(path))
        # 最大偏离距离
        pos = positions[i]
        min_dist = min(math.dist(pos, p) for p in path)
        deviations.append(min_dist)
    
    return max(blockage_ratios) if blockage_ratios else 0.0, \
           max(deviations) if deviations else 0.0
```

### 6.4 episode 结束时触发 trigger 更新

在 `collect_rollout()` 的 return 之前：

```python
# episode 结束后，更新 learned trigger
if isinstance(self.trigger, LearnedReplanTrigger):
    sr = sum(self.env.agent_done) / self.num_agents
    self.trigger.end_episode(sr)
```

---

## 7. 训练配置

在 `configs/mappo_config.py` 新增 trigger 相关参数：

```python
# ========== Learned Trigger 配置 ==========
use_learned_trigger: bool = False         # True=LearnedTrigger, False=手写ReplanTrigger
trigger_penalty_lambda: float = 0.5       # 重规划成本系数（越大越保守）
trigger_lr: float = 1e-3                  # trigger 网络学习率
```

---

## 8. 消融实验设计

Learned Trigger 的消融实验非常自然：

| 变体 | 说明 | 论文中的角色 |
|:---|:---|:---|
| Full Hybrid + Learned Trigger | 完整方法 | **Proposed method** |
| Full Hybrid + Heuristic Trigger | 手写阈值触发器 | Ablation: trigger 贡献 |
| Full Hybrid + No Trigger | 从不重规划 | Ablation: 重规划本身的价值 |
| Full Hybrid + Always Replan | 每步重规划 | Ablation: 重规划频率的上界 |

---

## 9. 实现步骤（给 Trae）

### Step 1: 新建 `planners/learned_trigger.py`

- 实现 `TriggerMLP` 网络类（5→16→16→1）
- 实现 `LearnedReplanTrigger` 类（`should_replan`, `end_episode`, `save`, `load`）
- 导出到 `planners/__init__.py`

### Step 2: 修改 `configs/mappo_config.py`

- 新增 `use_learned_trigger`, `trigger_penalty_lambda`, `trigger_lr` 三个字段

### Step 3: 修改 `algorithms/hybrid/cbs_hybrid_trainer.py`

- 接受 `use_learned_trigger` 配置，创建对应的 trigger 实例
- 在 `collect_rollout()` 中根据 trigger 类型走不同分支
- 新增 `_compute_trigger_features()` 方法
- episode 结束时调用 `trigger.end_episode()`
- `train()` 中记录 `history['trigger_loss']` 用于监控

### Step 4: 修改 `experiments/train_hybrid.py`

- 支持 CLI 参数 `--learned_trigger`
- 训练结束保存 trigger 网络权重

### Step 5: 修改 `experiments/compare_baselines.py`

- 加载 Hybrid 模型时同时加载 trigger 权重
- 评估时使用确定性策略（`p > 0.5` 即触发，不采样）

### Step 6: 验证

- Phase 2 开启动态障碍
- 跑 Hybrid + Learned Trigger vs Hybrid + Heuristic Trigger 对比
- 预期：Learned 版本的 SR 不低于 Heuristic 版本，且重规划次数更少

---

## 10. 文件清单

| 操作 | 文件 | 说明 |
|:---|:---|:---|
| 新建 | `planners/learned_trigger.py` | `TriggerMLP` + `LearnedReplanTrigger` |
| 修改 | `planners/__init__.py` | 导出 `LearnedReplanTrigger` |
| 修改 | `configs/mappo_config.py` | 新增 3 个 trigger 配置字段 |
| 修改 | `algorithms/hybrid/cbs_hybrid_trainer.py` | 集成 learned trigger + 特征提取 |
| 修改 | `experiments/train_hybrid.py` | CLI 参数 + trigger 保存 |
| 修改 | `experiments/compare_baselines.py` | trigger 加载 + 确定性评估 |
