# 实验执行步骤

> 默认地图: `map/Map.txt`（已设为默认值）, 4 agents
> **注意**: 方案 B（随机起止点）默认关闭，所有命令需显式加 `--randomize_start_goal`

---

## Step 0: 冒烟测试

```powershell
python experiments/train_mappo.py --randomize_start_goal --seed 42 --episodes 2
python experiments/train_hybrid.py --randomize_start_goal --seed 42 --episodes 2
python experiments/train_cbs_only.py --randomize_start_goal --seed 42 --episodes 2
```

---

## Phase 1: 静态环境基线（无障碍物）

### seed=30

```powershell
# 训练
python experiments/run_all.py --randomize_start_goal --seed 30 --episodes 2000

# 评估
python experiments/compare_baselines.py --results_dir results/all_experiments/seed30_n4_map --eval_episodes 50
```

### seed=42

```powershell
# 训练
python experiments/run_all.py --randomize_start_goal --seed 42 --episodes 2000

# 评估
python experiments/compare_baselines.py --results_dir results/all_experiments/seed42_n4_map --eval_episodes 50
```

**产出**: 论文 Table 1 — 三算法在静态仓库上的基线对比

---

## Phase 1b: 多地图扩展（静态环境，可选）

### 生成新地图

```powershell
python -c "from envs.warehouse_map_generator import generate_warehouse_map; print('\n'.join(generate_warehouse_map(size=10, num_aisles=2, cross_aisles=1)))" > map/Map_small.txt
python -c "from envs.warehouse_map_generator import generate_warehouse_map; print('\n'.join(generate_warehouse_map(size=24, num_aisles=4, cross_aisles=3)))" > map/Map_large.txt
```

### 小地图（10×10，拥挤）

```powershell
# 训练
python experiments/run_all.py --map_file map/Map_small.txt --randomize_start_goal --seed 30 --episodes 2000

# 评估
python experiments/compare_baselines.py --results_dir results/all_experiments/seed30_n4_map --eval_episodes 50
```

### 大地图（24×24，稀疏）

```powershell
# 训练
python experiments/run_all.py --map_file map/Map_large.txt --randomize_start_goal --seed 30 --episodes 2000

# 评估
python experiments/compare_baselines.py --results_dir results/all_experiments/seed30_n4_map --eval_episodes 50
```

### 零样本跨图泛化（可选）

```powershell
# Map.txt 训好的 Hybrid → 小地图直接评估
python experiments/evaluate_ablation.py --model_path results/all_experiments/seed30_n4_map/hybrid/results/hybrid_mappo.pt --map_file map/Map_small.txt --randomize_start_goal --eval_episodes 50

# Map.txt 训好的 Hybrid → 大地图直接评估
python experiments/evaluate_ablation.py --model_path results/all_experiments/seed30_n4_map/hybrid/results/hybrid_mappo.pt --map_file map/Map_large.txt --randomize_start_goal --eval_episodes 50
```

**产出**: 论文 Table 1b — 多地图静态基线对比 + 零样本泛化

---

## Phase 2a: 核心消融（动态环境，有障碍物）

> **注意**: `--output_name` 包含变体标识和 seed，避免不同 seed 互相覆盖

### seed=30

```powershell
# === A: 完整 Hybrid ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --output_name full_seed30 --seed 30 --episodes 2000

# === B: 无路径编码 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_path_encoding --output_name no_path_seed30 --seed 30 --episodes 2000

# === C: 无 CBS 奖励 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_cbs_reward --output_name no_cbs_reward_seed30 --seed 30 --episodes 2000

# === D: Pure MAPPO ===
python experiments/train_mappo.py --randomize_start_goal --enable_obstacles --output_name seed30 --seed 30 --episodes 2000

# === E: 手写 Trigger ===
python experiments/train_hybrid.py --randomize_start_goal --enable_obstacles --output_name heuristic_seed30 --seed 30 --episodes 2000

# === CBS: 规划基线 ===
python experiments/train_cbs_only.py --randomize_start_goal --enable_obstacles --seed 30 --episodes 2000

# ─── 评估 ───
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_full_seed30.pt --trigger_path results/hybrid_trigger_full_seed30.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_path_seed30.pt --trigger_path results/hybrid_trigger_no_path_seed30.pt --randomize_start_goal --enable_obstacles --no_path_encoding --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_cbs_reward_seed30.pt --randomize_start_goal --enable_obstacles --no_cbs_reward --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_heuristic_seed30.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/mappo_baseline_seed30.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
```

### seed=42

```powershell
# === A: 完整 Hybrid ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --output_name full_seed42 --seed 42 --episodes 2000

# === B: 无路径编码 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_path_encoding --output_name no_path_seed42 --seed 42 --episodes 2000

# === C: 无 CBS 奖励 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_cbs_reward --output_name no_cbs_reward_seed42 --seed 42 --episodes 2000

# === D: Pure MAPPO ===
python experiments/train_mappo.py --randomize_start_goal --enable_obstacles --output_name seed42 --seed 42 --episodes 2000

# === E: 手写 Trigger ===
python experiments/train_hybrid.py --randomize_start_goal --enable_obstacles --output_name heuristic_seed42 --seed 42 --episodes 2000

# === CBS: 规划基线 ===
python experiments/train_cbs_only.py --randomize_start_goal --enable_obstacles --seed 42 --episodes 2000

# ─── 评估 ───
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_full_seed42.pt --trigger_path results/hybrid_trigger_full_seed42.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_path_seed42.pt --trigger_path results/hybrid_trigger_no_path_seed42.pt --randomize_start_goal --enable_obstacles --no_path_encoding --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_cbs_reward_seed42.pt --randomize_start_goal --enable_obstacles --no_cbs_reward --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_heuristic_seed42.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/mappo_baseline_seed42.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
```

### seed=99

```powershell
# === A: 完整 Hybrid ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --output_name full_seed99 --seed 99 --episodes 2000

# === B: 无路径编码 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_path_encoding --output_name no_path_seed99 --seed 99 --episodes 2000

# === C: 无 CBS 奖励 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_cbs_reward --output_name no_cbs_reward_seed99 --seed 99 --episodes 2000

# === D: Pure MAPPO ===
python experiments/train_mappo.py --randomize_start_goal --enable_obstacles --output_name seed99 --seed 99 --episodes 2000

# === E: 手写 Trigger ===
python experiments/train_hybrid.py --randomize_start_goal --enable_obstacles --output_name heuristic_seed99 --seed 99 --episodes 2000

# === CBS: 规划基线 ===
python experiments/train_cbs_only.py --randomize_start_goal --enable_obstacles --seed 99 --episodes 2000

# ─── 评估 ───
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_full_seed99.pt --trigger_path results/hybrid_trigger_full_seed99.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_path_seed99.pt --trigger_path results/hybrid_trigger_no_path_seed99.pt --randomize_start_goal --enable_obstacles --no_path_encoding --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_cbs_reward_seed99.pt --randomize_start_goal --enable_obstacles --no_cbs_reward --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_heuristic_seed99.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
python experiments/evaluate_ablation.py --model_path results/mappo_baseline_seed99.pt --randomize_start_goal --enable_obstacles --eval_episodes 50
```

**产出**: 论文 Table 2 — 消融实验（A vs B vs C vs D vs E）

---

## Phase 2b: 补充消融（可选）

### seed=30

```powershell
# === F: 从不重规划 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --no_replan --output_name no_replan_seed30 --seed 30 --episodes 2000

# 评估
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_no_replan_seed30.pt --trigger_path results/hybrid_trigger_no_replan_seed30.pt --randomize_start_goal --enable_obstacles --no_replan --eval_episodes 50

# === G: 每步触发 ===
python experiments/train_hybrid.py --randomize_start_goal --learned_trigger --enable_obstacles --always_replan --output_name always_replan_seed30 --seed 30 --episodes 2000

# 评估
python experiments/evaluate_ablation.py --model_path results/hybrid_mappo_always_replan_seed30.pt --trigger_path results/hybrid_trigger_always_replan_seed30.pt --randomize_start_goal --enable_obstacles --always_replan --eval_episodes 50
```

**产出**: 论文补充材料 — 重规划频率敏感性分析

---

## 产出汇总

| 阶段 | Table | 内容 |
|:---|:---|:---|
| Phase 1 | Table 1 | 三算法静态基线: CBS vs MAPPO vs Hybrid |
| Phase 2a | Table 2 | 消融: A vs B vs C vs D vs E vs CBS |
| Phase 2b | 补充材料 | 重规划频率敏感性: F vs A vs G |
