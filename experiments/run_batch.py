#!/usr/bin/env python3
"""
6-AGV 批量训练脚本
依次运行 seed=42/99，每个 seed 跑 MAPPO + Hybrid + PA*
"""

import subprocess
import sys
import os

SEEDS = [20, 42, 66, 77, 88]
EPISODES = 4000
NUM_AGENTS = 6
SIZE = 16
DENSITY = 0.3

def run(cmd):
    print(f"\n{'='*70}")
    print(f"执行: {cmd}")
    print(f"{'='*70}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"[错误] 返回码: {result.returncode}")
    return result.returncode

for seed in SEEDS:
    base_dir = f"results/all_experiments/seed{seed}_n{NUM_AGENTS}_s{SIZE}_d{DENSITY}"
    
    print(f"\n{'#'*70}")
    print(f"# Seed {seed} / {len(SEEDS)}")
    print(f"# 输出: {base_dir}")
    print(f"{'#'*70}")
    
    # 训练三种算法
    cmd = (
        f"python experiments/run_all.py "
        f"--randomize_start_goal "
        f"--num_agents {NUM_AGENTS} "
        f"--seed {seed} "
        f"--episodes {EPISODES} "
        f"--size {SIZE} "
        f"--density {DENSITY} "
        f"--enable_obstacles"
    )
    run(cmd)
    
    # 评估对比
    if os.path.exists(base_dir):
        eval_cmd = (
            f"python experiments/compare_baselines.py "
            f"--results_dir {base_dir} "
            f"--eval_episodes 50"
        )
        run(eval_cmd)
        
        # 打印结果
        comp_path = os.path.join(base_dir, "comparison.txt")
        if os.path.exists(comp_path):
            print(f"\n--- Seed {seed} 结果 ---")
            with open(comp_path, "r") as f:
                print(f.read())

print(f"\n{'='*70}")
print("全部完成!")
print(f"结果目录: results/all_experiments/seed{{{SEEDS[0]},...}}_n{NUM_AGENTS}_s{SIZE}_d{DENSITY}/")
print(f"{'='*70}")
