"""
纯 PA* 基线实验脚本

不使用任何学习算法，仅依靠 PA* 规划器生成路径并直接执行。
当永久障碍物阻断路径时，触发增量重规划。

用法:
    python experiments/train_cbs_only.py
    python experiments/train_cbs_only.py --num_agents 8 --seed 1 --episodes 500
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import time
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from configs.warehouse_config import WarehouseConfig
from envs.warehouse_grid import WarehouseGridEnv
from planners import PrioritizedAStarPlanner, ReplanTrigger
from HelpView.map_renderer import save_episode_trajectory, save_episode_animation
from utils.grid_utils import path_to_action


def run_episode(env, planner, trigger):
    obs_list = env.reset()

    starts = env.agent_positions
    goals = env.agent_targets

    cbs_paths = planner.plan(starts, goals)
    if cbs_paths is None:
        cbs_paths = [[] for _ in range(env.num_agents)]

    spatial_paths = [
        [(x, y) for x, y, t in p] if p else []
        for p in cbs_paths
    ]

    # 跟踪每个 agent 跟随路径的步数（直接用时间索引）
    path_step = [0] * env.num_agents

    episode_reward = 0.0
    episode_replan = 0
    episode_replan_time = 0.0
    episode_length = 0
    episode_collisions = 0
    done = False

    trigger.reset()

    while not done and episode_length < env.config.max_episode_steps:
        actions = []
        for i in range(env.num_agents):
            pos = env.agent_positions[i]
            path = spatial_paths[i]

            if env.agent_done[i] or not path:
                actions.append(4)
                continue

            # 用步数直接索引路径（每个时间步依次走路径上的下一个点）
            step = path_step[i]
            if step + 1 < len(path):
                next_pos = path[step + 1]
                path_step[i] = step + 1
                actions.append(path_to_action(pos, next_pos))
            else:
                actions.append(4)  # 到达路径末端

        obs_list, rewards, done, info = env.step(actions)

        episode_reward += sum(rewards)
        episode_length += 1

        if env.perm_obs_manager:
            perm_obs = env.perm_obs_manager.obstacles
            should_trigger, triggered = trigger.check_global_trigger(
                env.agent_positions,
                spatial_paths,
                perm_obs,
                env.episode_step,
            )
            if should_trigger:
                episode_replan += 1
                planner.set_grid(env.current_grid)
                current_paths = {i: p for i, p in enumerate(cbs_paths)}
                replan_start = time.time()
                new_paths = planner.replan_incremental(
                    triggered[0][0],
                    env.agent_positions,
                    env.agent_targets,
                    current_paths,
                )
                episode_replan_time += (time.time() - replan_start) * 1000
                if new_paths:
                    cbs_paths = [
                        new_paths.get(i, cbs_paths[i])
                        for i in range(env.num_agents)
                    ]
                    spatial_paths = [
                        [(x, y) for x, y, t in p] if p else []
                        for p in cbs_paths
                    ]
                    # 重规划后重置路径步数（从新路径的第0步开始）
                    for i in range(env.num_agents):
                        if i in new_paths:
                            path_step[i] = 0

    episode_collisions = info.get("collision_count", 0)
    return {
        "total_reward": episode_reward,
        "episode_length": episode_length,
        "collision_count": episode_collisions,
        "replan_count": episode_replan,
        "replan_time": episode_replan_time,
    }


def evaluate(env, planner, trigger, num_episodes=10):
    total_rewards = []
    total_lengths = []
    total_collisions = []
    total_replans = []
    replan_times = []

    for ep in range(num_episodes):
        stats = run_episode(env, planner, trigger)
        total_rewards.append(stats["total_reward"])
        total_lengths.append(stats["episode_length"])
        total_collisions.append(stats["collision_count"])
        total_replans.append(stats["replan_count"])
        replan_times.append(stats["replan_time"])

    return {
        "eval_reward_mean": np.mean(total_rewards),
        "eval_reward_std": np.std(total_rewards),
        "eval_length_mean": np.mean(total_lengths),
        "eval_collision_mean": np.mean(total_collisions),
        "eval_replan_mean": np.mean(total_replans),
        "eval_replan_time_mean": np.mean(replan_times) if replan_times else 0.0,
    }


class TeeWriter:
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


def main():
    parser = argparse.ArgumentParser(description="Pure PA* 仿真")
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--size", type=int, default=16, help="地图尺寸（仅随机地图模式生效）")
    parser.add_argument("--density", type=float, default=0.3, help="障碍物密度（仅随机地图模式生效）")
    parser.add_argument("--use_warehouse_map", action="store_true", help="使用真实货架+巷道布局")
    parser.add_argument("--map_file", type=str, default=None, help="数字地图文件路径（None=随机栅格）")
    parser.add_argument("--randomize_start_goal", action="store_true", help="启用方案B: 每episode随机AGV起止点")
    parser.add_argument("--enable_obstacles", action="store_true", help="开启永久障碍物 (Phase 2)")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录（None=项目根results/）")
    parser.add_argument("--aisle_width", type=int, default=2)
    parser.add_argument("--shelf_width", type=int, default=2)
    parser.add_argument("--num_aisles", type=int, default=3)
    parser.add_argument("--cross_aisles", type=int, default=2)
    args = parser.parse_args()

    # 输出目录: 手动指定 or 自动生成 seed 隔离路径
    if args.output_dir:
        out_dir = args.output_dir
    else:
        if args.map_file:
            base = f"results/all_experiments/seed{args.seed}_n{args.num_agents}_map"
        else:
            base = f"results/all_experiments/seed{args.seed}_n{args.num_agents}_s{args.size}_d{args.density}"
        out_dir = os.path.join(_PROJECT_ROOT, base, "cbs")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/maps/static", exist_ok=True)
    os.makedirs(f"{out_dir}/maps/episodes/cbs", exist_ok=True)

    log_file = open(f"{out_dir}/train.log", "w", encoding="utf-8")
    sys.stdout = TeeWriter(sys.__stdout__, log_file)

    env_config = WarehouseConfig(
        num_agents=args.num_agents,
        size=args.size,
        density=args.density,
        use_warehouse_map=args.use_warehouse_map,
        map_file_path=args.map_file,
        randomize_start_goal=args.randomize_start_goal,
        aisle_width=args.aisle_width,
        shelf_width=args.shelf_width,
        num_aisles=args.num_aisles,
        cross_aisles=args.cross_aisles,
        obs_radius=2,
        max_episode_steps=64,
        enable_permanent_obstacles=args.enable_obstacles,
        permanent_obs_spawn_prob=0.02,
        permanent_obs_density=0.03,
        permanent_obs_on_path_prob=0.8,
        seed=args.seed,
    )

    env = WarehouseGridEnv(env_config)

    planner = PrioritizedAStarPlanner(
        grid=env.static_grid,
        priority_rule="shortest_path_first",
        max_time=64,
    )

    trigger = ReplanTrigger(
        blockage_threshold=1.0,
        deviation_threshold=2.0,
        cooldown_steps=5,
    )

    print(f"地图尺寸: {env.rows}x{env.cols}")
    print(f"AGV 数量: {env.num_agents}")
    print(f"规划器: PA* (shortest_path_first)")
    obs_status = "开启" if env.config.enable_permanent_obstacles else "关闭"
    print(f"障碍物: {obs_status}")
    print()

    num_episodes = args.episodes
    episode_rewards = []
    episode_lengths = []
    total_replan = 0
    saved_paths = {}
    saved_targets = {}

    key_episodes = {1, num_episodes // 2, num_episodes}

    print(f"{'Episode':>13}  {'Reward':>10}  {'Steps':>6}  {'Replans':>8}  {'Time':>8}")
    print("-" * 60)

    for ep in range(num_episodes):
        start_time = time.time()
        stats = run_episode(env, planner, trigger)
        elapsed = time.time() - start_time

        episode_rewards.append(stats["total_reward"])
        episode_lengths.append(stats["episode_length"])
        total_replan += stats["replan_count"]

        if (ep + 1) in key_episodes:
            saved_paths[ep + 1] = [list(p) for p in env.agent_paths]
            saved_targets[ep + 1] = [list(t) for t in env.agent_targets]

        if (ep + 1) % 20 == 0 or ep == 0:
            pct = (ep + 1) / num_episodes * 100
            avg_r = np.mean(episode_rewards[-20:]) if ep >= 19 else np.mean(episode_rewards)
            print(
                f"{ep + 1:>4d} ({pct:>3.0f}%)  {stats['total_reward']:>10.2f}  "
                f"{stats['episode_length']:>6d}  {stats['replan_count']:>8d}  "
                f"{elapsed:>7.3f}s"
            )

        if (ep + 1) % 50 == 0:
            pct = (ep + 1) / num_episodes * 100
            offset = max(0, ep - 49)
            recent = episode_rewards[offset:ep + 1]
            recent_len = episode_lengths[offset:ep + 1]
            print(
                f"  [50ep 均值] Reward: {np.mean(recent):.2f} +/- {np.std(recent):.2f}, "
                f"Steps: {np.mean(recent_len):.1f}"
            )

    print()
    print("=" * 55)
    print("训练完成!")
    print(f"最终 20ep 平均奖励: {np.mean(episode_rewards[-20:]):.2f}")
    print(f"最终 20ep 平均步数: {np.mean(episode_lengths[-20:]):.1f}")
    print(f"总重规划次数: {total_replan}")
    print()

    print("评估中 (10 episodes)...")
    eval_stats = evaluate(env, planner, trigger, num_episodes=10)

    print(f"评估奖励: {eval_stats['eval_reward_mean']:.2f} +/- {eval_stats['eval_reward_std']:.2f}")
    print(f"评估步数: {eval_stats['eval_length_mean']:.1f}")
    print(f"评估碰撞: {eval_stats['eval_collision_mean']:.2f}")
    print(f"评估重规划: {eval_stats['eval_replan_mean']:.2f}")

    for ep_id, paths in saved_paths.items():
        targets = saved_targets.get(ep_id, None)
        save_episode_trajectory(
            env,
            agent_paths=paths,
            agent_targets=targets,
            save_path=f"{out_dir}/maps/episodes/cbs/episode_{ep_id:03d}.png",
        )
        save_episode_animation(
            env,
            agent_paths=paths,
            save_path=f"{out_dir}/maps/episodes/cbs/animation_{ep_id:03d}.gif",
            fps=4,
        )

    env.close()

    log_file.close()


if __name__ == "__main__":
    main()
