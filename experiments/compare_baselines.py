"""
基线对比评估脚本（Eval-Only）

加载 run_all.py 产出的 .pt 模型，不重新训练，直接评估对比。

用法:
    python experiments/compare_baselines.py --results_dir results/all_experiments/seed42_n4_s16_d0.3
    python experiments/compare_baselines.py --results_dir results/all_experiments/seed42_n4_s16_d0.3 --eval_episodes 50
"""

import sys
import os
import argparse
import json
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from configs.warehouse_config import WarehouseConfig
from configs.mappo_config import MAPPOConfig
from envs.warehouse_grid import WarehouseGridEnv
from algorithms.mappo import MAPPOTrainer, obs_to_vector
from algorithms.hybrid import HybridMAPPOTrainer, PathEncoder
from planners import PrioritizedAStarPlanner, ReplanTrigger
from planners.learned_trigger import LearnedReplanTrigger
from utils.grid_utils import path_to_action


# ═══════════════════════════════════════════════════════════
#  Pure PA* 评估函数
# ═══════════════════════════════════════════════════════════

def _run_cbs_episode(env, planner, trigger, seed=None):
    obs_list = env.reset(seed=seed)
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
        "agent_done": [bool(d) for d in env.agent_done],
        "agent_paths": [list(p) for p in env.agent_paths],
    }


def _evaluate_cbs(env, planner, trigger, num_episodes=10, base_seed=42):
    total_rewards = []
    total_lengths = []
    total_collisions = []
    total_replans = []
    replan_times = []
    total_srs = []
    total_episode_srs = []
    total_socs = []
    total_makespans = []

    for ep in range(num_episodes):
        stats = _run_cbs_episode(env, planner, trigger, seed=base_seed + 1000 + ep)
        total_rewards.append(stats["total_reward"])
        total_lengths.append(stats["episode_length"])
        total_collisions.append(stats["collision_count"])
        total_replans.append(stats["replan_count"])
        replan_times.append(stats["replan_time"])
        agent_done = stats.get("agent_done", [])
        agent_paths = stats.get("agent_paths", [])
        total_srs.append(sum(agent_done) / len(agent_done) if agent_done else 0.0)
        total_episode_srs.append(1.0 if all(agent_done) else 0.0)
        if all(agent_done):
            total_socs.append(sum(max(0, len(p) - 1) for p in agent_paths))
            total_makespans.append(max((max(0, len(p) - 1) for p in agent_paths), default=0))
        else:
            total_makespans.append(stats["episode_length"])

    return {
        "eval_reward_mean": np.mean(total_rewards),
        "eval_reward_std": np.std(total_rewards),
        "eval_length_mean": np.mean(total_lengths),
        "eval_collision_mean": np.mean(total_collisions),
        "eval_replan_mean": np.mean(total_replans),
        "eval_replan_time_mean": np.mean(replan_times) if replan_times else 0.0,
        "eval_success_rate": np.mean(total_srs),
        "eval_episode_success_rate": np.mean(total_episode_srs),
        "eval_soc": np.mean(total_socs) if total_socs else None,
        "eval_makespan": np.mean(total_makespans),
    }


# ═══════════════════════════════════════════════════════════
#  加载模型并评估
# ═══════════════════════════════════════════════════════════

def _make_env_config(args, train_config):
    """从 config.json + CLI 参数构建环境配置"""
    # 优先从 config.json 读取 Map.txt 相关配置
    map_file = train_config.get("map_file", getattr(args, "map_file", None))
    randomize = train_config.get("randomize_start_goal", getattr(args, "randomize_start_goal", False))
    return WarehouseConfig(
        num_agents=train_config.get("num_agents", args.num_agents),
        size=train_config.get("size", args.size),
        density=args.override_density if args.override_density is not None else train_config.get("density", args.density),
        map_file_path=map_file,
        randomize_start_goal=randomize,
        obs_radius=2,
        max_episode_steps=64,
        enable_permanent_obstacles=False,
        permanent_obs_spawn_prob=0.02,
        permanent_obs_density=0.03,
        permanent_obs_on_path_prob=0.8,
        seed=train_config.get("seed", args.seed),
    )


def _make_mappo_config(args, train_config):
    """构建 MAPPO 配置（仅用于初始化 trainer）"""
    return MAPPOConfig(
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
        num_episodes=train_config.get("episodes", args.episodes),
        episode_length=64,
        num_epochs=5,
        batch_size=64,
        buffer_capacity=256,
        eval_interval=20,
        eval_episodes=5,
        device="cpu",
        seed=train_config.get("seed", args.seed),
    )


def load_and_evaluate_mappo(results_dir, env_config, mappo_config, eval_episodes):
    """加载 Pure MAPPO 模型并评估"""
    model_path = os.path.join(results_dir, "mappo", "mappo_baseline.pt")
    if not os.path.exists(model_path):
        print(f"  [跳过] MAPPO 模型不存在: {model_path}")
        return None

    print(f"  加载 MAPPO 模型: {model_path}")
    env = WarehouseGridEnv(env_config)
    grid_size = env.get_grid_size()
    obs_list = env.reset()
    obs_dim = obs_to_vector(obs_list[0], grid_size).shape[0]
    action_dim = env.get_action_space_size()

    trainer = MAPPOTrainer(env, mappo_config, obs_dim, action_dim, grid_size)
    trainer.load(model_path)

    print(f"  评估 MAPPO ({eval_episodes} episodes)...")
    eval_stats = trainer.evaluate(num_episodes=eval_episodes)
    env.close()
    return eval_stats


def load_and_evaluate_hybrid(results_dir, env_config, mappo_config, eval_episodes):
    """加载 CBS-Hybrid 模型并评估"""
    model_path = os.path.join(results_dir, "hybrid", "hybrid_mappo.pt")
    if not os.path.exists(model_path):
        print(f"  [跳过] Hybrid 模型不存在: {model_path}")
        return None

    print(f"  加载 Hybrid 模型: {model_path}")
    env = WarehouseGridEnv(env_config)
    grid_size = env.get_grid_size()
    obs_list = env.reset()
    base_obs_dim = obs_to_vector(obs_list[0], grid_size).shape[0]
    action_dim = env.get_action_space_size()

    planner = PrioritizedAStarPlanner(
        grid=env.static_grid,
        priority_rule="shortest_path_first",
        max_time=64,
    )
    trigger_path = os.path.join(results_dir, "hybrid", "hybrid_trigger.pt")
    if os.path.exists(trigger_path):
        trigger = LearnedReplanTrigger()
        trigger.load(trigger_path)
        trigger.set_eval_mode()
        print(f"  加载 LearnedTrigger: {trigger_path}")
    else:
        trigger = ReplanTrigger(
            blockage_threshold=1.0,
            deviation_threshold=2.0,
            cooldown_steps=5,
        )
    path_encoder = PathEncoder(max_len=8)

    trainer = HybridMAPPOTrainer(
        env=env,
        config=mappo_config,
        base_obs_dim=base_obs_dim,
        action_dim=action_dim,
        grid_size=grid_size,
        planner=planner,
        trigger=trigger,
        path_encoder=path_encoder,
        reward_cbs_follow=0.3,
        penalty_deviation=0.1,
    )
    trainer.load(model_path)

    print(f"  评估 Hybrid ({eval_episodes} episodes)...")
    eval_stats = trainer.evaluate(num_episodes=eval_episodes)
    env.close()
    return eval_stats


def evaluate_cbs(env_config, eval_episodes, base_seed=42):
    """运行 Pure PA* 评估（无需 .pt）"""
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

    print(f"  评估 Pure PA* ({eval_episodes} episodes)...")
    eval_stats = _evaluate_cbs(env, planner, trigger, num_episodes=eval_episodes, base_seed=base_seed)
    env.close()
    return eval_stats


# ═══════════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="加载已训练模型进行对比评估（Eval-Only）"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="run_all.py 输出的目录，如 results/all_experiments/seed42_n4_s16_d0.3",
    )
    parser.add_argument("--eval_episodes", type=int, default=50, help="评估 episode 数量")
    parser.add_argument("--num_agents", type=int, default=4, help="回退参数（当 config.json 缺失时）")
    parser.add_argument("--seed", type=int, default=42, help="回退参数")
    parser.add_argument("--size", type=int, default=16, help="回退参数")
    parser.add_argument("--density", type=float, default=0.3, help="回退参数")
    parser.add_argument("--episodes", type=int, default=200, help="回退参数")
    parser.add_argument("--map_file", type=str, default=None, help="Map.txt 路径（覆盖 config.json）")
    parser.add_argument("--randomize_start_goal", action="store_true", help="每轮随机起止点（覆盖 config.json）")
    parser.add_argument("--override_density", type=float, default=None, help="覆盖 config.json 中的障碍物密度（用于跨密度泛化测试）")
    args = parser.parse_args()

    results_dir = args.results_dir
    if not os.path.isdir(results_dir):
        print(f"[错误] 目录不存在: {results_dir}")
        sys.exit(1)

    # 读取训练配置
    config_path = os.path.join(results_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            train_config = json.load(f)
        print(f"[信息] 已加载训练配置: {config_path}")
    else:
        train_config = {}
        print(f"[警告] 未找到 config.json，使用 CLI 回退参数")

    env_config = _make_env_config(args, train_config)
    mappo_config = _make_mappo_config(args, train_config)

    print("\n" + "=" * 70)
    print("  基线对比评估 (Eval-Only)")
    print("=" * 70)
    map_info = f", map={env_config.map_file_path}" if env_config.map_file_path else f", {env_config.size}x{env_config.size}, d={env_config.density}"
    rand_info = ", randomize" if env_config.randomize_start_goal else ", fixed goals"
    print(f"  环境: {env_config.num_agents} agents{map_info}{rand_info}")
    print(f"  评估: {args.eval_episodes} episodes")
    print(f"  模型目录: {results_dir}")

    # ── 1. Pure PA* ──
    print("\n" + "-" * 50)
    print("  1/3  Pure PA*")
    print("-" * 50)
    start = time.time()
    cbs_eval = evaluate_cbs(env_config, args.eval_episodes, base_seed=env_config.seed + 9000)
    cbs_time = time.time() - start
    print(f"  评估奖励: {cbs_eval['eval_reward_mean']:.2f} +/- {cbs_eval['eval_reward_std']:.2f}")
    print(f"  评估步数: {cbs_eval['eval_length_mean']:.1f}")
    print(f"  评估碰撞: {cbs_eval['eval_collision_mean']:.2f}")
    rpt_cbs = cbs_eval.get("eval_replan_time_mean", 0)
    if rpt_cbs > 0:
        print(f"  均次重规划时间: {rpt_cbs:.1f} ms")
    print(f"  耗时: {cbs_time:.1f}s")

    # ── 2. Pure MAPPO ──
    print("\n" + "-" * 50)
    print("  2/3  Pure MAPPO")
    print("-" * 50)
    start = time.time()
    mappo_eval = load_and_evaluate_mappo(results_dir, env_config, mappo_config, args.eval_episodes)
    mappo_time = time.time() - start
    if mappo_eval:
        print(f"  评估奖励: {mappo_eval['eval_reward_mean']:.2f} +/- {mappo_eval['eval_reward_std']:.2f}")
        print(f"  评估步数: {mappo_eval['eval_length_mean']:.1f}")
        print(f"  评估碰撞: {mappo_eval['eval_collision_mean']:.2f}")
        print(f"  SR (agent): {mappo_eval.get('eval_success_rate', 0) * 100:.1f}%")
        print(f"  SR (episode): {mappo_eval.get('eval_episode_success_rate', 0) * 100:.1f}%")
        soc = mappo_eval.get('eval_soc')
        print(f"  SoC: {soc:.1f}" if soc is not None else "  SoC: N/A")
        print(f"  Makespan: {mappo_eval.get('eval_makespan', 0):.1f}")
        print(f"  耗时: {mappo_time:.1f}s")
    else:
        print("  [跳过]")

    # ── 3. CBS-MAPPO-Hybrid ──
    print("\n" + "-" * 50)
    print("  3/3  CBS-MAPPO-Hybrid")
    print("-" * 50)
    start = time.time()
    hybrid_eval = load_and_evaluate_hybrid(results_dir, env_config, mappo_config, args.eval_episodes)
    hybrid_time = time.time() - start
    if hybrid_eval:
        print(f"  评估奖励: {hybrid_eval['eval_reward_mean']:.2f} +/- {hybrid_eval['eval_reward_std']:.2f}")
        print(f"  评估步数: {hybrid_eval['eval_length_mean']:.1f}")
        print(f"  评估碰撞: {hybrid_eval['eval_collision_mean']:.2f}")
        rep_h = hybrid_eval.get("eval_replan_mean", 0)
        rpt_h = hybrid_eval.get("eval_replan_time_mean", 0)
        print(f"  评估重规划: {rep_h:.1f}")
        if rpt_h > 0:
            print(f"  均次重规划时间: {rpt_h:.1f} ms")
        print(f"  SR (agent): {hybrid_eval.get('eval_success_rate', 0) * 100:.1f}%")
        print(f"  SR (episode): {hybrid_eval.get('eval_episode_success_rate', 0) * 100:.1f}%")
        soc = hybrid_eval.get('eval_soc')
        print(f"  SoC: {soc:.1f}" if soc is not None else "  SoC: N/A")
        print(f"  Makespan: {hybrid_eval.get('eval_makespan', 0):.1f}")
        print(f"  耗时: {hybrid_time:.1f}s")
    else:
        print("  [跳过]")

    # ── 对比表格 ──
    print("\n" + "=" * 90)
    print("  对比结果")
    print("=" * 90)

    def _val(d, k, fmt=".2f"):
        if d is None or k not in d or d[k] is None:
            return "N/A"
        return format(d[k], fmt)

    print(f"{'指标':<28} {'Pure PA*':<18} {'Pure MAPPO':<18} {'CBS-Hybrid':<18}")
    print("-" * 90)
    print(f"{'评估奖励':<28} {_val(cbs_eval, 'eval_reward_mean'):<18} {_val(mappo_eval, 'eval_reward_mean'):<18} {_val(hybrid_eval, 'eval_reward_mean'):<18}")
    print(f"{'评估奖励 std':<28} {_val(cbs_eval, 'eval_reward_std'):<18} {_val(mappo_eval, 'eval_reward_std'):<18} {_val(hybrid_eval, 'eval_reward_std'):<18}")
    print(f"{'评估步数':<28} {_val(cbs_eval, 'eval_length_mean', '.1f'):<18} {_val(mappo_eval, 'eval_length_mean', '.1f'):<18} {_val(hybrid_eval, 'eval_length_mean', '.1f'):<18}")
    print(f"{'评估碰撞':<28} {_val(cbs_eval, 'eval_collision_mean'):<18} {_val(mappo_eval, 'eval_collision_mean'):<18} {_val(hybrid_eval, 'eval_collision_mean'):<18}")
    cbs_sr = _val(cbs_eval, 'eval_success_rate', '.1%') if cbs_eval else 'N/A'
    mappo_sr = _val(mappo_eval, 'eval_success_rate', '.1%') if mappo_eval else 'N/A'
    hybrid_sr = _val(hybrid_eval, 'eval_success_rate', '.1%') if hybrid_eval else 'N/A'
    cbs_ep_sr = _val(cbs_eval, 'eval_episode_success_rate', '.1%') if cbs_eval else 'N/A'
    mappo_ep_sr = _val(mappo_eval, 'eval_episode_success_rate', '.1%') if mappo_eval else 'N/A'
    hybrid_ep_sr = _val(hybrid_eval, 'eval_episode_success_rate', '.1%') if hybrid_eval else 'N/A'
    print(f"{'SR-agent (%)':<28} {cbs_sr:<18} {mappo_sr:<18} {hybrid_sr:<18}")
    print(f"{'SR-episode (%)':<28} {cbs_ep_sr:<18} {mappo_ep_sr:<18} {hybrid_ep_sr:<18}")
    print(f"{'SoC':<28} {_val(cbs_eval, 'eval_soc', '.1f'):<18} {_val(mappo_eval, 'eval_soc', '.1f'):<18} {_val(hybrid_eval, 'eval_soc', '.1f'):<18}")
    print(f"{'Makespan':<28} {_val(cbs_eval, 'eval_makespan', '.1f'):<18} {_val(mappo_eval, 'eval_makespan', '.1f'):<18} {_val(hybrid_eval, 'eval_makespan', '.1f'):<18}")
    print(f"{'评估重规划':<28} {_val(cbs_eval, 'eval_replan_mean', '.1f'):<18} {'0 (无重规划)':<18} {_val(hybrid_eval, 'eval_replan_mean', '.1f'):<18}")

    # ── 保存结果 ──
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "comparison.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("基线对比评估结果 (Eval-Only)\n")
        f.write("=" * 90 + "\n")
        f.write(f"模型来源: {results_dir}\n")
        map_desc = f"map={env_config.map_file_path}" if env_config.map_file_path else f"{env_config.size}x{env_config.size}, d={env_config.density}"
        rand_desc = "randomize" if env_config.randomize_start_goal else "fixed goals"
        f.write(f"环境: {env_config.num_agents} agents, {map_desc}, {rand_desc}\n")
        f.write(f"评估 episodes: {args.eval_episodes}\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"{'指标':<28} {'Pure PA*':<18} {'Pure MAPPO':<18} {'CBS-Hybrid':<18}\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'评估奖励':<28} {_val(cbs_eval, 'eval_reward_mean'):<18} {_val(mappo_eval, 'eval_reward_mean'):<18} {_val(hybrid_eval, 'eval_reward_mean'):<18}\n")
        f.write(f"{'评估奖励 std':<28} {_val(cbs_eval, 'eval_reward_std'):<18} {_val(mappo_eval, 'eval_reward_std'):<18} {_val(hybrid_eval, 'eval_reward_std'):<18}\n")
        f.write(f"{'评估步数':<28} {_val(cbs_eval, 'eval_length_mean', '.1f'):<18} {_val(mappo_eval, 'eval_length_mean', '.1f'):<18} {_val(hybrid_eval, 'eval_length_mean', '.1f'):<18}\n")
        f.write(f"{'评估碰撞':<28} {_val(cbs_eval, 'eval_collision_mean'):<18} {_val(mappo_eval, 'eval_collision_mean'):<18} {_val(hybrid_eval, 'eval_collision_mean'):<18}\n")
        f.write(f"{'SR-agent (%)':<28} {cbs_sr:<18} {mappo_sr:<18} {hybrid_sr:<18}\n")
        f.write(f"{'SR-episode (%)':<28} {cbs_ep_sr:<18} {mappo_ep_sr:<18} {hybrid_ep_sr:<18}\n")
        f.write(f"{'SoC':<28} {_val(cbs_eval, 'eval_soc', '.1f'):<18} {_val(mappo_eval, 'eval_soc', '.1f'):<18} {_val(hybrid_eval, 'eval_soc', '.1f'):<18}\n")
        f.write(f"{'Makespan':<28} {_val(cbs_eval, 'eval_makespan', '.1f'):<18} {_val(mappo_eval, 'eval_makespan', '.1f'):<18} {_val(hybrid_eval, 'eval_makespan', '.1f'):<18}\n")
        f.write(f"{'评估重规划':<28} {_val(cbs_eval, 'eval_replan_mean', '.1f'):<18} {'0 (无重规划)':<18} {_val(hybrid_eval, 'eval_replan_mean', '.1f'):<18}\n")

    print(f"\n结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
