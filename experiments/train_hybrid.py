"""
CBS-MAPPO 深度融合训练脚本

训练 CBS-MAPPO-Hybrid（本研究核心方法），与纯 MAPPO 基线对比。

用法:
    python experiments/train_hybrid.py
    python experiments/train_hybrid.py --num_agents 8 --seed 1 --episodes 500
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from configs.warehouse_config import WarehouseConfig
from configs.mappo_config import MAPPOConfig
from envs.warehouse_grid import WarehouseGridEnv
from algorithms.mappo import obs_to_vector
from algorithms.hybrid import HybridMAPPOTrainer, PathEncoder
from planners import PrioritizedAStarPlanner, ReplanTrigger
from planners.learned_trigger import LearnedReplanTrigger
from HelpView.map_renderer import save_static_map, save_episode_trajectory, save_episode_animation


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
    parser = argparse.ArgumentParser(description="CBS-MAPPO-Hybrid 训练")
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--size", type=int, default=16, help="地图尺寸（仅随机地图模式生效）")
    parser.add_argument("--density", type=float, default=0.3, help="障碍物密度（仅随机地图模式生效）")
    parser.add_argument("--use_warehouse_map", action="store_true", help="使用真实货架+巷道布局")
    parser.add_argument("--map_file", type=str, default=None, help="数字地图文件路径（None=随机栅格）")
    parser.add_argument("--randomize_start_goal", action="store_true", help="启用方案B: 每episode随机AGV起止点")
    parser.add_argument("--learned_trigger", action="store_true", help="使用 LearnedReplanTrigger 替代手写规则")
    parser.add_argument("--output_name", type=str, default=None, help="模型文件名后缀，用于消融变体区分")
    parser.add_argument("--no_path_encoding", action="store_true", help="消融: 不使用 PA* 路径编码")
    parser.add_argument("--no_cbs_reward", action="store_true", help="消融: 不使用 PA* 跟随/偏离奖励")
    parser.add_argument("--no_replan", action="store_true", help="消融: 永不触发重规划")
    parser.add_argument("--always_replan", action="store_true", help="消融: 每步强制重规划")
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
        out_dir = os.path.join(_PROJECT_ROOT, base, "hybrid")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/maps/static", exist_ok=True)
    os.makedirs(f"{out_dir}/maps/episodes/hybrid", exist_ok=True)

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
    grid_size = env.get_grid_size()

    obs_list = env.reset()
    base_obs_dim = obs_to_vector(obs_list[0], grid_size).shape[0]
    action_dim = env.get_action_space_size()

    print(f"地图尺寸: {grid_size}")
    print(f"AGV 数量: {env.num_agents}")
    print(f"原始观测维度: {base_obs_dim}")
    print(f"动作维度: {action_dim}")

    planner = PrioritizedAStarPlanner(
        grid=env.static_grid,
        priority_rule="shortest_path_first",
        max_time=64,
    )

    if args.learned_trigger:
        trigger = LearnedReplanTrigger(max_steps=64)
        print("使用 LearnedReplanTrigger（可学习触发器）")
    else:
        trigger = ReplanTrigger(
            blockage_threshold=1.0,
            deviation_threshold=2.0,
            cooldown_steps=5,
        )

    path_encoder = PathEncoder(max_len=8)
    enhanced_obs_dim = base_obs_dim + path_encoder.get_extra_dim()
    print(f"增强观测维度: {enhanced_obs_dim}")

    mappo_config = MAPPOConfig(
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
        num_episodes=args.episodes,
        episode_length=64,
        num_epochs=5,
        batch_size=64,
        buffer_capacity=256,
        eval_interval=20,
        eval_episodes=5,
        device="cpu",
        seed=args.seed,
    )

    trainer = HybridMAPPOTrainer(
        env=env,
        config=mappo_config,
        base_obs_dim=base_obs_dim,
        action_dim=action_dim,
        grid_size=grid_size,
        planner=planner,
        trigger=trigger,
        path_encoder=path_encoder,
        reward_cbs_follow=0.0 if args.no_cbs_reward else 0.3,
        penalty_deviation=0.0 if args.no_cbs_reward else 0.1,
        no_path_encoding=args.no_path_encoding,
        no_replan=args.no_replan,
        always_replan=args.always_replan,
    )

    ep_dir = f"{out_dir}/maps/episodes/hybrid_{args.output_name}" if args.output_name else f"{out_dir}/maps/episodes/hybrid"
    os.makedirs(f"{out_dir}/maps/static", exist_ok=True)
    os.makedirs(ep_dir, exist_ok=True)
    env.reset(seed=args.seed)
    save_static_map(env, save_path=f"{out_dir}/maps/static/hybrid_{args.num_agents}agv_seed{args.seed}.png")

    print(f"\n开始训练 CBS-MAPPO-Hybrid (agents={args.num_agents}, seed={args.seed}, episodes={args.episodes})...")
    history = trainer.train()

    if args.output_name:
        save_path = f"{out_dir}/hybrid_mappo_{args.output_name}.pt"
    else:
        save_path = f"{out_dir}/hybrid_mappo.pt"
    trainer.save(save_path)

    if args.learned_trigger:
        if args.output_name:
            trigger_path = f"{out_dir}/hybrid_trigger_{args.output_name}.pt"
        else:
            trigger_path = f"{out_dir}/hybrid_trigger.pt"
        trigger.save(trigger_path)
        print(f"trigger 已保存到 {trigger_path}")

    print("\n训练完成!")
    print(f"最终平均奖励: {np.mean(history['episode_rewards'][-20:]):.2f}")
    print(f"总重规划次数: {sum(history['replan_counts'])}")

    key_episodes = [1, args.episodes // 2, args.episodes]
    for ep_id in key_episodes:
        idx = ep_id - 1
        if idx < len(history.get("agent_paths", [])) and history["agent_paths"][idx]:
            agent_targets_list = history.get("agent_targets", [])
            targets = agent_targets_list[idx] if idx < len(agent_targets_list) else None
            save_episode_trajectory(
                env,
                agent_paths=history["agent_paths"][idx],
                agent_targets=targets,
                save_path=f"{out_dir}/maps/episodes/hybrid/episode_{ep_id:03d}.png",
            )
            save_episode_animation(
                env,
                agent_paths=history["agent_paths"][idx],
                save_path=f"{out_dir}/maps/episodes/hybrid/animation_{ep_id:03d}.gif",
                fps=4,
            )

    log_file.close()


if __name__ == "__main__":
    main()
