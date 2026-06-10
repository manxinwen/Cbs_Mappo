"""消融变体评估脚本：加载 Hybrid 模型，在指定条件下跑评估。"""
import sys
import os
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.warehouse_config import WarehouseConfig
from configs.mappo_config import MAPPOConfig
from envs.warehouse_grid import WarehouseGridEnv
from algorithms.mappo import obs_to_vector
from algorithms.hybrid import HybridMAPPOTrainer, PathEncoder
from planners import PrioritizedAStarPlanner, ReplanTrigger
from planners.learned_trigger import LearnedReplanTrigger


def main():
    parser = argparse.ArgumentParser(description="消融变体评估")
    parser.add_argument("--model_path", type=str, required=True, help="Hybrid 模型路径")
    parser.add_argument("--trigger_path", type=str, default=None, help="Learned Trigger 权重路径")
    parser.add_argument("--map_file", type=str, default="map/Map.txt")
    parser.add_argument("--randomize_start_goal", action="store_true", help="启用方案B")
    parser.add_argument("--enable_obstacles", action="store_true", help="开启永久障碍物")
    parser.add_argument("--no_path_encoding", action="store_true")
    parser.add_argument("--no_cbs_reward", action="store_true")
    parser.add_argument("--no_replan", action="store_true")
    parser.add_argument("--always_replan", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--eval_episodes", type=int, default=50)
    args = parser.parse_args()

    config = WarehouseConfig(
        map_file_path=os.path.abspath(args.map_file),
        randomize_start_goal=args.randomize_start_goal,
        enable_permanent_obstacles=args.enable_obstacles,
        num_agents=4,
        obs_radius=2,
        max_episode_steps=64,
        seed=args.seed,
    )
    env = WarehouseGridEnv(config)
    grid_size = env.get_grid_size()
    obs_list = env.reset(seed=args.seed)
    base_obs_dim = obs_to_vector(obs_list[0], grid_size).shape[0]
    action_dim = env.get_action_space_size()

    planner = PrioritizedAStarPlanner(
        grid=env.static_grid, priority_rule="shortest_path_first", max_time=64)

    if args.trigger_path and os.path.exists(args.trigger_path):
        trigger = LearnedReplanTrigger()
        trigger.load(args.trigger_path)
        trigger.set_eval_mode()
    else:
        trigger = ReplanTrigger(blockage_threshold=1.0, deviation_threshold=2.0, cooldown_steps=5)

    path_encoder = PathEncoder(max_len=8)
    mappo_config = MAPPOConfig(
        hidden_dim=64, num_layers=2, lr_actor=3e-4, lr_critic=3e-4,
        gamma=0.99, gae_lambda=0.95, clip_param=0.2, entropy_coef=0.01,
        value_loss_coef=0.5, max_grad_norm=0.5, num_episodes=1, episode_length=64,
        num_epochs=5, batch_size=64, buffer_capacity=256, eval_interval=1,
        eval_episodes=1, device="cpu", seed=args.seed,
    )
    trainer = HybridMAPPOTrainer(
        env=env, config=mappo_config, base_obs_dim=base_obs_dim,
        action_dim=action_dim, grid_size=grid_size, planner=planner,
        trigger=trigger, path_encoder=path_encoder,
        reward_cbs_follow=0.0 if args.no_cbs_reward else 0.3,
        penalty_deviation=0.0 if args.no_cbs_reward else 0.1,
        no_path_encoding=args.no_path_encoding,
        no_replan=args.no_replan, always_replan=args.always_replan,
    )
    trainer.load(args.model_path)

    print(f"模型: {args.model_path}")
    print(f"Trigger: {'learned' if isinstance(trigger, LearnedReplanTrigger) else 'heuristic'}")
    print(f"障碍物: {'开启' if args.enable_obstacles else '关闭'}")
    print(f"路径编码: {'无' if args.no_path_encoding else '有'}")
    print(f"CBS奖励: {'无' if args.no_cbs_reward else '有'}")
    print()

    eval_stats = trainer.evaluate(num_episodes=args.eval_episodes)
    env.close()

    print("\n" + "=" * 55)
    print("  评估结果")
    print("=" * 55)
    print(f"评估奖励: {eval_stats['eval_reward_mean']:.2f} +/- {eval_stats['eval_reward_std']:.2f}")
    print(f"评估步数: {eval_stats['eval_length_mean']:.1f}")
    sr = eval_stats.get("eval_success_rate", 0)
    print(f"成功率:   {sr * 100:.1f}%")
    soc = eval_stats.get("eval_soc", 0)
    print(f"SoC:       {soc:.1f}")
    ms = eval_stats.get("eval_makespan", 0)
    print(f"Makespan:  {ms:.1f}")
    col = eval_stats.get("eval_collision_mean", 0)
    print(f"评估碰撞: {col:.1f}")
    rep = eval_stats.get("eval_replan_mean", 0)
    print(f"评估重规划: {rep:.1f}")
    rpt = eval_stats.get("eval_replan_time_mean", 0)
    if rpt > 0:
        print(f"均次重规划时间: {rpt:.1f} ms")
    print("=" * 55)


if __name__ == "__main__":
    main()
