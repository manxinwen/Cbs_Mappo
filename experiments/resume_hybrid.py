"""加载已有 Hybrid 模型，继续训练指定轮数

用法:
    python experiments/resume_hybrid.py --seed 20 --extra_episodes 2000
    python experiments/resume_hybrid.py --model results/all_experiments/seed20_n6_map/hybrid/hybrid_mappo.pt --seed 20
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
from HelpView.map_renderer import save_static_map, save_episode_trajectory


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
    parser = argparse.ArgumentParser(description="Hybrid MAPPO 续训脚本")
    parser.add_argument("--model", type=str, default=None, help="要加载的模型路径（None=自动从 seed 目录找）")
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra_episodes", type=int, default=2000)
    parser.add_argument("--map_file", type=str, default="map/Map.txt")
    parser.add_argument("--randomize_start_goal", action="store_true")
    parser.add_argument("--enable_obstacles", action="store_true")
    parser.add_argument("--learned_trigger", action="store_true")
    parser.add_argument("--output_name", type=str, default=None, help="输出模型后缀（默认 hybrid_mappo_continued）")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir:
        out_dir = args.output_dir
    else:
        if args.map_file:
            base = f"results/all_experiments/seed{args.seed}_n{args.num_agents}_map"
        else:
            base = f"results/all_experiments/seed{args.seed}_n{args.num_agents}_s16_d0.3"
        out_dir = os.path.join(_PROJECT_ROOT, base, "hybrid")
    os.makedirs(out_dir, exist_ok=True)

    # 自动推断模型路径
    if args.model:
        model_path = args.model
    else:
        model_path = os.path.join(out_dir, "hybrid_mappo.pt")

    if not os.path.exists(model_path):
        print(f"[错误] 模型不存在: {model_path}")
        return

    log_path = os.path.join(out_dir, "train_continued.log")
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = TeeWriter(sys.__stdout__, log_file)

    env_config = WarehouseConfig(
        num_agents=args.num_agents,
        map_file_path=args.map_file,
        randomize_start_goal=args.randomize_start_goal,
        enable_permanent_obstacles=args.enable_obstacles,
        obs_radius=2,
        max_episode_steps=64,
        seed=args.seed,
    )
    env = WarehouseGridEnv(env_config)
    grid_size = env.get_grid_size()

    obs_list = env.reset()
    base_obs_dim = obs_to_vector(obs_list[0], grid_size).shape[0]
    action_dim = env.get_action_space_size()

    planner = PrioritizedAStarPlanner(
        grid=env.static_grid, priority_rule="shortest_path_first", max_time=64)

    if args.learned_trigger:
        trigger = LearnedReplanTrigger(max_steps=64)
        print("使用 LearnedReplanTrigger")
    else:
        trigger = ReplanTrigger(blockage_threshold=1.0, deviation_threshold=2.0, cooldown_steps=5)

    path_encoder = PathEncoder(max_len=8)

    mappo_config = MAPPOConfig(
        hidden_dim=64, num_layers=2, lr_actor=3e-4, lr_critic=3e-4,
        gamma=0.99, gae_lambda=0.95, clip_param=0.2, entropy_coef=0.01,
        value_loss_coef=0.5, max_grad_norm=0.5, num_episodes=args.extra_episodes,
        episode_length=64, num_epochs=5, batch_size=64, buffer_capacity=256,
        eval_interval=20, eval_episodes=5, device="cpu", seed=args.seed,
    )

    trainer = HybridMAPPOTrainer(
        env=env, config=mappo_config, base_obs_dim=base_obs_dim,
        action_dim=action_dim, grid_size=grid_size, planner=planner,
        trigger=trigger, path_encoder=path_encoder,
        reward_cbs_follow=0.3, penalty_deviation=0.1,
    )
    trainer.load(model_path)

    print(f"加载模型: {model_path}")
    print(f"输出目录: {out_dir}")
    print(f"继续训练 {args.extra_episodes} 轮...")

    history = trainer.train()

    out_name = args.output_name or "hybrid_mappo_continued"
    save_path = os.path.join(out_dir, f"{out_name}.pt")
    trainer.save(save_path)
    print(f"模型已保存: {save_path}")

    final_reward = np.mean(history['episode_rewards'][-20:])
    print(f"最终 20ep 平均奖励: {final_reward:.2f}")

    log_file.close()
    print(f"\n续训完成，模型: {save_path}, 日志: {log_path}")


if __name__ == "__main__":
    main()
