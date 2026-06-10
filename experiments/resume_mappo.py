"""加载已有模型，继续训练指定轮数

用法:
    python experiments/resume_mappo.py --seed 42 --extra_episodes 2000
    python experiments/resume_mappo.py --model results/all_experiments/seed42_n4_map/mappo/mappo_baseline.pt --seed 42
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
from algorithms.mappo import MAPPOTrainer, obs_to_vector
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
    parser = argparse.ArgumentParser(description="MAPPO 续训脚本")
    parser.add_argument("--model", type=str, default=None, help="要加载的模型路径（None=自动从 seed 目录找）")
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra_episodes", type=int, default=2000)
    parser.add_argument("--map_file", type=str, default="map/Map.txt")
    parser.add_argument("--randomize_start_goal", action="store_true")
    parser.add_argument("--enable_obstacles", action="store_true")
    parser.add_argument("--output_name", type=str, default=None, help="输出模型后缀（默认 mappo_baseline_continued）")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录（None=自动生成 seed 隔离路径）")
    args = parser.parse_args()

    # 输出目录: 手动指定 or 自动生成 seed 隔离路径
    if args.output_dir:
        out_dir = args.output_dir
    else:
        if args.map_file:
            base = f"results/all_experiments/seed{args.seed}_n{args.num_agents}_map"
        else:
            base = f"results/all_experiments/seed{args.seed}_n{args.num_agents}_s16_d0.3"
        out_dir = os.path.join(_PROJECT_ROOT, base, "mappo")
    os.makedirs(out_dir, exist_ok=True)

    # 自动推断模型路径
    if args.model:
        model_path = args.model
    else:
        model_path = os.path.join(out_dir, "mappo_baseline.pt")

    if not os.path.exists(model_path):
        print(f"[错误] 模型不存在: {model_path}")
        print("  提示: 先用 train_mappo.py 训练基线模型，或通过 --model 指定路径")
        return

    # 日志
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
    obs_dim = obs_to_vector(obs_list[0], grid_size).shape[0]

    mappo_config = MAPPOConfig(
        hidden_dim=64, num_layers=2, lr_actor=3e-4, lr_critic=3e-4,
        gamma=0.99, gae_lambda=0.95, clip_param=0.2, entropy_coef=0.01,
        value_loss_coef=0.5, max_grad_norm=0.5, num_episodes=args.extra_episodes,
        episode_length=64, num_epochs=5, batch_size=64, buffer_capacity=256,
        eval_interval=20, eval_episodes=5, device="cpu", seed=args.seed,
    )

    trainer = MAPPOTrainer(env, mappo_config, obs_dim, env.get_action_space_size(), grid_size)
    trainer.load(model_path)

    print(f"加载模型: {model_path}")
    print(f"输出目录: {out_dir}")
    print(f"继续训练 {args.extra_episodes} 轮...")

    history = trainer.train()

    out_name = args.output_name or "mappo_baseline_continued"
    save_path = os.path.join(out_dir, f"{out_name}.pt")
    trainer.save(save_path)
    print(f"模型已保存: {save_path}")

    final_reward = np.mean(history['episode_rewards'][-20:])
    print(f"最终 20ep 平均奖励: {final_reward:.2f}")

    log_file.close()
    print(f"\n续训完成，模型: {save_path}, 日志: {log_path}")


if __name__ == "__main__":
    main()
