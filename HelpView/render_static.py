"""
独立地图渲染脚本

运行方式:
    python HelpView/render_static.py --num_agents 4 --seed 42 --size 16

输出:
    - 终端 ASCII 地图 + AGV 起止点信息
    - results/maps/static/ 下的 PNG 静态地图
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse

from configs.warehouse_config import WarehouseConfig
from envs.warehouse_grid import WarehouseGridEnv
from HelpView.map_renderer import render_ascii_map, save_static_map


def main():
    parser = argparse.ArgumentParser(description="渲染并保存初始静态地图")
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--density", type=float, default=0.3)
    parser.add_argument("--use_warehouse_map", action="store_true", help="使用真实货架+巷道布局")
    parser.add_argument("--map_file", type=str, default="map/Map.txt", help="数字地图文件路径 (0=空地,1=障碍,2=送检点)")
    parser.add_argument("--randomize_start_goal", action="store_true", help="启用方案B: 每episode随机AGV起止点")
    parser.add_argument("--aisle_width", type=int, default=2)
    parser.add_argument("--shelf_width", type=int, default=2)
    parser.add_argument("--num_aisles", type=int, default=3)
    parser.add_argument("--cross_aisles", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="results/maps/static")
    args = parser.parse_args()

    config = WarehouseConfig(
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
        enable_permanent_obstacles=False,
        task_type="single",
        seed=args.seed,
    )

    env = WarehouseGridEnv(config)
    obs_list = env.reset()

    render_ascii_map(env.static_grid, env.agent_positions, env.agent_targets)

    print(f"地图尺寸: {env.rows} x {env.cols}")
    print(f"AGV 数量: {env.num_agents}")
    print()

    print("AGV 起点 -> 终点:")
    print("-" * 40)
    for i in range(env.num_agents):
        start = env.agent_positions[i]
        target = env.agent_targets[i]
        dist = abs(target[0] - start[0]) + abs(target[1] - start[1])
        print(f"  AGV-{i}: ({start[0]:2d},{start[1]:2d}) -> ({target[0]:2d},{target[1]:2d})  曼哈顿距离: {dist}")

    print()

    os.makedirs(args.output_dir, exist_ok=True)
    fname = f"warehouse_{args.num_agents}agv_seed{args.seed}.png"
    save_path = os.path.join(args.output_dir, fname)
    save_static_map(env, save_path=save_path)

    env.close()


if __name__ == "__main__":
    main()
