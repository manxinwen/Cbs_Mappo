"""
SVG 可视化脚本
调用 POGEMA 的 AnimationMonitor API 生成当前网格环境的 SVG 动画
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.warehouse_config import WarehouseConfig
from pogema import pogema_v0, AnimationMonitor, AnimationConfig
from pogema.grid_config import GridConfig


def generate_svg(
    config: WarehouseConfig = None,
    output_path: str = "warehouse_visualization.svg",
    max_steps: int = 64,
    static_frame: bool = False
):
    """
    生成仓储环境的 SVG 动画

    Args:
        config: WarehouseConfig 配置，默认使用 num_agents=4 的自定义地图
        output_path: 输出 SVG 文件路径
        max_steps: 最大运行步数
        static_frame: 是否同时保存一帧静态画面（取 episode 中间帧）
    """
    if config is None:
        config = WarehouseConfig(
            num_agents=4,
            obs_radius=3,
            max_episode_steps=max_steps,
            enable_permanent_obstacles=False,
            task_type="single",
            seed=42
        )

    # 获取地图字符串
    if config.map_str:
        map_str = config.map_str.strip()
    else:
        map_str = config.get_default_map()

    print(f"地图尺寸: {config.grid_size}x{config.grid_size}")
    print(f"智能体数量: {config.num_agents}")
    print(f"观测半径: {config.obs_radius}")
    print(f"输出文件: {output_path}")
    print()

    # 创建 POGEMA GridConfig
    grid_config = GridConfig(
        map=map_str,
        num_agents=config.num_agents,
        obs_radius=config.obs_radius,
        max_episode_steps=config.max_episode_steps,
        collision_system=config.collision_system,
        seed=config.seed,
        on_target="finish"  # 到达目标后结束
    )

    # 创建 POGEMA 环境并用 AnimationMonitor 包装
    base_env = pogema_v0(grid_config=grid_config)
    env = AnimationMonitor(base_env, animation_config=AnimationConfig(save_every_idx_episode=None))

    # 重置环境
    obs, info = env.reset()

    # 运行随机策略
    step = 0
    terminated = [False] * config.num_agents
    truncated = [False] * config.num_agents

    while not all(terminated) and not all(truncated) and step < max_steps:
        actions = [env.action_space.sample() for _ in range(config.num_agents)]
        obs, reward, terminated, truncated, info = env.step(actions)
        step += 1

    print(f"运行了 {step} 步")
    print(f"终止状态: terminated={terminated}, truncated={truncated}")

    # 保存 SVG 动画
    env.save_animation(output_path)
    print(f"动画 SVG 已保存到: {os.path.abspath(output_path)}")

    # 保存静态帧（取中间帧）
    if static_frame:
        static_path = output_path.replace(".svg", "_static.svg")
        mid_frame = step // 2 if step > 0 else 0
        env.save_animation(
            static_path,
            animation_config=AnimationConfig(static=True, frame_idx=mid_frame)
        )
        print(f"静态帧 SVG (frame {mid_frame}) 已保存到: {os.path.abspath(static_path)}")

    env.close()


if __name__ == "__main__":
    # 使用默认配置生成 SVG（同时保存静态帧）
    generate_svg(static_frame=True)
