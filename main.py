"""
仓储环境测试入口

运行方式:
    python main.py

功能:
    1. 测试基础 POGEMA 环境
    2. 测试自定义 WarehouseGridEnv
    3. 对比有无永久障碍物的效果
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.warehouse_config import WarehouseConfig
from envs.warehouse_grid import WarehouseGridEnv


def test_basic_env():
    """测试基础环境（无永久障碍）"""
    print("=" * 60)
    print("测试 1: 基础环境（无永久障碍，一段式任务）")
    print("=" * 60)

    config = WarehouseConfig(
        num_agents=4,
        obs_radius=3,
        max_episode_steps=64,
        enable_permanent_obstacles=False,  # 关闭永久障碍
        task_type="single",
        seed=42
    )

    env = WarehouseGridEnv(config)
    obs = env.reset()

    print(f"地图尺寸: {env.get_grid_size()}")
    print(f"智能体数量: {env.num_agents}")
    print(f"观测半径: {config.obs_radius}")
    print(f"观测形状: {env.get_observation_shape()}")
    print(f"动作空间: {env.get_action_space_size()}")
    print()

    # 打印初始状态
    print("初始地图:")
    env.render("human")

    # 运行随机策略
    total_reward = 0
    for step in range(config.max_episode_steps):
        actions = env.sample_actions()
        obs, rewards, done, info = env.step(actions)
        total_reward += sum(rewards)

        if step % 20 == 0:
            print(f"Step {step}: positions={info['agent_positions']}, "
                  f"rewards={[f'{r:.2f}' for r in rewards]}")

        if done:
            print(f"Episode finished at step {step}")
            break

    print(f"总奖励: {total_reward:.2f}")
    print(f"碰撞次数: {info['collision_count']}")
    print()
    env.close()


def test_with_permanent_obstacles():
    """测试带永久障碍的环境"""
    print("=" * 60)
    print("测试 2: 带永久障碍的环境")
    print("=" * 60)

    config = WarehouseConfig(
        num_agents=4,
        obs_radius=3,
        max_episode_steps=64,
        enable_permanent_obstacles=True,     # 开启永久障碍
        permanent_obs_spawn_prob=0.1,        # 每步 10% 概率生成
        permanent_obs_initial_density=0.02,  # 初始 2% 密度
        task_type="single",
        seed=42
    )

    env = WarehouseGridEnv(config)
    obs = env.reset()

    print("初始地图（含永久障碍）:")
    env.render("human")

    total_reward = 0
    for step in range(config.max_episode_steps):
        actions = env.sample_actions()
        obs, rewards, done, info = env.step(actions)
        total_reward += sum(rewards)

        # 打印障碍信息
        if "permanent_obstacles" in info:
            obs_info = info["permanent_obstacles"]
            if obs_info["count"] > 0 and step % 10 == 0:
                print(f"Step {step}: 永久障碍数量={obs_info['count']}, "
                      f"密度={obs_info['density']:.3f}")

        if done:
            print(f"Episode finished at step {step}")
            break

    print(f"总奖励: {total_reward:.2f}")
    print(f"碰撞次数: {info['collision_count']}")
    if "permanent_obstacles" in info:
        print(f"最终障碍统计: {info['permanent_obstacles']}")
    print()
    env.close()


def test_custom_map():
    """测试自定义地图"""
    print("=" * 60)
    print("测试 3: 自定义仓储地图")
    print("=" * 60)

    custom_map = """
    ................
    ................
    .....########...
    .....#......#...
    .....#......#...
    .....#......#...
    .....########...
    ................
    .....########...
    .....#......#...
    .....#......#...
    .....#......#...
    .....########...
    ................
    ................
    ................
    """

    config = WarehouseConfig(
        map_str=custom_map,
        num_agents=8,
        obs_radius=3,
        max_episode_steps=128,
        enable_permanent_obstacles=False,
        task_type="single",
        seed=42
    )

    env = WarehouseGridEnv(config)
    obs = env.reset()

    print(f"自定义地图尺寸: {env.get_grid_size()}")
    print("初始地图:")
    env.render("human")

    # 运行几步
    for step in range(10):
        actions = env.sample_actions()
        obs, rewards, done, info = env.step(actions)

        if step % 5 == 0:
            print(f"Step {step}:")
            env.render("human")

    print(f"智能体位置: {info['agent_positions']}")
    print(f"目标位置: {info['agent_targets']}")
    print()
    env.close()


def test_observation_structure():
    """测试观测数据结构"""
    print("=" * 60)
    print("测试 4: 观测数据结构")
    print("=" * 60)

    config = WarehouseConfig(num_agents=2, obs_radius=3, seed=42)
    env = WarehouseGridEnv(config)
    obs = env.reset()

    print(f"观测数量: {len(obs)} (应等于智能体数 {env.num_agents})")

    for i, agent_obs in enumerate(obs):
        print(f"
智能体 {i} 的观测:")
        for key, value in agent_obs.items():
            if isinstance(value, np.ndarray):
                print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                print(f"    内容:
{value}")
            else:
                print(f"  {key}: {value}")

    env.close()


def main():
    """主测试函数"""
    print("
" + "=" * 60)
    print("仓储多智能体路径规划环境 - 第一周测试")
    print("=" * 60 + "
")

    try:
        # 测试 1: 基础环境
        test_basic_env()

        # 测试 2: 带永久障碍
        test_with_permanent_obstacles()

        # 测试 3: 自定义地图
        test_custom_map()

        # 测试 4: 观测结构
        test_observation_structure()

        print("
" + "=" * 60)
        print("所有测试完成！")
        print("=" * 60)

    except Exception as e:
        print(f"
[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
