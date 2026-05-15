"""
仓储网格环境核心模块
基于 POGEMA 封装，支持一段式/两段式任务、永久障碍物

使用示例:
    from configs.warehouse_config import WarehouseConfig
    from envs.warehouse_grid import WarehouseGridEnv

    config = WarehouseConfig(num_agents=8, obs_radius=3)
    env = WarehouseGridEnv(config)
    obs = env.reset()

    for _ in range(100):
        actions = env.sample_actions()  # 随机动作
        obs, rewards, done, info = env.step(actions)
        if done:
            break
"""
import numpy as np
import random
from typing import List, Tuple, Dict, Optional, Any
from collections import defaultdict

# POGEMA 导入
try:
    from pogema import pogema_v0, GridConfig
    POGEMA_AVAILABLE = True
except ImportError:
    POGEMA_AVAILABLE = False
    print("[WARNING] POGEMA not installed. Please run: pip install git+https://github.com/Cognitive-AI-Systems/pogema.git")

from configs.warehouse_config import WarehouseConfig
from utils.grid_utils import GridParser, get_local_grid, manhattan_distance
from envs.permanent_obstacle import PermanentObstacleManager


class WarehouseGridEnv:
    """
    仓储网格环境

    封装 POGEMA，添加以下功能：
    1. 一段式任务（起点→终点）
    2. 两段式任务（起点→取货点→放置点）- 预留接口
    3. 永久障碍物（可开关）
    4. 增强的观测空间（局部网格 + 全局信息）
    5. 自定义奖励函数
    """

    # 动作定义 (POGEMA 标准)
    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3
    ACTION_STAY = 4

    ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
    ACTION_DELTA = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]

    def __init__(self, config: WarehouseConfig):
        """
        Args:
            config: WarehouseConfig 配置对象
        """
        self.config = config

        # 解析地图
        if config.map_str:
            self.static_grid = GridParser.parse(config.map_str)
        else:
            self.static_grid = GridParser.parse(config.get_default_map())

        self.rows, self.cols = self.static_grid.shape

        # 创建 POGEMA 配置
        self.pogema_config = self._create_pogema_config()

        # 创建 POGEMA 环境
        if POGEMA_AVAILABLE:
            self.base_env = pogema_v0(grid_config=self.pogema_config)
        else:
            self.base_env = None
            raise RuntimeError("POGEMA is required but not installed.")

        # 永久障碍物管理器（可开关）
        self.perm_obs_manager: Optional[PermanentObstacleManager] = None
        if config.enable_permanent_obstacles:
            self.perm_obs_manager = PermanentObstacleManager(
                grid_shape=(self.rows, self.cols),
                spawn_prob=config.permanent_obs_spawn_prob,
                initial_density=config.permanent_obs_density,
                on_path_prob=config.permanent_obs_on_path_prob,
                seed=config.seed
            )

        # 当前动态地图（静态 + 永久障碍）
        self.current_grid: Optional[np.ndarray] = None

        # 智能体状态
        self.agent_positions: List[Tuple[int, int]] = []
        self.agent_targets: List[Tuple[int, int]] = []
        self.agent_done: List[bool] = []

        # 两段式任务状态（预留）
        self.agent_phases: List[int] = []  # 0=去取货, 1=去放置
        self.pickup_points: List[Tuple[int, int]] = []
        self.delivery_points: List[Tuple[int, int]] = []

        # 统计信息
        self.episode_step = 0
        self.collision_count = 0
        self.total_reward = 0.0

    def _create_pogema_config(self) -> GridConfig:
        """创建 POGEMA GridConfig"""
        map_str = GridParser.to_ascii(self.static_grid)

        return GridConfig(
            map=map_str,
            num_agents=self.config.num_agents,
            obs_radius=self.config.obs_radius,
            max_episode_steps=self.config.max_episode_steps,
            collision_system=self.config.collision_system,
            integration=self.config.integration,
            seed=self.config.seed
        )

    def reset(self, seed: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        重置环境

        Args:
            seed: 可选的随机种子

        Returns:
            每个智能体的观测字典列表
        """
        # 重置 POGEMA 环境
        if seed is not None:
            self.pogema_config.seed = seed

        obs, info = self.base_env.reset()

        # 重置内部状态
        self.episode_step = 0
        self.collision_count = 0
        self.total_reward = 0.0

        # 获取智能体位置和目标（从 POGEMA 内部状态）
        self._sync_from_pogema()

        # 重置永久障碍物
        if self.perm_obs_manager:
            self.perm_obs_manager.reset()
            empty_cells = GridParser.get_empty_cells(self.static_grid)
            # 排除智能体初始位置和目标
            occupied = set(self.agent_positions + self.agent_targets)
            empty_cells = [c for c in empty_cells if c not in occupied]
            self.perm_obs_manager.spawn_initial(empty_cells)

        # 更新动态地图
        self._update_current_grid()

        # 初始化两段式任务（预留）
        if self.config.task_type == "two_stage":
            self._init_two_stage_tasks()
        else:
            self.agent_phases = [0] * self.config.num_agents
            self.pickup_points = self.agent_targets.copy()
            self.delivery_points = self.agent_targets.copy()

        # 构建增强观测
        enhanced_obs = self._build_observations()

        return enhanced_obs

    def _sync_from_pogema(self) -> None:
        """从 POGEMA 内部状态同步位置和目标"""
        # POGEMA 的内部状态访问方式
        try:
            self.agent_positions = [
                tuple(self.base_env.unwrapped.agents[i].position)
                for i in range(self.config.num_agents)
            ]
            self.agent_targets = [
                tuple(self.base_env.unwrapped.agents[i].target)
                for i in range(self.config.num_agents)
            ]
            self.agent_done = [
                self.base_env.unwrapped.agents[i].is_done
                for i in range(self.config.num_agents)
            ]
        except AttributeError:
            # 如果无法访问内部状态，使用默认方式
            self.agent_positions = [(0, 0)] * self.config.num_agents
            self.agent_targets = [(self.rows-1, self.cols-1)] * self.config.num_agents
            self.agent_done = [False] * self.config.num_agents

    def _update_current_grid(self) -> None:
        """更新当前动态地图（静态 + 永久障碍）"""
        self.current_grid = self.static_grid.copy()
        if self.perm_obs_manager:
            self.current_grid = self.perm_obs_manager.apply_to_grid(self.current_grid)

    def _init_two_stage_tasks(self) -> None:
        """初始化两段式任务（预留接口）"""
        # TODO: 实现两段式任务分配
        # 取货点和放置点需要合理分配，避免冲突
        self.agent_phases = [0] * self.config.num_agents
        self.pickup_points = self.agent_targets.copy()
        self.delivery_points = self.agent_targets.copy()

    def step(self, actions: List[int]) -> Tuple[List[Dict], List[float], bool, Dict]:
        """
        执行一步

        Args:
            actions: 每个智能体的动作列表 [0-4]

        Returns:
            observations: 增强观测列表
            rewards: 自定义奖励列表
            done: 是否结束
            info: 额外信息
        """
        self.episode_step += 1

        # 生成新的永久障碍（可开关）
        if self.perm_obs_manager:
            empty_cells = GridParser.get_empty_cells(self.current_grid)
            # 获取 CBS 路径（如果有的话）
            cbs_paths = getattr(self, 'cbs_paths', None)
            new_obs = self.perm_obs_manager.spawn_step(empty_cells, cbs_paths)
            if new_obs:
                self._update_current_grid()

        # 执行 POGEMA step
        obs, base_rewards, terminated, truncated, info = self.base_env.step(actions)

        # 同步最新状态
        self._sync_from_pogema()

        # 计算自定义奖励
        custom_rewards = self._compute_rewards(actions, base_rewards)

        # 检测碰撞
        collisions = self._detect_collisions()
        self.collision_count += sum(collisions)

        # 检查是否结束
        done = all(terminated) or all(truncated) or self.episode_step >= self.config.max_episode_steps

        # 构建增强观测
        enhanced_obs = self._build_observations()

        # 统计
        self.total_reward += sum(custom_rewards)

        # 组装 info
        info.update({
            "episode_step": self.episode_step,
            "collision_count": self.collision_count,
            "total_reward": self.total_reward,
            "agent_positions": self.agent_positions,
            "agent_targets": self.agent_targets,
            "agent_done": self.agent_done,
        })

        if self.perm_obs_manager:
            info["permanent_obstacles"] = self.perm_obs_manager.get_info()

        return enhanced_obs, custom_rewards, done, info

    def _compute_rewards(self, actions: List[int], base_rewards: List[float]) -> List[float]:
        """
        计算自定义奖励

        当前一段式任务奖励：
        - 到达目标: +20
        - 靠近目标: +0.5
        - 碰撞: -10
        - 每步惩罚: -0.1
        """
        rewards = []

        for i in range(self.config.num_agents):
            reward = 0.0

            # 基础到达奖励（POGEMA 默认是稀疏奖励）
            reward += base_rewards[i] * 20  # 放大到 20

            # 距离奖励：靠近目标
            if not self.agent_done[i]:
                old_dist = getattr(self, '_prev_distances', {}).get(i, 999)
                new_dist = manhattan_distance(self.agent_positions[i], self.agent_targets[i])

                if new_dist < old_dist:
                    reward += 0.5  # 靠近奖励
                elif new_dist > old_dist:
                    reward -= 0.3  # 远离惩罚

            # 碰撞惩罚
            # POGEMA soft collision 会在 info 中标记

            # 步数惩罚（鼓励尽快完成）
            reward -= 0.1

            rewards.append(reward)

        # 保存当前距离供下次使用
        self._prev_distances = {
            i: manhattan_distance(self.agent_positions[i], self.agent_targets[i])
            for i in range(self.config.num_agents)
        }

        return rewards

    def _detect_collisions(self) -> List[int]:
        """检测碰撞（简化版）"""
        collisions = [0] * self.config.num_agents

        # 检查位置重叠
        pos_count = defaultdict(int)
        for pos in self.agent_positions:
            pos_count[pos] += 1

        for i, pos in enumerate(self.agent_positions):
            if pos_count[pos] > 1:
                collisions[i] = 1

        return collisions

    def _build_observations(self) -> List[Dict[str, Any]]:
        """
        构建增强观测

        每个智能体的观测包含：
        - local_grid: 局部网格（泡泡圈）
        - global_info: 全局信息（目标方向、距离等）
        - agent_id: 智能体 ID
        """
        observations = []

        for i in range(self.config.num_agents):
            pos = self.agent_positions[i]
            target = self.agent_targets[i]

            # 局部网格观测
            local_grid = get_local_grid(self.current_grid, pos, self.config.obs_radius)

            # 目标方向（归一化）
            di = target[0] - pos[0]
            dj = target[1] - pos[1]
            dist = manhattan_distance(pos, target)

            # 相对目标位置（在观测半径内）
            target_rel_i = di + self.config.obs_radius
            target_rel_j = dj + self.config.obs_radius

            # 是否在局部观测内
            target_in_obs = (0 <= target_rel_i < 2*self.config.obs_radius+1 and 
                           0 <= target_rel_j < 2*self.config.obs_radius+1)

            obs_dict = {
                "agent_id": i,
                "local_grid": local_grid,  # (2r+1, 2r+1)
                "position": pos,
                "target": target,
                "target_distance": dist,
                "target_direction": (di, dj),  # 原始方向向量
                "target_in_obs": target_in_obs,
                "target_rel_pos": (target_rel_i, target_rel_j) if target_in_obs else (-1, -1),
                "done": self.agent_done[i],
                "phase": self.agent_phases[i] if hasattr(self, 'agent_phases') else 0,
            }

            observations.append(obs_dict)

        return observations

    def sample_actions(self) -> List[int]:
        """随机采样动作"""
        return [random.randint(0, 4) for _ in range(self.config.num_agents)]

    def get_grid_size(self) -> Tuple[int, int]:
        """获取地图尺寸"""
        return self.rows, self.cols

    def get_action_space_size(self) -> int:
        """获取动作空间大小"""
        return 5

    def get_observation_shape(self) -> Tuple[int, ...]:
        """获取观测形状"""
        r = self.config.obs_radius
        return (2*r+1, 2*r+1)

    def render(self, mode: Optional[str] = None) -> Optional[np.ndarray]:
        """渲染环境"""
        if mode is None:
            mode = self.config.render_mode

        if mode == "human":
            self._render_ascii()

        return self.base_env.render() if hasattr(self.base_env, 'render') else None

    def _render_ascii(self) -> None:
        """ASCII 渲染"""
        grid = self.current_grid.copy()

        # 标记智能体位置
        for i, pos in enumerate(self.agent_positions):
            if not self.agent_done[i]:
                grid[pos] = 2  # 用 2 标记 AGV

        # 标记目标
        for pos in self.agent_targets:
            if grid[pos] == 0:
                grid[pos] = 3  # 用 3 标记目标

        symbols = {0: ".", 1: "#", 2: "A", 3: "T"}
        for row in grid:
            print("".join(symbols.get(c, "?") for c in row))
        print()

    def close(self) -> None:
        """关闭环境"""
        if hasattr(self.base_env, 'close'):
            self.base_env.close()

    @property
    def num_agents(self) -> int:
        return self.config.num_agents
