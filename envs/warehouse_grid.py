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
import warnings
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

        # 解析地图: map_file_path > map_str > use_warehouse_map > 随机密度
        if config.map_file_path:
            self.static_grid, self.inspection_points = GridParser.parse_numeric_map(config.map_file_path)
        elif config.map_str:
            self.static_grid = GridParser.parse(config.map_str)
            self.inspection_points = []
        elif config.use_warehouse_map:
            from envs.warehouse_map_generator import generate_warehouse_map
            warehouse_map = "\n".join(generate_warehouse_map(
                size=config.size,
                aisle_width=config.aisle_width,
                shelf_width=config.shelf_width,
                num_aisles=config.num_aisles,
                cross_aisles=config.cross_aisles,
            ))
            self.static_grid = GridParser.parse(warehouse_map)
            self.inspection_points = []
        else:
            self.static_grid = None  # POGEMA 将从 size/density 随机生成
            self.inspection_points = []

        if self.static_grid is not None:
            self.rows, self.cols = self.static_grid.shape
        else:
            self.rows, self.cols = config.size, config.size

        # 创建 POGEMA 配置
        self.pogema_config = self._create_pogema_config()

        # 创建 POGEMA 环境
        if POGEMA_AVAILABLE:
            self.base_env = pogema_v0(grid_config=self.pogema_config)
        else:
            self.base_env = None
            raise RuntimeError("POGEMA is required but not installed.")

        # 注意：随机地图的 grid 在 reset() 后才可用，延迟提取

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
        self.agent_paths: List[List[Tuple[int, int]]] = []  # 每个agent走过的轨迹

        # 两段式任务状态（预留）
        self.agent_phases: List[int] = []  # 0=去取货, 1=去放置

        # 统计信息
        self.episode_step = 0
        self.collision_count = 0
        self.total_reward = 0.0
        self.last_reward_breakdown = None
        self.agent_arrival_steps = None

    @property
    def _empty_cells(self):
        return [(i, j) for i in range(self.rows) for j in range(self.cols)
                if self.static_grid is not None and self.static_grid[i, j] == 0]

    @property
    def _shelf_cells(self):
        return [(i, j) for i in range(self.rows) for j in range(self.cols)
                if self.static_grid is not None and self.static_grid[i, j] == 1]

    def _create_pogema_config(self) -> GridConfig:
        """创建 POGEMA GridConfig"""
        gc_kwargs = dict(
            num_agents=self.config.num_agents,
            obs_radius=self.config.obs_radius,
            max_episode_steps=self.config.max_episode_steps,
            collision_system=self.config.collision_system,
            integration=self.config.integration,
            seed=self.config.seed,
        )
        if self.static_grid is not None:
            gc_kwargs["map"] = GridParser.to_ascii(self.static_grid)
        else:
            gc_kwargs["size"] = self.config.size
            gc_kwargs["density"] = self.config.density

        return GridConfig(**gc_kwargs)

    def _extract_grid_from_pogema(self) -> None:
        """从 POGEMA 内部提取随机生成的地图网格"""
        cur = self.base_env
        while hasattr(cur, "pogema") or hasattr(cur, "env"):
            if hasattr(cur, "pogema"):
                cur = cur.pogema
            elif hasattr(cur, "env"):
                cur = cur.env
        obstacles = cur.get_obstacles()
        border = (obstacles.shape[0] - self.config.size) // 2
        if border > 0:
            self.static_grid = obstacles[border:-border, border:-border]
        else:
            self.static_grid = obstacles
        self.rows, self.cols = self.static_grid.shape

    def reset(self, seed: Optional[int] = None) -> List[Dict[str, Any]]:
        # === 方案B: 随机起止点 (仅当 randomize_start_goal=True 且 static_grid 存在) ===
        if self.config.randomize_start_goal and self.static_grid is not None:
            rng = random.Random(seed) if seed is not None else random.Random()

            empty_cells = self._empty_cells
            # 检查是否有送检点格子（value=2），有则从中选终点；没有（纯随机栅格）则从空地选
            checkpoint_cells = [(i, j) for i in range(self.rows) for j in range(self.cols)
                                if self.static_grid[i, j] == 2]
            goal_cells = checkpoint_cells if checkpoint_cells else empty_cells

            if len(empty_cells) < self.config.num_agents:
                raise ValueError(f"空地不足: {len(empty_cells)} < {self.config.num_agents}")
            if len(goal_cells) < self.config.num_agents:
                raise ValueError(f"目标格不足: {len(goal_cells)} < {self.config.num_agents}")

            starts = rng.sample(empty_cells, self.config.num_agents)
            goals = rng.sample(goal_cells, self.config.num_agents)

            start_set = set(starts)
            for i in range(self.config.num_agents):
                while goals[i] in start_set:
                    remaining = [g for g in goal_cells if g not in goals[:i] and g not in start_set]
                    if not remaining:
                        raise ValueError("无法找到不重叠的终点")
                    goals[i] = rng.choice(remaining)

            self.pogema_config.agents_xy = starts
            self.pogema_config.targets_xy = goals
        else:
            # 方案A / 随机地图: 清空之前可能设置的起止点, 让 POGEMA 自己生成
            self.pogema_config.agents_xy = None
            self.pogema_config.targets_xy = None

        # 重置 POGEMA 环境
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.static_grid is not None:
                obs, info = self.base_env.reset(seed=seed) if seed is not None else self.base_env.reset()
            else:
                obs, info = self.base_env.reset()

        # POGEMA 2.0 返回 dict 格式，转换为 list
        if isinstance(obs, dict):
            obs = [obs.get(f"player_{i}", obs.get(i)) for i in range(self.config.num_agents)]
        if isinstance(info, dict):
            info = [info.get(f"player_{i}", info.get(i)) for i in range(self.config.num_agents)]

        # 如果是随机地图，首次 reset 时从 POGEMA 提取实际生成的 grid
        if self.static_grid is None:
            self._extract_grid_from_pogema()

        # 重置内部状态
        self.episode_step = 0
        self.collision_count = 0
        self.total_reward = 0.0
        self._prev_distances = {}  # 修复：清除跨 episode 的距离缓存
        self.agent_collision_accum = [0] * self.config.num_agents
        self.agent_arrival_steps = [-1] * self.config.num_agents

        # 获取智能体位置和目标（从 POGEMA 内部状态）
        self._sync_from_pogema()

        # 初始化轨迹记录
        self.agent_paths = [
            [pos] for pos in self.agent_positions
        ]

        # 重置永久障碍物
        if self.perm_obs_manager:
            obs_seed = seed if seed is not None else self.config.seed
            self.perm_obs_manager.reset(seed=obs_seed)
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

        # 构建增强观测
        enhanced_obs = self._build_observations()

        return enhanced_obs

    def _sync_from_pogema(self) -> None:
        """从 POGEMA 内部状态同步位置和目标"""
        try:
            # 遍历包装器链找到底层 Pogema 环境
            cur = self.base_env
            while hasattr(cur, 'pogema') or hasattr(cur, 'env'):
                if hasattr(cur, 'pogema'):
                    cur = cur.pogema
                elif hasattr(cur, 'env'):
                    cur = cur.env

            # 获取带边界的坐标
            agents_xy = cur.get_agents_xy()
            targets_xy = cur.get_targets_xy()

            # 计算边界偏移（POGEMA 在地图周围添加了人工边界）
            obstacles = cur.get_obstacles()
            border = (obstacles.shape[0] - self.rows) // 2

            # 转换为内部坐标（去除边界偏移）
            self.agent_positions = [
                (x - border, y - border) for x, y in agents_xy
            ]
            self.agent_targets = [
                (x - border, y - border) for x, y in targets_xy
            ]

            # 使用 is_active 判断 agent 是否已完成
            # POGEMA 中 is_active={agent_id: bool}，False 表示已到达目标
            if hasattr(cur.grid, 'is_active'):
                is_active = cur.grid.is_active
                self.agent_done = [
                    not is_active.get(i, True)
                    for i in range(self.config.num_agents)
                ]
            else:
                self.agent_done = [False] * self.config.num_agents

        except (AttributeError, KeyError, IndexError, TypeError) as e:
            # POGEMA 内部 API 版本差异导致状态访问失败
            import warnings
            warnings.warn(
                f"[WarehouseGridEnv] 无法从 POGEMA 内部同步状态 ({type(e).__name__}: {e})，"
                f"使用回退默认值。位置和目标将不准确。"
            )
            self.agent_positions = [(0, 0)] * self.config.num_agents
            self.agent_targets = [(self.rows - 1, self.cols - 1)] * self.config.num_agents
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

        # 动作编号转换：WarehouseGridEnv 定义与 POGEMA 2.0 不一致
        # Warehouse: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=STAY
        # POGEMA  : 0=STAY, 1=UP, 2=DOWN, 3=LEFT, 4=RIGHT
        pogema_actions = [(a + 1) % 5 for a in actions]

        # === 基于意图检测碰撞（POGEMA 的 soft 系统会在内部撤销冲突动作，step 后再检测永远为 0）===
        intent_collisions = self._detect_intent_collisions(actions)
        self.collision_count += sum(intent_collisions)
        # 累加每个 agent 的碰撞次数（用于诊断）
        for i in range(self.config.num_agents):
            self.agent_collision_accum[i] += intent_collisions[i]

        # 执行 POGEMA step
        obs, base_rewards, terminated, truncated, info = self.base_env.step(pogema_actions)

        # POGEMA 2.0 返回 dict 格式，转换为 list
        if isinstance(obs, dict):
            obs = [obs.get(f"player_{i}", obs.get(i)) for i in range(self.config.num_agents)]
        if isinstance(base_rewards, dict):
            base_rewards = [base_rewards.get(f"player_{i}", base_rewards.get(i)) for i in range(self.config.num_agents)]
        if isinstance(terminated, dict):
            terminated = [terminated.get(f"player_{i}", terminated.get(i)) for i in range(self.config.num_agents)]
        if isinstance(truncated, dict):
            truncated = [truncated.get(f"player_{i}", truncated.get(i)) for i in range(self.config.num_agents)]
        # info 保持为 dict（POGEMA 的全局 info 格式），不转换为 list

        # 同步最新状态
        self._sync_from_pogema()

        # 记录每个 agent 首次到达目标的时刻
        for i in range(self.config.num_agents):
            if self.agent_done[i] and self.agent_arrival_steps[i] == -1:
                self.agent_arrival_steps[i] = self.episode_step

        # 记录轨迹
        for i in range(self.config.num_agents):
            if not self.agent_paths[i] or self.agent_paths[i][-1] != self.agent_positions[i]:
                self.agent_paths[i].append(self.agent_positions[i])

        # 检查是否结束
        done = all(terminated) or all(truncated) or self.episode_step >= self.config.max_episode_steps

        # 计算自定义奖励（传入 intent_collisions）
        custom_rewards = self._compute_rewards(actions, base_rewards, done, intent_collisions)

        # 构建增强观测
        enhanced_obs = self._build_observations()

        # 统计
        self.total_reward += sum(custom_rewards)

        # 组装 info：Gymnasium API 返回 list，转换为统一 dict 格式
        if isinstance(info, list):
            info_dict = {f"player_{i}": info[i] for i in range(len(info))}
        else:
            info_dict = info

        info_dict.update({
            "episode_step": self.episode_step,
            "collision_count": self.collision_count,
            "total_reward": self.total_reward,
            "agent_positions": self.agent_positions,
            "agent_targets": self.agent_targets,
            "agent_done": self.agent_done,
            "agent_paths": [list(p) for p in self.agent_paths],
            "agent_collisions": list(self.agent_collision_accum),
            "agent_arrival_steps": list(self.agent_arrival_steps),
            "success_rate": sum(self.agent_done) / self.config.num_agents,
            "makespan": self.episode_step if all(self.agent_done) else None,
        })
        if self.last_reward_breakdown is not None:
            info_dict["reward_breakdown"] = self.last_reward_breakdown

        if self.perm_obs_manager:
            info_dict["permanent_obstacles"] = self.perm_obs_manager.get_info()

        info = info_dict

        return enhanced_obs, custom_rewards, done, info

    def _detect_intent_collisions(self, actions: List[int]) -> List[int]:
        """
        基于动作意图检测碰撞（在 POGEMA step 之前调用）

        检测两类冲突：
        1. 目标格子冲突：多个 agent 同时试图进入同一个格子
        2. 交换位置冲突：两个 agent 试图互相交换位置

        返回: List[int]，每个 agent 是否参与碰撞（0/1）
        """
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # UP, DOWN, LEFT, RIGHT, STAY

        intent_collisions = [0] * self.config.num_agents
        target_cells = defaultdict(list)  # target_pos -> list of agent indices

        # 收集每个 agent 的目标位置
        for i in range(self.config.num_agents):
            if self.agent_done[i]:
                # 已完成的 agent 不参与碰撞检测
                target_cells[self.agent_positions[i]].append(i)
                continue

            action = actions[i]
            dr, dc = moves[action]
            target = (self.agent_positions[i][0] + dr, self.agent_positions[i][1] + dc)

            # 检查边界：试图移出地图也算冲突（POGEMA 会阻止）
            if not (0 <= target[0] < self.rows and 0 <= target[1] < self.cols):
                target = self.agent_positions[i]  # 被边界阻挡，留在原地

            target_cells[target].append(i)

        # 标记目标格子冲突
        for target, agents in target_cells.items():
            if len(agents) > 1:
                for i in agents:
                    intent_collisions[i] = 1

        # 标记交换位置冲突
        for i in range(self.config.num_agents):
            if self.agent_done[i] or intent_collisions[i]:
                continue
            action = actions[i]
            dr, dc = moves[action]
            target = (self.agent_positions[i][0] + dr, self.agent_positions[i][1] + dc)

            for j in range(i + 1, self.config.num_agents):
                if self.agent_done[j] or intent_collisions[j]:
                    continue
                other_action = actions[j]
                odr, odc = moves[other_action]
                other_target = (self.agent_positions[j][0] + odr, self.agent_positions[j][1] + odc)

                # 互相进入对方当前位置
                if target == self.agent_positions[j] and other_target == self.agent_positions[i]:
                    intent_collisions[i] = 1
                    intent_collisions[j] = 1

        return intent_collisions

    def _compute_rewards(self, actions, base_rewards, done=False, intent_collisions=None):
        rewards = []
        arrival_total = 0.0
        distance_total = 0.0
        step_total = 0.0
        timeout_total = 0.0
        collision_total = 0.0

        for i in range(self.config.num_agents):
            reward = 0.0

            # 到达奖励
            arrival = base_rewards[i] * 20
            reward += arrival
            arrival_total += arrival

            # 距离塑形（对称势能，不可利用）
            distance = 0.0
            if not self.agent_done[i]:
                old_dist = getattr(self, '_prev_distances', {}).get(i, 999)
                new_dist = manhattan_distance(self.agent_positions[i], self.agent_targets[i])
                if old_dist < 999:
                    distance = 0.3 * (old_dist - new_dist)
                    reward += distance
            distance_total += distance

            # 步数惩罚
            step_penalty = -0.1
            reward += step_penalty
            step_total += step_penalty

            # 超时惩罚
            timeout = 0.0
            if done and not self.agent_done[i]:
                timeout = -2.0
                reward += timeout
            timeout_total += timeout

            # 碰撞惩罚
            collision = 0.0
            if intent_collisions is not None:
                collision = -intent_collisions[i] * 2.0
                reward += collision
            collision_total += collision

            rewards.append(reward)

        # 保存当前距离
        self._prev_distances = {
            i: manhattan_distance(self.agent_positions[i], self.agent_targets[i])
            for i in range(self.config.num_agents)
        }

        # 记录奖励组成（不改变返回值，仅存储到实例变量供诊断用）
        self.last_reward_breakdown = {
            "arrival": arrival_total,
            "distance": distance_total,
            "step": step_total,
            "timeout": timeout_total,
            "collision": collision_total,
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
