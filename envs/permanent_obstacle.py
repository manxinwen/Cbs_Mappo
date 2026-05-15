"""
永久障碍物模块
模拟仓储环境中的掉落物品等永久障碍

使用方法：
  1. 在 WarehouseConfig 中设置 enable_permanent_obstacles=True 启用
  2. 或手动调用 PermanentObstacleManager.spawn() 添加障碍
"""
import numpy as np
import random
from typing import List, Tuple, Set, Optional, Dict


class PermanentObstacleManager:
    """永久障碍物管理器"""

    def __init__(
        self,
        grid_shape: Tuple[int, int],
        spawn_prob: float = 0.02,
        initial_density: float = 0.05,
        on_path_prob: float = 0.8,
        seed: Optional[int] = None
    ):
        """
        Args:
            grid_shape: (rows, cols) 地图尺寸
            spawn_prob: 每步生成新障碍的概率
            initial_density: 初始障碍密度（占地图比例）
            on_path_prob: 障碍出现在路径上的概率（vs 随机位置）
            seed: 随机种子
        """
        self.rows, self.cols = grid_shape
        self.spawn_prob = spawn_prob
        self.initial_density = initial_density
        self.on_path_prob = on_path_prob

        # 存储所有永久障碍位置
        self.obstacles: Set[Tuple[int, int]] = set()

        # 记录每个障碍的生成步数（用于分析）
        self.obstacle_history: Dict[Tuple[int, int], int] = {}

        # 当前步数
        self.step_count = 0

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def reset(self) -> None:
        """重置，清除所有障碍"""
        self.obstacles.clear()
        self.obstacle_history.clear()
        self.step_count = 0

    def spawn_initial(self, empty_cells: List[Tuple[int, int]]) -> None:
        """
        生成初始永久障碍

        Args:
            empty_cells: 可用的空格子列表
        """
        num_obs = int(len(empty_cells) * self.initial_density)
        if num_obs > 0:
            selected = random.sample(empty_cells, min(num_obs, len(empty_cells)))
            for pos in selected:
                self._add_obstacle(pos, step=0)

    def spawn_step(
        self,
        empty_cells: List[Tuple[int, int]],
        cbs_paths: Optional[List[List[Tuple[int, int]]]] = None
    ) -> List[Tuple[int, int]]:
        """
        每步生成新障碍（模拟运营中掉落物品）

        Args:
            empty_cells: 当前可用的空格子
            cbs_paths: 可选，CBS 规划路径，障碍优先出现在路径上

        Returns:
            本步新生成的障碍位置列表
        """
        self.step_count += 1
        new_obstacles = []

        if random.random() >= self.spawn_prob:
            return new_obstacles

        # 决定障碍位置：路径上 vs 随机
        if cbs_paths and random.random() < self.on_path_prob:
            # 优先在 CBS 路径上生成
            path_cells = []
            for path in cbs_paths:
                # 取路径中后段（AGV 尚未到达的部分）
                future_idx = min(len(path) // 2, len(path) - 1)
                path_cells.extend(path[future_idx:])

            # 过滤掉已有障碍的位置
            available_path = [p for p in path_cells if p not in self.obstacles and p in empty_cells]

            if available_path:
                pos = random.choice(available_path)
                self._add_obstacle(pos, self.step_count)
                new_obstacles.append(pos)
                return new_obstacles

        # 随机位置生成
        available = [p for p in empty_cells if p not in self.obstacles]
        if available:
            pos = random.choice(available)
            self._add_obstacle(pos, self.step_count)
            new_obstacles.append(pos)

        return new_obstacles

    def _add_obstacle(self, pos: Tuple[int, int], step: int) -> None:
        """添加单个障碍"""
        self.obstacles.add(pos)
        self.obstacle_history[pos] = step

    def apply_to_grid(self, grid: np.ndarray) -> np.ndarray:
        """
        将永久障碍应用到地图

        Args:
            grid: 原始地图（0=空地, 1=静态障碍）

        Returns:
            更新后的地图（永久障碍标记为 1）
        """
        new_grid = grid.copy()
        for (i, j) in self.obstacles:
            if 0 <= i < self.rows and 0 <= j < self.cols:
                new_grid[i, j] = 1
        return new_grid

    def get_obstacle_count(self) -> int:
        """获取当前永久障碍数量"""
        return len(self.obstacles)

    def get_density(self) -> float:
        """获取当前障碍密度"""
        total_cells = self.rows * self.cols
        return len(self.obstacles) / total_cells if total_cells > 0 else 0.0

    def is_blocked(self, pos: Tuple[int, int]) -> bool:
        """检查某位置是否被永久障碍阻挡"""
        return pos in self.obstacles

    def get_info(self) -> dict:
        """获取障碍统计信息"""
        return {
            "count": len(self.obstacles),
            "density": self.get_density(),
            "step_count": self.step_count,
            "latest_spawn_step": max(self.obstacle_history.values()) if self.obstacle_history else 0
        }
